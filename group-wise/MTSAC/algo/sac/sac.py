"""This modules creates a sac model in PyTorch."""
# yapf: disable
from collections import deque
import copy

from dowel import tabular
import numpy as np
import torch
import torch.nn.functional as F

from garage import log_performance, obtain_evaluation_episodes, StepType
from garage.np.algos import RLAlgorithm
from garage.torch import as_torch_dict, global_device
import os
from copy import deepcopy as dp
import time
from datetime import datetime
from garage.torch import as_torch
# yapf: enable


class SAC(RLAlgorithm):
    """A SAC Model in Torch.

    Based on Soft Actor-Critic and Applications:
        https://arxiv.org/abs/1812.05905

    Soft Actor-Critic (SAC) is an algorithm which optimizes a stochastic
    policy in an off-policy way, forming a bridge between stochastic policy
    optimization and DDPG-style approaches.
    A central feature of SAC is entropy regularization. The policy is trained
    to maximize a trade-off between expected return and entropy, a measure of
    randomness in the policy. This has a close connection to the
    exploration-exploitation trade-off: increasing entropy results in more
    exploration, which can accelerate learning later on. It can also prevent
    the policy from prematurely converging to a bad local optimum.

    Args:
        policy (garage.torch.policy.Policy): Policy/Actor/Agent that is being
            optimized by SAC.
        qf1 (garage.torch.q_function.ContinuousMLPQFunction): QFunction/Critic
            used for actor/policy optimization. See Soft Actor-Critic and
            Applications.
        qf2 (garage.torch.q_function.ContinuousMLPQFunction): QFunction/Critic
            used for actor/policy optimization. See Soft Actor-Critic and
            Applications.
        replay_buffer (ReplayBuffer): Stores transitions that are previously
            collected by the sampler.
        sampler (garage.sampler.Sampler): Sampler.
        env_spec (EnvSpec): The env_spec attribute of the environment that the
            agent is being trained in.
        max_episode_length_eval (int or None): Maximum length of episodes used
            for off-policy evaluation. If None, defaults to
            `env_spec.max_episode_length`.
        gradient_steps_per_itr (int): Number of optimization steps that should
        gradient_steps_per_itr(int): Number of optimization steps that should
            occur before the training step is over and a new batch of
            transitions is collected by the sampler.
        fixed_alpha (float): The entropy/temperature to be used if temperature
            is not supposed to be learned.
        target_entropy (float): target entropy to be used during
            entropy/temperature optimization. If None, the default heuristic
            from Soft Actor-Critic Algorithms and Applications is used.
        initial_log_entropy (float): initial entropy/temperature coefficient
            to be used if a fixed_alpha is not being used (fixed_alpha=None),
            and the entropy/temperature coefficient is being learned.
        discount (float): Discount factor to be used during sampling and
            critic/q_function optimization.
        buffer_batch_size (int): The number of transitions sampled from the
            replay buffer that are used during a single optimization step.
        min_buffer_size (int): The minimum number of transitions that need to
            be in the replay buffer before training can begin.
        target_update_tau (float): coefficient that controls the rate at which
            the target q_functions update over optimization iterations.
        policy_lr (float): learning rate for policy optimizers.
        qf_lr (float): learning rate for q_function optimizers.
        reward_scale (float): reward scale. Changing this hyperparameter
            changes the effect that the reward from a transition will have
            during optimization.
        optimizer (torch.optim.Optimizer): optimizer to be used for
            policy/actor, q_functions/critics, and temperature/entropy
            optimizations.
        steps_per_epoch (int): Number of train_once calls per epoch.
        num_evaluation_episodes (int): The number of evaluation episodes used
            for computing eval stats at the end of every epoch.
        eval_env (Environment): environment used for collecting evaluation
            episodes. If None, a copy of the train env is used.
        use_deterministic_evaluation (bool): True if the trained policy
            should be evaluated deterministically.

    """

    def __init__(
            self,
            env_spec,
            policy,
            qf1,
            qf2,
            replay_buffer,
            replay_buffer_one,
            sampler,
            *,  # Everything after this is numbers.
            max_episode_length_eval=None,
            gradient_steps_per_itr,
            fixed_alpha=None,
            target_entropy=None,
            initial_log_entropy=0.,
            discount=0.99,
            buffer_batch_size=64,
            min_buffer_size=int(1e4),
            target_update_tau=5e-3,
            policy_lr=3e-4,
            qf_lr=3e-4,
            reward_scale=1.0,
            optimizer=torch.optim.Adam,
            steps_per_epoch=1,
            num_evaluation_episodes=10,
            eval_env=None,
            use_deterministic_evaluation=True,
            task_names=[],
            seed=1,
            save_dir="",
            num_tasks=10):

        self._qf1 = qf1
        self._qf2 = qf2
        self.replay_buffer = replay_buffer
        self._tau = target_update_tau
        self._policy_lr = policy_lr
        self._qf_lr = qf_lr
        self._initial_log_entropy = initial_log_entropy
        self._gradient_steps = gradient_steps_per_itr
        self._optimizer = optimizer
        self._num_evaluation_episodes = num_evaluation_episodes
        self._eval_env = eval_env
        self.seed = seed
        self.save_dir = save_dir
        self.num_tasks = num_tasks

        self._min_buffer_size = min_buffer_size
        self._steps_per_epoch = steps_per_epoch
        self._buffer_batch_size = buffer_batch_size
        self._discount = discount
        self._reward_scale = reward_scale
        self.max_episode_length = env_spec.max_episode_length
        self._max_episode_length_eval = env_spec.max_episode_length

        if max_episode_length_eval is not None:
            self._max_episode_length_eval = max_episode_length_eval
        self._use_deterministic_evaluation = use_deterministic_evaluation

        self.policy = policy
        self.env_spec = env_spec
        self.replay_buffer = replay_buffer
        self.replay_buffer_ones = [dp(replay_buffer_one) for _ in range(num_tasks)] 

        self._sampler = sampler

        self._reward_scale = reward_scale
        # use 2 target q networks
        self._target_qf1 = copy.deepcopy(self._qf1)
        self._target_qf2 = copy.deepcopy(self._qf2)
        self._policy_optimizer = self._optimizer(self.policy.parameters(),
                                                 lr=self._policy_lr)
        self._qf1_optimizer = self._optimizer(self._qf1.parameters(),
                                              lr=self._qf_lr)
        self._qf2_optimizer = self._optimizer(self._qf2.parameters(),
                                              lr=self._qf_lr)
        # automatic entropy coefficient tuning
        self._use_automatic_entropy_tuning = fixed_alpha is None
        self._fixed_alpha = fixed_alpha
        if self._use_automatic_entropy_tuning:
            if target_entropy:
                self._target_entropy = target_entropy
            else:
                self._target_entropy = -np.prod(
                    self.env_spec.action_space.shape).item()
            self._log_alpha = torch.Tensor([self._initial_log_entropy
                                            ]).requires_grad_()
            self._alpha_optimizer = optimizer([self._log_alpha],
                                              lr=self._policy_lr)
        else:
            self._log_alpha = torch.Tensor([self._fixed_alpha]).log()
        self.episode_rewards = deque(maxlen=30)

        self.task_names = task_names
        

        self.flag = 0
        
        self.step_for_look = 0

        self.set_file()

        
    
    def save_model(self, epoch):
        os.makedirs(self.save_dir, exist_ok=True)
        save_path = os.path.join(self.save_dir, f'model_epoch_{epoch}.pt')
        torch.save({
            'epoch': epoch,
            'policy_state_dict': self.policy.state_dict(),
            'qf1_state_dict': self._qf1.state_dict(),
            'qf2_state_dict': self._qf2.state_dict(),
            'target_qf1_state_dict': self._target_qf1.state_dict(),
            'target_qf2_state_dict': self._target_qf2.state_dict(),
            'log_alpha': self._log_alpha.detach().cpu().numpy(),
            'target_entropy': self._target_entropy,
            'qf1_optimizer_state_dict': self._qf1_optimizer.state_dict(),
            'qf2_optimizer_state_dict': self._qf2_optimizer.state_dict(),
            'policy_optimizer_state_dict': self._policy_optimizer.state_dict(),
            'alpha_optimizer_state_dict': self._alpha_optimizer.state_dict() if self._use_automatic_entropy_tuning else None,
        }, save_path)

    def load_model(self, load_path):
        checkpoint = torch.load(load_path, map_location='cpu')

        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self._qf1.load_state_dict(checkpoint['qf1_state_dict'])
        self._qf2.load_state_dict(checkpoint['qf2_state_dict'])
        self._target_qf1.load_state_dict(checkpoint['target_qf1_state_dict'])
        self._target_qf2.load_state_dict(checkpoint['target_qf2_state_dict'])

        self._log_alpha = torch.tensor(checkpoint['log_alpha'], dtype=torch.float32, requires_grad=True)

        self._target_entropy = checkpoint['target_entropy']

        self._qf1_optimizer.load_state_dict(checkpoint['qf1_optimizer_state_dict'])
        self._qf2_optimizer.load_state_dict(checkpoint['qf2_optimizer_state_dict'])
        self._policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self._alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer_state_dict'])

        print(f"✅ model load from {load_path} successfully")

    


    def set_file(self):
    
        path_abnormal_q = "output/abnormal/q"
        path_abnormal_q1 = "output/abnormal/q1"
        path_abnormal_q2 = "output/abnormal/q2"

        path_aff_q = "output/aff_onetime/q"
        path_aff_q1 = "output/aff_onetime/q1"
        path_aff_q2 = "output/aff_onetime/q2"

        paths = [path_abnormal_q,path_abnormal_q1,path_abnormal_q2,
                 path_aff_q,path_aff_q1,path_aff_q2]
        
        for path_name in paths:
            if not os.path.exists(path_name):
                os.makedirs(path_name,exist_ok=True)
        
        num_path = len(os.listdir(path=path_aff_q))
        nums = num_path+1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.abnormal_aff_q_file = f"{path_abnormal_q}/mt{self.num_tasks}_seed{self.seed}_{nums}_{timestamp}"
        self.abnormal_aff_q1_file = f"{path_abnormal_q1}/mt{self.num_tasks}_seed{self.seed}_{nums}_{timestamp}"
        self.abnormal_aff_q2_file = f"{path_abnormal_q2}/mt{self.num_tasks}_seed{self.seed}_{nums}_{timestamp}"

        self.aff_q_file = f"{path_aff_q}/mt{self.num_tasks}_seed{self.seed}_{nums}_{timestamp}"
        self.aff_q1_file = f"{path_aff_q1}/mt{self.num_tasks}_seed{self.seed}_{nums}_{timestamp}"
        self.aff_q2_file = f"{path_aff_q2}/mt{self.num_tasks}_seed{self.seed}_{nums}_{timestamp}"

    def get_features(self,trainer,nums,path_model,path_feature):
        if not self._eval_env:
            self._eval_env = trainer.get_env_copy()

        self.load_model(path_model)

        task_names=list(self.task_names)

        features_actor = {task:[] for task in task_names}
        features_q1 = {task:[] for task in task_names}
        features_q2 = {task:[] for task in task_names}

        trajectory = trainer.obtain_samples(
                    trainer.step_itr, nums)
        
        observations = {task:[] for task in self.task_names}
        actions = {task:[] for task in self.task_names}
        

        for path in trajectory:
            observations[task_names[path['env_infos']['task_id'][0]]].append(path['observations'])
            actions[task_names[path['env_infos']['task_id'][0]]].append(path['actions'])

        # for path in trajectory:
        #     observations[task_names[0]].append(path['observations'])
        #     actions[task_names[0]].append(path['actions'])


        for task,obs in observations.items():
            for i in range(len(obs)):
                with torch.no_grad():
                    ob = as_torch(obs[i])
                    action = as_torch(actions[task][i])
                    actor_feature = self.policy.get_features(ob).to('cpu')
                    qf1_feature = self._qf1.get_features(ob,action).to('cpu')
                    qf2_feature = self._qf2.get_features(ob,action).to('cpu')

                features_actor[task].append(actor_feature)
                features_q1[task].append(qf1_feature)
                features_q2[task].append(qf2_feature)
        
        actor_file = os.path.join(path_feature,"feature_actor.pt")
        qf1_file = os.path.join(path_feature,"feature_q1.pt")
        qf2_file = os.path.join(path_feature,"feature_q2.pt")

        torch.save(features_actor,actor_file)
        torch.save(features_q1,qf1_file)
        torch.save(features_q2,qf2_file)
        
      

    def train(self, trainer):
        """Obtain samplers and start actual training for each epoch.

        Args:
            trainer (Trainer): Gives the algorithm the access to
                :method:`~Trainer.step_epochs()`, which provides services
                such as snapshotting and sampler control.

        Returns:
            float: The average return in last epoch cycle.

        """
        if not self._eval_env:
            self._eval_env = trainer.get_env_copy()
        last_return = None
        for epoch in trainer.step_epochs():
            for _ in range(self._steps_per_epoch):
                if not (self.replay_buffer.n_transitions_stored >=
                        self._min_buffer_size):
                    batch_size = int(self._min_buffer_size)
                else:
                    batch_size = None
                trainer.step_episode = trainer.obtain_samples(
                    trainer.step_itr, batch_size)
                #print(len(trainer.step_episode))
                path_returns = []
                for path in trainer.step_episode:
                    self.replay_buffer.add_path(
                        dict(observation=path['observations'],
                             action=path['actions'],
                             reward=path['rewards'].reshape(-1, 1),
                             next_observation=path['next_observations'],
                             terminal=np.array([
                                 step_type == StepType.TERMINAL
                                 for step_type in path['step_types']
                             ]).reshape(-1, 1)))

                    self.replay_buffer_ones[path['env_infos']['task_id'][0]].add_path(
                        dict(observation=path['observations'],
                             action=path['actions'],
                             reward=path['rewards'].reshape(-1, 1),
                             next_observation=path['next_observations'],
                             terminal=np.array([
                                 step_type == StepType.TERMINAL
                                 for step_type in path['step_types']
                             ]).reshape(-1, 1)))
                    path_returns.append(sum(path['rewards']))
                assert len(path_returns) == len(trainer.step_episode)
                self.episode_rewards.append(np.mean(path_returns))
                for _ in range(self._gradient_steps):
                    policy_loss, qf1_loss, qf2_loss = self.train_once()
                    self.step_for_look += 1
                    if self.step_for_look > 10000 and self.step_for_look % 1000 == 0:
                        self.cal_aff()
                    

                    
            if epoch % 25 == 0:
                self.save_model(epoch)
            last_return = self._evaluate_policy(trainer.step_itr)
            self._log_statistics(policy_loss, qf1_loss, qf2_loss)
            tabular.record('TotalEnvSteps', trainer.total_env_steps)
            trainer.step_itr += 1
        
    
        return np.mean(last_return)

    def cal_aff(self):
        print("calculating.......")
        start_time = time.time()

        saved_policy_state = copy.deepcopy(self.policy.state_dict())
        saved_qf1_state = copy.deepcopy(self._qf1.state_dict())
        saved_qf2_state = copy.deepcopy(self._qf2.state_dict())
        saved_target_qf1_state = copy.deepcopy(self._target_qf1.state_dict())
        saved_target_qf2_state = copy.deepcopy(self._target_qf2.state_dict())
        saved_log_alpha = self._log_alpha.detach().clone()
        saved_policy_opt_state = copy.deepcopy(self._policy_optimizer.state_dict())
        saved_qf1_opt_state = copy.deepcopy(self._qf1_optimizer.state_dict())
        saved_qf2_opt_state = copy.deepcopy(self._qf2_optimizer.state_dict())
        saved_alpha_opt_state = copy.deepcopy(self._alpha_optimizer.state_dict())

        
        samples = []
        q_before_list = []
        q1_before_list = []
        q2_before_list = []
        with torch.no_grad():
            for index in range(self.num_tasks):
                sample_data = self.sample_from_buffer(index,100)
                samples.append(sample_data)
                obs = sample_data['observation']
                actions = sample_data['action']

                q1_before = self._qf1(obs,actions)
                q2_before = self._qf2(obs,actions)
                q_before = torch.min(q1_before,q2_before)
                #print(len(q1_pred))
                q_before_list.append(q_before)
                q1_before_list.append(q1_before)
                q2_before_list.append(q2_before)

        aff_one_time_q={
                index:{index1:0. for index1 in range(self.num_tasks)}
                for index in range(self.num_tasks)
            }

        
        aff_one_time_q1 = dp(aff_one_time_q)
        aff_one_time_q2 = dp(aff_one_time_q)
        

        for index1 in range(self.num_tasks):
            self.train_once_onetask(index1,128*3)
            with torch.no_grad():
                for index2 in range(self.num_tasks):
                    sample_one = samples[index2]

                    obs_one = sample_one['observation']
                    action_one = sample_one['action']
                    
                    q1_after = self._qf1(obs_one, action_one)
                    q2_after = self._qf2(obs_one, action_one)
                    q_after = torch.min(q1_after,q2_after)
                    
        
                    aff_q = (q_after-q_before_list[index2])/torch.abs(q_before_list[index2])
                    aff_q1 = (q1_after-q1_before_list[index2])/torch.abs(q1_before_list[index2])
                    aff_q2 = (q2_after-q2_before_list[index2])/torch.abs(q2_before_list[index2])
                    
                    
                    abnormal_indices_aff_q = torch.where(torch.abs(aff_q)>1)[0]
                    if(len(abnormal_indices_aff_q) > 0):
                        mask = torch.ones_like(aff_q,dtype=torch.bool)
                        mask[abnormal_indices_aff_q] = False
                        aff_abnormal_q ={f"{index1}-{index2}:{aff_q[abnormal_indices_aff_q].tolist()}"}
                        with open(self.abnormal_aff_q_file,"a+",encoding="utf-8") as f:
                            f.write(f"timesteps:{self.step_for_look} abnormal:{aff_abnormal_q}\n")
                        aff_q = aff_q[mask]
                    abnormal_indices_aff_q1 = torch.where(torch.abs(aff_q1)>1)[0]
                    if(len(abnormal_indices_aff_q1) > 0):
                        mask = torch.ones_like(aff_q1,dtype=torch.bool)
                        mask[abnormal_indices_aff_q1] = False
                        aff_abnormal_q1 ={f"{index1}-{index2}:{aff_q1[abnormal_indices_aff_q1].tolist()}"}
                        with open(self.abnormal_aff_q1_file,"a+",encoding="utf-8") as f:
                            f.write(f"timesteps:{self.step_for_look} abnormal:{aff_abnormal_q1}\n")
                        aff_q1 = aff_q1[mask]
                    abnormal_indices_aff_q2 = torch.where(torch.abs(aff_q2)>1)[0]
                    if(len(abnormal_indices_aff_q2) > 0):
                        mask = torch.ones_like(aff_q2,dtype=torch.bool)
                        mask[abnormal_indices_aff_q2] = False
                        aff_abnormal_q2 ={f"{index1}-{index2}:{aff_q2[abnormal_indices_aff_q2].tolist()}"}
                        with open(self.abnormal_aff_q2_file,"a+",encoding="utf-8") as f:
                            f.write(f"timesteps:{self.step_for_look} abnormal:{aff_abnormal_q2}\n")
                        aff_q2 = aff_q2[mask]

                    aff_one_time_q[index1][index2] = torch.mean(aff_q).item()
                    aff_one_time_q1[index1][index2] = torch.mean(aff_q1).item()
                    aff_one_time_q2[index1][index2] = torch.mean(aff_q2).item()
                

            with torch.no_grad():
                self.policy.load_state_dict(saved_policy_state)
                self._qf1.load_state_dict(saved_qf1_state)
                self._qf2.load_state_dict(saved_qf2_state)
                self._target_qf1.load_state_dict(saved_target_qf1_state)
                self._target_qf2.load_state_dict(saved_target_qf2_state)
                self._policy_optimizer.load_state_dict(saved_policy_opt_state)
                self._qf1_optimizer.load_state_dict(saved_qf1_opt_state)
                self._qf2_optimizer.load_state_dict(saved_qf2_opt_state)
                self._alpha_optimizer.load_state_dict(saved_alpha_opt_state)

            self._log_alpha.data.copy_(saved_log_alpha)
        end_time = time.time()


        
        with open(self.aff_q_file,"a+",encoding="utf-8") as f:
            f.write(f"step{self.step_for_look} time{end_time-start_time}  Affinity{aff_one_time_q}\n")
    
        with open(self.aff_q1_file,"a+",encoding="utf-8") as f:
            f.write(f"step{self.step_for_look} time{end_time-start_time}  Affinity{aff_one_time_q1}\n")
        
        with open(self.aff_q2_file,"a+",encoding="utf-8") as f:
            f.write(f"step{self.step_for_look} time{end_time-start_time}  Affinity{aff_one_time_q2}\n")





    def sample_from_buffer(self,index,nums):
        # if self.replay_buffer_ones[index].n_transitions_stored >= self._min_buffer_size:
        samples = self.replay_buffer_ones[index].sample_transitions(
                nums)
        samples = as_torch_dict(samples)
        return samples
        
    def train_once_onetask(self,index,nums):
        #for _ in range(20):
        samples = self.sample_from_buffer(index,nums)
        policy_loss, qf1_loss, qf2_loss = self.optimize_policy(samples)


    def train_once(self, itr=None, paths=None):
        """Complete 1 training iteration of SAC.

        Args:
            itr (int): Iteration number. This argument is deprecated.
            paths (list[dict]): A list of collected paths.
                This argument is deprecated.

        Returns:
            torch.Tensor: loss from actor/policy network after optimization.
            torch.Tensor: loss from 1st q-function after optimization.
            torch.Tensor: loss from 2nd q-function after optimization.

        """
        del itr
        del paths
        if self.replay_buffer.n_transitions_stored >= self._min_buffer_size:
            samples = self.replay_buffer.sample_transitions(
                self._buffer_batch_size)
            samples = as_torch_dict(samples)
            #print(len(samples))
            policy_loss, qf1_loss, qf2_loss = self.optimize_policy(samples)
            self._update_targets()

        return policy_loss, qf1_loss, qf2_loss

    def _get_log_alpha(self, samples_data):
        """Return the value of log_alpha.

        Args:
            samples_data (dict): Transitions(S,A,R,S') that are sampled from
                the replay buffer. It should have the keys 'observation',
                'action', 'reward', 'terminal', and 'next_observations'.

        This function exists in case there are versions of sac that need
        access to a modified log_alpha, such as multi_task sac.

        Note:
            samples_data's entries should be torch.Tensor's with the following
            shapes:
                observation: :math:`(N, O^*)`
                action: :math:`(N, A^*)`
                reward: :math:`(N, 1)`
                terminal: :math:`(N, 1)`
                next_observation: :math:`(N, O^*)`

        Returns:
            torch.Tensor: log_alpha

        """
        del samples_data
        log_alpha = self._log_alpha
        return log_alpha

    def _temperature_objective(self, log_pi, samples_data):
        """Compute the temperature/alpha coefficient loss.

        Args:
            log_pi(torch.Tensor): log probability of actions that are sampled
                from the replay buffer. Shape is (1, buffer_batch_size).
            samples_data (dict): Transitions(S,A,R,S') that are sampled from
                the replay buffer. It should have the keys 'observation',
                'action', 'reward', 'terminal', and 'next_observations'.

        Note:
            samples_data's entries should be torch.Tensor's with the following
            shapes:
                observation: :math:`(N, O^*)`
                action: :math:`(N, A^*)`
                reward: :math:`(N, 1)`
                terminal: :math:`(N, 1)`
                next_observation: :math:`(N, O^*)`

        Returns:
            torch.Tensor: the temperature/alpha coefficient loss.

        """
        alpha_loss = 0
        if self._use_automatic_entropy_tuning:
            alpha_loss = (-(self._get_log_alpha(samples_data)) *
                          (log_pi.detach() + self._target_entropy)).mean()
        return alpha_loss

    def _actor_objective(self, samples_data, new_actions, log_pi_new_actions):
        """Compute the Policy/Actor loss.

        Args:
            samples_data (dict): Transitions(S,A,R,S') that are sampled from
                the replay buffer. It should have the keys 'observation',
                'action', 'reward', 'terminal', and 'next_observations'.
            new_actions (torch.Tensor): Actions resampled from the policy based
                based on the Observations, obs, which were sampled from the
                replay buffer. Shape is (action_dim, buffer_batch_size).
            log_pi_new_actions (torch.Tensor): Log probability of the new
                actions on the TanhNormal distributions that they were sampled
                from. Shape is (1, buffer_batch_size).

        Note:
            samples_data's entries should be torch.Tensor's with the following
            shapes:
                observation: :math:`(N, O^*)`
                action: :math:`(N, A^*)`
                reward: :math:`(N, 1)`
                terminal: :math:`(N, 1)`
                next_observation: :math:`(N, O^*)`

        Returns:
            torch.Tensor: loss from the Policy/Actor.

        """
        obs = samples_data['observation']
        with torch.no_grad():
            alpha = self._get_log_alpha(samples_data).exp()
        min_q_new_actions = torch.min(self._qf1(obs, new_actions),
                                      self._qf2(obs, new_actions))
        policy_objective = ((alpha * log_pi_new_actions) -
                            min_q_new_actions.flatten()).mean()
        return policy_objective

    def _critic_objective(self, samples_data):
        """Compute the Q-function/critic loss.

        Args:
            samples_data (dict): Transitions(S,A,R,S') that are sampled from
                the replay buffer. It should have the keys 'observation',
                'action', 'reward', 'terminal', and 'next_observations'.

        Note:
            samples_data's entries should be torch.Tensor's with the following
            shapes:
                observation: :math:`(N, O^*)`
                action: :math:`(N, A^*)`
                reward: :math:`(N, 1)`
                terminal: :math:`(N, 1)`
                next_observation: :math:`(N, O^*)`

        Returns:
            torch.Tensor: loss from 1st q-function after optimization.
            torch.Tensor: loss from 2nd q-function after optimization.

        """
        obs = samples_data['observation']
        actions = samples_data['action']
        rewards = samples_data['reward'].flatten()
        terminals = samples_data['terminal'].flatten()
        next_obs = samples_data['next_observation']
        with torch.no_grad():
            alpha = self._get_log_alpha(samples_data).exp()

        q1_pred = self._qf1(obs, actions)
        q2_pred = self._qf2(obs, actions)

        new_next_actions_dist = self.policy(next_obs)[0]
        new_next_actions_pre_tanh, new_next_actions = (
            new_next_actions_dist.rsample_with_pre_tanh_value())
        new_log_pi = new_next_actions_dist.log_prob(
            value=new_next_actions, pre_tanh_value=new_next_actions_pre_tanh)

        target_q_values = torch.min(
            self._target_qf1(next_obs, new_next_actions),
            self._target_qf2(
                next_obs, new_next_actions)).flatten() - (alpha * new_log_pi)
        with torch.no_grad():
            q_target = rewards * self._reward_scale + (
                1. - terminals) * self._discount * target_q_values
        qf1_loss = F.mse_loss(q1_pred.flatten(), q_target)
        qf2_loss = F.mse_loss(q2_pred.flatten(), q_target)

        return qf1_loss, qf2_loss

    def _update_targets(self):
        """Update parameters in the target q-functions."""
        target_qfs = [self._target_qf1, self._target_qf2]
        qfs = [self._qf1, self._qf2]
        for target_qf, qf in zip(target_qfs, qfs):
            for t_param, param in zip(target_qf.parameters(), qf.parameters()):
                t_param.data.copy_(t_param.data * (1.0 - self._tau) +
                                   param.data * self._tau)

    def optimize_policy(self, samples_data):
        """Optimize the policy q_functions, and temperature coefficient.

        Args:
            samples_data (dict): Transitions(S,A,R,S') that are sampled from
                the replay buffer. It should have the keys 'observation',
                'action', 'reward', 'terminal', and 'next_observations'.

        Note:
            samples_data's entries should be torch.Tensor's with the following
            shapes:
                observation: :math:`(N, O^*)`
                action: :math:`(N, A^*)`
                reward: :math:`(N, 1)`
                terminal: :math:`(N, 1)`
                next_observation: :math:`(N, O^*)`

        Returns:
            torch.Tensor: loss from actor/policy network after optimization.
            torch.Tensor: loss from 1st q-function after optimization.
            torch.Tensor: loss from 2nd q-function after optimization.

        """
        obs = samples_data['observation']
        qf1_loss, qf2_loss = self._critic_objective(samples_data)

        self._qf1_optimizer.zero_grad()
        qf1_loss.backward()
        self._qf1_optimizer.step()

        self._qf2_optimizer.zero_grad()
        qf2_loss.backward()
        self._qf2_optimizer.step()

        action_dists = self.policy(obs)[0]
        new_actions_pre_tanh, new_actions = (
            action_dists.rsample_with_pre_tanh_value())
        log_pi_new_actions = action_dists.log_prob(
            value=new_actions, pre_tanh_value=new_actions_pre_tanh)

        policy_loss = self._actor_objective(samples_data, new_actions,
                                            log_pi_new_actions)
        self._policy_optimizer.zero_grad()
        policy_loss.backward()

        self._policy_optimizer.step()

        if self._use_automatic_entropy_tuning:
            alpha_loss = self._temperature_objective(log_pi_new_actions,
                                                     samples_data)
            self._alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self._alpha_optimizer.step()

        return policy_loss, qf1_loss, qf2_loss

    def _evaluate_policy(self, epoch):
        """Evaluate the performance of the policy via deterministic sampling.

            Statistics such as (average) discounted return and success rate are
            recorded.

        Args:
            epoch (int): The current training epoch.

        Returns:
            float: The average return across self._num_evaluation_episodes
                episodes

        """
        eval_episodes = obtain_evaluation_episodes(
            self.policy,
            self._eval_env,
            self._max_episode_length_eval,
            num_eps=self._num_evaluation_episodes,
            deterministic=self._use_deterministic_evaluation)
        last_return = log_performance(epoch,
                                      eval_episodes,
                                      discount=self._discount)
        return last_return

    def _log_statistics(self, policy_loss, qf1_loss, qf2_loss):
        """Record training statistics to dowel such as losses and returns.

        Args:
            policy_loss (torch.Tensor): loss from actor/policy network.
            qf1_loss (torch.Tensor): loss from 1st qf/critic network.
            qf2_loss (torch.Tensor): loss from 2nd qf/critic network.

        """
        with torch.no_grad():
            tabular.record('AlphaTemperature/mean',
                           self._log_alpha.exp().mean().item())
        tabular.record('Policy/Loss', policy_loss.item())
        tabular.record('QF/{}'.format('Qf1Loss'), float(qf1_loss))
        tabular.record('QF/{}'.format('Qf2Loss'), float(qf2_loss))
        tabular.record('ReplayBuffer/buffer_size',
                       self.replay_buffer.n_transitions_stored)
        tabular.record('Average/TrainAverageReturn',
                       np.mean(self.episode_rewards))

    @property
    def networks(self):
        """Return all the networks within the model.

        Returns:
            list: A list of networks.

        """
        return [
            self.policy, self._qf1, self._qf2, self._target_qf1,
            self._target_qf2
        ]

    def to(self, device=None):
        """Put all the networks within the model on device.

        Args:
            device (str): ID of GPU or CPU.

        """
        if device is None:
            device = global_device()
        for net in self.networks:
            net.to(device)
        if not self._use_automatic_entropy_tuning:
            self._log_alpha = torch.Tensor([self._fixed_alpha
                                            ]).log().to(device)
        else:
            self._log_alpha = torch.Tensor([self._initial_log_entropy
                                            ]).to(device).requires_grad_()
            self._alpha_optimizer = self._optimizer([self._log_alpha],
                                                    lr=self._policy_lr)
