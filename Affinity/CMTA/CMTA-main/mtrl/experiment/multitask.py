# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""`Experiment` class manages the lifecycle of a multi-task model."""

import time
from typing import Dict, List, Tuple

import hydra
import numpy as np
import torch

from mtrl.agent import utils as agent_utils
from mtrl.env.types import EnvType
from mtrl.env.vec_env import VecEnv  # type: ignore
from mtrl.experiment import experiment
from mtrl.utils.types import ConfigType, EnvMetaDataType, EnvsDictType, ListConfigType
from mtrl.logger import AverageMeter1
import pdb
from torch.utils.tensorboard import SummaryWriter
import os
from datetime import datetime
import time
from copy import deepcopy as dp

class Experiment(experiment.Experiment):
    def __init__(self, config: ConfigType, experiment_id: str = "0"):
        """Experiment Class to manage the lifecycle of a multi-task model.

        Args:
            config (ConfigType):
            experiment_id (str, optional): Defaults to "0".
        """
        super().__init__(config, experiment_id)
        self.eval_modes_to_env_ids = self.create_eval_modes_to_env_ids()
        self.should_reset_env_manually = False
        self.metrics_to_track = {
            x[0] for x in self.config.metrics["train"] if not x[0].endswith("_")
        }
        self.seed = config['setup']['seed']
        self.num_envs_1 = self.config.env.num_envs
        self.accuracy = AverageMeter1(1)
        self.set_file()

    def set_file(self):
        path_aff_q = "../../../output/aff_onetime/q"
        path_aff_q1 = "../../../output/aff_onetime/q1"
        path_aff_q2 = "../../../output/aff_onetime/q2"

        path_abnormal_aff_q = "../../../output/abnormal/q"
        path_abnormal_aff_q1 = "../../../output/abnormal/q1"
        path_abnormal_aff_q2 = "../../../output/abnormal/q2"

        paths = [path_aff_q,path_aff_q1,path_aff_q2,path_abnormal_aff_q,path_abnormal_aff_q1,path_abnormal_aff_q2]

        for path_name in paths:
            if not os.path.exists(path_name):
                os.makedirs(path_name,exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        num_path1=len(os.listdir(path=path_aff_q))
        
        nums = num_path1+1
        
        self.aff_q_file = f"{path_aff_q}/mt{self.num_envs_1}_seed{self.seed}_{nums}_{timestamp}"
        self.aff_q1_file = f"{path_aff_q1}/mt{self.num_envs_1}_seed{self.seed}_{nums}_{timestamp}"
        self.aff_q2_file = f"{path_aff_q2}/mt{self.num_envs_1}_seed{self.seed}_{nums}_{timestamp}"

        self.abnormal_aff_q_file = f"{path_abnormal_aff_q}/mt{self.num_envs_1}_seed{self.seed}_{nums}_{timestamp}"
        self.abnormal_aff_q1_file = f"{path_abnormal_aff_q1}/mt{self.num_envs_1}_seed{self.seed}_{nums}_{timestamp}"
        self.abnormal_aff_q2_file = f"{path_abnormal_aff_q2}/mt{self.num_envs_1}_seed{self.seed}_{nums}_{timestamp}"


    def build_envs(self) -> Tuple[EnvsDictType, EnvMetaDataType]:
        """Build environments and return env-related metadata"""
        if "dmcontrol" not in self.config.env.name:
            raise NotImplementedError
        envs: EnvsDictType = {}
        mode = "train"
        env_id_list = self.config.env[mode]
        num_envs = len(env_id_list)
        seed_list = list(range(1, num_envs + 1))
        mode_list = [mode for _ in range(num_envs)]

        envs[mode] = hydra.utils.instantiate(
            self.config.env.builder,
            env_id_list=env_id_list,
            seed_list=seed_list, 
            mode_list=mode_list,
        )
        envs["eval"] = self._create_dmcontrol_vec_envs_for_eval()
        metadata = self.get_env_metadata(env=envs["train"])
        return envs, metadata

    def create_eval_modes_to_env_ids(self) -> Dict[str, List[int]]:
        """Map each eval mode to a list of environment index.

            The eval modes are of the form `eval_xyz` where `xyz` specifies
            the specific type of evaluation. For example. `eval_interpolation`
            means that we are using interpolation environments for evaluation.
            The eval moe can also be set to just `eval`.

        Returns:
            Dict[str, List[int]]: dictionary with different eval modes as
                keys and list of environment index as values.
        """
        eval_modes_to_env_ids: Dict[str, List[int]] = {}
        eval_modes = [
            key for key in self.config.metrics.keys() if not key.startswith("train")
        ]
        for mode in eval_modes:
            # todo: add support for mode == "eval"
            if "_" in mode:
                _mode, _submode = mode.split("_")
                env_ids = self.config.env[_mode][_submode]
                eval_modes_to_env_ids[mode] = env_ids
            elif mode != "eval":
                raise ValueError(f"eval mode = `{mode}`` is not supported.")
        return eval_modes_to_env_ids

    def _create_dmcontrol_vec_envs_for_eval(self) -> EnvType:
        """Method to create the vec env with multiple copies of the same
        environment. It is useful when evaluating the agent multiple times
        in the same env.

        The vec env is organized as follows - number of modes x number of tasks per mode x number of episodes per task

        """

        env_id_list: List[str] = []
        seed_list: List[int] = []
        mode_list: List[str] = []
        num_episodes_per_env = self.config.experiment.num_eval_episodes
        for mode in self.config.metrics.keys():
            if mode == "train":
                continue

            if "_" in mode:
                _mode, _submode = mode.split("_")
                if _mode != "eval":
                    raise ValueError("`mode` does not start with `eval_`")
                if not isinstance(self.config.env.eval, ConfigType):
                    raise ValueError(
                        f"""`self.config.env.eval` should either be a DictConfig.
                        Detected type is {type(self.config.env.eval)}"""
                    )
                if _submode in self.config.env.eval:
                    for _id in self.config.env[_mode][_submode]:
                        env_id_list += [_id for _ in range(num_episodes_per_env)]
                        seed_list += list(range(1, num_episodes_per_env + 1))
                        mode_list += [_submode for _ in range(num_episodes_per_env)]
            elif mode == "eval":
                if isinstance(self.config.env.eval, ListConfigType):
                    for _id in self.config.env[mode]:
                        env_id_list += [_id for _ in range(num_episodes_per_env)]
                        seed_list += list(range(1, num_episodes_per_env + 1))
                        mode_list += [mode for _ in range(num_episodes_per_env)]
            else:
                raise ValueError(f"eval mode = `{mode}` is not supported.")
        env = hydra.utils.instantiate(
            self.config.env.builder,
            env_id_list=env_id_list,
            seed_list=seed_list,
            mode_list=mode_list,
        )

        return env

    def run(self):
        """Run the experiment."""
        exp_config = self.config.experiment

        vec_env = self.envs["train"]

        Writer = SummaryWriter("../../../eval_summary")

        episode_reward, episode_step, done = [
            np.full(shape=vec_env.num_envs, fill_value=fill_value)
            for fill_value in [0.0, 0, True]
        ]  # (num_envs, 1)

        if "success" in self.metrics_to_track:
            success = np.full(shape=vec_env.num_envs, fill_value=0.0)

        info = {}

        assert self.start_step >= 0
        episode = self.start_step // self.max_episode_steps

        begin_time = time.time()

        start_time = time.time()

        multitask_obs = vec_env.reset()  # (num_envs, 9, 84, 84)
        env_indices = multitask_obs["task_obs"]

        train_mode = ["train" for _ in range(vec_env.num_envs)]
 
        hidden = self.agent.get_initial_states()   
        multitask_obs["hidden"] = hidden

        if exp_config.eval_only:
            eval_step = self.start_step
  
            eval_num = 10
            success_eval = 0
            # num of eval times
            for i in range(eval_num):                
                success_eval += self.evaluate_vec_env_of_tasks(
                        vec_env=self.envs["eval"], step=self.start_step+i, episode=episode,writer = Writer
                    )
            success_eval_ave = success_eval / eval_num  
            print(f'ave_success: ***{success_eval_ave}***')
        else:
            for step in range(self.start_step, exp_config.num_train_steps):
                if step > 10000 and step % 1000 == 0:
                    self.cal_aff(step)
                if step % self.max_episode_steps == 0:  # todo
                    if step > 0:
                        if "success" in self.metrics_to_track:
                            print('success:',success)
                            success = (success > 0).astype("float")
                            for index, _ in enumerate(env_indices):
                                # pdb.set_trace()
                                self.logger.log(
                                    f"train/success_env_index_{index}",
                                    success[index],
                                    step,
                                )
                            self.logger.log("train/success", success.mean(), step)
    
                        self.logger.log("train/duration", time.time() - start_time, step)
                        self.logger.log("train/hours", (time.time() - begin_time)/3600, step)
                        start_time = time.time()
                        self.logger.dump(step)
    
                    # evaluate agent periodically
                    # if step % exp_config.eval_freq == 0 and step > 0:
                    if step % exp_config.eval_freq == 0:
                        _ = self.evaluate_vec_env_of_tasks(
                            vec_env=self.envs["eval"], step=step, episode=episode,writer = Writer
                        )
                        if step % 100000 == 0:
                            self.agent.save(
                                self.model_dir,
                                step=step,
                                retain_last_n=exp_config.save.model.retain_last_n,
                            )
                        if exp_config.save.buffer.should_save:
                            self.replay_buffer.save(
                                self.buffer_dir,
                                size_per_chunk=exp_config.save.buffer.size_per_chunk,
                                num_samples_to_save=exp_config.save.buffer.num_samples_to_save,
                            )

                    episode += 1
                    episode_reward = np.full(shape=vec_env.num_envs, fill_value=0.0)
                    if "success" in self.metrics_to_track:
                        success = np.full(shape=vec_env.num_envs, fill_value=0.0)
    
                    self.logger.log("train/episode", episode, step)
    
                if step < exp_config.init_steps:
                    action = np.asarray(
                        [self.action_space.sample() for _ in range(vec_env.num_envs)]
                    )  # (num_envs, action_dim)
                    with agent_utils.eval_mode(self.agent):
                        # multitask_obs = {"env_obs": obs, "task_obs": env_indices}
                        _, next_hidden = self.agent.sample_action(
                            multitask_obs=multitask_obs,
                            modes=[
                                train_mode,
                            ],
                        )  # (num_envs, action_dim)
                
    
                else:
                    with agent_utils.eval_mode(self.agent):
                        # multitask_obs = {"env_obs": obs, "task_obs": env_indices}
                        action, next_hidden = self.agent.sample_action(
                            multitask_obs=multitask_obs,
                            modes=[
                                train_mode,
                            ],
                        )  # (num_envs, action_dim)
                
                # run training update
                if step >= exp_config.init_steps and step % 1 == 0:
                    num_updates = (
                        1
                    )
                    for _ in range(num_updates):
                        self.agent.update(self.replay_buffer, self.logger, step)
                next_multitask_obs, reward, done, info = vec_env.step(action)
                next_multitask_obs["hidden"] = next_hidden
                if self.should_reset_env_manually:
                    if (episode_step[0] + 1) % self.max_episode_steps == 0:
                        # we do a +2 because we started the counting from 0 and episode_step is incremented after updating the buffer
                        next_multitask_obs = vec_env.reset()
                        next_multitask_obs["hidden"] = self.agent.get_initial_states()  
       
                episode_reward += reward
                if "success" in self.metrics_to_track:
                    # success += np.asarray([x["success"] for x in info])
                    success += np.asarray([x for x in info['success']])
                    # success = (success > 0).astype("float")
                # allow infinite bootstrap
                for index, env_index in enumerate(env_indices):
                    done_bool = (
                        0
                        if episode_step[index] + 1 == self.max_episode_steps
                        else float(done[index])
                    )
                     
                    if index not in self.envs_to_exclude_during_training:
                        if success[index] <= 150 and step >= 0.5 * exp_config.init_steps :
                            self.replay_buffer.add(
                                multitask_obs["env_obs"][index],
                                action[index],
                                reward[index],
                                next_multitask_obs["env_obs"][index],
                                done_bool,
                                env_index, # task_obs
                                multitask_obs["hidden"][0][0][index] if self.recurrent else None,
                                multitask_obs["hidden"][1][0][index] if self.recurrent else None,
                                next_multitask_obs["hidden"][0][0][index] if self.recurrent else None,
                                next_multitask_obs["hidden"][1][0][index] if self.recurrent else None,
                            )
                            self.replay_buffer_ones[index].add(
                                multitask_obs["env_obs"][index],
                                action[index],
                                reward[index],
                                next_multitask_obs["env_obs"][index],
                                done_bool,
                                env_index, # task_obs
                                multitask_obs["hidden"][0][0][index] if self.recurrent else None,
                                multitask_obs["hidden"][1][0][index] if self.recurrent else None,
                                next_multitask_obs["hidden"][0][0][index] if self.recurrent else None,
                                next_multitask_obs["hidden"][1][0][index] if self.recurrent else None,
                            )
    
                multitask_obs = next_multitask_obs
                episode_step += 1
            Writer.close()
            self.replay_buffer.delete_from_filesystem(self.buffer_dir)
            self.close_envs()

    def cal_aff(self,step):
        start_time = time.time()
        saved_actor_dict = dp(self.agent.actor.state_dict())
        saved_critic_dict = dp(self.agent.critic.state_dict())
        saved_task_encoder_dict = dp(self.agent.task_encoder.state_dict())
        saved_critic_target_dict = dp(self.agent.critic_target.state_dict())
        saved_log_alpha = self.agent.log_alpha.detach().clone()
        saved_pf_optimizer = dp(self.agent.actor_optimizer.state_dict())
        saved_qf_optimizer = dp(self.agent.critic_optimizer.state_dict())
        saved_task_encoder_optimizer = dp(self.agent.task_encoder_optimizer.state_dict())
        saved_log_alpha_optimizer = dp(self.agent.log_alpha_optimizer.state_dict())

        samples = []
        q_before_list = []
        q1_before_list = []
        q2_before_list = []

        for index in range(self.num_envs_1):
            sample_data = self.sample_from_buffer(index,batch_size = 100)
            samples.append(sample_data)
            
            q1_before,q2_before = self.agent.get_Q_value(sample_data)
            q1_before = q1_before.squeeze(-1)
            q2_before = q2_before.squeeze(-1)
            q_before = torch.min(q1_before,q2_before)
            q_before_list.append(q_before)
            q1_before_list.append(q1_before)
            q2_before_list.append(q2_before)

        aff_one_time_q = {
            index:{index1:0. for index1 in range(self.num_envs_1)}
            for index in range(self.num_envs_1)
        }


        
        aff_one_time_q1 = dp(aff_one_time_q)
        aff_one_time_q2 = dp(aff_one_time_q)     

        for index1 in range(self.num_envs_1):
            self.agent.update_no_encoder(self.replay_buffer_ones[index1],self.logger,1,batch_size = 128*3)
            
            for index2 in range(self.num_envs_1):
                sample_one = samples[index2]

                q1_after,q2_after = self.agent.get_Q_value(sample_one)
                q1_after = q1_after.squeeze(-1)
                q2_after = q2_after.squeeze(-1)
                q_after = torch.min(q1_after,q2_after)

                aff_q = (q_after - q_before_list[index2])/torch.abs(q_before_list[index2])
                aff_q1 = (q1_after - q1_before_list[index2])/torch.abs(q1_before_list[index2])
                aff_q2 = (q2_after - q2_before_list[index2])/torch.abs(q2_before_list[index2])

                abnormal_indices_aff_q = torch.where(torch.abs(aff_q)>1)[0]
                if(len(abnormal_indices_aff_q) > 0):
                    mask = torch.ones_like(aff_q,dtype=torch.bool)
                    mask[abnormal_indices_aff_q] = False
                    aff_abnormal_q ={f"{index1}-{index2}:{aff_q[abnormal_indices_aff_q].tolist()}"}
                    with open(self.abnormal_aff_q_file,"a+",encoding="utf-8") as f:
                        f.write(f"timesteps:{step} abnormal:{aff_abnormal_q}\n")
                    aff_q = aff_q[mask]
                abnormal_indices_aff_q1 = torch.where(torch.abs(aff_q1)>1)[0]
                if(len(abnormal_indices_aff_q1) > 0):
                    mask = torch.ones_like(aff_q1,dtype=torch.bool)
                    mask[abnormal_indices_aff_q1] = False
                    aff_abnormal_q1 ={f"{index1}-{index2}:{aff_q1[abnormal_indices_aff_q1].tolist()}"}
                    with open(self.abnormal_aff_q1_file,"a+",encoding="utf-8") as f:
                        f.write(f"timesteps:{step} abnormal:{aff_abnormal_q1}\n")
                    aff_q1 = aff_q1[mask]
                abnormal_indices_aff_q2 = torch.where(torch.abs(aff_q2)>1)[0]
                if(len(abnormal_indices_aff_q2) > 0):
                    mask = torch.ones_like(aff_q2,dtype=torch.bool)
                    mask[abnormal_indices_aff_q2] = False
                    aff_abnormal_q2 ={f"{index1}-{index2}:{aff_q2[abnormal_indices_aff_q2].tolist()}"}
                    with open(self.abnormal_aff_q2_file,"a+",encoding="utf-8") as f:
                        f.write(f"timesteps:{step} abnormal:{aff_abnormal_q2}\n")
                    aff_q2 = aff_q2[mask]

                aff_one_time_q[index1][index2] = torch.mean(aff_q).item()
                aff_one_time_q1[index1][index2] = torch.mean(aff_q1).item()
                aff_one_time_q2[index1][index2] = torch.mean(aff_q2).item()
            
            with torch.no_grad():
                self.agent.actor.load_state_dict(saved_actor_dict)
                self.agent.critic.load_state_dict(saved_critic_dict)
                self.agent.task_encoder.load_state_dict(saved_task_encoder_dict)
                self.agent.critic_target.load_state_dict(saved_critic_target_dict)
                self.agent.actor_optimizer.load_state_dict(saved_pf_optimizer)
                self.agent.critic_optimizer.load_state_dict(saved_qf_optimizer)
                self.agent.task_encoder_optimizer.load_state_dict(saved_task_encoder_optimizer)
                self.agent.log_alpha_optimizer.load_state_dict(saved_log_alpha_optimizer)

            self.agent.log_alpha.data.copy_(saved_log_alpha)
            
        end_time = time.time()
    
        with open(self.aff_q_file,"a+",encoding="utf-8") as f:
            f.write(f"{step} time{end_time-start_time}  Affinity{aff_one_time_q}\n")
    
        with open(self.aff_q1_file,"a+",encoding="utf-8") as f:
            f.write(f"{step} time{end_time-start_time}  Affinity{aff_one_time_q1}\n")
        with open(self.aff_q2_file,"a+",encoding="utf-8") as f:
            f.write(f"{step} time{end_time-start_time}  Affinity{aff_one_time_q2}\n")




    def sample_from_buffer(self,index,batch_size):
        batch = self.replay_buffer_ones[index].sample_batch(batch_size=batch_size)
        return batch  


    def collect_trajectory(self, vec_env: VecEnv, num_steps: int, random: bool=False) -> None:
        """Collect some trajectories, by unrolling the policy (in train mode),
        and update the replay buffer.
        Args:
            vec_env (VecEnv): environment to collect data from.
            num_steps (int): number of steps to collect data for.

        """
        raise NotImplementedError
 