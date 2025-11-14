#!/usr/bin/env python3
"""MTSAC implementation based on Metaworld. Benchmarked on MT10.

https://arxiv.org/pdf/1910.10897.pdf
"""
import click
import metaworld
import numpy as np
from torch import nn
from torch.nn import functional as F

from garage import wrap_experiment
from garage.envs import normalize
from garage.experiment import deterministic
from garage.experiment.task_sampler import MetaWorldTaskSampler
from garage.replay_buffer import PathBuffer
from garage.sampler import FragmentWorker, LocalSampler
from garage.torch import set_gpu_mode
from garage.torch.algos import MTSAC
from garage.torch.policies import TanhGaussianMLPPolicy
from garage.torch.q_functions import ContinuousMLPQFunction
from garage.trainer import Trainer
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.abspath(os.path.join(current_dir, os.pardir))
project_root = current_dir
sys.path.append(project_root)
from algo.mtsac import MTSAC_No_Aff
import ast


@click.command()
@click.option('--tasks_list',default="['push-v2']")
@click.option('--seed', 'seed', type=int, default=1)
@click.option('--gpu', '_gpu', type=int, default=1)
@click.option('--n_tasks', default=10)
@click.option('--timesteps', default=2000000)
@wrap_experiment(snapshot_mode='none')
def mtsac_mt10(ctxt=None, *, tasks_list,seed, _gpu, n_tasks, timesteps):
    """Train MTSAC with MT10 environment.

    Args:
        ctxt (garage.experiment.ExperimentContext): The experiment
            configuration used by Trainer to create the snapshotter.
        seed (int): Used to seed the random number generator to produce
            determinism.
        _gpu (int): The ID of the gpu to be used (used on multi-gpu machines).
        n_tasks (int): Number of tasks to use. Should be a multiple of 10.
        timesteps (int): Number of timesteps to run.

    """
    # tasks_list = ['push-v2', 'pick-place-v2','button-press-topdown-v2','peg-insert-side-v2']
    tasks_list = ast.literal_eval(tasks_list)

    deterministic.set_seed(seed)
    trainer = Trainer(ctxt)
    save_dir = os.path.join(ctxt.snapshot_dir,"model")
    mt_group = metaworld.MT_GROUP(tasks_list)  # pylint: disable=no-member
    mt_group_test = metaworld.MT_GROUP(tasks_list)  # pylint: disable=no-member

    # pylint: disable=missing-return-doc, missing-return-type-doc
    def wrap(env, _):
        return normalize(env, normalize_reward=True)

    train_task_sampler = MetaWorldTaskSampler(mt_group,
                                              'train',
                                    
                                              add_env_onehot=True)
    test_task_sampler = MetaWorldTaskSampler(mt_group_test,
                                             'train',
                                             add_env_onehot=True)
    assert n_tasks % 4 == 0
    assert n_tasks <= 500
    mt_group_train_envs = train_task_sampler.sample(n_tasks)
    env = mt_group_train_envs[0]()
    mt_group_test_envs = [env_up() for env_up in test_task_sampler.sample(n_tasks)]

    policy = TanhGaussianMLPPolicy(
        env_spec=env.spec,
        hidden_sizes=[400, 400, 400],
        hidden_nonlinearity=nn.ReLU,
        output_nonlinearity=None,
        min_std=np.exp(-20.),
        max_std=np.exp(2.),
    )

    qf1 = ContinuousMLPQFunction(env_spec=env.spec,
                                 hidden_sizes=[400, 400, 400],
                                 hidden_nonlinearity=F.relu)

    qf2 = ContinuousMLPQFunction(env_spec=env.spec,
                                 hidden_sizes=[400, 400, 400],
                                 hidden_nonlinearity=F.relu)

    replay_buffer = PathBuffer(capacity_in_transitions=int(1e6), )
    meta_batch_size = 20

    sampler = LocalSampler(
        agents=policy,
        envs=mt_group_train_envs,
        max_episode_length=200,
        # 1 sampler worker for each environment
        n_workers=meta_batch_size,
        worker_class=FragmentWorker,
        # increasing n_envs increases the vectorization of a sampler worker
        # which improves runtime performance, but you will need to adjust this
        # depending on your memory constraints. For reference, each worker by
        # default uses n_envs=8. Each environment is approximately ~50mb large
        # so creating 50 envs with 8 copies comes out to 20gb of memory. Many
        # users want to be able to run multiple seeds on 1 machine, so I have
        # reduced this to n_envs = 2 for 2 copies in the meantime.
        worker_args=dict(n_envs=2))

    batch_size = int(200 * 4)
    num_evaluation_points = 500
    epochs = timesteps // batch_size
    epoch_cycles = epochs // num_evaluation_points
    epochs = epochs // epoch_cycles
    mtsac = MTSAC_No_Aff(policy=policy,
                  qf1=qf1,
                  qf2=qf2,
                  sampler=sampler,
                  gradient_steps_per_itr=200,
                  eval_env=mt_group_test_envs,
                  env_spec=env.spec,
                  num_tasks=4,
                  steps_per_epoch=epoch_cycles,
                  replay_buffer=replay_buffer,
                  min_buffer_size=1500,
                  target_update_tau=5e-3,
                  discount=0.99,
                  buffer_batch_size=512,
                  save_dir = save_dir)
    if _gpu is not None:
        set_gpu_mode(True, _gpu)
    mtsac.to()
    trainer.setup(algo=mtsac, env=mt_group_train_envs)
    trainer.train(n_epochs=epochs, batch_size=batch_size)



# pylint: disable=missing-kwoa
mtsac_mt10()
