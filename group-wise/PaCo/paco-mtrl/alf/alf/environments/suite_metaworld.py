# Copyright (c) 2021 Horizon Robotics and ALF Contributors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from os import environ
import numpy as np
import copy
import gym
import metaworld
import random
import gin
import alf
from alf.environments import alf_wrappers, suite_gym
from alf.environments.meta_world_wrapper import SuccessRateWrapper, MultitaskMetaworldWrapper


@alf.configurable
def load(environment_name,
         env_id=None,
         discount=1.0,
         max_episode_steps=None,
         seed=0,
         gym_env_wrappers=(),
         alf_env_wrappers=(),
         task_index_list=""):
    """
    Load selected metaworld environment or benchmark environments with specifed wrappers.
    Note that metaworld env itself does not have a time limit in environment but a maximum
    of 500 steps in simulation. Default limit length is set to 150.

    Args:
        environment_name:
        env_id:
        discount:
        max_episode_steps:
        gym_env_wrappers:
        alf_env_wrappers:
    """
    if environment_name == 'mt1-reach':
        task_name = 'reach-v2'
    elif environment_name == 'mt1-push':
        task_name = 'push-v2'
    elif environment_name == 'mt1-pickplace':
        task_name = 'pick-place-v2'
    elif environment_name == 'mt1-peginsert':
        task_name = 'peg-insert-side-v2'
    elif environment_name == 'mt1-drawerclose':
        task_name = 'drawer-close-v2'
    else:
        task_name = environment_name

    mt = metaworld.MT1(task_name, seed=seed)
    env = mt.train_classes[task_name]()
    task = mt.train_tasks[0]
    env.set_task(task)

    if not max_episode_steps:  # None or 0
        max_episode_steps = env.max_path_length
    max_episode_steps = min(env.max_path_length, max_episode_steps)

    return suite_gym.wrap_env(
        env,
        env_id=env_id,
        discount=discount,
        max_episode_steps=max_episode_steps,
        gym_env_wrappers=gym_env_wrappers,
        alf_env_wrappers=alf_env_wrappers)


@alf.configurable
def load_mt(environment_name,
            env_id=None,
            discount=1.0,
            max_episode_steps=None,
            sample_strategy='uniform',
            sample_goal=False,
            seed=0,
            gym_env_wrappers=(),
            alf_env_wrappers=()):
    if environment_name == "mt1-reach-peg":
        environment_name_list = ['reach-v2', 'peg-insert-side-v2']
    elif environment_name == "mt1-transfer-base":
        environment_name_list = [
            'reach-v2', 'door-open-v2', 'drawer-open-v2', 'window-close-v2'
        ]
    elif environment_name == "mt1-transfer-window-open-set":
        environment_name_list = ['window-open-v2']
    elif environment_name == "mt1-transfer-button-press-set":
        environment_name_list = ['button-press-v2']
    elif environment_name == "mt1-transfer-drawer-close-set":
        environment_name_list = ['drawer-close-v2']
    elif environment_name == "mt1-transfer-door-close-set":
        environment_name_list = ['door-close-v2']
    elif environment_name == "mt1-transfer-set":
        environment_name_list = [
            'button-press-v2', 'drawer-close-v2', "window-open-v2",
            "door-close-v2"
        ]
    elif environment_name == "mt1-reach-medium":
        environment_name_list = ['reach-v2', 'door-open-v2', 'drawer-open-v2']
    elif environment_name == "mt1-simple":
        environment_name_list = ['reach-v2', 'drawer-close-v2']
    elif environment_name == "mt1-reach-pick":
        environment_name_list = ["reach-v2", 'pick-place-v2']
    elif environment_name == 'mt1-reach-push-peg':
        environment_name_list = ['reach-v2', 'push-v2', 'peg-insert-side-v2']
    elif environment_name == 'mt1-pick-peg':
        environment_name_list = ['pick-place-v2', 'peg-insert-side-v2']
    elif environment_name == 'mt1-peg':
        environment_name_list = ['peg-insert-side-v2']
    elif environment_name == 'mt1-pick':
        environment_name_list = ['pick-place-v2']
    else:
        environment_name_list = [environment_name]
        # return NotImplementedError
    envs = []
    full_env_name_list = []
    goal_dict = {} if sample_goal else None

    exist_duplicate = len(environment_name_list) != len(
        set(environment_name_list))
    for i, env_name in enumerate(environment_name_list):
        mt = metaworld.MT1(env_name, seed=seed)
        env = mt.train_classes[env_name]()
        # policy conditioned on goals, sample goal at every reset
        task = mt.train_tasks[0]
        env.set_task(task)

        if exist_duplicate:
            full_env_name = str(i) + '-' + env_name
        else:
            full_env_name = env_name
        full_env_name_list.append(full_env_name)

        if goal_dict is not None:
            goal_dict[full_env_name] = mt.train_tasks

        if not max_episode_steps:  # None or 0
            max_episode_steps = env.max_path_length
        max_episode_steps = min(env.max_path_length, max_episode_steps)

        env = suite_gym.wrap_env(
            env,
            env_id=env_id,
            discount=discount,
            gym_env_wrappers=gym_env_wrappers,
            alf_env_wrappers=alf_env_wrappers)
        envs.append(env)

    mtenv = MultitaskMetaworldWrapper(
        envs,
        task_names=full_env_name_list,
        goal_dict=goal_dict,
        sample_strategy=sample_strategy,
        env_id=env_id)
    mtenv = alf_wrappers.TimeLimit(mtenv, duration=max_episode_steps)

    return mtenv


@alf.configurable
def load_mt_benchmark(environment_name,
                      env_id=None,
                      discount=1.0,
                      max_episode_steps=150,
                      seed=1,
                      sample_strategy='uniform',
                      sample_goal=False,
                      gym_env_wrappers=(),
                      alf_env_wrappers=(),
                      task_index_list = [],
                      task_id_file = ""
                      ):
    
    tasks = environment_name['tasks']
    environment_name = environment_name['env_name']
    tasks_num = -1
    assert environment_name in ['mt10', 'mt50','group_mt10', 'group_mt50','mt50_single','mt10_single','group_single','group_mt50_single']
    if environment_name == 'mt10':
        mt_benchmark = metaworld.MT10(seed=seed)
        if task_index_list:
            task_names = list(mt_benchmark.train_classes.keys())
            task_mapping = dict(zip(task_names,task_index_list))
    
    elif environment_name == 'group_mt10':
        assert len(tasks) != 0
        mt_benchmark = metaworld.MT10_GROUP(tasks_list=tasks,seed=seed)
        if task_index_list:
            task_names = list(mt_benchmark.train_classes.keys())
            task_mapping = dict(zip(task_names,task_index_list))
    
    elif environment_name == 'group_mt50':
        assert len(tasks) != 0
        mt_benchmark = metaworld.MT50_GROUP(tasks_list=tasks,seed=seed)
        if task_index_list:
            task_names = list(mt_benchmark.train_classes.keys())
            task_mapping = dict(zip(task_names,task_index_list))
    
    elif environment_name == 'mt50_single':
        # benchmark = metaworld.MT50(seed=seed)
        tasks_names = ['assembly-v2', 'basketball-v2', 'bin-picking-v2', 'box-close-v2', 'button-press-topdown-v2',
                        'button-press-topdown-wall-v2', 'button-press-v2', 'button-press-wall-v2', 'coffee-button-v2',
                        'coffee-pull-v2', 'coffee-push-v2', 'dial-turn-v2', 'disassemble-v2', 'door-close-v2', 'door-lock-v2', 
                        'door-open-v2', 'door-unlock-v2', 'hand-insert-v2', 'drawer-close-v2', 'drawer-open-v2', 'faucet-open-v2',
                        'faucet-close-v2', 'hammer-v2', 'handle-press-side-v2', 'handle-press-v2', 'handle-pull-side-v2',
                        'handle-pull-v2', 'lever-pull-v2', 'peg-insert-side-v2', 'pick-place-wall-v2', 'pick-out-of-hole-v2', 
                        'reach-v2', 'push-back-v2', 'push-v2', 'pick-place-v2', 'plate-slide-v2', 'plate-slide-side-v2', 
                        'plate-slide-back-v2', 'plate-slide-back-side-v2', 'peg-unplug-side-v2', 'soccer-v2', 'stick-push-v2', 
                        'stick-pull-v2', 'push-wall-v2', 'reach-wall-v2', 'shelf-place-v2', 'sweep-into-v2', 'sweep-v2', 'window-open-v2', 
                        'window-close-v2']
        task_name = tasks_names[env_id]
        mt_benchmark = metaworld.MT1(task_name,seed=seed)
        tasks_num = 50

    elif environment_name == "mt10_single":
        tasks_names = ['reach-v2', 'push-v2', 'pick-place-v2', 'door-open-v2', 'drawer-open-v2', 'drawer-close-v2', 'button-press-topdown-v2', 'peg-insert-side-v2', 'window-open-v2', 'window-close-v2']
        task_name = tasks_names[env_id]
        mt_benchmark = metaworld.MT1(task_name,seed=seed)
        tasks_num = 10

    elif environment_name == "group_single":
        tasks_names = tasks
        task_name = tasks_names[env_id]
        mt_benchmark = metaworld.MT1(task_name,seed=seed)
        tasks_num = len(tasks)

    elif environment_name == "group_mt50_single":
        tasks_names = tasks
        task_name = tasks_names[env_id]
        mt_benchmark = metaworld.MT1(task_name,seed=seed)
        tasks_num = len(tasks)
        
    else:
        mt_benchmark = metaworld.MT50(seed=seed)
        if task_index_list:
            task_names = list(mt_benchmark.train_classes.keys())
            task_mapping = dict(zip(task_names,task_index_list))
    envs = []
    goal_dict = {} if sample_goal else None
    random.seed(seed)
    task_id_list = []
    for env_name, env_cls in mt_benchmark.train_classes.items():
        #print(env_name)
        env = env_cls()
        env_tasks = [
            task for task in mt_benchmark.train_tasks
            if task.env_name == env_name
        ]
        if environment_name == 'mt10' or environment_name == 'mt50' or environment_name == 'group_mt10' or environment_name == 'group_mt50':
            if not task_index_list:
                task = random.choice(env_tasks)
                task_index = env_tasks.index(task)
            else:
                task = env_tasks[task_mapping[env_name]]
                task_index = task_mapping[env_name]
        else:
            if not task_index_list:
                task = random.choice(env_tasks)
                task_index = env_tasks.index(task)
            else:
                task = env_tasks[task_index_list[env_id]]
                task_index = task_index_list[env_id]
        task_id_list.append(task_index)
        env.set_task(task)
        if goal_dict is not None:
            goal_dict[env_name] = env_tasks
        if not max_episode_steps:  # None or 0
            max_episode_steps = env.max_path_length
        max_episode_steps = min(env.max_path_length, max_episode_steps)
        env = suite_gym.wrap_env(
            env,
            env_id=env_id,
            discount=discount,
            gym_env_wrappers=gym_env_wrappers,
            alf_env_wrappers=alf_env_wrappers)
        envs.append(env)
    environment_name_list = [t[0] for t in mt_benchmark.train_classes.items()]
    mtenv = MultitaskMetaworldWrapper(
        envs,
        task_names=environment_name_list,
        goal_dict=goal_dict,
        sample_strategy=sample_strategy,
        env_id=env_id,
        tasks_num = tasks_num)
    if env_id== None:
        env_id = -1
    mtenv = alf_wrappers.TimeLimit(mtenv, duration=max_episode_steps,task_index=task_id_list)
    return mtenv


@alf.configurable
def load_test_pickplace_duplicate(env_name,
                                  env_id=None,
                                  discount=1.0,
                                  max_episode_steps=None,
                                  sample_strategy='uniform',
                                  seed=0,
                                  gym_env_wrappers=(),
                                  alf_env_wrappers=()):
    task_name = 'pick-place-v2'
    environment_name_list = ['pick-place-v2']
    mt = metaworld.MT1(task_name, seed=seed)
    env = mt.train_classes[task_name]()
    task = mt.train_tasks[0]
    env.set_task(task)

    if not max_episode_steps:  # None or 0
        max_episode_steps = env.max_path_length
    max_episode_steps = min(env.max_path_length, max_episode_steps)
    mt_env = [
        suite_gym.wrap_env(
            env,
            discount=discount,
            gym_env_wrappers=gym_env_wrappers,
            alf_env_wrappers=alf_env_wrappers)
    ]
    mt_env = MultitaskMetaworldWrapper(
        mt_env,
        task_names=environment_name_list,
        sample_strategy=sample_strategy,
        env_id=env_id,
        mode='onehot-dict')
    mt_env = alf_wrappers.TimeLimit(mt_env, duration=max_episode_steps)

    single_env = suite_gym.wrap_env(
        env,
        env_id=env_id,
        discount=discount,
        max_episode_steps=max_episode_steps,
        gym_env_wrappers=gym_env_wrappers,
        alf_env_wrappers=alf_env_wrappers)
    if env_name == 'single':
        return single_env
    else:
        return mt_env
