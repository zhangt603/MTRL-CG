# CARE Group-wise Training

## 🚀 Example Usage
The following command runs CARE on a task group `['reach', 'push']`:

```bash
cd mtrl-main

PYTHONPATH=. python3 -u main.py \
env=metaworld-group \
env.benchmark._target_=metaworld.MT_Group \
env.benchmark.task_list=['reach-v2','push-v2'] \
env.num_envs=2 \
agent.multitask.num_envs=2 \
setup.seed=1 \
replay_buffer.batch_size=128*2

```

🔧Argument Instructions
Replace env.benchmark.task_list with the task list for the current group.
Set both env.num_envs and agent.multitask.num_envs to the number of tasks in that group.
Set replay_buffer.batch_size to 128 × number of tasks.
