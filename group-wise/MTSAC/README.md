# MTSAC Group-wise Training

## 🚀 Example Usage
The following command runs MTSAC on a task group `['reach', 'push']`:

```bash
python mtsac_mt10.py --tasks_list="['reach-v2','push-v2']" --n_tasks=2 --timestps=4000000
```

🔧Argument Instructions
Replace --tasks_list with the task list for the current group.
Set --n_tasks to the number of tasks in that group.
Set --timesteps to 2,000,000 × number of tasks.