# PaCo Group-wise Training

## 🚀 Example Usage
The following command runs PaCo on a task group `['reach', 'push']`:

```bash
cd paco-mtrl/paco/examples
CUDA_VISIBLE_DEVICES=0 python3 -m alf.bin.train --conf=mt10.py --root_dir=mt10
```

🔧Argument Instructions
To specify the current task group, you need to modify the group_tasks variable in the configuration file:
```python
# File: paco-mtrl/paco/examples/mt10.py

group_tasks = ['reach-v2', 'push-v2']
```