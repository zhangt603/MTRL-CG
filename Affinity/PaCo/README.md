# Environment Setup
This implementation is based on the https://github.com/TToTMooN/paco-mtrl library.
Please follow the installation instructions provided in the official repository to set up the environment and dependencies.

# Running the Code
After setting up the environment, run the following script to start training.

```bash
cd paco-mtrl/paco/examples
CUDA_VISIBLE_DEVICES=0 python3 -m alf.bin.train --conf=mt10.py --root_dir=mt10
```


# Affinity Computation

The affinity computation logic is implemented in:
```bash
paco-main/alf/alf/algorithms/algorithm.py
```
The relevant method is:
```python
def cal_aff(self, ...)
```
The affinity results from multiple computations are saved in the `paco-main/paco/examples/output` folder.