# Environment Setup
This implementation is based on the https://github.com/niiceMing/CMTA library.
Please follow the installation instructions provided in the official repository to set up the environment and dependencies.

# Running the Code
After setting up the environment, run the following script to start training.

```bash
cd CMTA-main/scripts
bash CMTA.sh
```


# Affinity Computation

The affinity computation logic is implemented in:
```bash
CMTA-main/mtrl/experiment/multitask.py
```
The relevant method is:
```python
def cal_aff(self, ...)
```
The affinity results from multiple computations are saved in the `CMTA-main/output` folder.