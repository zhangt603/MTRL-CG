# Environment Setup
This implementation is based on the garage reinforcement learning library. https://github.com/rlworkgroup/garage/tree/master
Please follow the installation instructions provided in the official garage repository to properly configure the environment and dependencies.

# Running the Code
After setting up the environment, run the following script to start training on the MT10 benchmark using the Multi-Task Soft Actor-Critic (MT-SAC) algorithm:

```bash
python mtsac_mt10.py
```


# Affinity Computation

The affinity computation logic is implemented in:
```bash
algo/sac/sac.py
```
The relevant method is:
```python
def cal_aff(self, ...)
```
This method computes the affinity matrix during training, which reflects the interaction between tasks. It serves as the basis for further analysis or grouping strategies.
The affinity results from multiple computations are saved in the `\output` folder.