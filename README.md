# Multi-Task Affinity-Based Grouping Framework

This repository provides the implementation of our **MTRL-CG**.
We evaluate our method on the MT10 benchmark using four backbone algorithms: **MT-SAC**, **CARE**, **CMTA**, and **PaCo**.

---

## 📌 Framework Overview

Our framework consists of two main stages:

### 1. Grouping Tasks in Multi-Task RL
   - **Step 1.1: Inter-task Affinity Computation**  
     During training, we compute a inter-task affinity matrix to capture the relationship between tasks.
   - **Step 1.2: Task Grouping via Spectral Clustering**  
     After training, we use spectral clustering to group tasks based on the affinity matrix.

### 2. Group-wise Training in Multi-Task RL  
   Using the clustered task groups, we train separate  policies for each group.

---

## 🧠 Step 1: Grouping Tasks in Multi-Task RL
### 🧩 Step 1.1: Inter-task Affinity Computation during Training
For each method, please refer to the `README.md` file under its corresponding subfolder in the `Affinity/` directory  to run training and compute the affinity matrix.
The computed affinity matrix will be saved automatically for later use in task grouping.

### 🧩 Step 1.2: Task Grouping via Spectral Clustering
Once training is completed and the affinity matrix is available, run the following command to perform clustering:

```bash
cd group_method
ptyhon group.py
```
## 🧠 Step 2: Group-wise Training in Multi-Task RL
Once the task groups are determined, you can perform group-wise training using each backbone algorithm.

Please follow the instructions in the corresponding `README.md` files under the `group-wise/` directory to run training for each method:

- `group-wise/MT-SAC/README.md`
- `group-wise/CARE/README.md`
- `group-wise/CMTA/README.md`
- `group-wise/PaCo/README.md`

Each README provides detailed command-line examples and parameter configurations for running group-wise training with the task groups.
