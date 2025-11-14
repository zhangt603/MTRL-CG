import re
from collections import defaultdict
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import TSNE
from mpl_toolkits.mplot3d import Axes3D
from collections import defaultdict

def load_affinity_matrix(file_path):
    matrix = []
    with open(file_path, 'r') as f:
        for line in f:
            clean_line = line.strip().strip('[]')
            if clean_line: 
                row = [float(num) for num in clean_line.split()]
                matrix.append(row)
    return np.array(matrix)

sum_matrix = [[0.0 for _ in range(10)] for _ in range(10)]
count = 0
match_value = 0

aff_file = "CARE/mtrl-main/output/aff_onetime/q1/mt10_seed1"
with open(aff_file, "r", encoding='utf-8') as f:
    for line_num,line in enumerate(f,1):
        if line_num <= 10:
            continue
        match = re.search(r"Affinity({.*})", line)
        if not match:
            continue

        try:
            affinity_dict = eval(match.group(1))
            
            for outer_key in range(10):
                for inner_key in range(10):
                    current_value = affinity_dict[outer_key][inner_key]
                    sum_matrix[outer_key][inner_key] += current_value
        except Exception as e:
            print(f"error: {line[:50]}... | {str(e)}") 
            continue

for row in sum_matrix:
    print("[ " + "  ".join(f"{num:8.4f}" for num in row) + " ]")

output_path = "CARE/aff_add/mt10_seed1.txt"
with open(output_path, "w", encoding="utf-8") as out_file:
    for row in sum_matrix:
        out_file.write("[ " + "  ".join(f"{num:8.4f}" for num in row) + " ]\n")

print(f"save to {output_path}")


# matirx_file_path = '/data/zhangteng/codes_results/fix/CARE/mt10/output1/abnormal/lt2/q1/mt10_seed3_final_matrix.txt'
# A = load_affinity_matrix(matirx_file_path)

A = np.array(sum_matrix)
np.fill_diagonal(A, 0)

A_scaled = np.tanh(A)

#  symmetrical
A_sym = (A + A.T) / 2

# A_scaled_sym = np.tanh(A_sym)
A_scaled_sym = (A_scaled + A_scaled.T)/2
A_sym = A_scaled_sym
print(A_scaled_sym)

# A+ and A-
A_pos = np.where(A_sym > 0, A_sym, 0)
A_neg = np.where(A_sym < 0, -A_sym, 0)

#  D+ and D-
D_pos = np.diag(np.sum(A_pos, axis=1))
D_neg = np.diag(np.sum(A_neg, axis=1))

#  L+ and L-
L_pos = D_pos - A_pos  
L_neg = D_neg - A_neg 


tau_plus = 0.5
tau_minus = 0.5



M = L_pos + tau_minus * D_neg
N = L_neg + tau_plus * D_pos


k = 3  

eigvals, eigvecs = eigh(M, N)
idx = np.argsort(eigvals)[:k]
embedding = eigvecs[:, idx]

print("Embedding (each row is a task's k-dimensional representation):")
print(embedding)

# k-means++
kmeans = KMeans(n_clusters=k, n_init=50, random_state=42)
labels = kmeans.fit_predict(embedding)
print("Cluster labels for tasks:")
print(labels)

sil_score = silhouette_score(embedding, labels)
print("Silhouette Score:", sil_score)

db_score = davies_bouldin_score(embedding, labels)
print("Davies-Bouldin Index:", db_score)



label_to_tasks = defaultdict(list)
for task_idx, label in enumerate(labels):
    label_to_tasks[label].append(task_idx)

for label, tasks in label_to_tasks.items():
    print(f"Cluster {label}: tasks {tasks}")
with open('CARE/mt10_seed1.txt', 'w') as f:
    for label, tasks in label_to_tasks.items():
        f.write(f"Cluster {label}: tasks {tasks}\n")



tsne = TSNE(n_components=2, random_state=42, perplexity=5)
embedding_2d = tsne.fit_transform(embedding)

scatter = plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=labels, cmap='viridis', s=100)
for i in range(embedding_2d.shape[0]):
    plt.text(embedding_2d[i, 0], embedding_2d[i, 1], str(i), fontsize=12)
plt.title("Task clustering based on SPONGE embedding (t-SNE)")
plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")
plt.legend(*scatter.legend_elements(), title="Clusters", loc="upper right")
plt.savefig("CARE/mt10_seed1_2d.png",dpi=300, bbox_inches='tight', transparent=False)
plt.show()


fig = plt.figure(figsize=(12, 9))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(embedding[:, 0], embedding[:, 1], embedding[:, 2], c=labels, cmap='viridis', s=100)
for i in range(embedding.shape[0]):
    ax.text(embedding[i, 0], embedding[i, 1], embedding[i, 2], str(i), fontsize=12)
ax.set_title("Task clustering based on SPONGE embedding (3D)")
ax.set_xlabel("Dimension 1")
ax.set_ylabel("Dimension 2")
ax.set_zlabel("Dimension 3")

cbar = fig.colorbar(scatter, ax=ax, shrink=0.6)
cbar.set_label("Cluster Label")

plt.savefig("CARE/mt10_seed1_3d.png", dpi=300, bbox_inches='tight')
plt.show()