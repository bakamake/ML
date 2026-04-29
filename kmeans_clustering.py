import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

# 1. 读取本地 CSV 文件
df = pd.read_csv('iris.csv')

# 看看数据长什么样（调试用）
print(df.head())

# 2. 提取特征和真实标签
# 前四列是特征，最后一列是品种名
X = df.iloc[:, :-1]
y_true = df.iloc[:, -1]

# 3. 标准化特征（K-means对尺度敏感）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. K-means 聚类 (K=3 对应 3 个物种)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_pred = kmeans.fit_predict(X_scaled)

# 5. K-means 聚类标签是随机的，需要映射到真实标签
def map_labels(y_true, y_pred):
    """将聚类标签映射到真实标签"""
    from scipy.optimize import linear_sum_assignment
    labels = np.unique(y_true)
    cluster_labels = np.unique(y_pred)
    cost_matrix = np.zeros((len(labels), len(cluster_labels)))
    for i, label in enumerate(labels):
        for j, cluster in enumerate(cluster_labels):
            cost_matrix[i, j] = -np.sum((y_true == label) & (y_pred == cluster))
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    mapping = dict(zip(col_ind, labels[row_ind]))
    return np.array([mapping[p] for p in y_pred])

y_mapped = map_labels(y_true.values, y_pred)

# 6. 评估结果
print(f"\n=== K-means 聚类结果 ===")
print(f"准确率: {accuracy_score(y_true, y_mapped):.2%}")
print(f"\n混淆矩阵:\n{confusion_matrix(y_true, y_mapped)}")
print(f"\n分类报告:\n{classification_report(y_true, y_mapped)}")
print(f"\n聚类中心 (标准化后的特征):\n{kmeans.cluster_centers_}")
print(f"各簇样本数: {np.bincount(kmeans.labels_)}")

# 7. 可视化
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：聚类结果（使用 petal_length 和 petal_width）
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
species_list = ['setosa', 'versicolor', 'virginica']

for i in range(3):
    mask = y_pred == i
    axes[0].scatter(
        X_scaled[mask, 2],  # petal_length
        X_scaled[mask, 3],  # petal_width
        c=colors[i], label=f'Cluster {i}', alpha=0.6, edgecolors='white'
    )

# 绘制聚类中心
centers = kmeans.cluster_centers_
axes[0].scatter(centers[:, 2], centers[:, 3], c='black', marker='X', s=200, label='Centroids')
axes[0].set_xlabel('Petal Length (standardized)')
axes[0].set_ylabel('Petal Width (standardized)')
axes[0].set_title('K-means Clustering (K=3)')
axes[0].legend()

# 右图：真实标签分布
for i, species in enumerate(species_list):
    mask = y_true == species
    axes[1].scatter(
        X_scaled[mask, 2],
        X_scaled[mask, 3],
        c=colors[i], label=species, alpha=0.6, edgecolors='white'
    )
axes[1].set_xlabel('Petal Length (standardized)')
axes[1].set_ylabel('Petal Width (standardized)')
axes[1].set_title('True Species Distribution')
axes[1].legend()

plt.tight_layout()
plt.savefig('kmeans_result.png', dpi=150, bbox_inches='tight')
print("\n图片已保存: kmeans_result.png")
plt.show()
