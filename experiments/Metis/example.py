import numpy as np
from sklearn.neighbors import kneighbors_graph
import networkx as nx
import metis
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1. 예시 Point Cloud 데이터 생성
# Nx3 형태의 Point Cloud 데이터를 생성 (임의 데이터)
# 만약 실제 데이터가 있다면, 이를 대체할 수 있습니다.
N = 100  # Number of points
point_cloud = np.random.rand(N, 3)  # Nx3 point cloud data

# 2. KNN 그래프 생성
# 포인트-포인트 유클리드 거리 기반 KNN 그래프 생성 (k=5)
k = 5
knn_graph = kneighbors_graph(point_cloud, k, mode='connectivity', include_self=False)

# 3. NetworkX 그래프로 변환
G = nx.from_scipy_sparse_matrix(knn_graph)

# 4. Metis를 이용한 그래프 분할
num_clusters = 4  # 원하는 클러스터 개수
(edgecuts, parts) = metis.part_graph(G, nparts=num_clusters)

# parts 리스트는 각 노드가 속한 클러스터 정보를 담고 있음
cluster_assignments = np.array(parts)

# 5. 시각화 (3D scatter plot으로 Point Cloud 클러스터링 결과 시각화)
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# 각 클러스터에 대해 다른 색으로 표시
for cluster_id in range(num_clusters):
    ax.scatter(point_cloud[cluster_assignments == cluster_id][:, 0],
               point_cloud[cluster_assignments == cluster_id][:, 1],
               point_cloud[cluster_assignments == cluster_id][:, 2], label=f'Cluster {cluster_id}')

ax.set_title("Point Cloud Clustering using KNN and Metis")
ax.set_xlabel("X axis")
ax.set_ylabel("Y axis")
ax.set_zlabel("Z axis")
plt.legend()
plt.show()
