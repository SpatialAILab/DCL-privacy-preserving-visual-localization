import faiss
import numpy as np
from tqdm import tqdm
ngpu=1
resources = [faiss.StandardGpuResources() for i in range(ngpu)]

if not faiss.get_num_gpus():
    raise RuntimeError("No FAISS-compatible GPU found.")
else:
    print('GPU is available')
pts3d = np.random.randn(100,3)

# Move points to GPU and set up FAISS index for L2 (Euclidean) distance
pts3d_gpu = np.ascontiguousarray(pts3d.astype('float32'))  # Ensure data is contiguous
d = pts3d.shape[1]  # Dimension of the point cloud, should be 3 for 3D
index = faiss.IndexFlatL2(d)  # Use flat index (brute force)
res = faiss.StandardGpuResources()  # Initialize GPU resources
gpu_index = faiss.index_cpu_to_gpu(res, 0, index)  # Transfer index to GPU

# Add the points to the FAISS index
gpu_index.add(pts3d_gpu)

# Dictionary to store the top-k closest points for each voxel center
voxel_top_k_dict = {}
count_same_top_k = 0
count_under_top_k = 0
count_zero_top_k = 0
linear_indices = []

# for voxel in tqdm(voxel_grid.get_voxels()):
#     x, y, z = voxel.grid_index
#     voxel_center = voxel_grid.get_voxel_center_coordinate(voxel.grid_index)
    
#     # Get the linear index for the current voxel
#     linear_index = to_linear_index(x, y, z)
#     linear_indices.append(linear_index)

#     # Find all points in the current voxel
    # pts_in_same_voxel = []
#     ptsIndices_in_same_voxel = []
#     for pt_idx, pt in enumerate(pts3d):
#         if np.array_equal(voxel_grid.get_voxel(pt), voxel.grid_index):
#             pts_in_same_voxel.append(pt)
#             ptsIndices_in_same_voxel.append(pt_idx)
    
#     # If no points in the same voxel, skip
#     if len(pts_in_same_voxel) == 0:
#         continue

#     # Convert the voxel center to FAISS-compatible format
#     voxel_center = np.ascontiguousarray(np.array([voxel_center], dtype='float32'))

#     # Perform the top-k search using FAISS
#     num_nn = int(min(top_k, len(ptsIndices_in_same_voxel)))
#     if num_nn == top_k:
#         count_same_top_k += 1
#     else:
#         count_under_top_k += 1
#         if num_nn == 1:
#             count_zero_top_k += 1

#     # Query the GPU index to get the top-k closest points
#     distances, indices = gpu_index.search(voxel_center, num_nn)

#     # Store the indices of the top-k closest points in the dictionary
#     voxel_top_k_dict[linear_index] = np.array(ptsIndices_in_same_voxel)[indices[0]]

