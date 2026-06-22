import numpy as np
import os
import sys
import open3d as o3d
import metis
import networkx as nx

from tqdm import tqdm
import torch
import static.variable as VAR
from scipy.spatial import KDTree, distance_matrix
from sklearn.metrics import pairwise_distances

device = torch.device(VAR.CUDA)
np.random.seed(VAR.RANDOM_SEED)

def getHash(lst):
    s = 0
    for l in lst:
        s += hash(l)
    return s

def id_ind_connect(pair_ind,ids):    
    ind_to_id=[]
    id_to_ind=[]
    for pind in pair_ind:
        ind_to_id_tmp = {}
        id_to_ind_tmp = {}
        for j,pt_id in enumerate(ids[pind]):
            ind_to_id_tmp[j] = pt_id
            id_to_ind_tmp[pt_id] = j
        ind_to_id.append(ind_to_id_tmp)
        id_to_ind.append(id_to_ind_tmp)
        
    return ind_to_id, id_to_ind

def drawlines_olc(pts,ids):
    num = len(pts)
    np.random.seed(91)
    lines = np.random.randn(num,3)
    lines /= np.linalg.norm(lines, axis=1, keepdims=True)+1e-7
    pair_ind =  np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind],ids)
    
    return [pts], lines, ind_to_id, id_to_ind

def drawlines_olc_2D(pts_2d, ids):
    '''
    Lift 2D keypoints into 2D lines
    l.transpose() * x = 0
    '''
    np.random.seed(91)
    num = len(pts_2d)
    lines = []

    lines_tmp = np.random.randn(num,2)
    for idx, pt_2d in enumerate(pts_2d):
        l1 = lines_tmp[idx][0] 
        l2 = lines_tmp[idx][1]
        l3 = -(l1*pt_2d[0] + l2*pt_2d[1])
        lines.append([l1, l2, l3])
    
    ## Normalize
    lines = np.array(lines)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True)+1e-7)
    
    pair_ind =  np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind],ids)
    
    return pts_2d, lines, ind_to_id, id_to_ind

def drawlines_tp_two_sets(pts,pre_ind): # lines from two peaks (PPL)
    if len(pts)%2==0:
        pass
    else:
        pts = pts[:-1]
    
    permut_ind = np.random.permutation(len(pts))
    pair_index = pre_ind[permut_ind]
    point_pair = pts[permut_ind].reshape(-1,2,3)
    tmplines = np.subtract(point_pair[:,1,:],point_pair[:,0,:]).reshape(-1,3)
    tmplines /= np.linalg.norm(tmplines,axis=1,keepdims=True) + 1e-7
    
    points_tp_a = point_pair[:,0,:].reshape(-1,3)
    points_tp_b = point_pair[:,1,:].reshape(-1,3)
    lines_tp = tmplines
    ind_tp_a = pair_index[::2]
    ind_tp_b = pair_index[1::2]
    
    return [points_tp_a,points_tp_b], lines_tp,[ind_tp_a,ind_tp_b]

def drawlines_permut_two_sets(pts,pre_ind): 
    ## Draw 3D lines by 3D points coordinate permutation 
    if len(pts)%2==0:
        pass
    else:
        pts = pts[:-1]
    
    permut_ind = np.random.permutation(len(pts))
    pair_index = pre_ind[permut_ind]
    point_pair = pts[permut_ind].reshape(-1,2,3)
    
    points_pairA = point_pair[:,0,:]
    points_pairB = point_pair[:,1,:]
    
    pts_3d_1_permut = []
    pts_3d_2_permut = []
    tmplines = []

    for i in range(len(points_pairA)):
        pt_3d_1_tmp_x, pt_3d_1_tmp_y, pt_3d_1_tmp_z = points_pairA[i]
        pt_3d_2_tmp_x, pt_3d_2_tmp_y, pt_3d_2_tmp_z = points_pairB[i]

        ## Randomly select axis to permutate
        swap_mode = np.random.choice(np.arange(3), p=[1/3, 1/3, 1/3])
        
        ## Swap via x-axis
        if swap_mode == 0:
            pt_3d_1_permut_x = pt_3d_2_tmp_x
            pt_3d_1_permut_y = pt_3d_1_tmp_y
            pt_3d_1_permut_z = pt_3d_1_tmp_z
        
            pt_3d_2_permut_x = pt_3d_1_tmp_x
            pt_3d_2_permut_y = pt_3d_2_tmp_y
            pt_3d_2_permut_z = pt_3d_2_tmp_z
            
            tmplines.append([1,0,0])
            
        ## Swap via y-axis
        elif swap_mode == 1:
            pt_3d_1_permut_x = pt_3d_1_tmp_x
            pt_3d_1_permut_y = pt_3d_2_tmp_y
            pt_3d_1_permut_z = pt_3d_1_tmp_z
        
            pt_3d_2_permut_x = pt_3d_2_tmp_x
            pt_3d_2_permut_y = pt_3d_1_tmp_y
            pt_3d_2_permut_z = pt_3d_2_tmp_z
            
            tmplines.append([0,1,0])

        ## Swap via z-axis
        elif swap_mode == 2:
            pt_3d_1_permut_x = pt_3d_1_tmp_x
            pt_3d_1_permut_y = pt_3d_1_tmp_y
            pt_3d_1_permut_z = pt_3d_2_tmp_z
        
            pt_3d_2_permut_x = pt_3d_2_tmp_x
            pt_3d_2_permut_y = pt_3d_2_tmp_y
            pt_3d_2_permut_z = pt_3d_1_tmp_z
            
            tmplines.append([0,0,1])

        pt_3d_1_permut = np.array([pt_3d_1_permut_x, pt_3d_1_permut_y, pt_3d_1_permut_z])
        pt_3d_2_permut = np.array([pt_3d_2_permut_x, pt_3d_2_permut_y, pt_3d_2_permut_z])
        
        pts_3d_1_permut.append(pt_3d_1_permut)
        pts_3d_2_permut.append(pt_3d_2_permut)

    ## Normalize line        
    tmplines /= np.linalg.norm(tmplines,axis=1,keepdims=True) + 1e-7
    
    points_a = point_pair[:,0,:].reshape(-1,3)
    points_b = point_pair[:,1,:].reshape(-1,3)
    points_permut_a = np.array(pts_3d_1_permut).reshape(-1,3)
    points_permut_b = np.array(pts_3d_2_permut).reshape(-1,3)
    lines_tp = tmplines
    ind_tp_a = pair_index[::2]
    ind_tp_b = pair_index[1::2]
    
    return [points_a,points_b], [points_permut_a,points_permut_b], lines_tp, [ind_tp_a,ind_tp_b]

def drawlines_ppl(pts3d,ids):
    # pts - list [ptsA, ptsB], pair_ind - list [pair_indA, pair_indB]
    pts, lines, pair_ind = drawlines_tp_two_sets(pts3d,np.arange(len(pts3d)))
    
    print('pair_ind shape:', np.array(pair_ind).shape)
    print('ids shape:', np.array(ids).shape)
    
    ind_to_id, id_to_ind = id_ind_connect(pair_ind,ids)
    
    return pts, lines, ind_to_id, id_to_ind

def drawlines_pplplus(pts3d,ids,THR_LOOP=1000, THR_ANGLE=20):
    pts, lines, pair_ind = drawlines_tp_reject_plane(pts3d,THR_LOOP, THR_ANGLE)
    
    ind_to_id, id_to_ind = id_ind_connect(pair_ind,ids)

    return pts, lines, ind_to_id, id_to_ind

def drawlines_permutation_3d(pts3d, ids):
    '''
    pts3d - 3D points list 
    ids - 3D points IDs
    
    return
    - pts: Unpermutated 3D points [permut_ptsA, permut_ptsB]
    '''
    ## Draw 3D lines by 3D points coordinate permutation 
    if len(pts3d)%2==0:
        pass
    else:
        pts3d = pts3d[:-1]
        ids = ids[:-1]

    num = len(pts3d)

    permut_ind = np.random.permutation(len(pts3d))
    permut_ind_1 = permut_ind[:int(len(pts3d)//2)]
    permut_ind_2 = permut_ind[int(len(pts3d)//2):]
    
    ## permut_ind_1[i]와 permut_ind_2[i] 간 페어링
    permut_ind_1_to_pts3d_ind = []
    permut_ind_2_to_pts3d_ind = []

    for i in range(len(permut_ind_1)):
        permut_ind_1_to_pts3d_ind.append(permut_ind_1[i])
    for i in range(len(permut_ind_2)):
        permut_ind_2_to_pts3d_ind.append(permut_ind_2[i])

    pair_index = ids[permut_ind]
    point_pair = pts3d[permut_ind].reshape(-1,2,3)
    
    points_pairA = pts3d[permut_ind_1]
    points_pairB = pts3d[permut_ind_2]    
    points_pairA_permut = []
    points_pairB_permut = []

    tmplines = []
    points_permut = {}
    lines_permut = {}
    for i in range(len(points_pairA)):
        pt_3d_1_tmp_x, pt_3d_1_tmp_y, pt_3d_1_tmp_z = points_pairA[i]
        pt_3d_2_tmp_x, pt_3d_2_tmp_y, pt_3d_2_tmp_z = points_pairB[i]

        ## Randomly select axis to permutate
        swap_mode = np.random.choice(np.arange(3), p=[1/3, 1/3, 1/3])
        
        ## Swap via x-axis
        if swap_mode == 0:
            pt_3d_1_permut_x = pt_3d_2_tmp_x
            pt_3d_1_permut_y = pt_3d_1_tmp_y
            pt_3d_1_permut_z = pt_3d_1_tmp_z
        
            pt_3d_2_permut_x = pt_3d_1_tmp_x
            pt_3d_2_permut_y = pt_3d_2_tmp_y
            pt_3d_2_permut_z = pt_3d_2_tmp_z
            
            tmplines.append([1,0,0])
            
        ## Swap via y-axis
        elif swap_mode == 1:
            pt_3d_1_permut_x = pt_3d_1_tmp_x
            pt_3d_1_permut_y = pt_3d_2_tmp_y
            pt_3d_1_permut_z = pt_3d_1_tmp_z
        
            pt_3d_2_permut_x = pt_3d_2_tmp_x
            pt_3d_2_permut_y = pt_3d_1_tmp_y
            pt_3d_2_permut_z = pt_3d_2_tmp_z
            
            tmplines.append([0,1,0])

        ## Swap via z-axis
        elif swap_mode == 2:
            pt_3d_1_permut_x = pt_3d_1_tmp_x
            pt_3d_1_permut_y = pt_3d_1_tmp_y
            pt_3d_1_permut_z = pt_3d_2_tmp_z
        
            pt_3d_2_permut_x = pt_3d_2_tmp_x
            pt_3d_2_permut_y = pt_3d_2_tmp_y
            pt_3d_2_permut_z = pt_3d_1_tmp_z
            
            tmplines.append([0,0,1])

        pt_3d_1_permut = np.array([pt_3d_1_permut_x, pt_3d_1_permut_y, pt_3d_1_permut_z])
        pt_3d_2_permut = np.array([pt_3d_2_permut_x, pt_3d_2_permut_y, pt_3d_2_permut_z])
        
        points_pairA_permut.append(pt_3d_1_permut)
        points_pairB_permut.append(pt_3d_2_permut)

    ## Normalize line        
    tmplines = np.array(tmplines)

    ## points 
    for i in range(len(points_pairA_permut)):
        pts3d_idx = permut_ind_1_to_pts3d_ind[i]
        points_permut[pts3d_idx] = points_pairA_permut[i]
        lines_permut[pts3d_idx] = tmplines[i]
    
    for i in range(len(points_pairB_permut)):
        pts3d_idx = permut_ind_2_to_pts3d_ind[i]
        points_permut[pts3d_idx] = points_pairB_permut[i]
        lines_permut[pts3d_idx] = tmplines[i]

    points = [points_permut[key] for key in sorted(points_permut.keys())]
    lines = [lines_permut[key] for key in sorted(points_permut.keys())]

    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind],ids)
    
    return [points], lines, ind_to_id, id_to_ind

def drawlines_rayclouds_2D_ver2(pts_2d, img_w, img_h, patch_size=100):
    
    pts_ids = np.arange(len(pts_2d))
    
    # Divide the image into patches
    num_patches_x = img_w // patch_size + 1
    num_patches_y = img_h // patch_size + 1
    num_total_patches = num_patches_x * num_patches_y
    print('num_total_patches:', num_total_patches)

    # Create a list to store the clustered points
    clustered_pts = [[] for _ in range(num_patches_x * num_patches_y)]
    clustered_pts_line_dirs = [[] for _ in range(num_patches_x * num_patches_y)]
    print('len(clustered_pts):', len(clustered_pts))

    # Generate local random lines
    uniform_lines = np.random.randn(num_total_patches,2)
    lines = []
    patch_indices = []

    # Assign each point to a patch
    for pt, pt_id in zip(pts_2d, pts_ids):
        
        patch_x = int(pt[0] // patch_size)
        patch_y = int(pt[1] // patch_size)
        patch_index = patch_y * num_patches_x + patch_x
        # print('patch_index:', patch_index)
        
        clustered_pts[patch_index].append(pt_id)
        clustered_pts_line_dirs[patch_index].append(uniform_lines[patch_index])
        
        ## append l1, l2, l3
        l1 = -uniform_lines[patch_index][1]
        l2 = uniform_lines[patch_index][0]
        l3 = -(l1*pt[0] + l2*pt[1])
        lines.append([l1, l2, l3])
        
        ## append patch index
        patch_indices.append(patch_index)
        
    ## Normalize
    lines = np.array(lines)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True)+1e-7)
    patch_indices = np.array(patch_indices)
    
    '''
    # Filter out empty patches
    clustered_pts = [cluster for cluster in clustered_pts if cluster]
    clustered_pts_line_dirs = [clustered_pts_line_dirs for cluster in clustered_pts if cluster]
    
    # Flatten the list of clustered points
    pts_ids_clustered = [pt_id for cluster in clustered_pts for pt_id in cluster]
    '''
    return pts_2d, lines, patch_indices
    

def drawlines_ray_clouds_single(pts3d, pts_ids, center_point):
    '''
    pts3d: 3D points
    pts_ids: 3D point ids
    center_points: center points
    '''
    
    num = len(pts3d)
    lines = [] # Unit direction vector of rays
    center_pts = [] # Save paired center points of rays
    lines_center_indices = [] # Pairing arrangement between ray(3Dpoint) and ray center

    for i, pt in enumerate(pts3d):
        
        # For the ease of the point reconstruction, we set direction from 3D point -> virtual camera center direction.
        # The line directions will be inversed during localization.
        line = np.subtract(center_point, pt)
        lines.append(line)

    lines = np.array(lines, dtype=np.float64).reshape(-1,3)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True)) 

    center_pts = np.asarray(center_pts, dtype=np.float64).reshape(-1,3)
    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind], pts_ids)

    return pts3d, lines, ind_to_id, id_to_ind

def drawlines_ray_clouds_multi(pts3d, pts_ids, center_points):
    '''
    pts3d: 3D points
    pts_ids: 3D point ids
    center_points: center points
    '''
    
    num = len(pts3d)
    lines = [] # Unit direction vector of rays
    center_pts = [] # Save paired center points of rays
    lines_center_indices = [] # Pairing arrangement between ray(3Dpoint) and ray center

    for i, pt in enumerate(pts3d):
        
        # Randomly select index of center point per 3D point
        arr = np.arange(len(center_points))
        center_point_idx = np.random.choice(arr)
        center_point = center_points[center_point_idx] # Randomly select ray center
        
        # For the ease of the point reconstruction, we set direction from 3D point -> virtual camera center direction.
        # The line directions will be inversed during localization.
        line = np.subtract(center_point, pt)
        lines.append(line)
        center_pts.append(center_point)
        lines_center_indices.append(center_point_idx)

    lines = np.array(lines, dtype=np.float64).reshape(-1,3)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True)) 

    center_pts = np.asarray(center_pts, dtype=np.float64).reshape(-1,3)
    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind], pts_ids)

    return pts3d, lines, ind_to_id, id_to_ind, center_pts, np.array(lines_center_indices)

def drawlines_ray_clouds_voxelize(pts3d, pts_ids, center_points, voxel_size):
    '''
    pts3d: 3D points
    pts_ids: 3D point ids
    center_points: center points
    voxel_size: size of voxels
    '''
    
    num = len(pts3d)
    lines = []
    center_pts = []
    lines_center_indices = []

    # Voxelize
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts3d))
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    print('Number of voxels:', voxel_grid)

    for i, pt in enumerate(pts3d):

        # Select index of center point according to voxel_id
        # get_voxel(query pt) -> Returns voxel index given query point.
        center_point_idx = voxel_3d_to_1d(np.asarray(voxel_grid.get_voxel(pt))) % len(center_points)
        center_point = center_points[center_point_idx]

        # For the ease of the point reconstruction, we set direction from 3D point -> virtual camera center direction.
        # The line directions will be inversed during localization.
        line = np.subtract(center_point, pt)

        lines.append(line)
        center_pts.append(center_point)
        lines_center_indices.append(center_point_idx)

    lines = np.array(lines, dtype=np.float64).reshape(-1, 3)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True)) 

    center_pts = np.asarray(center_pts, dtype=np.float64).reshape(-1, 3)
    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind], pts_ids)

    return pts3d, lines, ind_to_id, id_to_ind, center_pts, np.array(lines_center_indices)

def drawlines_ray_clouds_voxelize_multi(pts3d, pts_ids, anchor_points, voxel_size):
    
    num = len(pts3d)
    num_centers = int(len(anchor_points))
    lines = []
    anc_pts = []
    lines_anchor_indices = []

    # Voxelize
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts3d))
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    print('Voxel number:', voxel_grid)

    # 복셀 그리드의 너비, 높이, 깊이 계산
    voxel_grid_size = voxel_grid.get_max_bound() - voxel_grid.get_min_bound()
    width, height, depth = np.ceil(voxel_grid_size / voxel_size).astype(int)

    max_value = np.max([width, height, depth])
    if max_value % 2 == 0:
        max_value += 1
    
    # print('width:', width, 'height:', height, 'depth:', depth)
    print('max value from widht, height, depth:', max_value)

    # 3D 인덱스를 1D 인덱스로 변환
    def to_linear_index(x, y, z):
        # return x * (height * depth) + y * depth + z
        # return z * (width * height) + y * width + x
        return x * (max_value * max_value) + y * max_value + z

    # 해당 값이 있는 배열의 인덱스 찾기
    def find_value_in_arrays(arrays, value):
        for i, arr in enumerate(arrays):
            if value in arr:
                return i
        return -1

    # 복셀 인덱스 변환
    linear_indices = []
    for voxel in voxel_grid.get_voxels():
        x, y, z = voxel.grid_index
        # print('x:', x, 'y:', y, 'z:', z)
        linear_index = to_linear_index(x, y, z)
        linear_indices.append(linear_index)
        
    linear_indices = np.array(linear_indices)    
    np.random.shuffle(linear_indices)
    print('np.max linear_indices:', np.max(linear_indices), 'np.min linear_indices:', np.min(linear_indices))
    
    # splitted_linear_indices = np.array_split(linear_indices, num_centers)    
    # print('len linear_indices:', len(linear_indices), linear_indices.shape)
    # print('unique len linear indices:', len(np.unique(linear_indices)))
    assert len(linear_indices) == len(np.unique(linear_indices))

    for i, pt in enumerate(pts3d):
        # anchor points의 갯수 range중 하나 선택
        # anchor_point_idx = find_value_in_arrays(splitted_linear_indices, to_linear_index(voxel_grid.get_voxel(pt)[0], voxel_grid.get_voxel(pt)[1], voxel_grid.get_voxel(pt)[2]))
        anchor_point_idx = to_linear_index(voxel_grid.get_voxel(pt)[0], voxel_grid.get_voxel(pt)[1], voxel_grid.get_voxel(pt)[2]) % num_centers
        
        anchor_point = anchor_points[anchor_point_idx]
        line = np.subtract(anchor_point, pt)
        lines.append(line)
        anc_pts.append(anchor_point)
        lines_anchor_indices.append(anchor_point_idx)

    lines = np.array(lines, dtype=np.float64).reshape(-1, 3)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True) + 1e-7)

    anc_pts = np.asarray(anc_pts, dtype=np.float64).reshape(-1, 3)
    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind], pts_ids)
    
    lines_anchor_indices = np.array(lines_anchor_indices)
    for i in range(num_centers):
        print(f'{i}th voxel assigned points num:', len(np.where(lines_anchor_indices==i)[0]))
    print()
    
    return pts3d, lines, ind_to_id, id_to_ind, anc_pts, lines_anchor_indices

def drawlines_ray_clouds_voxelize_multi_ver2(pts3d, pts_ids, voxel_size):
    
    num = len(pts3d)
    lines = []
    anc_pts = []
    lines_anchor_indices = []
    non_empty_voxel_indices = []
    
    # Voxelize
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts3d))
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    voxels = voxel_grid.get_voxels()
    num_centers = len(voxel_grid.get_voxels())
    
    print('Voxel number:', voxel_grid)
    print('num_centers:', num_centers)
    
    # 복셀 그리드의 너비, 높이, 깊이 계산
    voxel_grid_size = voxel_grid.get_max_bound() - voxel_grid.get_min_bound()
    width, height, depth = np.ceil(voxel_grid_size / voxel_size).astype(int)
    print(f'Voxel-Grid width:{width}, height:{height}, depth:{depth}')
    
    # Update the to_linear_index function call
    def to_linear_index(x, y, z):
        return x + y * width + z * width * height

    ray_centers = {}
    voxel_to_index = {}
    current_index = 0
     
    for i, voxel in enumerate(voxels):
        linear_voxel_index = to_linear_index(voxel.grid_index[0], voxel.grid_index[1], voxel.grid_index[2])
        voxel_to_index[linear_voxel_index] = current_index
        current_index += 1
    
    for i, pt in enumerate(pts3d):
        voxel = voxel_grid.get_voxel(pt)
        voxel_linear_idx = to_linear_index(voxel_grid.get_voxel(pt)[0], voxel_grid.get_voxel(pt)[1], voxel_grid.get_voxel(pt)[2])
        if voxel_linear_idx in voxel_to_index:
            ''' 
            Anchor idx: Representing the index range from 0 ~ (# voxel)-1
            '''
            anchor_idx = voxel_to_index[voxel_linear_idx]
            ## Set anchor point as center of its voxel
            anchor_point = voxel_grid.get_voxel_center_coordinate(voxel)
            line = np.subtract(anchor_point, pt)
            lines.append(line)
            anc_pts.append(anchor_point)
            lines_anchor_indices.append(anchor_idx)
            ray_centers[anchor_idx] = anchor_point

        else:
            print('No points exist in voxel!')
            exit(-1)

    lines = np.array(lines, dtype=np.float64).reshape(-1, 3)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True) + 1e-7)

    anc_pts = np.asarray(anc_pts, dtype=np.float64).reshape(-1, 3)
    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind], pts_ids)
    lines_anchor_indices = np.array(lines_anchor_indices)

    # for i, anchor_idx in enumerate(np.unique(lines_anchor_indices, axis=0)):
    #     assigned_pts_indices = np.where(lines_anchor_indices==anchor_idx)[0]
    #     lines_anchor_indices[assigned_pts_indices] = i
    # lines_anchor_indices = np.array(lines_anchor_indices)
    #

    return pts3d, lines, ind_to_id, id_to_ind, anc_pts, lines_anchor_indices, ray_centers

def drawlines_ray_clouds_voxelize_multi_ver3(pts3d, pts_ids, voxel_size):
    num = len(pts3d)
    lines = []
    anc_pts = []
    lines_anchor_indices = []
    non_empty_voxel_indices = []
    
    # Voxelize
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts3d))
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    voxels = voxel_grid.get_voxels()
    num_centers = len(voxel_grid.get_voxels())
    
    print('Voxel number:', voxel_grid)
    print('num_centers:', num_centers)
    
    # 복셀 그리드의 너비, 높이, 깊이 계산
    voxel_grid_size = voxel_grid.get_max_bound() - voxel_grid.get_min_bound()
    width, height, depth = np.ceil(voxel_grid_size / voxel_size).astype(int)
    print(f'Voxel-Grid width:{width}, height:{height}, depth:{depth}')
    
    # Update the to_linear_index function call
    def to_linear_index(x, y, z):
        return x + y * width + z * width * height

    ray_centers = {}
    voxel_to_index = {}
    voxel_to_lines = {}
    current_index = 0
    
    # uniform_lines = np.random.randn(len(voxels),3)
    # predefined_lines = np.zeros((len(voxels),3))
    # angle_increment = 360 / len(voxels)
    # for i in range(len(voxels)):
    #     angle = np.deg2rad(i * angle_increment)
    #     predefined_lines[i] = [np.cos(angle), np.sin(angle), 0]
        
    for i, voxel in enumerate(voxels):
        linear_voxel_index = to_linear_index(voxel.grid_index[0], voxel.grid_index[1], voxel.grid_index[2])
        voxel_to_index[linear_voxel_index] = current_index
        # voxel_to_lines[linear_voxel_index] = predefined_lines[i]
        # voxel_to_lines[linear_voxel_index] = uniform_lines[i]
        current_index += 1
    
    for i, pt in enumerate(pts3d):
        voxel = voxel_grid.get_voxel(pt)
        voxel_linear_idx = to_linear_index(voxel_grid.get_voxel(pt)[0], voxel_grid.get_voxel(pt)[1], voxel_grid.get_voxel(pt)[2])
        if voxel_linear_idx in voxel_to_index:
            ''' 
            Anchor idx: Representing the index range from 0 ~ (# voxel)-1
            '''
            anchor_idx = voxel_to_index[voxel_linear_idx]
            ## Set anchor point as center of its voxel
            anchor_point = voxel_grid.get_voxel_center_coordinate(voxel)
            # lines.append(voxel_to_lines[voxel_linear_idx])            
            
            anc_pts.append(anchor_point)
            lines_anchor_indices.append(anchor_idx)
            ray_centers[anchor_idx] = anchor_point
            
            # Set line as one of (1,0,0), (0,1,0), (0,0,1) based on the voxel index
            if anchor_idx % 3 == 0:
                line = np.array([1, 0, 0], dtype=np.float64)
            elif anchor_idx % 3 == 1:
                line = np.array([0, 1, 0], dtype=np.float64)
            else:
                line = np.array([0, 0, 1], dtype=np.float64)
            
            
            # Add a small perturbation to ensure each line is unique
            perturbation = np.random.normal(0, 1e-6, 3)
            line += perturbation
            line /= np.linalg.norm(line)  # Normalize the line vector
            lines.append(line)

        else:
            print('No points exist in voxel!')
            exit(-1)

    lines = np.array(lines, dtype=np.float64).reshape(-1, 3)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True) + 1e-7)

    anc_pts = np.asarray(anc_pts, dtype=np.float64).reshape(-1, 3)
    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind], pts_ids)
    lines_anchor_indices = np.array(lines_anchor_indices)

    # for i, anchor_idx in enumerate(np.unique(lines_anchor_indices, axis=0)):
    #     assigned_pts_indices = np.where(lines_anchor_indices==anchor_idx)[0]
    #     lines_anchor_indices[assigned_pts_indices] = i
    # lines_anchor_indices = np.array(lines_anchor_indices)

    return pts3d, lines, ind_to_id, id_to_ind, anc_pts, lines_anchor_indices, ray_centers
  
def drawlines_graph_cut(pts3d, pts_ids, num_clusters):
    """
    Clusters 3D points using the graph-cut algorithm based on the metis library.
    
    Parameters:
    pts3d (numpy.ndarray): Array of 3D points.
    pts_ids (numpy.ndarray): Array of point IDs.
    
    Returns:
    tuple: Clustered points, lines, ind_to_id, id_to_ind, anchor points, lines anchor indices, ray centers.
    """
    pts3d = pts3d
    num = len(pts3d)
    
    # Create a KDTree for efficient nearest neighbor search
    kdtree = KDTree(pts3d)
    
    ## Create a NetworkX graph
    Graph = nx.Graph()

    print('Start making graphs!')
    # Add nodes to the graph
    for i, point in enumerate(pts3d):
        Graph.add_node(i, pos=point)    

    # Define the number of nearest neighbors to consider
    num_neighbors = 10

    # Add edges to the graph based on nearest neighbors
    for i in tqdm(range(num)):
        distances, indices = kdtree.query(pts3d[i], k=num_neighbors)
        for j, distance in zip(indices, distances):
            if i != j:  # Avoid self-loops
                # if distance > dist_threshold:
                #     continue
                Graph.add_edge(i, j, weight=1/distance)
    print('End making graphs!')
    
    _, parts = metis.part_graph(Graph, nparts=num_clusters)
    print('parts shape:', np.array(parts).shape) ## (110310,)
    
    ## Assign points to clusters
    clusters = [[] for _ in range(num_clusters)]
    ptIdx_to_clusterID = []
    
    for i, part in enumerate(parts):
        clusters[part].append(i)
        ptIdx_to_clusterID.append(part)

    lines = []
    anc_pts = []
    lines_anchor_indices = []
    ray_centers = {}
        
    ## Calculate location of anchor as centroid of each cluster 
    for cluster_idx, cluster in enumerate(clusters):
        cluster_pts = pts3d[cluster]
        anchor_point = np.mean(cluster_pts, axis=0) 
        ray_centers[cluster_idx] = anchor_point

    
    for pt_id, pt_3d in enumerate(pts3d):
        
        cluster_idx = ptIdx_to_clusterID[pt_id]
        anchor_pt = ray_centers[cluster_idx]
        line = np.subtract(anchor_pt, pt_3d)
        lines.append(line)
        anc_pts.append(anchor_pt)
        lines_anchor_indices.append(cluster_idx)

    lines = np.array(lines, dtype=np.float64).reshape(-1, 3)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True) + 1e-7)
    anc_pts = np.asarray(anc_pts, dtype=np.float64).reshape(-1, 3)
    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind], pts_ids)
    lines_anchor_indices = np.array(lines_anchor_indices)

    return pts3d, lines, ind_to_id, id_to_ind, anc_pts, lines_anchor_indices, ray_centers


def drawlines_graph_cut_2d(pts2d, num_clusters):
    """
    Clusters 2D key points using the graph-cut algorithm based on the metis library.
    
    Parameters:
    pts2d (numpy.ndarray): Array of 2D key points.
    dist_threshold (pixel): Threshold to cluster whether it is nearest neighbor
    
    Returns:
    tuple: Clustered points, lines, ind_to_id, id_to_ind, anchor points, lines anchor indices, ray centers.
    """
    # Create a KDTree for efficient nearest neighbor search
    kdtree = KDTree(pts2d)
    num = len(pts2d)
    pts_ids = np.arange(num)
    
    ## Use pre-defined results
    # distances = distance_matrix(pts2d, pts2d)
    
    ## Create a NetworkX graph
    Graph = nx.Graph()

    print('Start making graphs!')
    ## Add nodes to the graph
    for i, point in enumerate(pts2d):
        Graph.add_node(i, pos=point)    

    ## Define the number of nearest neighbors to consider
    num_neighbors = 10
    
    ## Add edges to the graph based on nearest neighbors
    for i in tqdm(range(num)):
        distances, indices = kdtree.query(pts2d[i], k=num_neighbors)
        for j, distance in zip(indices, distances):
            if i != j:  # Avoid self-loops
                Graph.add_edge(i, j, weight=1/distance)
    print('End making graphs!')
    
    _, parts = metis.part_graph(Graph, nparts=num_clusters)
    print('parts shape:', np.array(parts).shape) ## (110310,)
    
    ## Assign points to clusters
    clusters = [[] for _ in range(num_clusters)]
    ptIdx_to_clusterID = []
    
    for i, part in enumerate(parts):
        clusters[part].append(i)
        ptIdx_to_clusterID.append(part)

    lines = []
    anc_pts = []
    lines_anchor_indices = []
    ray_centers = {}
        
    ## Calculate location of anchor as centroid of each cluster 
    for cluster_idx, cluster in enumerate(clusters):
        cluster_pts = pts2d[cluster]
        anchor_point = np.mean(cluster_pts, axis=0) 
        ray_centers[cluster_idx] = anchor_point
    
    for pt_id, pt_2d in enumerate(pts2d):
        
        cluster_idx = ptIdx_to_clusterID[pt_id]
        anchor_pt = ray_centers[cluster_idx]
        anc_pts.append(anchor_pt)
        lines_anchor_indices.append(cluster_idx)
        line_dir = np.subtract(pt_2d, anchor_pt)
                
        ## [l1, l2, l3] is orthogonal to line direction
        l1 = -line_dir[1]
        l2 = line_dir[0]
        l3 = -(l1*pt_2d[0] + l2*pt_2d[1])
        lines.append([l1, l2, l3])

    lines = np.array(lines, dtype=np.float64).reshape(-1, 3)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True) + 1e-7)
    anc_pts = np.asarray(anc_pts, dtype=np.float64).reshape(-1, 2)
    pair_ind = np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind], pts_ids)
    lines_anchor_indices = np.array(lines_anchor_indices)

    return pts2d, lines, anc_pts, lines_anchor_indices, ray_centers

def drawlines_rayclouds_2D_split(pts_2d, ids, centers, image_center, is_split):
    anchor1 = centers[0]
    anchor2 = centers[1]
    
    if is_split:
        anchors = np.where(pts_2d[:, 0:1] < image_center[0], anchor1, anchor2)
        anchor_indices = np.where(pts_2d[:, 0:1] < image_center[0], 0, 1)
    else:
        random_selector = np.random.rand(len(pts_2d)) < 0.5  # True는 anchor1, False는 anchor2
        anchors = np.where(random_selector[:, np.newaxis], anchor1, anchor2)  
        anchor_indices = np.where(random_selector[:, np.newaxis], 0, 1)
          
    lines_dir = pts_2d - anchors
    lines_dir /= (np.linalg.norm(lines_dir, axis=1, keepdims=True)+1e-7)
    
    lines=[]
    num = len(pts_2d)

    for idx, pt_2d in enumerate(pts_2d):
        l1 = -lines_dir[idx][1] 
        l2 = lines_dir[idx][0]
        l3 = -(l1*pt_2d[0] + l2*pt_2d[1])
        lines.append([l1, l2, l3])
    
    ## Normalize
    lines = np.array(lines)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True)+1e-7)
    
    pair_ind =  np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind],ids)
    
    return pts_2d, lines, ind_to_id, id_to_ind, anchors, anchor_indices.reshape(-1)

def drawlines_rayclouds_2D(pts_2d, ids, centers, center_indices):
    anchor1 = centers[0]
    anchor2 = centers[1]
    
    anchors = np.where(center_indices[:, np.newaxis] == 0, anchor1, anchor2)
    lines_dir = pts_2d - anchors
    lines_dir /= (np.linalg.norm(lines_dir, axis=1, keepdims=True)+1e-7)
    
    lines=[]
    num = len(pts_2d)

    for idx, pt_2d in enumerate(pts_2d):
        l1 = -lines_dir[idx][1] 
        l2 = lines_dir[idx][0]
        l3 = -(l1*pt_2d[0] + l2*pt_2d[1])
        lines.append([l1, l2, l3]) 
    
    ## Normalize
    lines = np.array(lines)
    lines /= (np.linalg.norm(lines, axis=1, keepdims=True)+1e-7)
    
    pair_ind =  np.arange(num)
    ind_to_id, id_to_ind = id_ind_connect([pair_ind],ids)
    
    return pts_2d, lines, ind_to_id, id_to_ind, anchors 

def get_ptsIndices_near_voxel_center(pts3d, pts_ids, anchor_points, voxel_size, top_k=100):
    
    pts_sparsed_indices = []    

    # Voxelize
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts3d))
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    print('Voxel number:', voxel_grid)

    # 복셀 그리드의 너비, 높이, 깊이 계산
    voxel_grid_size = voxel_grid.get_max_bound() - voxel_grid.get_min_bound()
    width, height, depth = np.ceil(voxel_grid_size / voxel_size).astype(int)

    max_value = np.max([width, height, depth])
    if max_value % 2 == 0:
        max_value += 1
    
    # print('width:', width, 'height:', height, 'depth:', depth)
    print('max value from widht, height, depth:', max_value)

    # 3D 인덱스를 1D 인덱스로 변환
    def to_linear_index(x, y, z):
        return x * (max_value * max_value) + y * max_value + z

    # 복셀 인덱스 변환
    print('Calculate closest points near voxel center!')    
    # Dictionary to store the top-k closest points for each voxel center
    voxel_top_k_dict = {}
    count_same_top_k = 0
    count_under_top_k = 0
    count_zero_top_k = 0
    num_valid_count = 0
    num_invalid_count = 0
    linear_indices = []
    
    ## CPU
    for voxel in tqdm(voxel_grid.get_voxels()):
        x, y, z = voxel.grid_index
        voxel_center = voxel_grid.get_voxel_center_coordinate(voxel.grid_index)
        
        # Get the linear index for the current voxel
        linear_index = to_linear_index(x, y, z)
        linear_indices.append(linear_index)

        # Find all points in the current voxel
        pts_in_same_voxel = []
        ptsIndices_in_same_voxel = []
        for pt_idx, pt in enumerate(pts3d):        
            if np.array_equal(voxel_grid.get_voxel(pt), voxel.grid_index):
                pts_in_same_voxel.append(pt)
                ptsIndices_in_same_voxel.append(pt_idx)
        pts_in_same_voxel = np.array(pts_in_same_voxel)
        ptsIndices_in_same_voxel = np.array(ptsIndices_in_same_voxel, dtype=np.int64)

        # Create a KDTree for the same voxel points
        tree = KDTree(pts_in_same_voxel)
        
        # Query the tree for distances to the voxel center
        num_nn = int(min(top_k, len(ptsIndices_in_same_voxel)))
        if num_nn == top_k:
            count_same_top_k += 1
        else:
            count_under_top_k += 1
            if num_nn == 1:
                count_zero_top_k += 1
                
        _, indices = tree.query(voxel_center, k=num_nn)
        
        # Store the indices of the top-k closest points in the dictionary
        voxel_top_k_dict[linear_index] = np.array(ptsIndices_in_same_voxel[indices])

    print('Search nearest points near voxel centers')
    sparsed_voxel_indices = []
    for i, pt in enumerate(pts3d):
        # anchor points의 갯수 range중 하나 선택
        voxel_idx = to_linear_index(voxel_grid.get_voxel(pt)[0], voxel_grid.get_voxel(pt)[1], voxel_grid.get_voxel(pt)[2])
        
        # Get the top-k closest points in the same voxel to the voxel center
        voxel_top_k_indices = voxel_top_k_dict[voxel_idx]
        
        ## Check if top_k_indices is a valid list or array
        if isinstance(voxel_top_k_indices, (list, np.ndarray)):
            num_valid_count += 1
        else:
            num_invalid_count += 1
            continue
        
        if i in voxel_top_k_indices:
            pts_sparsed_indices.append(i)
            sparsed_voxel_indices.append(voxel_idx)

    sparsed_voxel_indices = np.array(sparsed_voxel_indices)
    print('Unique length of sparsed voxel:', len(np.unique(sparsed_voxel_indices)))       
    pts_sparsed_indices = np.array(pts_sparsed_indices, dtype=np.int32)   

    return pts3d[pts_sparsed_indices], pts_sparsed_indices

def get_ptsIndices_near_voxel_center2(pts3d, pts_ids, anchor_points, voxel_size, threshold):
    '''
    threshold: distance from voxel center
    '''
    
    pts_sparsed_indices = []    

    # Voxelize
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts3d))
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    print('Voxel number:', voxel_grid)

    # 복셀 그리드의 너비, 높이, 깊이 계산
    voxel_grid_size = voxel_grid.get_max_bound() - voxel_grid.get_min_bound()
    width, height, depth = np.ceil(voxel_grid_size / voxel_size).astype(int)

    max_value = np.max([width, height, depth])
    if max_value % 2 == 0:
        max_value += 1    
    print('max value from widht, height, depth:', max_value)

    ## 3D voxel 인덱스를 1D 인덱스로 변환
    def to_linear_index(x, y, z):
        return x * (max_value * max_value) + y * max_value + z

    ## 복셀 인덱스 변환
    print(f'Calculate closest points within {threshold} from voxel center!')    
    ## Dictionary to store the points within the threshold for each voxel center
    voxel_pts_within_threshold_dict = {}
    linear_indices = []

    count_same_top_k = 0
    count_under_top_k = 0
    count_zero_top_k = 0
    num_valid_count = 0
    num_invalid_count = 0
    
    ## CPU
    for voxel in tqdm(voxel_grid.get_voxels()):
        x, y, z = voxel.grid_index
        voxel_center = voxel_grid.get_voxel_center_coordinate(voxel.grid_index)
        
        # Get the linear index for the current voxel
        linear_index = to_linear_index(x, y, z)
        linear_indices.append(linear_index)

        # Find all points in the current voxel
        pts_in_same_voxel = []
        ptsIndices_in_same_voxel = []
        for pt_idx, pt in enumerate(pts3d):        
            if np.array_equal(voxel_grid.get_voxel(pt), voxel.grid_index):
                pts_in_same_voxel.append(pt)
                ptsIndices_in_same_voxel.append(pt_idx)
        pts_in_same_voxel = np.array(pts_in_same_voxel)
        ptsIndices_in_same_voxel = np.array(ptsIndices_in_same_voxel, dtype=np.int64)

        # Convert to torch tensors for GPU acceleration
        pts_in_same_voxel_tensor = torch.tensor(pts_in_same_voxel, device=device)
        voxel_center_tensor = torch.tensor(voxel_center, device=device)

        # Calculate distances from voxel center to points in the same voxel
        distances = torch.norm(pts_in_same_voxel_tensor - voxel_center_tensor, dim=1)
        
        # Find the points within the threshold distance
        within_threshold_indices = ptsIndices_in_same_voxel[distances.cpu().numpy() <= threshold]
        
        # Store the indices of the points within the threshold in the dictionary
        voxel_pts_within_threshold_dict[linear_index] = within_threshold_indices

    print('Search nearest points near voxel centers')
    sparsed_voxel_indices = []
    for i, pt in enumerate(pts3d):
        # anchor points의 갯수 range중 하나 선택
        voxel_idx = to_linear_index(voxel_grid.get_voxel(pt)[0], voxel_grid.get_voxel(pt)[1], voxel_grid.get_voxel(pt)[2])
        
        # Get the points within the threshold distance in the same voxel
        voxel_within_threshold_indices = voxel_pts_within_threshold_dict[voxel_idx]
        
        ## Check if within_threshold_indices is a valid list or array
        if isinstance(voxel_within_threshold_indices, (list, np.ndarray)) and len(voxel_within_threshold_indices) > 0:
            if i in voxel_within_threshold_indices:
                pts_sparsed_indices.append(i)
                sparsed_voxel_indices.append(voxel_idx)

    sparsed_voxel_indices = np.array(sparsed_voxel_indices)
    print('Unique length of sparsed voxel:', len(np.unique(sparsed_voxel_indices)))       
    pts_sparsed_indices = np.array(pts_sparsed_indices, dtype=np.int32)   

    return pts3d[pts_sparsed_indices], pts_sparsed_indices

def get_ptsIndices_near_voxel_center3(pts3d, pts_ids, anchor_points, voxel_size, threshold):
    '''
    threshold: percentage of points
    '''
    
    pts_sparsed_indices = []    

    # Voxelize
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts3d))
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    print('Voxel number:', voxel_grid)

    # 복셀 그리드의 너비, 높이, 깊이 계산
    voxel_grid_size = voxel_grid.get_max_bound() - voxel_grid.get_min_bound()
    width, height, depth = np.ceil(voxel_grid_size / voxel_size).astype(int)

    max_value = np.max([width, height, depth])
    if max_value % 2 == 0:
        max_value += 1    
    print('max value from widht, height, depth:', max_value)

    ## 3D voxel 인덱스를 1D 인덱스로 변환
    def to_linear_index(x, y, z):
        return x * (max_value * max_value) + y * max_value + z

    ## 복셀 인덱스 변환
    print(f'Calculate {round(threshold*100,2)}% closest points from voxel center!')    
    ## Dictionary to store the points within the threshold for each voxel center
    voxel_pts_within_threshold_dict = {}
    linear_indices = []

    count_same_top_k = 0
    count_under_top_k = 0
    count_zero_top_k = 0
    num_valid_count = 0
    num_invalid_count = 0
    
    ## CPU
    for voxel in tqdm(voxel_grid.get_voxels()):
        x, y, z = voxel.grid_index
        voxel_center = voxel_grid.get_voxel_center_coordinate(voxel.grid_index)
        
        # Get the linear index for the current voxel
        linear_index = to_linear_index(x, y, z)
        linear_indices.append(linear_index)

        # Find all points in the current voxel
        pts_in_same_voxel = []
        ptsIndices_in_same_voxel = []
        for pt_idx, pt in enumerate(pts3d):        
            if np.array_equal(voxel_grid.get_voxel(pt), voxel.grid_index):
                pts_in_same_voxel.append(pt)
                ptsIndices_in_same_voxel.append(pt_idx)
        pts_in_same_voxel = np.array(pts_in_same_voxel)
        ptsIndices_in_same_voxel = np.array(ptsIndices_in_same_voxel, dtype=np.int64)

        # Convert to torch tensors for GPU acceleration
        pts_in_same_voxel_tensor = torch.tensor(pts_in_same_voxel, device=device)
        voxel_center_tensor = torch.tensor(voxel_center, device=device)

        # Calculate distances from voxel center to points in the same voxel
        distances = torch.norm(pts_in_same_voxel_tensor - voxel_center_tensor, dim=1)
        
        # Sort distances and get the (threshold)% closest points
        num_points = len(distances)
        num_selected = max(1, int(threshold * num_points))
        _, sorted_indices = torch.topk(distances, num_selected, largest=False)
        within_threshold_indices = ptsIndices_in_same_voxel[sorted_indices.cpu().numpy()]
        
        # Store the indices of the points within the (threshold)% closest in the dictionary
        voxel_pts_within_threshold_dict[linear_index] = within_threshold_indices
        
    print('Search nearest points near voxel centers')
    sparsed_voxel_indices = []
    for i, pt in enumerate(pts3d):
        # anchor points의 갯수 range중 하나 선택
        voxel_idx = to_linear_index(voxel_grid.get_voxel(pt)[0], voxel_grid.get_voxel(pt)[1], voxel_grid.get_voxel(pt)[2])
        
        # Get the points within the threshold distance in the same voxel
        voxel_within_threshold_indices = voxel_pts_within_threshold_dict[voxel_idx]
        
        ## Check if within_threshold_indices is a valid list or array
        if isinstance(voxel_within_threshold_indices, (list, np.ndarray)) and len(voxel_within_threshold_indices) > 0:
            if i in voxel_within_threshold_indices:
                pts_sparsed_indices.append(i)
                sparsed_voxel_indices.append(voxel_idx)

    sparsed_voxel_indices = np.array(sparsed_voxel_indices)
    print('Unique length of sparsed voxel:', len(np.unique(sparsed_voxel_indices)))       
    pts_sparsed_indices = np.array(pts_sparsed_indices, dtype=np.int32)   

    return pts3d[pts_sparsed_indices], pts_sparsed_indices

def get_vec_from_nn_torch(pt,pts,num_nn):
    dist = torch.norm(pts - pt,dim=1)
    _, ii_nn = torch.topk(dist, num_nn + 1, largest=False)
    nn_idx = ii_nn[1:num_nn+1]
    vec = pts[nn_idx]-pt
    return vec

def compare_normal_svd(lines,compare_rq):
    nn_vec,s_nn_vec,num_nn_p2p,thre_ang = compare_rq
    
    # cross over NN (must not include line)
    nn_normal_vec= np.cross(s_nn_vec, nn_vec) # shape : (num_pts//2, num_nn_p2p, 3)
    normal_angle = np.zeros((lines.shape[0]))
    for i,nnv in enumerate(nn_normal_vec):
        U, s, vt = np.linalg.svd(nnv)
        normal_vec = vt[0]
        normal_cos = np.abs(np.dot(lines[i],normal_vec)) # scalar
        normal_angle[i] = np.arccos(normal_cos)*180/np.pi
        
    # Find the point where most angle is smaller than threshold
    num_ortho_ang = np.where((normal_angle>=(90-thre_ang)),1,0) # (num_pts//2,)
    idx_tp_onplane = np.where(num_ortho_ang>=1)[0]
    
    return idx_tp_onplane

def test_in_plane(lines,nn_vec,s_nn_vec,num_nn_p2p,thre_ang):
        
    # Normalize vectors
    lines /= np.linalg.norm(lines,axis=1,keepdims=True)+1e-7 # already normalzied but to be sure
    
    compare_rq = [nn_vec,s_nn_vec, num_nn_p2p,thre_ang]
    ind_onplane = compare_normal_svd(lines, compare_rq)
    # onplane index matching
    ind_not_onplane = np.setdiff1d(np.arange(len(lines)),ind_onplane)
    
    return ind_onplane, ind_not_onplane

def list2array_append(pts_use,lines_use,ind_use):
    # list to array
    pts_tp = np.zeros((1,3))
    lines_tp = np.zeros((1,3))
    ind_tp = np.zeros(1,dtype=np.int32)
    for p,l,i in zip(pts_use,lines_use,ind_use):
        pts_tp = np.vstack((pts_tp,p))
        lines_tp = np.vstack((lines_tp,l))
        ind_tp = np.hstack((ind_tp,i))
    pts_tp = np.delete(pts_tp,0,axis=0)
    lines_tp = np.delete(lines_tp,0,axis=0)
    ind_tp = np.delete(ind_tp,0)
    
    return pts_tp, lines_tp, ind_tp

def drawlines_tp_reject_plane(pts, THR_LOOP, THR_ANGLE):
    # To pair up normal vectors, mk whole nn vector sets
    if len(pts)%2==0:
        pass
    else:
        pts = pts[:-1]
    num_pts = len(pts)
    num_pts -= num_pts&1
    num_nn_p2p = int(min(num_pts*0.01,100))
    num_nn_p2p -= num_nn_p2p&1
    nn_vec = np.zeros((num_pts, num_nn_p2p, 3))
    s_nn_vec = np.zeros((nn_vec.shape)) 
    print("Make Nearest Neighbor vector set")
    # for i in tqdm(range(num_pts)):
    #     nn_vec[i] = get_vec_from_nn(pts[i],pts,num_nn_p2p) # (n, nn_p2p,3)
    
    pts = torch.from_numpy(pts).to(device)
    nn_vec = torch.from_numpy(nn_vec).to(device) 
    s_nn_vec = torch.from_numpy(s_nn_vec).to(device)
    for i in tqdm(range(num_pts)):
        nn_vec[i] = get_vec_from_nn_torch(pts[i],pts,num_nn_p2p) # (n, nn_p2p,3)
        n_U, n_s, n_vt = torch.svd(nn_vec[i]) # (num_nn_p2p, 3)
        nn_normal = n_vt[0] # (3,)
        s_nn_vec[i] = nn_normal # if only fits for axis 2, values are duplicated and fill axis1
        
    pts = pts.cpu().numpy()
    nn_vec = nn_vec.cpu().numpy()
    s_nn_vec = s_nn_vec.cpu().numpy()

    pre_ind = np.arange(num_pts)
    # tp draw lines
    test_ptss, test_lines, test_inds = drawlines_tp_two_sets(pts,pre_ind)  
    
    count=0
    num_pts_onplane = []
    pts_tp_use_a = []
    pts_tp_use_b = []
    lines_tp_use = []
    ind_tp_use_a = []
    ind_tp_use_b = []
    print("Compare normal vectors over NN by loop")
    while count<THR_LOOP:
        # find indx on plane
        ind_half_onplane, ind_half_use = test_in_plane(test_lines,nn_vec[test_inds[0]],s_nn_vec[test_inds[0]],num_nn_p2p,THR_ANGLE) # max: num_pts//2
        
        pts_tp_use_a.append(test_ptss[0][ind_half_use])
        pts_tp_use_b.append(test_ptss[1][ind_half_use])
        lines_tp_use.append(test_lines[ind_half_use])
        ind_tp_use_a.append(test_inds[0][ind_half_use])
        ind_tp_use_b.append(test_inds[1][ind_half_use])
        
        # If he onplane points dosen't diminishs for 10 iteration
        repeated_onplane = False
        num_pts_onplane.append(len(ind_half_onplane))
        if len(num_pts_onplane)>100:
            rep_onplane = []
            for n in num_pts_onplane[-50:]:
                if n == num_pts_onplane[-50]:
                    rep_onplane.append(True)
                else:
                    rep_onplane.append(False)
            repeated_onplane = all(rep_onplane)

        # if less than 10 pts in plane, then break
        if len(ind_half_onplane)<10 or repeated_onplane:
            break
        
        pts_onplane = np.vstack((test_ptss[0][ind_half_onplane],test_ptss[1][ind_half_onplane]))
        pre_ind = np.hstack((test_inds[0][ind_half_onplane],test_inds[1][ind_half_onplane]))
        
        # make tp again using pts on plane
        test_ptss, test_lines, test_inds = drawlines_tp_two_sets(pts_onplane,pre_ind)  
        count+=1
        
    print()
    print(len(ind_half_onplane),"points left on plane")
    print(f"{count} iteration loop finished")
    
    
    pts_tp_a, lines_tp, ind_tp_a = list2array_append(pts_tp_use_a,lines_tp_use,ind_tp_use_a)
    pts_tp_b, _, ind_tp_b = list2array_append(pts_tp_use_b,lines_tp_use,ind_tp_use_b)
    
    print("Test index_a,b has no intersection :",all([True if i not in ind_tp_b else False for i in ind_tp_a]))
    
    return [pts_tp_a, pts_tp_b], lines_tp, [ind_tp_a, ind_tp_b]

def voxel_3d_to_1d(voxel_index):
    i, j, k = voxel_index
    return i + j + k


