import numpy as np
import open3d as o3d
import os
import sys
from sklearn.cluster import KMeans
from multi_rejection import find_smallest_angle_lines_multi
from experiments_utils import *
from static import variable

num_clusters = 3
threshold_ratio = 0.01

if __name__ == '__main__':
    
    # ptstype = 'cuboid_noroof' # ['gaussian', 'cuboid_noroof', 'donut', 'circle']
    # pts = mk_pts(50000, ptstype, length=2)
    
    pts = load_real_data()

    pts_ids = np.arange(len(pts))
    pcd =o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    o3d.visualization.draw_geometries([pcd])
    
    # K-means into each cluster
    print('K-means cluster point clouds')
    kmeans = KMeans(n_clusters=num_clusters, random_state=variable.RANDOM_SEED)
    kmeans.fit(pts)
    center_pts = kmeans.cluster_centers_    
    points_3D, line_3d, ind_to_id, id_to_ind, center_points, lines_center_indices = line.drawlines_ray_clouds_multi(pts, pts_ids, center_pts)
    visualize_clusters(pts, num_clusters, lines_center_indices)

    rejected_line_indices = find_smallest_angle_lines_multi(line_3d, threshold_ratio, center_pts, lines_center_indices)
    
    # visualize rejected lines
    lines = line_3d

    pair = []
    num_pts = len(pts)
    portion = int(num_pts * 0.1)
    line_indices = np.random.choice(np.arange(num_pts), portion)
    for i in line_indices:
        pair.append((i, i))

    pts_0 = pts - lines * 10
    pts_1 = pts + lines * 10
    pcd_0 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_0))
    pcd_1 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_1))
    lcd = o3d.geometry.LineSet.create_from_point_cloud_correspondences(pcd_0, pcd_1, pair)

    rejected_indices = np.where(rejected_line_indices==1)[0]
    print('len rejected_indices:', len(rejected_indices))
    pts_rejected = pts[rejected_indices]
    lines_rejected = lines[rejected_indices]
    
    pair_rejected = []
    num_pts_rejected = len(pts_rejected)
    portion_rejected = int(num_pts_rejected * 1.0)
    line_indices_rejected = np.random.choice(np.arange(num_pts_rejected), portion_rejected)
    for i in line_indices_rejected:
        pair_rejected.append((i, i))
    
    pts_0_rejected = pts_rejected - lines_rejected * 10
    pts_1_rejected = pts_rejected + lines_rejected * 10
    pcd_0_rejected = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_0_rejected))
    pcd_1_rejected = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_1_rejected))
    lcd_rejected = o3d.geometry.LineSet.create_from_point_cloud_correspondences(pcd_0_rejected, pcd_1_rejected, pair_rejected)

    pcd_origin = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd_origin.paint_uniform_color([0, 0, 0])
    lcd.paint_uniform_color([0.7, 0.7, 0.7])
    lcd_rejected.paint_uniform_color([1.0, 0.0, 0.0])
    o3d.visualization.draw_geometries([pcd_origin, lcd_rejected])
                
