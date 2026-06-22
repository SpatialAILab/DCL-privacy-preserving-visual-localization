import numpy as np
import open3d as o3d
import os
import sys
from sklearn.cluster import KMeans

curdir_new = os.path.dirname(os.path.abspath('__file__'))
sys.path.append(curdir_new)

from static import variable
from utils.colmap.read_write_model import *
from utils.pose.pose_estimation import *
from utils.pose import line
from utils.pose.vector import *
from utils.l2precon import calculate
from utils.remove_outliers import remove_outliers, remove_overlap_pts
from experiments.line_rejection_test.experiments_utils import *

np.random.seed(1) # set random seed

# Options
num_clusters = 4
threshold_ratio = 0.05
visualie_raycloud = True
voxel_size = 0.1 / variable.getScale('apt2_luke')
if __name__ == '__main__':
    
    ## Synthetic data    
    ptstype = 'cuboid_noroof' # ['gaussian', 'cuboid_noroof', 'donut', 'circle']
    pts = mk_pts(50000, ptstype, length=2)
    
    ## Load real data
    # pts = load_real_data()

    pts_ids = np.arange(len(pts))
    pcd =o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    # o3d.visualization.draw_geometries([pcd])
    
    ## K-means into each cluster
    print('K-means cluster point clouds')
    kmeans = KMeans(n_clusters=num_clusters, random_state=variable.RANDOM_SEED)
    kmeans.fit(pts)
    center_pts = kmeans.cluster_centers_
    print('center_pts:', center_pts)    
    points_3D, line_3d, ind_to_id, id_to_ind, center_points, lines_center_indices = line.drawlines_ray_clouds_voxelize_multi(pts, pts_ids, center_pts, voxel_size)
    visualize_clusters(pts, num_clusters, lines_center_indices)

    ## visualize rejected lines
    if visualie_raycloud:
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

        pcd_origin = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pcd_origin.paint_uniform_color([0, 0, 0])
        lcd.paint_uniform_color([0.7, 0.7, 0.7])
        o3d.visualization.draw_geometries([lcd])
                
    ## visualize rejected lines
    