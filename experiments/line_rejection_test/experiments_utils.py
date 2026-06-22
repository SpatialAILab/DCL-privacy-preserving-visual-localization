import numpy as np
import open3d as o3d
import time
import os
import sys

curdir_new = os.path.dirname(os.path.abspath('__file__'))
sys.path.append(curdir_new)

from static import variable
from utils.colmap.read_write_model import *
from utils.pose.pose_estimation import *
from utils.pose import line
from utils.pose.vector import *
from utils.l2precon import calculate
from utils.remove_outliers import remove_outliers, remove_overlap_pts

np.random.seed(1) # set random seed

########################################################################################################################################
'''
Make 3D synthtic points
'''
########################################################################################################################################

def mk_pts(num_pts, ptstype, length=1):
    if ptstype == 'gaussian':
        points = np.random.randn(num_pts, 3)
        # points_upper = np.random.randn(num_pts,3)+10
        # points_lower = np.random.randn(num_pts,3)-10
        # points = np.concatenate((points_upper,points_lower),axis=0)

    elif ptstype == 'gaussian_multi':
        n = 10
        points = np.zeros((n * num_pts, 3))
        for i in range(n):
            random_loc = np.random.uniform(-1, 1, size=3) * n * 2
            a = np.tile(random_loc, [num_pts, 1])
            points[i * num_pts:(i + 1) * num_pts] = np.random.randn(num_pts, 3) + np.tile(random_loc, [num_pts, 1])

    elif ptstype == 'cube_surf':
        # Points on a surface of a cube
        points = np.zeros((num_pts, 3))
        noise = 0.00
        dist = 0.8
        if num_pts % 6 == 0:
            for i in range(3):
                n_face = num_pts // 6

                l = 2 * i * n_face
                m = (2 * i + 1) * n_face
                r = (2 * i + 2) * n_face

                points[l:m, i] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[l:m, (i + 1) % 3] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[l:m, (i + 2) % 3] = -dist + np.random.rand(n_face) * noise
                points[m:r, i] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[m:r, (i + 1) % 3] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[m:r, (i + 2) % 3] = dist + np.random.rand(n_face) * noise
        else:
            for i in range(3):
                n_face = num_pts // 6
                n_res = num_pts % 6
                l = 2 * i * n_face
                m = (2 * i + 1) * n_face
                r = (2 * i + 2) * n_face
                points[l:m, i] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[l:m, (i + 1) % 3] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[l:m, (i + 2) % 3] = -dist + np.random.rand(n_face) * noise
                if i < 2:
                    points[m:r, i] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                    points[m:r, (i + 1) % 3] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                    points[m:r, (i + 2) % 3] = dist + np.random.rand(n_face) * noise
                else:
                    points[m:r + n_res, i] = np.random.rand(n_face + n_res) - 0.5 + np.random.rand(
                        n_face + n_res) * noise
                    points[m:r + n_res, (i + 1) % 3] = np.random.rand(n_face + n_res) - 0.5 + np.random.rand(
                        n_face + n_res) * noise
                    points[m:r + n_res, (i + 2) % 3] = dist + np.random.rand(n_face + n_res) * noise

    elif ptstype == 'wall_surf':
        # Points on a surface of a cube
        points = np.zeros((num_pts, 3))
        noise = 0
        dist = 5
        plane_size = 10
        if num_pts % 2 == 0:
            n_face = num_pts // 2

            l = 0
            m = n_face
            r = 2 * n_face

            points[l:m, :2] = plane_size * np.random.rand(n_face, 2) - 0.5 + np.random.rand(n_face, 2) * noise
            points[l:m, 2] = -dist + np.random.rand(n_face) * noise
            points[m:r, :2] = plane_size * np.random.rand(n_face, 2) - 0.5 + np.random.rand(n_face, 2) * noise
            points[m:r, 2] = dist + np.random.rand(n_face) * noise
        else:
            for i in range(3):
                n_face = num_pts // 2
                n_res = num_pts % 2

                l = 0
                m = n_face
                r = 2 * n_face

                points[l:m, :2] = np.random.rand(n_face, 2) - 0.5 + np.random.rand(n_face, 2) * noise
                points[l:m, 2] = -dist + np.random.rand(n_face) * noise
                points[m:r + n_res, :2] = np.random.rand(n_face + n_res, 2) - 0.5 + np.random.rand(n_face + n_res,
                                                                                                   2) * noise
                points[m:r + n_res, 2] = dist + np.random.randn(n_face + n_res) * noise

    elif ptstype == 'cube_noroof':
        # Points on a surface of a cube
        points = np.zeros((num_pts, 3))
        noise = 0.00
        dist = 0.5
        if num_pts % 6 == 0:
            for i in range(2):
                n_face = num_pts // 4

                l = 2 * i * n_face
                m = (2 * i + 1) * n_face
                r = (2 * i + 2) * n_face

                points[l:m, i] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[l:m, (i + 1) % 3] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[l:m, (i + 2) % 3] = -dist + np.random.rand(n_face) * noise
                points[m:r, i] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[m:r, (i + 1) % 3] = np.random.rand(n_face) - 0.5 + np.random.rand(n_face) * noise
                points[m:r, (i + 2) % 3] = dist + np.random.rand(n_face) * noise

    elif ptstype == 'cuboid_noroof':
        # Points on a surface of a cube
        n_face = 0
        n_face1 = int(num_pts / (2 + 2 * length))
        n_face2 = int(num_pts / (2 + 2 * length) * length)
        points = np.zeros((2 * (n_face1 + n_face2), 3))
        noise = 0.1
        w = 0.5
        h = 0.5
        length /= 2
        for i in range(2):
            # n_face = num_pts//4
            if i == 0:
                n_face = n_face1
                k = 0
                m = n_face
                r = 2 * n_face
                points[k:m, 0] = scatterpoints(w, n_face, noise)
                points[k:m, 1] = -length + np.random.uniform(-noise, noise, size=n_face)
                points[k:m, 2] = scatterpoints(h, n_face, noise)

                points[m:r, 0] = scatterpoints(w, n_face, noise)
                points[m:r, 1] = length + np.random.uniform(-noise, noise, size=n_face)
                points[m:r, 2] = scatterpoints(h, n_face, noise)
            if i == 1:
                n_face = n_face2
                k = 2 * n_face1
                m = 2 * n_face1 + n_face
                r = 2 * n_face1 + 2 * n_face
                points[k:m, 0] = -w + np.random.uniform(-noise, noise, size=n_face)
                points[k:m, 1] = scatterpoints(length, n_face, noise)
                points[k:m, 2] = scatterpoints(h, n_face, noise)

                points[m:r, 0] = w + np.random.uniform(-noise, noise, size=n_face)
                points[m:r, 1] = scatterpoints(length, n_face, noise)
                points[m:r, 2] = scatterpoints(h, n_face, noise)

    elif ptstype == 'donut':
        main_radius = 5
        tube_radius = 1
        angles = np.random.uniform(0, 2 * np.pi, num_pts)
        distances = np.random.uniform(0, tube_radius, num_pts) + main_radius
        x = distances * np.cos(angles)
        y = distances * np.sin(angles)
        z = np.random.uniform(-tube_radius, tube_radius, num_pts)
        # z = np.zeros_like(x)  # All points lie in the z=0 plane

        points = (np.column_stack((x, y, z)))

    elif ptstype == 'circle':

        # Radius of the circle
        radius = 5
        tube_radius = 1

        # Generate random radii and angles
        radii = np.sqrt(np.random.uniform(0, radius ** 2, num_pts))
        angles = np.random.uniform(0, 2 * np.pi, num_pts)

        # Convert polar coordinates to Cartesian coordinates
        x = radii * np.cos(angles)
        y = radii * np.sin(angles)
        z = np.random.uniform(-tube_radius, tube_radius, num_pts)
        # z = np.zeros_like(x)  # All points lie in the z=0 plane
        points = (np.column_stack((x, y, z)))

    elif ptstype == 'wall':
        points = np.zeros((num_pts, 3))
        noise = 0
        dist = 5
        plane_size = 10
        if num_pts % 2 == 0:
            n_face = num_pts // 2
            l = 0
            m = n_face
            points[l:m, :2] = plane_size * np.random.rand(n_face, 2) - 0.5 + np.random.rand(n_face, 2) * noise
            points[l:m, 2] = -dist + np.random.rand(n_face) * noise

    else:
        print("Pick among ['gaussian','gaussian_multi','cube_surf','wall_surf','cube_noroof','cuboid_noroof']")
        raise NameError

    return points

def scatterpoints(x, nface, noise):
    _x = 2 * x * np.random.rand(nface) - x + np.random.uniform(-noise, noise, size=nface)
    return _x

########################################################################################################################################
'''
Load 12scenes/Cambridge point cloud
'''
########################################################################################################################################

def load_real_data():
    cur_dir = curdir_new
    DATASET_MOUNT = "../../"
    dataset = "energy"  # cambridge, energy, colmap
    scene = "apt2_luke"
    dataset_path = os.path.abspath(os.path.join(cur_dir, DATASET_MOUNT, dataset, scene))

    pts_2d_query = read_images_text(os.path.join(dataset_path, "sparse_queryadded", "images.txt"))
    pts_3d_query = read_points3D_text(os.path.join(dataset_path, "sparse_queryadded", "points3D.txt"))

    pts_3d_query, pts_2d_query = remove_outliers(pts_3d_query, pts_2d_query, variable.THR_OUT_NN, variable.THR_OUT_STD)
    pts_3d_query, pts_2d_query = remove_overlap_pts(pts_3d_query, pts_2d_query)

    pts = np.array([v.xyz for v in pts_3d_query.values()])

    return pts

########################################################################################################################################

def visualize_clusters(points, n_clusters, labels):

    # 클러스터링 결과에 따라 각 포인트에 색상 할당
    colors = np.random.rand(n_clusters, 3)  # 각 클러스터에 대한 랜덤 색상 생성
    # colors = [[1, 0, 0],
    #           [0, 1, 0],
    #           [0, 0, 1],
    #           [1, 1, 0],
    #           [1, 0, 1],
    #           [0, 1, 1],
    #           [0.5, 0, 0],
    #           [0, 0.5, 0],
    #           [0, 0, 0.5],
    #           [0.75, 0.75, 0]]
    colored_points = np.array([colors[label] for label in labels])

    # 색칠된 포인트 클라우드 생성
    colored_point_cloud = o3d.geometry.PointCloud()
    colored_point_cloud.points = o3d.utility.Vector3dVector(points)
    colored_point_cloud.colors = o3d.utility.Vector3dVector(colored_points)

    world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0, origin=[0, 0, 0])

    o3d.visualization.draw_geometries([colored_point_cloud, world_frame])
