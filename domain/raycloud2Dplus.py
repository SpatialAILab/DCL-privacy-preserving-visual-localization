import random
import os
from .master import Master
import numpy as np
import poselib
import time
import math
import open3d as o3d
from collections import defaultdict
import itertools
import test_module.linecloud as lineCloudTest
import test_module.recontest as recontest
import matplotlib.pyplot as plt
import sys
import cv2
import types # <<< [수정] SimpleNamespace를 사용하기 위해 임포트

import utils.pose.pose_estimation as pe
import utils.pose.vector as Vector
from utils.pose import dataset
from utils.pose import line
from utils.l2precon import calculate
from static import variable
from sklearn.cluster import KMeans

from utils.pose.vector import *
from utils.l2precon import save
from utils.invsfm import reconstruction
from utils.invsfm import database
from utils.colmap.read_write_model import *

## Import Pyceres
cur_dir = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
cur_dir_components = str(cur_dir).split('/')
pyceres_path = '/home/goni/git_reposit2/ceres-bin/lib' ## Chelani implementation

sys.path.append(pyceres_path)
print('pyceres_path:', pyceres_path)

import PyCeres
# Set random seed
np.random.seed(variable.RANDOM_SEED)
random.seed(variable.RANDOM_SEED)

class RayCloud2Dplus(Master):
    def __init__(self, dataset_path, output_path):
        self.map_type = "RayCloud2Dplus"
        super().__init__(dataset_path, output_path)

        self.num_clusters = int(variable.NUM_CENTERS)
        self.pts_3d_ids = list(self.reconstruction.points3D.keys())
        np.random.shuffle(self.pts_3d_ids)

        self.total_pts_query = {}
        self.total_descs_query = {}
        self.total_rgb_query = {}
        self.total_lines_query = {}
        self.total_anchors_query = {}
        self.total_anchorIndices_query = {}

        self.is_split = True
        self.sparse_type = 'None'
        self.visualization_done = False # 시각화가 한 번만 실행되도록 플래그 추가

    def makeLineCloud(self):
        pass

    def maskSparsity(self, sparisty_level):
        pass

    def matchCorrespondences(self, qname, sparisty_level):
        # Master 클래스에서 hloc 파이프라인을 통해 2D-3D 점 대응을 찾습니다.
        super().matchCorrespondences(qname)

        if self._x1.shape[0] == 0:
            self._x1_lines = np.array([])
            self._x2_points = np.array([])
            self.anchor1 = None
            self.anchor2 = None
            self.anchorIndices_connected = np.array([])
            return

        # 쿼리 카메라 정보에서 이미지 크기 가져오기
        query_camera = self.queryCameras[qname]
        width, height = query_camera.width, query_camera.height

        ###################################
        # 앵커 포인트 설정: 이미지 중앙 세로선의 양 끝점
        # center_h = height / 2
        # self.anchor1 = np.array([0, center_h])
        # self.anchor2 = np.array([width, center_h])

        ################# 원본
        center_x = width / 2
        self.anchor1 = np.array([center_x, 0])
        self.anchor2 = np.array([center_x, height])
        #####################

        # self.anchor1 = np.array([0, height])
        # self.anchor2 = np.array([width, 0])        
        ###################################

        self.anchors = np.array([self.anchor1, self.anchor2])

        #################################
        # ################# 원본
        # # # 분할선을 기준으로 점들을 나누고 앵커 인덱스 할당
        # # # x좌표가 center_x보다 작으면 0 (anchor1), 크면 1 (anchor2)
        self.division_line_x = center_x # 시각화를 위해 분할선 x좌표 저장
        labels = (self._x1[:, 0] > center_x).astype(int)
        # ##########################
        # self.division_line_x = center_h # 시각화를 위해 분할선 x좌표 저장
        # labels = (self._x1[:, 1] > center_h).astype(int)        

        # # ###############
        # # 벡터 연산을 위해 x, y 좌표 분리
        # x_coords = self._x1[:, 0]
        # y_coords = self._x1[:, 1]
        # # 부등식 계산
        # vals = (height * x_coords) + (width * y_coords)
        # threshold = width * height
        # # Threshold보다 크면(우하단 영역) 1, 작으면(좌상단 영역) 0
        # labels = (vals > threshold).astype(int)
        # # ###########3
        #################################3

        self.anchorIndices_connected = np.array(labels)

        # 2D 포인트와 앵커를 연결하여 2D 라인 생성
        _pts_ids = np.arange(len(self._x1))
        _, self._x1_lines, _, _, _ = line.drawlines_rayclouds_2D(self._x1, _pts_ids, self.anchors, self.anchorIndices_connected)
        self._x2_points = self._x1 # 원본 2D 점 유지

    def addNoise(self, noise_level): 
        super().addNoise(noise_level)

    def estimatePose(self, qname):
        # if self._x1.shape[0] < 6:
        #     raise ValueError("Not enough total correspondences (less than 6).")

        # --- 수정된 부분 시작 ---
        # 앵커에 연결된 포인트 수 계산 (매칭이 0개인 경우도 처리)
        if self._x1.shape[0] == 0:
            counts = [0, 0]
        else:
            counts = np.bincount(self.anchorIndices_connected, minlength=2)

        # if counts[0] < 3 or counts[1] < 3:
        #     raise ValueError(f"Not enough points for each anchor. Anchor1 has {counts[0]}, Anchor2 has {counts[1]}. Requires >= 3 for each.")


        gt_img = None
        # if self.dataset.lower() != 'aachen':
        #     for k, v in self.image_dict_gt.items():
        #         if v.name == qname:
        #             gt_img = v
        #             break
        #     if gt_img is None:
        #         print(f"Ground truth for query {qname} not found.")
        #         return
########################

        # 기본 설정 (Balanced case)
        sampling_mode = 0 
        target_anchor1 = self.anchor1
        target_anchor2 = self.anchor2
        target_indices = self.anchorIndices_connected
        
        total_pts = self._x1.shape[0]
        c0, c1 = counts[0], counts[1]

        # Degenerate Case 확인: 
        # (전체 6개 미만) OR (둘 중 하나라도 0개)
        if total_pts < 6 or c0 == 0 or c1 == 0:
             is_degenerate = True
        else:
             is_degenerate = False
             
             # Case 1: 둘 다 충분함 (Balanced)
             if c0 >= 3 and c1 >= 3:
                 sampling_mode = 0
             
             # Case 2: Unbalanced (하나가 1~2개) -> Unbalanced 모드 활성화
             else:
                 sampling_mode = 1
                 # 만약 Anchor 2가 부족한 쪽이라면, Swap하여 Anchor 1 자리에 넣음
                 if c1 < 3:
                     target_anchor1 = self.anchor2
                     target_anchor2 = self.anchor1
                     # 인덱스 반전 (0->1, 1->0)
                     target_indices = 1 - self.anchorIndices_connected
                 # 만약 Anchor 1이 부족한 쪽이라면 (c0 < 3), 그대로 두면 됨 (Bucket1이 sparse가 됨)
        query_camera = self.queryCameras[qname]
        cam_l6p = [{'model': query_camera.model.name,
                    'width': int(query_camera.width),
                    'height': int(query_camera.height),
                    'params': query_camera.params}]
        if is_degenerate:
            # ... 기존 Degenerate 처리 로직 (Dummy pose 저장 등) ...

            dummy_pose = types.SimpleNamespace(
                q=np.array([0.0, 1.0, 0.0, 0.0]), 
                t=np.array([1.0e4, 1.0e4, 1.0e4])
            )
            dummy_res = [dummy_pose]
            
            print(f"Degenerate case for {qname}: Total points {self._x1.shape[0]}, Anchor1 {counts[0]}, Anchor2 {counts[1]}. Saving 0-pose.")
            super().savePoseAccuracy(dummy_res, gt_img, cam_l6p[0], 0.0, qname)
            return
        # --- 수정된 로직 끝 ---        
#######################33
        start = time.time()
        res = poselib.estimate_l6p_two_anchors(
            self._p2, 
            target_anchor1, 
            target_anchor2, 
            target_indices, 
            self._x2_points, 
            self.is_split, 
            cam_l6p, 
            variable.RANSAC_OPTIONS, 
            variable.BUNDLE_OPTIONS, 
            variable.REFINE_OPTION,
            sampling_mode  # <--- 추가된 파라미터
        )
        end = time.time()

        super().savePoseAccuracy(res, gt_img, cam_l6p[0], end-start, qname)

    
    def visualize_anchors_and_keypoints(self, qname):
        print(f"Visualizing anchors and keypoints for {qname}...")
        
        # 쿼리 이미지 경로 설정 (hloc 데이터 구조에 맞게)
        image_path = os.path.join(self.basepath, qname)
        image = cv2.imread(image_path)
        if image is None:
            print(f"Could not read image for visualization: {image_path}")
            return
            
        overlay = image.copy()
        
        # 색상 정의 (B, G, R)
        color_anchor1 = (0, 0, 255)  # 빨간색
        color_anchor2 = (255, 0, 0)  # 파란색
        
        # 키포인트 시각화
        for point, label in zip(self._x2_points, self.anchorIndices_connected):
            color = color_anchor1 if label == 0 else color_anchor2
            cv2.circle(overlay, (int(point[0]), int(point[1])), 5, color, -1)
            
        # 투명도 적용
        alpha = 0.5
        image_with_kpts = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
        
        # 앵커 시각화 (더 크게)
        anchor_size = 15
        cv2.rectangle(image_with_kpts, 
                      (int(self.anchor1[0]) - anchor_size//2, int(self.anchor1[1]) - anchor_size//2),
                      (int(self.anchor1[0]) + anchor_size//2, int(self.anchor1[1]) + anchor_size//2),
                      color_anchor1, -1)
        cv2.rectangle(image_with_kpts, 
                      (int(self.anchor2[0]) - anchor_size//2, int(self.anchor2[1]) - anchor_size//2),
                      (int(self.anchor2[0]) + anchor_size//2, int(self.anchor2[1]) + anchor_size//2),
                      color_anchor2, -1)
                      
        # 분할선 시각화
        h, w, _ = image.shape
        pt1 = (int(self.division_line_x), 0)
        pt2 = (int(self.division_line_x), h)
        cv2.line(image_with_kpts, pt1, pt2, (0, 255, 0), 2) # 초록색 선

        # 저장 경로 설정 및 저장
        vis_dir = os.path.join(self.output_path, "visualization")
        os.makedirs(vis_dir, exist_ok=True)
        save_path = os.path.join(vis_dir, f"{self.map_type}_{os.path.basename(qname)}")
        cv2.imwrite(save_path, image_with_kpts)
        print(f"Visualization saved to {save_path}")


    def savePose(self, sparisty_level, noise_level):
        super().savePose(sparisty_level, noise_level)

    def saveAllPoseCSV(self):
        super().saveAllPoseCSV()

    def recoverPts(self, estimator, sparsity_level, noise_level):
        pass

    def recoverFeatures(self, query_id_lst, esttype, sparsity_level, noise_level):
        pass

    def loadFeatures(self):
        pass

    def reconTest(self, estimator):
        pass

    def test(self, recover, esttype):
        pass