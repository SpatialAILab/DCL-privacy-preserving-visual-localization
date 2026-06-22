from .master import Master
import numpy as np
import poselib
import time
import math
import os
import cv2
import matplotlib.pyplot as plt
import sys

import test_module.linecloud as lineCloudTest
import test_module.recontest as Recontest

import utils.pose.pose_estimation as pe
import utils.pose.vector as Vector
from utils.pose import dataset
from utils.pose import line
from utils.l2precon import calculate
from static import variable
from utils.invsfm import reconstruction
from utils.invsfm import database

from utils.l2precon.calculate import get_rgb_values

## Import Pyceres
cur_dir = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
cur_dir_components = str(cur_dir).split('/')
pyceres_path = '/home/goni/git_reposit2/ceres-bin/lib' ## Chelani implementation

sys.path.append(pyceres_path)
print('pyceres_path:', pyceres_path)

import PyCeres

np.random.seed(variable.RANDOM_SEED)
class OLC2D(Master):
    def __init__(self, dataset_path, output_path):
        self.map_type = "OLC2D"
        super().__init__(dataset_path, output_path)

        self.pts_3d_ids = list(self.reconstruction.points3D.keys())
        np.random.shuffle(self.pts_3d_ids)

        self.total_pts_query = {}
        self.total_descs_query = {}
        self.total_rgb_query = {}
        self.total_lines_query = {}

    def makeLineCloud(self):
        pass

    def maskSparsity(self, sparisty_level):
        pass

    def matchCorrespondences(self, qname, sparisty_level):
        # Master 클래스에서 hloc 파이프라인을 통해 2D-3D 점 대응을 찾습니다.
        super().matchCorrespondences(qname)

        # OLC2D의 핵심 로직: 2D 포인트를 랜덤 2D 라인으로 변환합니다.
        # poselib의 l6p 솔버는 2D 라인과 그 라인 위의 2D 점을 모두 필요로 합니다.
        if self._x1.shape[0] > 0:
            _pts_ids = np.arange(len(self._x1))
            _, self._x1_lines, _, _ = line.drawlines_olc_2D(self._x1, _pts_ids)
            self._x2 = self._x1 # 원본 2D 점을 _x2로 유지
        else:
            self._x1_lines = np.array([])
            self._x2 = np.array([])


    def addNoise(self, noise_level):
        super().addNoise(noise_level)

    def estimatePose(self, qname):
        if self._x1.shape[0] >= 6:
            # Aachen 데이터셋은 GT가 없으므로 GT를 찾는 로직을 분기 처리합니다.
            gt_img = None
            # if self.dataset.lower() != 'aachen':
            #     for k, v in self.image_dict_gt.items():
            #         if v.name == qname:
            #             gt_img = v
            #             break
            #     if gt_img is None:
            #         print(f"Ground truth for query {qname} not found.")
            #         return

            query_camera = self.queryCameras[qname]
            # pycolmap.Camera 객체에서 파라미터를 dict로 변환 (타입 에러 해결)
            cam_l6p = [{'model': query_camera.model.name,
                       'width': int(query_camera.width),
                       'height': int(query_camera.height),
                       'params': query_camera.params}]

            start = time.time()
            # poselib의 라인 기반 솔버(l6p)를 사용합니다.
            res = poselib.estimate_l6p_absolute_pose(self._p2, self._x1_lines, self._x2, cam_l6p, variable.RANSAC_OPTIONS, variable.BUNDLE_OPTIONS, variable.REFINE_OPTION)
            end = time.time()

            # gt_img가 None일 수 있는 경우(Aachen)를 처리하도록 savePoseAccuracy 호출
            super().savePoseAccuracy(res, gt_img, cam_l6p[0], end-start, qname)
        else:
            print("TOO sparse point cloud")


    def savePose(self, sparisty_level, noise_level):
        super().savePose(sparisty_level, noise_level)

    def saveAllPoseCSV(self):
        super().saveAllPoseCSV()

    def recoverPts(self, estimator, sparsity_level, noise_level):
        pass

    def recoverFeatures(self, qname_lst, esttype, sparsity_level, noise_level):
        pass # 이 부분은 현재 hloc 파이프라인과 직접적인 관련이 없으므로 비워둡니다.

    def loadFeatures(self):
        pass

    def reconTest(self,estimator):
        pass

    def test(self,recover,esttype):
        pass

    def drawCorrespondences(self, query_id):
        pass