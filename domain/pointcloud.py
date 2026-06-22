from .master import Master
import numpy as np
import poselib
import os
import math
import time

import utils.pose.pose_estimation as pe
import utils.pose.vector as vector
from utils.pose import dataset
from utils.colmap import read_write_model
from static import variable

np.random.seed(variable.RANDOM_SEED)

class PointCloud(Master):
    def __init__(self, dataset_path, output_path):
        self.map_type = "PC"
        super().__init__(dataset_path, output_path)
        self.pts_3d_ids = list(self.reconstruction.points3D.keys())
        np.random.shuffle(self.pts_3d_ids)


    def makeLineCloud(self):
        print("Point Cloud")
        pass

    def maskSparsity(self, sparisty_level):
        new_shape = int(len(self.pts_3d_ids) * sparisty_level)
        self.sparse_pts_3d_ids = set(self.pts_3d_ids[:new_shape])

    def matchCorrespondences(self, qname):
        super().matchCorrespondences(qname)
        # sparsity_level을 적용하기 위해 sparse_pts_3d_ids를 사용해야 하지만,
        # hloc 파이프라인에서는 매칭 결과에 따라 correspondence가 결정되므로,
        # maskSparsity 로직은 현재로서는 직접 적용하기 어렵습니다.
        # 필요하다면 매칭된 3D 포인트 중 일부를 샘플링하는 방식으로 구현할 수 있습니다.


    def addNoise(self, noise_level):
        super().addNoise(noise_level)


    def estimatePose(self, qname):
        if self._x1.shape[0] >= 3:
            # Aachen 데이터셋은 GT가 없으므로 GT를 찾는 로직을 제거합니다.
            gt_img = None
            # if self.dataset.lower() != 'aachen':
            #     for k, v in self.image_dict_gt.items():
            #         if v.name == qname:
            #             gt_img = v
            #             break
            #     if gt_img is None:
            #         print(f"Ground truth for query {qname} not found.")
            #         # Aachen이 아닌데 GT가 없으면 다음 쿼리로 넘어갑니다.
            #         return

            query_camera = self.queryCameras[qname]
            # pycolmap.Camera 객체에서 파라미터를 dict로 변환
            cam_p3p = {'model': query_camera.model.name,
                       'width': int(query_camera.width), 
                       'height': int(query_camera.height), 
                       'params': query_camera.params}
            start = time.time()
            res = poselib.estimate_absolute_pose(self._x1, self._p2, cam_p3p, variable.RANSAC_OPTIONS, variable.BUNDLE_OPTIONS, variable.REFINE_OPTION)
            end = time.time()
            super().savePoseAccuracy(res, gt_img, cam_p3p, end-start, qname)
        else:
            print("TOO sparse point cloud")


    def savePose(self, sparisty_level, noise_level):
        super().savePose(sparisty_level, noise_level)


    def saveAllPoseCSV(self):
        super().saveAllPoseCSV()


    def recoverPts(self,estimator, sparsity_level,noise_level):
        recon_output_path = os.path.join(self.output_path, "L2Precon")
        os.makedirs(recon_output_path, exist_ok=True)
        filename = "_".join([self.map_type,self.dataset,'noest','sp'+str(sparsity_level),'n'+str(noise_level),'sw0']) + ".txt"

        fout = os.path.join(recon_output_path,filename)
        new_pts={}
        for id in self.sparse_pts_3d_ids:
            new_pts[id]= self.reconstruction.points3D[id]
        read_write_model.write_points3D_text(new_pts,fout)

    def reconTest(self,estimator):
        pass


    def test(self,recover,esttype):
        pass