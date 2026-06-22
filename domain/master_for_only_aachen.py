from abc import *
import time
import math
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import pycolmap
from pathlib import Path # pathlib 임포트 추가

from static import variable as VAR

import test_module.linecloud as lineCloudTest
import test_module.recontest as recontest

from utils.colmap.read_write_model import *
import utils.pose.pose_estimation as pe
import utils.pose.vector as vector
from utils.pose import dataset
from utils.pose import line
from utils.l2precon import save
from utils.l2precon import calculate
from utils.invsfm import reconstruction
from utils.invsfm import database
from utils.remove_outliers import *

from domain import *

# hloc 유틸리티 임포트
from utils.io import get_keypoints, get_matches
from utils.parsers import parse_image_lists, parse_retrieval

class Master(metaclass=ABCMeta):
    """
     Load 3D Points/Lines from Colmap dataset.

     @param {string} relative path from main.py to colmap dataset (points3d.txt, images.txt, ...)
     @param {list[Point 2D]} 3D points.
     @param {list[Point 3D]} 2D points.
     @param {list[int]} query image ids.
     @param {dict} GT image dictionary. (GT pose)
     @param {dict} GT camera dictionary.
    """

    def __init__(self, cur_dir, dataset):
        self.dataset = dataset
        self.curdir = cur_dir
        # hloc의 SfM 모델 경로를 사용하도록 수정
        dataset_path = os.path.join(cur_dir, VAR.DATASET_MOUNT, VAR.getDatasetName(self.dataset), self.dataset)
        self.basepath = dataset_path
        self.output_path = os.path.join(cur_dir, "output", VAR.getDatasetName(self.dataset), self.dataset)
        # hloc의 features, matches, retrieval 경로 설정
        if VAR.getDatasetName(self.dataset) == 'aachen':        
            sfm_path = os.path.join(dataset_path, "sfm_superpoint+superglue") #sfm_superpoint+NN
            self.features_path = os.path.join(dataset_path, "feats-superpoint-n4096-r1024.h5")
            self.matches_path = os.path.join(dataset_path, "feats-superpoint-n4096-r1024_matches-superglue_pairs-query-netvlad50.h5") #feats-superpoint-n4096-r1024_matches-NN-mutual-dist.7_chess_top10.h5
            retrieval_path = Path(dataset_path, "pairs-query-netvlad50.txt") # Path(dataset_path, f"../{self.dataset}_top10.txt")
            queries_path = Path(dataset_path, "*_time_queries_with_intrinsics.txt") #query_list_with_intrinsics.txt
        elif VAR.getDatasetName(self.dataset) == '7scenes':
            sfm_path = os.path.join(dataset_path, "sfm_superpoint+NN")
            self.features_path = os.path.join(dataset_path, "feats-superpoint-n4096-r1024.h5")
            self.matches_path = os.path.join(dataset_path, f"feats-superpoint-n4096-r1024_matches-NN-mutual-dist.7_{self.dataset}_top10.h5")
            retrieval_path = Path(dataset_path, f"../{self.dataset}_top10.txt")
            queries_path = Path(dataset_path, "query_list_with_intrinsics.txt")
            gt_path = os.path.join(dataset_path, "sparse_gt")
        else:
            # 다른 데이터셋에 대한 기본 경로 설정 (필요시 추가)
            sfm_path = os.path.join(dataset_path, "sfm_superpoint+superglue")
            self.features_path = os.path.join(dataset_path, "features.h5")
            self.matches_path = os.path.join(dataset_path, "matches.h5")
            retrieval_path = Path(dataset_path, "pairs.txt")
            queries_path = Path(dataset_path, "query_list_with_intrinsics.txt")
            gt_path = os.path.join(dataset_path, "sparse_gt")
         

        # hloc의 3D 모델을 로드
        self.reconstruction = pycolmap.Reconstruction(sfm_path)
        self.db_name_to_id = {img.name: i for i, img in self.reconstruction.images.items()}


        # NetVLAD 결과 파싱
        self.retrieval_dict = parse_retrieval(retrieval_path)
        # hloc과 동일한 방식으로 쿼리 목록 파싱
        self.queries = parse_image_lists(queries_path, with_intrinsics=True)
        self.queryNames = [q[0] for q in self.queries]
        self.queryCameras = {q[0]: q[1] for q in self.queries}


        if VAR.getDatasetName(self.dataset) == 'aachen':
            print('No Sparse gt exist in Aachen')
            self.camera_dict_gt = self.reconstruction.cameras
            self.image_dict_gt = self.reconstruction.images
        else:
            gt_path = os.path.join(dataset_path, "sparse_gt")
            # print(f'No Sparse gt exist in {self.dataset}')
            self.camera_dict_gt = read_cameras_text(os.path.join(gt_path, "cameras.txt"))
            self.image_dict_gt = read_images_text(os.path.join(gt_path, "images.txt"))


        self.files = []
        self.checkedfiles = []

        # AttributeError 해결을 위해 속성 초기화
        self.resultPose = list()
        self.resultPoseAachen = list()


        print("Load dataset sample for debugging")
        print("--- Query Image ----")
        print(self.queryNames[:1], "\n")
        print("--- Points 3D ----")
        print(list(self.reconstruction.points3D.values())[0], "\n")
        print("--- GT Image ----")
        print(list(self.image_dict_gt.values())[0], "\n")
        print("--- Images ----")
        print(list(self.camera_dict_gt.values())[0], "\n")
        print("--- Query Image Names ----")
        print(self.queryNames[:3], "\n")
        print("Dataset loaded successfully", "\n")


    @abstractmethod
    def makeLineCloud(self):
        pass

    @abstractmethod
    def maskSparsity(self, sparisty_level):
        pass


    @abstractmethod
    def matchCorrespondences(self, qname):
        kpq = get_keypoints(self.features_path, qname)
        kpq += 0.5  # COLMAP coordinates

        db_names = self.retrieval_dict[qname]
        db_ids = [self.db_name_to_id[n] for n in db_names if n in self.db_name_to_id]

        kp_idx_to_3D = defaultdict(list)
        num_matches = 0
        for i, db_id in enumerate(db_ids):
            image = self.reconstruction.images[db_id]
            if image.num_points3D == 0:
                continue
            points3D_ids = np.array(
                [p.point3D_id if p.has_point3D() else -1 for p in image.points2D]
            )

            matches, _ = get_matches(self.matches_path, qname, image.name)
            # --- 수정된 부분 시작 ---
            # 1. matches의 인덱스가 points3D_ids의 범위를 벗어나지 않도록 필터링
            valid_mask = matches[:, 1] < len(points3D_ids)
            matches = matches[valid_mask]

            # 2. 3D 포인트가 있는 매칭만 필터링
            has_3d_mask = points3D_ids[matches[:, 1]] != -1
            matches = matches[has_3d_mask]
            num_matches += len(matches)
            for idx, m in matches:
                id_3D = points3D_ids[m]
                if id_3D not in kp_idx_to_3D[idx]:
                    kp_idx_to_3D[idx].append(id_3D)

        idxs = list(kp_idx_to_3D.keys())
        mkp_idxs = [i for i in idxs for _ in kp_idx_to_3D[i]]
        mp3d_ids = [j for i in idxs for j in kp_idx_to_3D[i]]

        points2D = kpq[mkp_idxs]
        points3D = [self.reconstruction.points3D[j].xyz for j in mp3d_ids]

        self._x1 = np.array(points2D, dtype=np.float64)
        self._p2 = np.array(points3D, dtype=np.float64)


    @abstractmethod
    def addNoise(self, noise_level):
        self._x1 += np.random.rand(*self._x1.shape)*noise_level
        self._p2 += np.random.rand(*self._p2.shape)*noise_level

    @abstractmethod
    def estimatePose(self):
        pass

    def savePoseAccuracy(self, res, gt_img, cam, time, qname):
        # Aachen 데이터셋처럼 GT 포즈가 없는 경우
        if gt_img is None:
            if VAR.getDatasetName(self.dataset) == 'aachen':
                # 추정된 포즈 결과만 저장
                self.resultPoseAachen.append((qname, (res[0].q, res[0].t)))
            return

        # GT 포즈가 있는 경우에만 에러 계산 수행
        error_r, error_t = vector.calculate_loss(gt_img, res)

        # Convert to Degree
        error_r = math.degrees(error_r)

        print('error_r:', error_r)
        print('error_t:', error_t)
        print()

        if VAR.RANSAC_TYPE == 'LORANSAC':
            # Get RANSAC results
            iterations = res[1]['iterations']
            inlier_ratio = res[1]['inlier_ratio']

            # Append localization results
            self.resultPose.append([res[0].q, res[0].t, error_r, error_t, time, iterations, inlier_ratio])

        elif VAR.RANSAC_TYPE == 'GCRANSAC':
            self.resultPose.append([res[0].q, res[0].t, error_r, error_t, time])

        ######### for aachen
        if VAR.getDatasetName(self.dataset) == 'aachen':
            file_name = os.path.basename(gt.name)
            self.resultPoseAachen.append([file_name,res[0].q, res[0].t])


    @abstractmethod
    def savePose(self, sparsity_level, noise_level, solver=None, num_cluster=2):
        if VAR.REFINE_OPTION:
            pose_output_path = os.path.join(self.output_path, "PoseAccuracy","refined")
        else:
            pose_output_path = os.path.join(self.output_path, "PoseAccuracy","notrefined")
        os.makedirs(pose_output_path, exist_ok=True)

        print("Saving pose estimation result.", self.dataset, "Sparsity: ", sparsity_level, " Noise: ", noise_level)

        filename = "_".join([self.map_type, self.dataset, "NA", "sp"+str(sparsity_level), "n"+str(noise_level), "sw0"]) + ".txt"


        mean_r_error = -1
        median_r_error = -1
        mean_t_error = -1
        median_t_error = -1
        mean_time = -1

        if VAR.RANSAC_TYPE == 'LORANSAC':
            mean_iter = -1
            mean_inliers = -1
            if self.resultPose:
                r_error_lst=np.empty(len(self.resultPose))
                t_error_lst=np.empty(len(self.resultPose))
                time_lst=np.empty(len(self.resultPose))
                iter_lst=np.empty(len(self.resultPose))
                inlier_lst=np.empty(len(self.resultPose))
                for i in range(len(self.resultPose)):
                    r_error_lst[i] = self.resultPose[i][2]
                    t_error_lst[i] = self.resultPose[i][3]
                    time_lst[i] = self.resultPose[i][4]
                    iter_lst[i] = self.resultPose[i][5]
                    inlier_lst[i] = self.resultPose[i][6]
                mean_r_error = np.mean(r_error_lst)
                median_r_error = np.median(r_error_lst)
                mean_t_error = np.mean(t_error_lst)
                median_t_error = np.median(t_error_lst)
                mean_time = np.mean(time_lst)
                mean_iter = np.mean(iter_lst)
                mean_inliers = np.mean(inlier_lst)

                print("Final Mean Error R:",mean_r_error)
                print("Final Mean Error T:",mean_t_error)
                print("Final Mean Pose Inference time:",mean_time)
                print("Final Mean Iterations:",mean_iter)
                print("Final Mean inlier ratio:",mean_inliers)

            with open(os.path.join(pose_output_path, filename), "w") as f:
                f.write(f"R_Mean:{mean_r_error}, t_Mean:{mean_t_error}, R_Median:{median_r_error}, t_Meidan:{median_t_error} " + "\n")
                f.write(f"Mean_time:{mean_time}"+"\n")
                f.write(f"Mean_iteration:{mean_iter}"+"\n")
                f.write(f"Mean_inlier_ratio:{mean_inliers}"+"\n")
                f.write(f"Effective Queries: {len(self.resultPose)}/{len(self.queryNames)}" + "\n")
                f.write("qvec(4) tvec(3) error_r(1) error_t(1) time(1) iterations(1) inlier_ratio(1) solutions(1)" + "\n")
                for q, t, e_r, e_t, sec, _iter, _inlier in self.resultPose:
                    q = " ".join(list(map(str, (q.tolist())))) + " "
                    t = " ".join(list(map(str, (t.tolist())))) + " "
                    _r = " ".join(list(map(str, ([e_r, e_t, sec, _iter, _inlier]))))
                    f.write(q + t + _r + "\n")

        elif VAR.RANSAC_TYPE == 'GCRANSAC':
            r_error_lst=np.empty(len(self.resultPose))
            t_error_lst=np.empty(len(self.resultPose))
            time_lst=np.empty(len(self.resultPose))
            for i in range(len(self.resultPose)):
                r_error_lst[i] = self.resultPose[i][2]
                t_error_lst[i] = self.resultPose[i][3]
                time_lst[i] = self.resultPose[i][4]

            mean_r_error = np.mean(r_error_lst)
            median_r_error = np.median(r_error_lst)
            mean_t_error = np.nanmean(t_error_lst)
            median_t_error = np.nanmedian(t_error_lst)
            mean_time = np.mean(time_lst)

            print("Final Mean Error R:",mean_r_error)
            print("Final Mean Error T:",mean_t_error)
            print("Final Mean Pose Inference time:",mean_time)

            with open(os.path.join(pose_output_path, filename), "w") as f:
                f.write(f"R_Mean:{mean_r_error}, t_Mean:{mean_t_error}, R_Median:{median_r_error}, t_Meidan:{median_t_error} " + "\n")
                f.write(f"Mean_time:{mean_time}"+"\n")
                f.write(f"Effective Queries: {len(self.resultPose)}/{len(self.queryNames)}" + "\n")
                f.write("qvec(4) tvec(3) error_r(1) error_t(1) time(1)" + "\n")
                for q, t, e_r, e_t, sec in self.resultPose:
                    q = " ".join(list(map(str, (q.tolist())))) + " "
                    t = " ".join(list(map(str, (t.tolist())))) + " "
                    _r = " ".join(list(map(str, ([e_r, e_t, sec]))))
                    f.write(q + t + _r + "\n")


        #########for aachen
        if VAR.getDatasetName(self.dataset) == 'aachen':
            filename_for_aachen = "_".join([self.map_type, self.dataset]) + ".txt"
            with open(os.path.join(pose_output_path, filename_for_aachen), "w") as f:
                for name, (q, t) in self.resultPoseAachen:
                    # 파일 이름만 추출하도록 수정
                    image_name = os.path.basename(name)                    
                    qvec = " ".join(map(str, q))
                    tvec = " ".join(map(str, t))
                    # f.write(f"{name} {qvec} {tvec}\n")
                    f.write(f"{image_name} {qvec} {tvec}\n")


        # Reset List
        self.resultPoseAachen = list()
        self.resultPose = list()

    @abstractmethod
    def saveAllPoseCSV(self):
        pose_output_path = os.path.join(self.output_path, "PoseAccuracy")

        n_query = len(self.queryNames)
        sparisty_noise_level_variations = len(VAR.SPARSITY_LEVEL) * len(VAR.NOISE_LEVEL)

        csv_result = np.zeros((n_query, 5 * sparisty_noise_level_variations), dtype=object)
        for _j in range(sparisty_noise_level_variations):
            for _i in range(n_query):
                q, t, e_r, e_t, sec, _, _ = self.resultPose[_i + _j*n_query]
                csv_result[_i][_j*5] = ", ".join(list(map(str, (q.tolist()))))
                csv_result[_i][_j*5+1] = ", ".join(list(map(str, (t.tolist()))))
                csv_result[_i][_j*5+2] = e_r
                csv_result[_i][_j*5+3] = (e_t)
                csv_result[_i][_j*5+4] = sec

        csv_columns = []
        for _i in range(len(VAR.SPARSITY_LEVEL)):
            for _j in range(len(VAR.NOISE_LEVEL)):
                _sl = VAR.SPARSITY_LEVEL[_i]
                _nl = VAR.NOISE_LEVEL[_j]
                csv_columns.append("Sparsity: " + str(_sl) + " Noise : " + str(_nl) + " qvec")
                csv_columns += ["tvec", "error_r", "error_t", "time"]

        _res_csv = pd.DataFrame(csv_result, columns=csv_columns)
        _fname = self.dataset + "_" + self.map_type + ".csv"
        _res_csv.to_csv(os.path.join(pose_output_path, _fname))

    def mapPointtoPPL(self):
        pass

    def mapPointtoPermutation3D(self):
        pass

    # @abstractmethod
    def saveReconpoints(self, estimatedPoints, info):
        pass

    def saveReconpointswithswap(self,estimatedPoints,info):
        pass

    def saveReconpoints_raycloud(self, estimatedPoints, info):
        pass

    @abstractmethod
    def recoverPts(self):
        pass

    def recoverPPLbase(self,estimator, sparsity_level, noise_level):
        pass

    @abstractmethod
    def reconTest(self,estimator):
        pass

    @abstractmethod
    def test(self,recover,esttype):
        pass

    def loadFeatures(self):
        pass

    def append_filenames(self,sparsity_level,noise_level,esttype,swap_level):
        filename = "_".join([self.map_type, self.dataset, esttype,'sp'+str(sparsity_level),'n'+str(noise_level),'sw'+str(swap_level)]) + ".txt"
        print(f'File name appended: {filename}')
        self.files.append(filename)

    def checkexists(self):
        reconpts_path = os.path.join(self.output_path,'L2Precon')
        if not os.path.exists(reconpts_path):
            return
        existing_files = os.listdir(reconpts_path)
        for file in self.files:
            if file in existing_files:
                self.checkedfiles.append(file)

    def reconImg(self,device):
        # Recover scene images from reconstructed 3D point cloud
        print("Inversion process starts.")
        self.output_path = os.path.join(self.curdir, "output", VAR.getDatasetName(self.dataset), self.dataset)

        recon_path = os.path.join(self.output_path,"L2Precon")
        inv_q_path = os.path.join(self.output_path,"Quality")

        vars = [VAR.INPUT_ATTR,VAR.SCALE_SIZE,VAR.CROP_SIZE,VAR.SAMPLE_SIZE,device]
        reconstruction.invsfm(self.checkedfiles,self.basepath,recon_path,inv_q_path,vars, self.output_path)

    def reconImg2(self, device):
        pass

    def reconFeaturetoImg(self, device, recon_info):
        pass

    def visualize_2d_features(self, pts2d, lines2d, query_id, anchor_indices, mode, colors):
        pass

    def visualize_2d_anti_features(self, pts2d, reconpts_2d, lines2d, query_id, anchor_indices, mode, colors):
        pass