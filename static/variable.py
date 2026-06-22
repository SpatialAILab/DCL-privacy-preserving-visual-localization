import poselib
import pandas as pd
import os
 
# DATASET_MOUNT = "../../../" # For local environment 
# DATASET_MOUNT = "../../Desktop/gon_local_pixloc_dataset" # For local environment
DATASET_MOUNT = "/home/goni/git_reposit_privacy/Hierarchical-Localization/outputs/" # For local environment

# GPU, CPU usage options
CUDA = 'cuda:0' # 'cpu' or 'cuda:0'

# SPARSITY LEVEL should have at least one value for any process to run
SPARSITY_LEVEL = [1.0]

# NOISE LEVEL should have at least one value for any process to run
NOISE_LEVEL = [0.0]

##################################################
############## Line type selection ###############
################################################# #
# Multiple LINE TPYE could be selected
# LINE_TYPE = ["PC"]
# LINE_TYPE = ["Fullfeat", "OLC2D"]

### Pose estimation
# LINE_TYPE = ["Fullfeat"] ## Naive P3P
# LINE_TYPE = ["fullfeatori"] ## Naive P2ORI
# LINE_TYPE = ["fullfeatori"]


### Brute-force attack
# LINE_TYPE = ["Fullfeat", "OLC2D"]
LINE_TYPE = ["RayCloud2Dplus"] # RayCloud2Dplus PC olc2d Permutation2D
SPARSITY_TYPE = "random" # "random", "grid"



##################################################
## Options for lattice
##################################################
NUM_N = 5

## Options for SHIFTING lattice Server-side attack
SHIFT_RATIO = 0.5 ## percent
SHIFT_RANGE = 20 ## pixel-unit
##################################################

##################################################
# Options for PPLplus
##################################################
THR_LOOP = 1000
THR_PLANE = 30
THR_ANGLE = 20
##################################################

##################################################
# Options for Raycloud
##################################################
NUM_CENTERS = 2
# Option for prevent trivial solutions, by only using 3d rays from opposite center point.
USE_RAYS_FROM_OPPOSITE_CENTER = True
# Option for applying 3D Rays rejection sampling
LINE_REJECTION = False
REJECTION_RATIO = 0.01 # 0.1, 0.25, 0. 5,0.75, 0.9
# Option for minimal solver for pose estimation
POSE_SOLVER = 'p5+1r' # 'p5+1r', 'p6l'
# Options for Voxel-based Raycloud
VOXEL_SIZE = 1.0 # (m)

##################################################
############ Outlier removal threshold ###########
##################################################
## nb_neighbors, which specifies how many neighbors are taken into account
## in order to calculate the average distance for a given point.
THR_OUT_NN = 20
# std_ratio, which allows setting the threshold level
# based on the standard deviation of the average distances across the point cloud.
# The lower this number the more aggressive the filter will be.
THR_OUT_STD = 10

##################################################
###### Line to point reconstruction options ######
##################################################
## Chelani et al. (single-peak finding) options
REFINE_ITER = 3
# Structure Recovery
## "SPF": Single-peak (Chelani et al, 2021) | "TPF": Two-peak (Lee et al, 2023) 
## | "OPT": Optimize (Chelani et al, 2024) | "OPT0.9": Optimize with 90% inlier ratio | "OPT0.7": Optimize with 70% inlier ratio
## 'BFS0.99:' Brute-force search for lattice
ESTIMATOR = ["OPT"]
# ESTIMATOR = ["BFS0.8"]
# Ratio of swapping
# SWAP_RATIO = [1.0, 0.75, 0.5, 0.25, 0]
SWAP_RATIO = [0]

##################################################
################# Image recovery #################
##################################################
# Input atrribute choices=['depth','depth_sift','depth_rgb','depth_sift_rgb']
INPUT_ATTR = 'depth_sift_rgb'
# INPUT_ATTR = 'depth_rgb' # No feature test
# Scale choices=[256,394,512]
SCALE_SIZE = 512
# Crop choices=[256,512]
CROP_SIZE = 512

# Sample size must be bigger than 0
SAMPLE_SIZE = 32
SAMPLE_SIZE = max(SAMPLE_SIZE,1)

##################################################
########### Camera relocalization error ##########
##################################################
# RANSAC TYPE
RANSAC_TYPE = "LORANSAC" ## Select from ["LORANSAC", "GCRANSAC"]

# Turn on off the refinement on pose estimation
REFINE_OPTION = True
RANDOM_SEED = 91
# Poselib options
BUNDLE_OPTIONS = poselib.BundleOptions()
RANSAC_OPTIONS = poselib.RansacOptions()
RANSAC_OPTIONS["min_iterations"] = 10
#########gon
# BUNDLE_OPTIONS["loss_type"] = 'TRUNCATED'
###########
# RANSAC_OPTIONS["max_reprojection_error"] = 4.0
# RANSAC_OPTIONS["max_epipolar_error"] = 2.0
# RANSAC_OPTIONS["min_iterations"] = 10
# RANSAC_OPTIONS["max_epipolar_error"] = 8.5
# # RANSAC_OPTIONS["max_reprojection_error"] = 8.5
# RANSAC_OPTIONS["max_reprojection_error"] = 12.0

# RANSAC_OPTIONS["max_epipolar_error"] = 2.8
# RANSAC_OPTIONS["max_reprojection_error"] = 2.8

# ##################aachen 12scenes
# RANSAC_OPTIONS["max_epipolar_error"] = 5.7
# # RANSAC_OPTIONS["max_reprojection_error"] = 5.7
# RANSAC_OPTIONS["max_reprojection_error"] = 8.0

# # #####################7scenes
RANSAC_OPTIONS["max_epipolar_error"] = 2.8
RANSAC_OPTIONS["max_reprojection_error"] = 2.8
# RANSAC_OPTIONS["max_reprojection_error"] = 4.0

# ####################cambridge
# RANSAC_OPTIONS["max_epipolar_error"] = 12.7
# RANSAC_OPTIONS["max_reprojection_error"] = 12.7

# ## For coordinate permutation
# RANSAC_OPTIONS["max_permu_error"] = 12.0
# RANSAC_OPTIONS["max_symmetric_error"] = 12.0
# RANSAC_OPTIONS["chunk_size"] = 20.0

# ## Bundle options
## BUNDLE_OPTIONS["max_iterations"] = 500

##################################################
################## Raise errors ##################
##################################################

## Dataset check
SEVEN_DATASET = ["chess","fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
CAMBRIDGE_DATASET_LOWER = ["kingscollege","oldhospital", "shopfacade", "stmaryschurch", "greatcourt"]
CAMBRIDGE_DATASET = ["KingsCollege","OldHospital", "ShopFacade", "StMarysChurch", "GreatCourt"]
INTERNET_DATASET = ["alamo", "gendarmenmarkt","tower_of_london"]
COLMAP_DATASET = ["south_building", "gerrard_hall", "graham_hall", "person_hall"]
ENERGY_DATASET = ["apt1_kitchen", "apt1_living", "apt2_bed", "apt2_kitchen",
                    "apt2_living", "apt2_luke", "office1_gates362", "office1_gates381",
                    "office1_lounge", "office1_manolis", "office2_5a", "office2_5b"]
# ALL_DATASET = ["apt1_kitchen", "apt1_living", "apt2_bed", "apt2_kitchen",
#                 "apt2_living", "apt2_luke", "office1_gates362", "office1_gates381",
#                 "office1_lounge", "office1_manolis", "office2_5a", "office2_5b",
#                 "kingscollege","oldhospital", "shopfacade", "stmaryschurch", "trinitygreatcourt"]
ALL_DATASET = ["apt1_kitchen", "apt1_living", "apt2_bed", "apt2_kitchen",
                "apt2_living", "apt2_luke", "office1_gates362", "office1_gates381",
                "office1_lounge", "office1_manolis", "office2_5a", "office2_5b"]

# SPARSITY LEVEL should have at least one value for any process to run
def raise_errors(dataset):
    work_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Scale size should be smaller than crop size
    if SCALE_SIZE < CROP_SIZE: 
        raise ValueError('SCALE_SIZE must be >= CROP_SIZE')

    # Query image & txt file list accordance check
    print("Check query image list accord with query textfile")
    basepath = os.path.join(work_dir, DATASET_MOUNT, getDatasetName(dataset),dataset)
    path_querytxt = os.path.join(basepath,'query_imgs.txt')

def getDatasetName(dataset):
    if dataset.lower() in CAMBRIDGE_DATASET_LOWER:
        return "cambridge"

    if dataset.lower() in INTERNET_DATASET:
        return "Internet"

    if dataset.lower() in ENERGY_DATASET:
        return "12scenes"

    if dataset.lower() in COLMAP_DATASET:
        return "colmap"

    if dataset.lower() in SEVEN_DATASET:
        return "7scenes"

    if dataset.lower() in ['aachen']:
        return "aachen"

    return "none"

def getScale(dataset):
    return 1
