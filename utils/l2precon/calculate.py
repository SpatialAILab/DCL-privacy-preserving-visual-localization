import numpy as np
from  tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy import stats
import heapq
import torch
import static.variable as VAR
import itertools
import cv2
from scipy.spatial import cKDTree
from scipy.spatial import distance
from scipy.stats import mode

from collections import defaultdict
import sys
import os

## Import Pyceres
cur_dir = os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
cur_dir_components = str(cur_dir).split('/')
pyceres_path = '/home/goni/git_reposit2/ceres-bin/lib' ## Chelani implementation

sys.path.append(pyceres_path)
print('pyceres_path:', pyceres_path)
import PyCeres

device = torch.device(VAR.CUDA)

def coarse_est_spf(pts,lines):
    num_pts = pts.shape[0]    
    num_nn_l2l = int(min(500,0.05*num_pts))
    
    print("Calculating l2l neighbours")
    _nn_l2l = np.zeros([num_pts,num_nn_l2l],dtype=np.int32)
    nn_l2l = calc_l2l_nn(pts,lines,_nn_l2l,num_pts,num_nn_l2l)

    ## Oracle case: When indices of true neighbors are known
    ## For uniform line cloud, get indices of closest points with k-nearest neighbor
    # print("Calculating p2p neighbours (oracle case) for uniform line cloud")
    # nn_l2l = calculate_closest_p2p(pts) # Oracle case (ULC)
    
    print("Calculating peak.")
    est_peak = estimate_all_pts_one_peak(pts,lines, nn_l2l)
    errs = np.abs(est_peak)
    pts_est = pts + est_peak.reshape(-1, 1) * lines

    print("Coarse estimation done.")
    print("Mean error : {}".format(np.mean(errs)))
    print("Median error : {}".format(np.median(errs)))
    return est_peak, pts_est

def coarse_est_spf_raycloud(pts,lines,center_indices=None,rejected_indices=None):

    num_pts = pts.shape[0]    
    num_nn_l2l = int(min(500,0.05*num_pts)) # Number of nearest neighboring 3D lines(rays) to estimate

    print("Calculating l2l neighbours for ray cloud")
    print("Modified version!")
    _nn_l2l = np.zeros([num_pts,num_nn_l2l],dtype=np.int32)
    nn_l2l = calc_l2l_nn_raycloud(pts,lines,_nn_l2l,num_pts,num_nn_l2l,center_indices,rejected_indices) # Nearest neighboring 3D lines(rays) indices

    ### Oracle case: When indices of true neighbor points are known
    ### For ray cloud, get indices of closest points from opposite center
    ## print("Calculating p2p neighbours (oracle case) for ray cloud")
    ## nn_l2l = calculate_closest_p2p_raycloud(pts, center_indices) 
    
    print("Calculating peak.")
    est_peak = estimate_all_pts_one_peak(pts, lines, nn_l2l)
    errs = np.abs(est_peak)
    pts_est = pts + est_peak.reshape(-1, 1) * lines
    
    print("Coarse estimation done.")
    print("Mean error : {}".format(np.mean(errs)))
    print("Median error : {}".format(np.median(errs)))
    print('Coarse pts_est.shape:', pts_est.shape)

    return est_peak, pts_est

def coarse_est_spf_harsh(points3d,lines,ind_to_ids,swap_levels):
    pts, pts2 = points3d
    ind_to_id1, ind_to_id2 = ind_to_ids
    swapped_ind_id1, swapped_id_ind1 = [], []
    swapped_ind_id2, swapped_id_ind2 = [], []
    num_pts = pts.shape[0]    
    num_nn_l2l = int(min(1000,0.05*num_pts))
    
    print("Calculating l2l neighbours")
    _nn_l2l = np.zeros([num_pts,num_nn_l2l],dtype=np.int32)
    nn_l2l = calc_l2l_nn(pts,lines,_nn_l2l,num_pts,num_nn_l2l)
    
    print("Calculating peak.")
    # Beta Peak Location
    dist = np.linalg.norm(np.subtract(pts2, pts), axis=1)
    est_peak = estimate_all_pts_one_peak(pts,lines, nn_l2l)
    inv_est_peak = dist - est_peak
    close_choice = est_peak<=inv_est_peak
    closeid = np.where(close_choice,list(ind_to_id1.values()),list(ind_to_id2.values()))
    distantid = np.where(close_choice,list(ind_to_id2.values()),list(ind_to_id1.values()))
    
    print("Coarse estimation done.")
    
    print("Start swap")
    for swap in swap_levels:
        new_ind_id1, new_ind_id2 = {},{}
        new_id_ind1, new_id_ind2 = {},{}
        swapped_setA,swapped_setB = swap_harsh_spf(closeid,distantid,swap)
        for i in range(num_pts):
            new_ind_id1[i] = swapped_setA[i]
            new_id_ind1[swapped_setA[i]] = i
            new_ind_id2[i] = swapped_setB[i]
            new_id_ind2[swapped_setB[i]] = i
        swapped_ind_id1.append(new_ind_id1)
        swapped_id_ind1.append(new_id_ind1)
        swapped_ind_id2.append(new_ind_id2)
        swapped_id_ind2.append(new_id_ind2)
    
    # TODO print errors w.r.t swapped points
    # errs_a = np.linalg.norm(np.subtract(pts_est1,pts),axis=1)
    # errs_b = np.linalg.norm(np.subtract(pts_est2,pts2),axis=1)
    
    # print("Errors")
    # print("1st Point Mean error : {}".format(np.mean(errs_a)))
    # print("1st Point Median error : {}".format(np.median(errs_a)))
    # print("2nd Point Mean error : {}".format(np.mean(errs_b)))
    # print("2nd Point Median error : {}".format(np.median(errs_b)))
    # print()
    
    return est_peak, [swapped_ind_id1,swapped_ind_id2], [swapped_id_ind1,swapped_id_ind2]
    
def swap_harsh_spf(close,distant,swap):
    setA,setB = np.array([]),np.array([])
    if swap==1:
        print("100% swap")
        setA, setB = distant, close
    elif swap==0:
        print("No swap")
        setA, setB = close, distant
    else:
        print(f"{100*swap}% swap")
        n = len(close)
        randchoice = np.ones(n)
        rand_ind= np.random.permutation(n)[:int(n*swap)]
        randchoice[rand_ind]=0
        setA = np.where(randchoice==1,close,distant)
        setB = np.where(randchoice==0,close,distant)

    return setA, setB

def calc_max_dist(pts,pts2,num_pts):
    max_d = -1e9
    pts_temp = np.concatenate((pts, pts2))
    temp = torch.zeros(num_pts*2).to(device)
    pts_temp = torch.from_numpy(pts_temp).to(device)
    for i in tqdm(range(num_pts*2)):
        temp[i] = torch.max(torch.norm(pts_temp - torch.roll(pts_temp, i, 0), dim=1))
    max_d = torch.max(temp).cpu().numpy()
    X_MAX = max_d * 0.75
    return X_MAX

def calc_l2l_nn(pts,lines,nn_l2l,num_pts,num_nn_l2l):
    pts = torch.from_numpy(pts).to(device)
    lines = torch.from_numpy(lines).to(device)
    nn_l2l = torch.from_numpy(nn_l2l).to(device)
    for i in tqdm(range(num_pts)):
        nn_l2l[i] = get_n_closest_lines_from_line_torch(pts[i].repeat(num_pts,1),lines[i].repeat(num_pts,1),pts,lines,num_nn_l2l)
    pts = pts.cpu().numpy()
    lines = lines.cpu().numpy()
    nn_l2l = nn_l2l.cpu().numpy()
    return nn_l2l

def calc_l2l_nn_raycloud(pts,lines,nn_l2l,num_pts,num_nn_l2l,center_indices=None,rejected_line_indices=None):
    '''
    Get indices of nearest neighbor line indices.
    This implementation is basically from Chelani et al.
    We slightly modified code to be compatible with uniform line clouds and variants of ray cloud.
    Also, we provide two options, CPU version and GPU version (default).

    pts: 3D line offsets
    lines: 3D line direction vectors
    nn_l2l: Indices of nearest neighbor line indices for all pts
    num_nn_l2l: Number of neighboring lines to estimate
    num_pts: number of 3D lines(3D points) to recover
    '''

    print('pts shape:', pts.shape)
    pts = torch.from_numpy(pts).to(device)
    lines = torch.from_numpy(lines).to(device)
    nn_l2l = torch.from_numpy(nn_l2l).to(device)

    if center_indices is not None:
        center_indices = torch.from_numpy(np.array(center_indices)).to(device)
    
    if VAR.LINE_REJECTION:
        # Filtered line indices that were used for NN-estimation of the ray cloud
        filtered_indices = torch.from_numpy(np.where(rejected_line_indices == 0)[0]).to(device)

    for i in tqdm(range(num_pts)):
        
        # In cases of uniform line cloud or ray cloud without preventing trivial solutions
        if VAR.USE_RAYS_FROM_OPPOSITE_CENTER == False:
            nn_l2l[i] = get_n_closest_lines_from_line_torch(pts[i].repeat(num_pts,1),lines[i].repeat(num_pts,1),pts,lines,num_nn_l2l)
        # In case with preventing trivial solutions in variants of ray cloud
        else:
            pt_center_index = center_indices[i]  # Index of current center point connected with ith virtual cam
            if VAR.LINE_REJECTION: # If ray rejection sampling is applied
                ## CPU version
                # nn_diff_tmp = np.where(center_indices != pt_center_index)[0]  
                # nn_diff = np.intersect1d(nn_diff_tmp, filtered_indices)

                ## GPU version
                ## Get indices of rays from opposite center point -> 0 ~ max NN?
                nn_diff_tmp = torch.where(center_indices != pt_center_index)[0]
                ## Get intersected indices between rays from opposite center and non-rejected rays in neighbor estimation
                nn_diff_tmp_cat_filtered_indices, counts = torch.cat([nn_diff_tmp, filtered_indices]).unique(return_counts=True)
                nn_diff = nn_diff_tmp_cat_filtered_indices[torch.where(counts.gt(1))] # Get duplicated item indices (greater than 1)           

            else: # Without rejection sampling, just get indices of rays from opposite center
                ## CPU version
                # nn_diff = np.where(center_indices != pt_center_index)[0]  # 현재 line cluster와 다른 line cluster select

                ## GPU version
                nn_diff = torch.where(center_indices != pt_center_index)[0]

            len_nn_diff = len(pts[nn_diff]) # number of nearest neighboring rays used for reconstruction

            ## CPU version
            ## nn_diff = torch.from_numpy(nn_diff).to(device)
            # nn_l2l_tmp = get_n_closest_lines_from_line_torch(pts[i].repeat(len_nn_diff, 1), lines[i].repeat(len_nn_diff, 1), pts[nn_diff], lines[nn_diff], num_nn_l2l).cpu().numpy()
            # nn_l2l[i] = torch.from_numpy(nn_diff[nn_l2l_tmp]).to(device)

            ## GPU version
            nn_l2l_tmp = get_n_closest_rays_from_ray_torch(pts[i].repeat(len_nn_diff, 1), lines[i].repeat(len_nn_diff, 1), pts[nn_diff], lines[nn_diff], num_nn_l2l)
            nn_l2l[i] = nn_diff[nn_l2l_tmp]

    pts = pts.cpu().numpy()
    lines = lines.cpu().numpy()
    nn_l2l = nn_l2l.cpu().numpy()
    
    return nn_l2l

def coarse_est_tpf(points3d, lines, swap_level):
    pts, pts2 = points3d
    num_pts = pts.shape[0]
    num_nn_l2l = int(min(1000,0.05*num_pts))
    
    print("Calculating max distance")
    maxDist = calc_max_dist(pts,pts2,num_pts)
    print("Calculating l2l neighbours")
    _nn_l2l = np.zeros([num_pts,num_nn_l2l],dtype=np.int32)
    nn_l2l = calc_l2l_nn(pts,lines,_nn_l2l,num_pts,num_nn_l2l)
    
    print("Calculating peak.")
    # Beta Peak Location
    gt_beta_B = np.linalg.norm(np.subtract(pts2, pts), axis=1)
    est_peak1, est_peak2 = estimate_all_pts_two_peaks(pts,lines, nn_l2l, gt_beta_B, maxDist)
    print("Coarse estimation done.")
    
    est1 = pts + est_peak1.reshape(-1, 1) * lines
    est2 = pts + est_peak2.reshape(-1, 1) * lines
    
    print("Start swap")
    ests_pts=[]
    for swap in swap_level:
        if swap==1:
            print("100% swap")
            pts_est1, est_peak1, pts_est2, est_peak2 = est2, est_peak2, est1, est_peak1
        elif swap==0:
            print("No swap")
            pts_est1, pts_est2 = est1, est2
        else:
            print(f"{100*swap}% swap")
            randchoice = np.ones(len(pts))
            rand_ind= np.random.permutation(len(pts))[:int(len(pts)*swap)]
            randchoice[rand_ind]=0
            random_choice = np.repeat(randchoice,3).reshape(-1,3)
            pts_est1 = np.where(random_choice==1,est1,est2) # in order
            pts_est2 = np.where(random_choice==0,est1,est2) # swapped
            
        ests_pts.append([pts_est1, pts_est2])
        errs_a = np.linalg.norm(np.subtract(pts_est1,pts),axis=1)
        errs_b = np.linalg.norm(np.subtract(pts_est2,pts2),axis=1)
        
        print("Errors")
        print("1st Point Mean error : {}".format(np.mean(errs_a)))
        print("1st Point Median error : {}".format(np.median(errs_a)))
        print("2nd Point Mean error : {}".format(np.mean(errs_b)))
        print("2nd Point Median error : {}".format(np.median(errs_b)))
        print()
    
    return ests_pts

def refine_est_spf(pts,lines,est_peak,iter_num):
    num_pts = pts.shape[0]
    num_nn_l2p = 100
    num_nn_p2l = 100
    
    print("Refine estimation starts.")
    
    for i in range(iter_num):
        pts_est = pts + est_peak.reshape(-1, 1) * lines
        
        nn_l2p = np.zeros([num_pts, num_nn_l2p], dtype=np.int32)
        nn_p2l = np.zeros([num_pts, num_nn_p2l], dtype=np.int32)

        pts = torch.from_numpy(pts).to(device)
        pts_est = torch.from_numpy(pts_est).to(device)
        lines = torch.from_numpy(lines).to(device)
        nn_l2p = torch.from_numpy(nn_l2p).to(device)
        nn_p2l = torch.from_numpy(nn_p2l).to(device)

        print("Calculating l2p neighbours")
        for i in range(num_pts):
            nn_l2p[i, :] = get_n_closest_points_from_line_torch(pts[i, :].repeat(num_pts,1), lines[i, :].repeat(num_pts,1), pts_est, num_nn_l2p)

        print("Calculating p2l neighbours")
        for i in range(num_pts):
            nn_p2l[i, :] = get_n_closest_lines_from_point_torch(pts_est[i, :].repeat(num_pts,1), pts, lines, num_nn_p2l)
        pts = pts.cpu().numpy()
        pts_est = pts_est.cpu().numpy()
        lines = lines.cpu().numpy()
        nn_l2p = nn_l2p.cpu().numpy()
        nn_p2l = nn_p2l.cpu().numpy()

        nns = {}

        print("Finding refined estimates using intersection when possible")
        print(num_pts)
        for i in range(num_pts):

            set_p2l = set(nn_p2l[i, :])
            set_l2p = set(nn_l2p[i, :])
            set_intersection = set_p2l.intersection(set_l2p)

            if len(set_intersection) > 10:  # Threshld can be changed as well. A distance metric combining both l2p and p2l can also be defined.
                nns[i] = np.array(list(set_intersection), dtype=np.int32)
            else:
                nns[i] = nn_l2p[i, :]
                
        # TODO error w.r.t swapped points
        est_peak = estimate_all_pts_one_peak(pts, lines, nns)
        errs = np.abs(est_peak)

        print("Mean error : {}".format(np.mean(errs)))
        print("Median error : {}".format(np.median(errs)))
        print(f"Refine iteration {i} finished")

    pts_est = pts + est_peak.reshape(-1, 1) * lines
    
    return pts_est

def refine_est_spf_raycloud(pts, lines, est_peak, iter_num, anchor_indices=None, rejected_line_indices=None):

    num_pts = pts.shape[0]
    num_nn_l2p = 100 # number of nearest neighboring points from current line
    num_nn_p2l = 100 # number of nearest neighboring lines from current point

    if anchor_indices is not None:
        anchor_indices = torch.from_numpy(np.array(anchor_indices)).to(device)
    if VAR.LINE_REJECTION:
        filtered_indices = torch.from_numpy(np.where(rejected_line_indices == 0)[0]).to(device)
    
    print("Ray cloud refine estimation starts.")
    for iter in range(iter_num):
        print(f'Refine:{iter} start!')
        pts_est = pts + est_peak.reshape(-1, 1) * lines
        
        nn_l2p = np.zeros([num_pts, num_nn_l2p], dtype=np.int32)
        nn_p2l = np.zeros([num_pts, num_nn_p2l], dtype=np.int32)

        pts = torch.from_numpy(pts).to(device)
        pts_est = torch.from_numpy(pts_est).to(device)
        lines = torch.from_numpy(lines).to(device)
        nn_l2p = torch.from_numpy(nn_l2p).to(device)
        nn_p2l = torch.from_numpy(nn_p2l).to(device)

        print("Calculating l2p neighbours with modified")
        for i in tqdm(range(num_pts)):
            if VAR.USE_RAYS_FROM_OPPOSITE_CENTER == False:
                nn_l2p[i, :] = get_n_closest_points_from_line_torch(pts[i, :].repeat(num_pts,1), lines[i, :].repeat(num_pts, 1), pts_est, num_nn_l2p)
            else:
                # Current ray's center index
                pt_anchor_index = anchor_indices[i]
                # Get indices of rays from opposite center
                nn_diff = torch.where(anchor_indices != pt_anchor_index)[0]                    
                len_nn_diff = len(pts[nn_diff])

                # CPU version
                # nn_l2p_tmp = get_n_closest_points_from_line_torch(pts[i, :].repeat(len_nn_diff, 1), lines[i, :].repeat(len_nn_diff, 1), pts_est[nn_diff], num_nn_l2p).cpu().numpy()
                # nn_l2p[i, :] = torch.from_numpy(nn_diff[nn_l2p_tmp]).to(device)

                # GPU version
                nn_l2p_tmp = get_n_closest_points_from_ray_torch(pts[i, :].repeat(len_nn_diff, 1), lines[i, :].repeat(len_nn_diff, 1), pts_est[nn_diff], num_nn_l2p)
                nn_l2p[i, :] = nn_diff[nn_l2p_tmp]

        print("Calculating p2l neighbours")
        for i in tqdm(range(num_pts)):
            if VAR.USE_RAYS_FROM_OPPOSITE_CENTER == False: # Without preventing trivial solutions
                nn_p2l[i, :] = get_n_closest_lines_from_point_torch(pts_est[i, :].repeat(num_pts,1), pts, lines, num_nn_p2l)
            else:
                pt_anchor_index = anchor_indices[i]
                nn_diff = torch.where(anchor_indices != pt_anchor_index)[0]                
                len_nn_diff = len(pts[nn_diff])

                # CPU version
                # nn_p2l_tmp = get_n_closest_lines_from_point_torch(pts_est[i, :].repeat(len_nn_diff, 1), pts[nn_diff], lines[nn_diff], num_nn_p2l).cpu().numpy()
                # nn_p2l[i, :] = torch.from_numpy(nn_diff[nn_p2l_tmp]).to(device)

                # GPU version
                nn_p2l_tmp = get_n_closest_rays_from_point_torch(pts_est[i, :].repeat(len_nn_diff, 1), pts[nn_diff], lines[nn_diff], num_nn_p2l)
                nn_p2l[i, :] = nn_diff[nn_p2l_tmp]

        pts = pts.cpu().numpy()
        pts_est = pts_est.cpu().numpy()
        lines = lines.cpu().numpy()
        nn_l2p = nn_l2p.cpu().numpy()
        nn_p2l = nn_p2l.cpu().numpy()
        nns = {}

        print("Finding refined estimates using intersection when possible")
        for i in range(num_pts):
            set_p2l = set(nn_p2l[i, :])
            set_l2p = set(nn_l2p[i, :])
            set_intersection = set_p2l.intersection(set_l2p)

            if len(set_intersection) > 10:  # Threshld can be changed as well. A distance metric combining both l2p and p2l can also be defined.
                nns[i] = np.array(list(set_intersection), dtype=np.int32)
            else:
                nns[i] = nn_l2p[i, :]
                
        # TODO error w.r.t swapped points
        est_peak = estimate_all_pts_one_peak(pts, lines, nns)
        errs = np.abs(est_peak)
        print("Mean error : {}".format(np.mean(errs)))
        print("Median error : {}".format(np.median(errs)))
        print(f"Refine iteration {iter} finished")

    # Final esimated 3D points
    pts_est = pts + est_peak.reshape(-1, 1) * lines
    
    return pts_est, est_peak


def refine_est_spf_harsh(points3d,lines,ind_to_ids,swap_levels,est_peak,iter_num):
    pts, pts2 = points3d
    ind_to_id1, ind_to_id2 = ind_to_ids
    swapped_ind_id1, swapped_id_ind1 = [], []
    swapped_ind_id2, swapped_id_ind2 = [], []
    num_pts = pts.shape[0]    
    num_nn_l2l = int(min(1000,0.05*num_pts))
    num_nn_l2p = 100
    num_nn_p2l = 100
    
    print("Refine estimation starts.")
    
    for i in range(iter_num):
        pts_est = pts + est_peak.reshape(-1, 1) * lines
        
        nn_l2p = np.zeros([num_pts, num_nn_l2p], dtype=np.int32)
        nn_p2l = np.zeros([num_pts, num_nn_p2l], dtype=np.int32)

        pts = torch.from_numpy(pts).to(device)
        pts_est = torch.from_numpy(pts_est).to(device)
        lines = torch.from_numpy(lines).to(device)
        nn_l2p = torch.from_numpy(nn_l2p).to(device)
        nn_p2l = torch.from_numpy(nn_p2l).to(device)

        print("Calculating l2p neighbours")
        for i in range(num_pts):
            nn_l2p[i, :] = get_n_closest_points_from_line_torch(pts[i, :].repeat(num_pts,1), lines[i, :].repeat(num_pts,1), pts_est, num_nn_l2p)

        print("Calculating p2l neighbours")
        for i in range(num_pts):
            nn_p2l[i, :] = get_n_closest_lines_from_point_torch(pts_est[i, :].repeat(num_pts,1), pts, lines, num_nn_p2l)
        pts = pts.cpu().numpy()
        pts_est = pts_est.cpu().numpy()
        lines = lines.cpu().numpy()
        nn_l2p = nn_l2p.cpu().numpy()
        nn_p2l = nn_p2l.cpu().numpy()

        nns = {}

        print("Finding refined estimates using intersection when possible")
        print(num_pts)
        for i in range(num_pts):

            set_p2l = set(nn_p2l[i, :])
            set_l2p = set(nn_l2p[i, :])
            set_intersection = set_p2l.intersection(set_l2p)

            if len(set_intersection) > 10:  # Threshlod can be changed as well. A distance metric combining both l2p and p2l can also be defined.
                nns[i] = np.array(list(set_intersection), dtype=np.int32)
            else:
                nns[i] = nn_l2p[i, :]
                
        # TODO error w.r.t swapped points
        est_peak = estimate_all_pts_one_peak(pts, lines, nns)
        errs = np.abs(est_peak)

        print("Mean error : {}".format(np.mean(errs)))
        print("Median error : {}".format(np.median(errs)))
        print(f"Refine iteration {i} finished")
    
    dist = np.linalg.norm(np.subtract(pts2, pts), axis=1)
    inv_est_peak = dist - est_peak
    close_choice = est_peak<=inv_est_peak
    closeid = np.where(close_choice,list(ind_to_id1.values()),list(ind_to_id2.values()))
    distantid = np.where(close_choice,list(ind_to_id2.values()),list(ind_to_id1.values()))
    
    print("Coarse estimation done.")
    
    print("Start swap")
    for swap in swap_levels:
        new_ind_id1, new_ind_id2 = {},{}
        new_id_ind1, new_id_ind2 = {},{}
        swapped_setA,swapped_setB = swap_harsh_spf(closeid,distantid,swap)
        for i in range(num_pts):
            new_ind_id1[i] = swapped_setA[i]
            new_id_ind1[swapped_setA[i]] = i
            new_ind_id2[i] = swapped_setB[i]
            new_id_ind2[swapped_setB[i]] = i
        swapped_ind_id1.append(new_ind_id1)
        swapped_id_ind1.append(new_id_ind1)
        swapped_ind_id2.append(new_ind_id2)
        swapped_id_ind2.append(new_id_ind2)
    
    # TODO print errors w.r.t swapped points
    # errs_a = np.linalg.norm(np.subtract(pts_est1,pts),axis=1)
    # errs_b = np.linalg.norm(np.subtract(pts_est2,pts2),axis=1)
    
    # print("Errors")
    # print("1st Point Mean error : {}".format(np.mean(errs_a)))
    # print("1st Point Median error : {}".format(np.median(errs_a)))
    # print("2nd Point Mean error : {}".format(np.mean(errs_b)))
    # print("2nd Point Median error : {}".format(np.median(errs_b)))
    # print()

    pts_est = pts + est_peak.reshape(-1, 1) * lines
    
    return pts_est, [swapped_ind_id1,swapped_ind_id2], [swapped_id_ind1,swapped_id_ind2]

def point_distance(x, y):
    return np.linalg.norm(np.subtract(y, x))

def get_n_closest_lines_from_line_torch(pt, line, pts, lines, num_nn):
    num_pts = len(pts)
    
    n = torch.cross(line, lines)
    n /= torch.linalg.norm(n, axis=1, keepdims=True) + 10e-7

    dist = torch.abs(torch.sum(torch.multiply(pts - pt, n), axis=1)) 
    _,ii_nn = torch.topk(dist, num_nn + 1, largest=False)

    return ii_nn[1:num_nn+1]

def get_n_closest_rays_from_ray_torch(pt, line, pts, lines, num_nn):
    num_pts = len(pts)
    
    n = torch.cross(line, lines)
    n /= torch.linalg.norm(n, axis=1, keepdims=True) + 10e-7

    dist = torch.abs(torch.sum(torch.multiply(pts - pt, n), axis=1)) 
    _,ii_nn = torch.topk(dist, num_nn, largest=False)

    return ii_nn[:num_nn]

def get_n_closest_points_from_line_torch(pt, line, pts, num_nn):
    num_pts = len(pts)
    
    n = torch.cross(pts - pt, line)
    n /= torch.linalg.norm(n, axis=1, keepdims=True) + 10e-7
    
    n1 = torch.cross(n, line)
    n1 /= torch.linalg.norm(n1, axis=1, keepdims=True) + 10e-7

    dist = torch.abs(torch.sum(torch.multiply(pts - pt, n1), axis=1)) 
    _,ii_nn = torch.topk(dist, num_nn + 1, largest=False)

    return ii_nn[1:num_nn + 1]

def get_n_closest_points_from_ray_torch(pt, line, pts, num_nn):
    num_pts = len(pts)
    
    n = torch.cross(pts - pt, line)
    n /= torch.linalg.norm(n, axis=1, keepdims=True) + 10e-7
    
    n1 = torch.cross(n, line)
    n1 /= torch.linalg.norm(n1, axis=1, keepdims=True) + 10e-7

    dist = torch.abs(torch.sum(torch.multiply(pts - pt, n1), axis=1)) 
    _,ii_nn = torch.topk(dist, num_nn, largest=False)

    return ii_nn[:num_nn]

def get_n_closest_lines_from_point_torch(pt, pts, lines, num_nn):
    num_pts = len(pts)
    
    n = torch.cross(pts-pt,lines)
    n /= torch.linalg.norm(n, axis=1, keepdims=True) + 10e-7
    
    n1 = torch.cross(n, lines)
    n1 /= torch.linalg.norm(n1, axis=1, keepdims=True) + 10e-7

    dist = torch.abs(torch.sum(torch.multiply(pts - pt, n1), axis=1)) 
    _,ii_nn = torch.topk(dist, num_nn + 1, largest=False)

    return ii_nn[1:num_nn + 1]

def get_n_closest_rays_from_point_torch(pt, pts, lines, num_nn):
    num_pts = len(pts)
    
    n = torch.cross(pts-pt,lines)
    n /= torch.linalg.norm(n, axis=1, keepdims=True) + 10e-7
    
    n1 = torch.cross(n, lines)
    n1 /= torch.linalg.norm(n1, axis=1, keepdims=True) + 10e-7

    dist = torch.abs(torch.sum(torch.multiply(pts - pt, n1), axis=1)) 
    _,ii_nn = torch.topk(dist, num_nn, largest=False)

    return ii_nn[:num_nn]

def calc_estimate_from_line(pt_est, line_est, pt_use, line_use):
    n = np.cross(line_est, line_use)  # li, lj 모두에 orthogonal. Distance Vector의 방향
    n /= np.linalg.norm(n) + 10e-7

    n2 = np.cross(n, line_use)
    n2 /= np.linalg.norm(n2) + 10e-7

    est = np.dot((pt_use - pt_est), n2) / (np.dot(line_est, n2) + 10e-7)
    return est

def calc_estimates_from_lines(pt, line, neigh_pts, neigh_lines):
    ests = []
    for i in range(neigh_lines.shape[0]):
        est = calc_estimate_from_line(pt, line, neigh_pts[i, :], neigh_lines[i, :])
        ests.append(est)

    return ests

def find_peak(estimates, num_bins=500):
    # Implement the Kolmogorov-Smirnov and Kuiper's here
    hist_cs = np.zeros(num_bins + 1)
    uni_cs = np.zeros(num_bins + 1)

    uni = np.ones(num_bins) / num_bins
    hist, edges = np.histogram(estimates, bins=num_bins)

    hist_cs[1:] = np.cumsum(hist) / np.sum(hist)
    uni_cs[1:] = np.cumsum(uni) / np.sum(uni)

    min_diff_ind = np.argmin(hist_cs[0:int(0.9 * num_bins)] - uni_cs[0:int(0.9 * num_bins)])
    max_diff_ind = np.argmax(hist_cs[min_diff_ind:-1] - uni_cs[min_diff_ind:-1]) + min_diff_ind
    kuipers_value = hist_cs[max_diff_ind] + uni_cs[min_diff_ind] - hist_cs[min_diff_ind] - uni_cs[max_diff_ind]
    
    in_peak = (estimates < edges[max_diff_ind]) & (estimates > edges[min_diff_ind])
    return in_peak, kuipers_value  # Returns the indices of estimates within peak and kuipers's statistic

def get_peak(estimates, num_bins=500, nro=5):
    est_clean = np.sort(estimates)[nro:-1 * nro]
    kv = 1
    max_kv = 0
    while est_clean.shape[0] > 5 and kv > 0.3:
        in_peak, kv = find_peak(est_clean, num_bins)
        est_clean = est_clean[in_peak]
        if kv > max_kv:
            max_kv = kv
    if (est_clean.shape[0] == 0):
        peak = np.median(estimates)
    else:
        peak = np.median(est_clean)
    return peak, max_kv

def get_peak_kde(estimates, gt_beta, X_MAX, drawGraph, num_bins=500, nro=5):
    THRESHOLD_HEIGHT = 0.001 # Minimum Height between two peaks
    HEIGHT_RANGE = np.linspace(THRESHOLD_HEIGHT, 0.2, 10)

    counts, bins = np.histogram(estimates.flatten(), bins=num_bins) # Graph 보여주기 용
    kde_estimator = stats.gaussian_kde(estimates.flatten(), bw_method=0.07)

    x_axis = np.linspace(-10, X_MAX, 10000)
    K = kde_estimator(x_axis)

    for h in HEIGHT_RANGE[::-1]:
        peaks, _ = find_peaks(K, height=h) # height: Required minimal height of peaks
        idx = heapq.nlargest(2, range(len(K[peaks])), key=K[peaks].__getitem__)
        if len(idx) == 2:
            break

    if len(idx) == 2:
        _a, _b = x_axis[peaks[idx]]

    elif len(K[peaks[idx]]) == 1:
        _a, _b = x_axis[peaks[idx]], x_axis[peaks[idx]] + np.random.uniform(-0.05, 0.05)

    else:
        # TODO More resonable guess
        _a, _b = np.random.uniform(-2, 2), np.random.uniform(-2, 2)

    if abs(_a) > abs(_b):
        _a, _b = _b, _a
    
    norm_coeff = np.max(counts)/(np.max(K) +1e-7) # modified 10.30. jhl
   
    return _a, _b

def estimate_all_pts_one_peak(pts, lines, nns):
    num_pts = pts.shape[0]
    estimates = {}
    estimates_peak = np.zeros([num_pts])

    for i in tqdm(range(num_pts)):
        if isinstance(nns, dict):
            nn = nns[i]
        else:
            nn = nns[i,:]
        estimates[i] = calc_estimates_from_lines(pts[i, :], lines[i, :], pts[nn, :], lines[nn, :])

    print("Finding peaks.")
    for i in range(num_pts):
        estimates_peak[i], _ = get_peak(np.array(estimates[i]))

    return estimates_peak

def estimate_all_pts_two_peaks(pts, lines, nns, gt_beta_B, X_MAX):
    num_pts = pts.shape[0]
    estimates = {}
    estimates_peak1 = np.zeros([num_pts])
    estimates_peak2 = np.zeros([num_pts])
    print("Calculate candidates for estimation")
    for i in tqdm(range(num_pts)):
        if isinstance(nns, dict):
            nn = nns[i]
        else:
            nn = nns[i,:]
        estimates[i] = calc_estimates_from_lines(pts[i, :], lines[i, :], pts[nn, :], lines[nn, :])

    print("Start TPF")
    for i in tqdm(range(num_pts)):
        if i < 7:
            drawGraph = False
        else:
            drawGraph = False
        try:
            estimates_peak1[i], estimates_peak2[i] = get_peak_kde(np.array(estimates[i]), gt_beta_B[i], X_MAX, drawGraph)

        except ValueError:
            print("No estimate(peak) is found", get_peak_kde(np.array(estimates[i]), gt_beta_B[i]), X_MAX, False)
            counts, bins = np.histogram(np.array(estimates[i]).flatten(), bins=500)
            plt.stairs(counts, bins)
            plt.show()
            exit(1)
                    
    return estimates_peak1, estimates_peak2

def line_rejection_percentage(lines_direction, threshold_ratio, center_pts):
    '''
    lines_direction: Direction vectors of 3D lines(rays)
    threshold_ratio: Beta (%)
    center_pts: center points of ray cloud
    '''

    # angles
    angles = []

    # Set default as False
    rejection = np.zeros(len(lines_direction))

    # Select two points
    combinations = list(itertools.combinations(center_pts, 2))
    combinations = np.array(combinations)

    for (center_pt1, center_pt2) in combinations:
        # Normalize baseline vector
        baseline = np.subtract(center_pt2, center_pt1)
        baseline /= np.linalg.norm(baseline)
        lines_direction /= np.linalg.norm(lines_direction, axis=1, keepdims=True)
        print('line rejection center1:', center_pt1, 'center2:', center_pt2, 'baseline:', baseline)
        
        for i, line_direction in enumerate(lines_direction):
            
            # Calculating the angles between two lines using dot products
            angle1 = np.arccos(np.dot(line_direction, baseline))
            angle2 = np.arccos(np.dot(line_direction, -baseline))

            angle1 = np.degrees(angle1)  # Rad to degree
            angle2 = np.degrees(angle2)  # Rad to degree

            angle1 = np.minimum(angle1, (180 - angle1))
            angle2 = np.minimum(angle2, (180 - angle2))

            angle = np.minimum(angle1, angle2)
            angles.append(angle)

    angles = np.array(angles)
    num_filtered_lines = int(len(lines_direction) * threshold_ratio)
    sorted_angles_indices = np.argsort(angles)
    rejected_indices = sorted_angles_indices[:num_filtered_lines] # Get indices of lower angles below threshold

    rejection[rejected_indices] = 1

    print('Rejected line numbers:', len(np.where(rejection == 1)[0]))
    print('Filtered line numbers:', len(np.where(rejection == 0)[0]))

    return rejection

def line_rejection_angle(lines_direction, threshold_angle, anchor_pts):

    print(f'Filtering lines with thrshold {str(threshold_angle)}')

    # Set default as False
    rejection = np.zeros(len(lines_direction))

    # Select two points
    combinations = list(itertools.combinations(anchor_pts, 2))
    combinations = np.array(combinations)

    for (anchor_pt1, anchor_pt2) in combinations:

        # Normalize vector
        anchor_line = np.subtract(anchor_pt2, anchor_pt1)
        anchor_line /= np.linalg.norm(anchor_line)
        lines_direction /= np.linalg.norm(lines_direction, axis=1, keepdims=True)
        print('anchor_line:', anchor_line)
        angles = []
        for i, line_direction in enumerate(lines_direction):
            # Calculating the angles between two lines using dot products
            angle1 = np.arccos(np.dot(line_direction, anchor_line))
            angle2 = np.arccos(np.dot(line_direction, -anchor_line))

            angle1 = np.degrees(angle1) # Rad to degree
            angle2 = np.degrees(angle2) # Rad to degree

            angle1 = np.minimum(angle1, (180-angle1))
            angle2 = np.minimum(angle2, (180-angle2))

            angles.append(angle2)
            # If the angle is smaller than threshold, regard it as parallel
            if angle1 < threshold_angle or angle2 < threshold_angle:
                rejection[i] = 1

    print('Rejected line numbers:', len(np.where(rejection==1)[0]))
    print('Filtered line numbers:', len(np.where(rejection==0)[0]))

    return rejection


def line_rejection_percentage_multi(lines, threshold_ratio, center_pts, pts_to_center_indices):
    '''
    @lines: 3D line directions
    @center_pts: center points (k-means?)
    @pts_to_center_indices: pt -> center mapping
    '''
    rejection = np.zeros(len(lines))
    rejected_indices_total = []
    centers_baselines = []
    
    # Calculate baselines
    # Select two points
    combinations = list(itertools.combinations(center_pts, 2))
    combinations = np.array(combinations)
    print('len(combinations):', len(combinations))
    
    for (center_pt1, center_pt2) in combinations:
        # Normalize baseline vector
        baseline = np.subtract(center_pt2, center_pt1)
        baseline /= np.linalg.norm(baseline)
        centers_baselines.append([center_pt1, center_pt2, baseline])
    
    # Calculate with baseline
    for center1, center2, baseline in centers_baselines:
        
        angles_ith = []
        
        # Indices of center points
        center1_idx = np.where(center1 == center_pts)[0][0]
        center2_idx = np.where(center2 == center_pts)[0][0]
        print('center1 idx:', center1_idx, 'center2 idx:', center2_idx)
        
        lines1_indices = np.where(pts_to_center_indices==center1_idx)[0]
        lines2_indices = np.where(pts_to_center_indices==center2_idx)[0]
        lines_indices = np.union1d(lines1_indices, lines2_indices)
        lines_ith = lines[lines_indices]
        print('len lines1_indices:', len(lines1_indices), 'len lines2_indices:', len(lines2_indices), 'len lines_indices:', len(lines_indices))
        
        for line in lines_ith:
            
            # Check norm of line & baseline
            assert np.linalg.norm(line) <= (1 + (1e-4))
            assert np.linalg.norm(baseline) <= (1 + (1e-4))
    
            cos_angle = np.dot(line, baseline) / (np.linalg.norm(line) * np.linalg.norm(baseline))
            cos_angle = min(1.0, max(cos_angle, -1.0))
            
            angle_tmp = np.degrees(np.arccos(cos_angle))
            angle = np.minimum(angle_tmp, (180 - angle_tmp))
            angles_ith.append(angle)
        
        # Find indices of minimum angles 
        angles_ith = np.array(angles_ith)
        num_filtered_lines = int(len(lines_ith) * threshold_ratio)
        sorted_angles_indices = np.argsort(angles_ith)
        ith_rejected_indices_tmp = sorted_angles_indices[:num_filtered_lines] # Get indices of lower angles below threshold
        ith_rejected_indices = lines_indices[ith_rejected_indices_tmp]
        rejected_indices_total.append(ith_rejected_indices)
        
        print('len lines_ith:', len(lines_ith))
        print('len ith_rejected_indices:', len(ith_rejected_indices))
        
    print('#'*50)
    rejected_indices_total = np.array(list(itertools.chain.from_iterable(rejected_indices_total)))
    rejected_indices_total = np.unique(rejected_indices_total)
    print('total lines:', lines.shape[0])
    print('rejected_indices_total shape:', rejected_indices_total.shape[0])
    print('#'*50)
    
    # Set
    rejection[rejected_indices_total] = 1
    
    return rejection

def calculate_closest_p2p(pts, num_neighbors):

    num_nn_p2p = num_neighbors # used number of neighbors for reconstruction
    p2p_lst = []
    num_pts = len(pts)

    # Build ckDTree for all points
    kdtree = cKDTree(pts)
    for i in tqdm(range(num_pts)):
        query_point = pts[i]
        # Get closest point-point distances and indices with the number of num_nn_p2p of 2 times
        distances, indices = kdtree.query(query_point, k=num_nn_p2p*2)
        
        # Remove distances that are almost zero
        valid_indices = distances > 1e-4
        distances = distances[valid_indices]
        indices = indices[valid_indices]
        
        p2p_lst.append(indices[:num_nn_p2p]) # Exclude containing by itself

    p2p_lst = np.array(p2p_lst, dtype=np.int32)
    print('p2p_lst shape:', p2p_lst.shape)
    return p2p_lst

def calculate_closest_p2p_perturb(pts, num_neighbors, inlier_ratio):
    num_nn_p2p = num_neighbors  # 재구성에 사용할 neighbor 수
    p2p_lst = []
    num_pts = len(pts)
    # 모든 점들에 대해 cKDTree 구축
    kdtree = cKDTree(pts)
    for i in tqdm(range(num_pts)):
        query_point = pts[i]
        # 2*num_nn_p2p 개의 최근접 이웃을 가져옴
        distances, indices = kdtree.query(query_point, k=num_nn_p2p+1)
        # 거의 0인 거리는 (자기 자신 등) 제거
        valid = distances > 1e-4
        distances = distances[valid]
        indices = indices[valid]
        # inlier와 outlier의 수 결정 (inlier_ratio에 따른)
        num_inliers = int(np.ceil(num_nn_p2p * inlier_ratio))
        num_outliers = num_nn_p2p - num_inliers
        # 후보 indices에서 무작위로 inlier_indices 선택
        inlier_indices = np.random.choice(indices, size=num_inliers, replace=False)
        # 전체 점들 중 kd-tree에서 구한 indices (주변 점들)와 현재 점 i를 제외한 나머지에서 선택
        candidate_outliers = np.setdiff1d(np.arange(num_pts), np.concatenate((indices, [i])))
        # 무작위로 num_outliers개 선택
        outlier_indices = np.random.choice(candidate_outliers, size=num_outliers, replace=False)
        # inlier와 outlier를 합쳐 최종 neighbor 목록 구성
        combined_indices = np.concatenate((outlier_indices, inlier_indices))
        p2p_lst.append(combined_indices)
    p2p_lst = np.array(p2p_lst, dtype=np.int32)
    print('num_inliers:', num_inliers)
    print('num_outliers:', num_outliers)
    print('p2p_lst shape:', p2p_lst.shape)
    return p2p_lst

# def calculate_closest_p2p_perturb(pts, num_neighbors, inlier_ratio):
#     num_nn_p2p = num_neighbors  # 재구성에 사용할 neighbor 수
#     p2p_lst = []
#     num_pts = len(pts)

#     # 모든 점들에 대해 cKDTree 구축
#     kdtree = cKDTree(pts)
#     for i in tqdm(range(num_pts)):
#         query_point = pts[i]
#         # 2*num_nn_p2p 개의 최근접 이웃을 가져옴
#         distances, indices = kdtree.query(query_point, k=num_nn_p2p+1)
        
#         # 거의 0인 거리는 (자기 자신 등) 제거
#         valid = distances > 1e-4
#         distances = distances[valid]
#         indices = indices[valid]
        
#         # inlier와 outlier의 수 결정 (inlier_ratio에 따른)
#         num_inliers = int(np.ceil(num_nn_p2p * inlier_ratio))
#         num_outliers = num_nn_p2p - num_inliers
        
#         # 후보 indices에서 무작위로 inlier_indices 선택
#         if len(indices) < num_inliers:
#             inlier_indices = indices
#         else:
#             inlier_indices = np.random.choice(indices, size=num_inliers, replace=False)
        
#         # 후보 indices 중 이미 선택한 inlier를 제외한 나머지에서 outlier_indices 선택
#         remaining_candidates = np.setdiff1d(indices, inlier_indices)
#         if len(remaining_candidates) < num_outliers:
#             # 만약 남은 후보가 부족하다면 전체 포인트 집합에서 (자기 자신과 inlier를 제외한) 추가 선택
#             all_candidates = np.delete(np.arange(num_pts), np.concatenate(([i], inlier_indices)))
#             outlier_indices = np.random.choice(all_candidates, size=num_outliers, replace=False)
#         else:
#             outlier_indices = np.random.choice(remaining_candidates, size=num_outliers, replace=False)
        
#         # inlier와 outlier를 합쳐 최종 neighbor 목록 구성
#         combined_indices = np.concatenate((inlier_indices, outlier_indices))
#         p2p_lst.append(combined_indices)

#     p2p_lst = np.array(p2p_lst, dtype=np.int32)
#     print('num_inliers:', num_inliers)
#     print('num_outliers:', num_outliers)
#     print('p2p_lst shape:', p2p_lst.shape)

    return p2p_lst



def calculate_closest_p2p_raycloud(pts, num_neighbors, anchor_indices):
    '''
    pts: 3D points
    anchor_indices: pairing indices of pts with center points
    '''
    num_nn_p2p = num_neighbors # used number of neighbors from opposite center for reconstruction
    p2p_lst = []
    num_pts = len(pts)

    anchor0_idx = np.where(anchor_indices == 0)[0] # ray indices of index which belongs to center1
    anchor1_idx = np.where(anchor_indices == 1)[0] # ray indices of index which belongs to center2

    pts_anchor0 = pts[anchor0_idx] # point indices of index which belongs to center1
    pts_anchor1 = pts[anchor1_idx] # point indices of index which belongs to center2

    # If intersection of two center indices exists, raise error!
    if len(set(anchor0_idx).intersection(set(anchor1_idx))) > 0:
        print('Error occured!')
        exit(1)

    kdtree_0 = cKDTree(pts_anchor0) # cKDTree for pts_anchor0
    kdtree_1 = cKDTree(pts_anchor1) # cKDTree for pts_anchor1

    for i in tqdm(range(num_pts)):
        query_point = pts[i]
        # If index of query point is 0, get nearest point indices which belong to center1
        if anchor_indices[i] == 0:
            distances, indices = kdtree_1.query(query_point, k=num_nn_p2p)
            p2p_lst.append(anchor1_idx[indices])
        # If index of query point is 1, get nearest point indices which belong to center0
        elif anchor_indices[i] == 1:
            distances, indices = kdtree_0.query(query_point, k=num_nn_p2p)
            p2p_lst.append(anchor0_idx[indices])

    p2p_lst = np.array(p2p_lst, dtype=np.int32)
    print('p2p_lst shape:', p2p_lst.shape)

    return p2p_lst


def calculate_closest_p2p_raycloud_multi(pts, num_neighbors, anchor_indices, num_centers=VAR.NUM_CENTERS):
    '''
    pts: 3D points
    anchor_indices: pairing indices of pts with center points
    '''
    p2p_lst = []
    num_pts = len(pts)
    pts_ids = np.arange(num_pts)
    print('num_centers:', num_centers)
    ptsIndices_anchor = {} ## Key: anchor | value: indices of pts sharing same anchor
    kdtree_dict = {}

    ## 각 anchor index 별로 KDTree 생성
    for anchor_id in range(int(num_centers)):
        same_anchor_indices = np.where(anchor_indices == anchor_id)[0]
        
        if same_anchor_indices is None:
            print('same_anchor_indices is None!')
        
        if len(same_anchor_indices) > 0:
            ptsIndices_anchor[anchor_id] = same_anchor_indices
            kdtree_dict[anchor_id] = cKDTree(pts[same_anchor_indices])

    ## Iterate over each point
    for i in tqdm(range(num_pts)):

        ## Get query point's info
        query_point = pts[i]
        query_anchor_id = anchor_indices[i]
        closest_points_dists = []
        closest_points_indices = []

        # Visit all the KDtrees that have different anchor index -> shape(max_pair_id-1, num_neighbors)
        for anchor_id in range(int(num_centers)):
            ## Exclude searching of points sharing same anchor
            if anchor_id != query_anchor_id:
                ## Set num_nn
                num_nn_p2p = min(num_neighbors, len(kdtree_dict[anchor_id].data))
                distances, indices = kdtree_dict[anchor_id].query(query_point, k=num_nn_p2p)
                if indices is None:
                    continue
                if len([distances]) == 1:
                    distances = [distances]
                    indices = [indices]

                distances = np.array(distances).reshape(-1)
                indices = np.array(indices).reshape(-1)

                ## Accumulate to total list
                closest_points_dists.extend(distances)
                closest_points_indices.extend(ptsIndices_anchor[anchor_id][indices])

        closest_points_dists = np.array(closest_points_dists).reshape(-1)
        closest_points_indices = np.array(closest_points_indices).reshape(-1)

        sorted_indices = np.argsort(closest_points_dists)[:num_neighbors]
        closest_points_indices = closest_points_indices[sorted_indices]
        p2p_lst.append(closest_points_indices)

    # Ensure that p2p_lst for each i row doesn't contain points with the same pair_id
    filtered_p2p_lst = []
    for i, indices in enumerate(p2p_lst):
        query_pair_id = anchor_indices[i]
        filtered_indices = [idx for idx in indices if anchor_indices[idx] != query_pair_id]
        filtered_p2p_lst.append(filtered_indices)
    p2p_lst = np.array(filtered_p2p_lst, dtype=np.int32)
    print('Filtered p2p_lst shape:', p2p_lst.shape)
 
    return p2p_lst

def calculate_closest_p2p_raycloud_multi_voxelplus(pts, num_neighbors, anchor_indices, valid_anchor_indices):
    '''
    pts: 3D points
    anchor_indices: pairing indices of pts with center points
    '''
    p2p_lst = []
    num_pts = len(pts)
    pts_ids = np.arange(num_pts)
    print('num_centers:', len(valid_anchor_indices))
    
    assert valid_anchor_indices.all() == np.unique(anchor_indices).all(), "Valid anchor indices not matched"
    
    ptsIndices_anchor = {} ## Key: anchor | value: indices of pts sharing same anchor
    kdtree_dict = {}

    ## 각 anchor index 별로 KDTree 생성
    for anchor_id in valid_anchor_indices:
        same_anchor_indices = np.where(anchor_indices == anchor_id)[0]
        
        if same_anchor_indices is None:
            print('same_anchor_indices is None!')
        
        if len(same_anchor_indices) > 0:
            ptsIndices_anchor[anchor_id] = same_anchor_indices
            kdtree_dict[anchor_id] = cKDTree(pts[same_anchor_indices])

    ## Iterate over each point
    for i in tqdm(range(num_pts)):

        ## Get query point's info
        query_point = pts[i]
        query_anchor_id = anchor_indices[i]
        closest_points_dists = []
        closest_points_indices = []

        # Visit all the KDtrees that have different anchor index -> shape(max_pair_id-1, num_neighbors)
        for anchor_id in valid_anchor_indices:
            ## Exclude searching of points sharing same anchor
            if anchor_id != query_anchor_id:
                ## Set num_nn
                num_nn_p2p = min(num_neighbors, len(kdtree_dict[anchor_id].data))
                distances, indices = kdtree_dict[anchor_id].query(query_point, k=num_nn_p2p)
                if indices is None:
                    continue
                if len([distances]) == 1:
                    distances = [distances]
                    indices = [indices]

                distances = np.array(distances).reshape(-1)
                indices = np.array(indices).reshape(-1)

                ## Accumulate to total list
                closest_points_dists.extend(distances)
                closest_points_indices.extend(ptsIndices_anchor[anchor_id][indices])

        closest_points_dists = np.array(closest_points_dists).reshape(-1)
        closest_points_indices = np.array(closest_points_indices).reshape(-1)

        sorted_indices = np.argsort(closest_points_dists)[:num_neighbors]
        closest_points_indices = closest_points_indices[sorted_indices]
        p2p_lst.append(closest_points_indices)

    # Ensure that p2p_lst for each i row doesn't contain points with the same pair_id
    filtered_p2p_lst = []
    for i, indices in enumerate(p2p_lst):
        query_pair_id = anchor_indices[i]
        filtered_indices = [idx for idx in indices if anchor_indices[idx] != query_pair_id]
        filtered_p2p_lst.append(filtered_indices)
    p2p_lst = np.array(filtered_p2p_lst, dtype=np.int32)
    print('Filtered p2p_lst shape:', p2p_lst.shape)
 
    return p2p_lst

def reconPts_optimize(pts, lines, nn_indices, scale=1):
    '''
    New chelain attack!
    '''
    print('Start optimize!')
    recon_pts = PyCeres.optimize_points(pts, lines, nn_indices, scale=1)
    recon_pts = np.array(recon_pts)
    print('End optimize!')
    
    return recon_pts

def get_rgb_values(image_path, pts2d):
        '''
        image_path: Path of image to read
        pts2d: x,y value of keypoint (float)
        '''
        print('image_path:', image_path)
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Cannot read image. Check image path!")

        if len(img.shape) == 2:  # Check if the image is grayscale
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        rgb_values = []
        for pt_2d in pts2d:
            x, y = int(pt_2d[0]), int(pt_2d[1])
            ## Check if x and y is within image
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                b, g, r = img[y, x]
                # OpenCV: Change BGR to RGB
                rgb_values.append((r, g, b))
            else:  # Out of image range
                print('return None!')
                # rgb_values.append(None)
                rgb_values.append((0, 0, 0))

        rgb_values = np.array(rgb_values, dtype=np.float32)
        return rgb_values
    
def checkPixel_range(image_path, pts2d):
        '''
        image_path: Path of image to read
        pts2d: x,y value of keypoint (float)
        '''
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Cannot read image. Check image path!")

        rgb_values = []
        for pt_2d in pts2d:
            x, y = int(pt_2d[0]), int(pt_2d[1])
            ## Check if x and y is within image
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                b, g, r = img[y, x]
                # OpenCV: Change BGR to RGB
                rgb_values.append((r, g, b))
            else:  # Out of image range
                rgb_values.append(None)

        rgb_values = np.array(rgb_values, dtype=np.float32)
        return rgb_values
    

def calculate_desc_distance(descriptor, neighbor_descriptors):
    """
    Calculate the distance between a descriptor and a set of neighboring line descriptors.
    Only considers the closest descriptor of each neighboring line.
    Each line has two descriptors
    """
    distances = [min(np.linalg.norm(descriptor - d1), np.linalg.norm(descriptor - d2))
                 for d1, d2 in neighbor_descriptors]
    return sum(distances)

def assign_descriptors(descriptors, neighbor_sets):
    """
    Assign each descriptor to the most similar set of neighboring lines.

    :param descriptors: A list of two descriptors to be assigned (descriptor1, descriptor2)
    :param neighbor_sets: A list of two sets of neighboring line descriptors (neighbors1, neighbors2)
                          Each neighbor set is a list of tuples, where each tuple contains two descriptors.
    :return: A list of assigned descriptors for each set of neighboring lines.
    """
    descriptor1, descriptor2 = descriptors[0], descriptors[1]
    neighbors1, neighbors2 = neighbor_sets[0], neighbor_sets[1] ## neighbors1, neighbors2 -> (100,2,128)
    
    # Calculate distances for all (4) possible assignments
    distance_1_to_1 = calculate_desc_distance(descriptor1, neighbors1)
    distance_1_to_2 = calculate_desc_distance(descriptor1, neighbors2)
    distance_2_to_1 = calculate_desc_distance(descriptor2, neighbors1)
    distance_2_to_2 = calculate_desc_distance(descriptor2, neighbors2)

    # Calculate cumulative distances for both possible assignments
    assignment_1 = distance_1_to_1 + distance_2_to_2
    assignment_2 = distance_1_to_2 + distance_2_to_1

    # Assign descriptors to minimize cumulative distance
    if assignment_1 <= assignment_2:
        return [descriptor1, descriptor2], False
    else:
        return [descriptor2, descriptor1], True

def calc_p2p_nn_pairs(pts1, pts2, nn_l2l, num_nn):
    '''
    pts1 and pts2 are paired in the same ordered sequence
    '''
    pts_stacked = np.vstack([pts1, pts2])
    kdtree = cKDTree(pts_stacked)
    num_pts = len(pts1)
    # print('pst_stacked:', pts_stacked.shape)
    # print('pts1:', pts1.shape)

    print("Calculating p2p neighbours from two pairs")
    for i in tqdm(range(num_pts)):
        query_point = pts1[i]
        distances, indices = kdtree.query(query_point, k=num_nn + 5)
        non_zero_indices = [indices[j] for j in range(len(distances)) if distances[j] > 0] ## Prevent identical point included!
        nn_l2l_tmp = np.array(non_zero_indices[:num_nn])
        ## Set indices found at pairB in propoer range (line index should not exceed num_pairs)
        nn_l2l_tmp = np.where(nn_l2l_tmp >= num_pts, nn_l2l_tmp - num_pts, nn_l2l_tmp)

        # If same line included, delete!
        if i in nn_l2l_tmp:
            del_idx = np.where(nn_l2l_tmp==i)[0]
            nn_l2l_tmp = list(np.delete(nn_l2l_tmp, del_idx))

            append_idx = non_zero_indices[num_nn]
            if append_idx >= num_pts:
                append_idx -= num_pts
            nn_l2l_tmp.append(append_idx)
        nn_l2l[i] = nn_l2l_tmp

    return nn_l2l

def calc_anti_points(pts, lines_dir, lines_anchor_indices, threshold, num_NN=100):
    '''
    pts: Original points
    lines_dir: Direction of lines
    lines_anchor_indices: Center indices of lines 
    threshold: For anti-chelani process
    
    return sparse_line_indices
    '''
    
    sparse_line_indices = np.arange(len(pts))    
    ptsIndices_in_originalPts = {}
    for idx in range(len(pts)):
        ptsIndices_in_originalPts[idx] = True
    
    ## Repeat 
    for ii in range(5):
        ## Calculate oracle NNs
        p2p_nn_indices = calculate_closest_p2p_raycloud_multi(pts, num_NN, lines_anchor_indices)
        
        ## Set intial points
        init_pts = pts + lines_dir * 10

        ## Reconstruct points 
        ests_pts = PyCeres.optimize_points_2d(init_pts, lines_dir, p2p_nn_indices, scale=1.0)

        ## Calculate recon errors
        recon_errs = []
        for pt_idx, pt in enumerate(ests_pts):
            recon_errs.append(np.linalg.norm(np.subtract(pts[pt_idx],pt)))
        recon_errs = np.abs(np.array(recon_errs))
        mean_err = np.mean(recon_errs)
        med_err = np.median(recon_errs)
        print(f'{ii}th Reconstructed points mean error: {mean_err:.2f} pixel \n')
        print(f'{ii}th Reconstructed points median error: {med_err:.2f} pixel \n')

        ## Filter points based on reconstruction error threshold
        removed_indices = np.where(recon_errs <= threshold)[0]
        filtered_indices = np.where(recon_errs > threshold)[0]
        print(f'Number of points with recon error less than threshold: {len(removed_indices)}')

        ## Update points and lines_dir with filtered points
        pts = pts[filtered_indices]
        lines_dir = lines_dir[filtered_indices]
        lines_anchor_indices = lines_anchor_indices[filtered_indices]
        sparse_line_indices = sparse_line_indices[filtered_indices]               

    return sparse_line_indices
        
def optimize_ppl_points(points3d, lines, descs, rgbs, num_NN=100):

    '''
    Assume that 50% of the descriptors is swapped in PPL
    
    ## All of the points3d, lines, descs are aligned with pair_id
    param points3d: | Key = pair_id | Value: pointA, pointB
    param lines:    | Key = pair_id | Value: 3D line direction (pointA -> pointB)
    param descs:    | Key = pair_id | Value: descA, descB
    param ind_to_ids:
    
    return: Two points per single PPL-line
    '''

    pts1, pts2 = points3d[:, 0], points3d[:, 1]
    descs_est1 = []
    descs_est2 = []
    rgbs_est1 = []
    rgbs_est2 = []
    
    num_lines = len(lines)
    
    print("Recovering via optimization starts.")
    pts_init = pts1 + 10 * lines

    print("Calculating oracle neighbours for each point on a ppl line")    
    _nn_pair1 = calculate_closest_p2p(pts1, num_NN)
    _nn_pair2 = calculate_closest_p2p(pts2, num_NN)
    print('nn_p2p_1 shape:', _nn_pair1.shape)
    print('nn_p2p_2 shape:', _nn_pair2.shape)
    
    print("Descriptor Assignment for Paired-Point-Lines")
    for i in range(num_lines):

        set_NN1 = _nn_pair1[i]
        set_NN2 = _nn_pair2[i]

        ## Two descriptors & RGB values on current line
        cur_descriptors = descs[i]
        cur_rgbs = rgbs[i]

        ## Get NN descriptors per each points
        nn_descriptors1 = descs[set_NN1]
        nn_descriptors2 = descs[set_NN2]
        nn_descriptors = [nn_descriptors1, nn_descriptors2]
        # print('nn_descriptors shape:', np.array(nn_descriptors).shape) ## (2, 100, 2, 128)

        ## Estimated descriptors
        descriptors_est, swapped = assign_descriptors(cur_descriptors, nn_descriptors)
        descs_est1.append(descriptors_est[0]) 
        descs_est2.append(descriptors_est[1])

        if swapped:
            ## cur_descriptors[0] -> descs_est2, cur_descriptors[1] -> descs_est1 
            rgbs_est1.append(cur_rgbs[1])
            rgbs_est2.append(cur_rgbs[0])
            est_rgbs = [cur_rgbs[1], cur_rgbs[0]]
        else: ## cur_descriptors[0] -> descs_est1, cur_descriptors[1] -> descs_est2 
            rgbs_est1.append(cur_rgbs[0])
            rgbs_est2.append(cur_rgbs[1])
            est_rgbs = [cur_rgbs[0], cur_rgbs[1]]
            
        if i < 3:
            print("GT Descriptors:", cur_descriptors[0][:1], cur_descriptors[1][:1])
            print("Estimated Descriptors:", descriptors_est[0][:1], descriptors_est[1][:1])
            print("cur_rgbs:", cur_rgbs)
            print("After swapped rgbs:", est_rgbs, '\n')


    ## Reconstruct 3D points based on New Chelani
    pts_est1 = reconPts_optimize(pts_init, lines, _nn_pair1)
    pts_est2 = reconPts_optimize(pts_init, lines, _nn_pair2)
    pts_est_stacked = np.vstack([pts_est1, pts_est2])
    pts_est1 = np.array(pts_est1)
    pts_est2 = np.array(pts_est2)
    descs_est1 = np.array(descs_est1)
    descs_est2 = np.array(descs_est2)
    rgbs_est1 = np.array(rgbs_est1)
    rgbs_est2 = np.array(rgbs_est2)
    
    ## Calculate geometric errors
    errs = []
    gt_pts_stacked = np.vstack([pts1, pts2])
    for i in range(len(pts_est_stacked)):
        err = np.linalg.norm(np.subtract(pts_est_stacked[i], gt_pts_stacked[i]))
        errs.append(err)
    print("Mean error : {}".format(np.mean(errs)))
    print("Median error : {}".format(np.median(errs)))
    
    return [pts_est1, pts_est2], [descs_est1, descs_est2], [rgbs_est1, rgbs_est2]

def brute_force_attack_wo_random(pts_query_mixedup, TP_num, TP_for_debugging, num_lattices_accumul, num_neighbors=20):
        lattice_keypoints = pts_query_mixedup
        # True points 개수
        num_clusters = TP_num
        # est_tp와 est_tp_index 리스트를 초기화합니다.
        est_tp_idx = []
        est_tp_index = []
        p2p_nn_indices = calculate_closest_p2p(TP_for_debugging,  num_neighbors)
        # 각 클러스터에 대해 반복
        for i in range(num_clusters):
            ## 클러스터 i의 키포인트 개수
            num_lattice = num_lattices_accumul[i+1] - num_lattices_accumul[i]
            votes = np.zeros(num_lattice)  # 각 클러스터 내에서 num_lattice개의 keypoint에 대한 투표를 저장할 배열
            # i 클러스터의 keypoints (0, 1, 2, 3, 4, 5 인덱스)
            # cluster_i = lattice_keypoints[6*i : 6*(i+1)]
            cluster_i = lattice_keypoints[num_lattices_accumul[i] : num_lattices_accumul[i+1]]
            # 다른 클러스터들에 대해 반복
            for j in p2p_nn_indices[i]:
                if i == j:
                    continue  # 같은 클러스터는 건너뜁니다.
                # j 클러스터의 keypoints (6*j, 6*j+1, ..., 6*j+5 인덱스)
                # cluster_j = lattice_keypoints[6*j : 6*(j+1)]
                cluster_j = lattice_keypoints[num_lattices_accumul[j] : num_lattices_accumul[j+1]]
                # print('cluster_i shape:', cluster_i.shape)
                # print('cluster_j shape:', cluster_j.shape)
                # 클러스터 i의 모든 포인트와 클러스터 j의 모든 포인트 사이의 거리를 계산
                distances = np.linalg.norm(cluster_i[:, np.newaxis] - cluster_j, axis=2)  # (6, 6) 크기의 거리 배열
                # print('distances shape:', distances.shape)
                # cluster_i의 각 포인트에 대해 cluster_j와의 최소 거리와 그 인덱스를 찾음
                min_dist_for_each_point = np.min(distances, axis=1)  # 각 포인트별 최소 거리 (6개의 요소)
                min_idx_for_each_point = np.argmin(distances, axis=1)  # 각 포인트별 최소 거리의 인덱스 (6개의 요소)
                min_value = np.min(min_dist_for_each_point)
                # Find all indices where the value is within 2 px of the minimum value
                allowed_indices = np.where(min_dist_for_each_point <= min_value + 2)[0]
                votes[allowed_indices] += 1  # 해당 인덱스에 투표
            # votes 배열에서 가장 많이 투표된 인덱스들을 찾습니다.
            most_voted_indices = np.flatnonzero(votes == votes.max())
            for best_cand_idx in most_voted_indices:
                est_tp_idx.append(num_lattices_accumul[i] + best_cand_idx)
        # est_tp 중 0이 아닌 값의 비율 계산
        est_tp_idx = np.array(est_tp_idx)  # 리스트를 numpy 배열로 변환
        return est_tp_idx


def brute_force_attack_voting(pts_query_mixedup, TP_num, TP_for_debugging, num_lattices_accumul, num_neighbors=20):
        
        lattice_keypoints = pts_query_mixedup

        # True points 개수
        num_clusters = TP_num

        # est_tp와 est_tp_index 리스트를 초기화합니다.
        est_tp = []
        est_tp_index = []
        p2p_nn_indices = calculate_closest_p2p(TP_for_debugging,  num_neighbors)

        # 각 클러스터에 대해 반복
        for i in range(num_clusters):
            ## 클러스터 i의 키포인트 개수
            num_lattice = num_lattices_accumul[i+1] - num_lattices_accumul[i]
            votes = np.zeros(num_lattice)  # 각 클러스터 내에서 num_lattice개의 keypoint에 대한 투표를 저장할 배열
            # i 클러스터의 keypoints (0, 1, 2, 3, 4, 5 인덱스)
            # cluster_i = lattice_keypoints[6*i : 6*(i+1)]
            cluster_i = lattice_keypoints[num_lattices_accumul[i] : num_lattices_accumul[i+1]]
            # 다른 클러스터들에 대해 반복
            for j in p2p_nn_indices[i]:
                if i == j:
                    continue  # 같은 클러스터는 건너뜁니다.
                # j 클러스터의 keypoints (6*j, 6*j+1, ..., 6*j+5 인덱스)
                # cluster_j = lattice_keypoints[6*j : 6*(j+1)]
                cluster_j = lattice_keypoints[num_lattices_accumul[j] : num_lattices_accumul[j+1]]
                # print('cluster_i shape:', cluster_i.shape)
                # print('cluster_j shape:', cluster_j.shape)
                # 클러스터 i의 모든 포인트와 클러스터 j의 모든 포인트 사이의 거리를 계산
                distances = np.linalg.norm(cluster_i[:, np.newaxis] - cluster_j, axis=2) 
                # print('distances shape:', distances.shape)
                # cluster_i의 각 포인트에 대해 cluster_j와의 최소 거리와 그 인덱스를 찾음
                min_dist_for_each_point = np.min(distances, axis=1)  # Lattice i의 각 점 별 최소 거리
                
                min_idx_for_each_point = np.argmin(distances, axis=1)  # 각 포인트별 최소 거리의 인덱스 (6개의 요소)
                min_value = np.min(min_dist_for_each_point)
                # Find all indices where the value is within 2 px of the minimum value
                allowed_indices = np.where(min_dist_for_each_point <= min_value + 2)[0]
                votes[allowed_indices] += 1  # 해당 인덱스에 투표

            # votes 배열에서 가장 많이 투표된 인덱스를 찾습니다.
            # most_voted_idx = np.argmax(votes)
            # votes 배열에서 가장 많이 투표된 인덱스들을 찾습니다.
            most_voted_indices = np.flatnonzero(votes == votes.max())

            # 가장 많이 투표된 인덱스들 중 하나를 랜덤으로 선택합니다.
            most_voted_idx = np.random.choice(most_voted_indices)

            # est_tp.append(lattice_keypoints[6*i + most_voted_idx])  # 추정된 TP를 추가
            est_tp.append(lattice_keypoints[num_lattices_accumul[i] + most_voted_idx])  # 추정된 TP를 추가
            est_tp_index.append(most_voted_idx)  # 투표로 결정된 인덱스를 추가

        # est_tp 중 0이 아닌 값의 비율 계산
        est_tp = np.array(est_tp)  # 리스트를 numpy 배열로 변환
        matches = np.all(np.isclose(est_tp, TP_for_debugging, atol=1e-7), axis=1)  # 각 행이 같은지 비교 (허용 오차 1e-7)
        num_matches = np.sum(matches)
        match_ratio = num_matches / len(est_tp)
        print(f"recover TP: {num_matches}")
        print(f"recover FP: { len(est_tp)- num_matches}")
        print(f"est_tp와 keypoints가 같은 비율: {match_ratio}")

        return est_tp, match_ratio

def brute_force_attack_l1(pts_query_mixedup, TP_num, TP_for_debugging, num_lattices_accumul, num_neighbors=20):
        
        lattice_keypoints = pts_query_mixedup

        # True points 개수
        num_clusters = TP_num

        # est_tp와 est_tp_index 리스트를 초기화합니다.
        est_tp = []
        est_tp_index = []
        p2p_nn_indices = calculate_closest_p2p(TP_for_debugging,  num_neighbors)

        # 각 클러스터에 대해 반복
        for i in range(num_clusters):
            ## 클러스터 i의 키포인트 개수
            num_lattice_points = num_lattices_accumul[i+1] - num_lattices_accumul[i]
            sum_dist = np.zeros(num_lattice_points)
            nn_distances = np.zeros((num_lattice_points, len(p2p_nn_indices[i])))
            
            # i 클러스터의 keypoints (0, 1, 2, 3, 4, 5 인덱스)
            cluster_i = lattice_keypoints[num_lattices_accumul[i] : num_lattices_accumul[i+1]]
            k = 0 # counter
            
            # 다른 클러스터들에 대해 반복
            for j in p2p_nn_indices[i]:
                if i == j:
                    continue  # 같은 클러스터는 건너뜁니다.
                
                ## lattice points in j-th NN lattice
                cluster_j = lattice_keypoints[num_lattices_accumul[j] : num_lattices_accumul[j+1]]

                # 클러스터 i의 모든 포인트와 클러스터 j의 모든 포인트 사이의 거리를 계산
                distances = np.linalg.norm(cluster_i[:, np.newaxis] - cluster_j, axis=2) 

                # cluster_i의 각 포인트에 대해 cluster_j와의 최소 거리와 그 인덱스를 찾음
                min_dist_for_each_point = np.min(distances, axis=1)  # Lattice i의 각 점 별 최소 거리
                
                nn_distances[:,k] = min_dist_for_each_point
                sum_dist += min_dist_for_each_point
                k+=1
                
            med_dist = np.median(nn_distances, axis=1)
            best_lattice_point = np.flatnonzero(med_dist == med_dist.min())

            # 가장 많이 투표된 인덱스들 중 하나를 랜덤으로 선택합니다.
            most_voted_idx = np.random.choice(best_lattice_point)

            # est_tp.append(lattice_keypoints[6*i + most_voted_idx])  # 추정된 TP를 추가
            est_tp.append(lattice_keypoints[num_lattices_accumul[i] + most_voted_idx])  # 추정된 TP를 추가
            est_tp_index.append(most_voted_idx)  # 투표로 결정된 인덱스를 추가

        # est_tp 중 0이 아닌 값의 비율 계산
        est_tp = np.array(est_tp)  # 리스트를 numpy 배열로 변환
        matches = np.all(np.isclose(est_tp, TP_for_debugging, atol=1e-7), axis=1)  # 각 행이 같은지 비교 (허용 오차 1e-7)
        num_matches = np.sum(matches)
        match_ratio = num_matches / len(est_tp)
        print(f"recover TP: {num_matches}")
        print(f"recover FP: { len(est_tp)- num_matches}")
        print(f"est_tp와 keypoints가 같은 비율: {match_ratio}")

        return est_tp, match_ratio

def brute_force_attack(pts_query_mixedup, TP_num, TP_for_debugging, num_lattices_accumul, num_neighbors=20):
         
    lattice_keypoints = pts_query_mixedup

    # True points 개수
    num_clusters = TP_num

    # est_tp와 est_tp_index 리스트를 초기화합니다.
    est_tp = []
    est_tp_index = []
    p2p_nn_indices = calculate_closest_p2p(TP_for_debugging,  num_neighbors)

    # 각 클러스터에 대해 반복
    for i in range(num_clusters):
        ## 클러스터 i의 키포인트 개수
        num_lattice_points = num_lattices_accumul[i+1] - num_lattices_accumul[i]
        nn_distances = np.zeros((num_lattice_points, len(p2p_nn_indices[i])))
        
        # i 클러스터의 keypoints (0, 1, 2, 3, 4, 5 인덱스)
        cluster_i = lattice_keypoints[num_lattices_accumul[i] : num_lattices_accumul[i+1]]
        k = 0 # counter
        
        # 다른 클러스터들에 대해 반복
        for j in p2p_nn_indices[i]:
            if i == j:
                continue  # 같은 클러스터는 건너뜁니다.
            
            ## lattice points in j-th NN lattice
            cluster_j = lattice_keypoints[num_lattices_accumul[j] : num_lattices_accumul[j+1]]

            # 클러스터 i의 모든 포인트와 클러스터 j의 모든 포인트 사이의 거리를 계산
            distances = np.linalg.norm(cluster_i[:, np.newaxis] - cluster_j, axis=2) 
            # print('distances shape:', distances.shape)

            # cluster_i의 각 포인트에 대해 cluster_j와의 최소 거리와 그 인덱스를 찾음
            min_dist_for_each_point = np.min(distances, axis=1)  # Lattice i의 각 점 별 최소 거리
            # print('min_dist_for_each_point shape:', nn_distances.shape)
            
            nn_distances[:,k] = min_dist_for_each_point
            # print('nn_distances shape:', nn_distances.shape)
            k += 1
            
        mean_dist = np.mean(nn_distances, axis=1)
        best_indices = np.flatnonzero(mean_dist == mean_dist.min())
        best_idx = np.random.choice(best_indices) ## Random choice
        est_tp.append(lattice_keypoints[num_lattices_accumul[i] + best_idx])  # 추정된 TP를 추가
        est_tp_index.append(best_idx)  # 투표로 결정된 인덱스를 추가

    # est_tp 중 0이 아닌 값의 비율 계산
    est_tp = np.array(est_tp)  # 리스트를 numpy 배열로 변환
    matches = np.all(np.isclose(est_tp, TP_for_debugging, atol=1e-7), axis=1)  # 각 행이 같은지 비교 (허용 오차 1e-7)
    num_matches = np.sum(matches)
    match_ratio = num_matches / len(est_tp)
    print(f"recover TP: {num_matches}")
    print(f"recover FP: { len(est_tp)- num_matches}")
    print(f"est_tp와 keypoints가 같은 비율: {match_ratio} \n")
    
    return est_tp, match_ratio


def calculate_closest_p2p_only_server(pts, connected2d_indices, num_neighbors):

    num_nn_p2p = num_neighbors # used number of neighbors for reconstruction
    p2p_lst = []
    num_pts = len(pts)
    
    # Build ckDTree for sever points
    pts_server = pts[connected2d_indices]
    kdtree = cKDTree(pts_server)
    ## Iterate for all true points!
    for i in tqdm(range(num_pts)):
        query_point = pts[i]
        
        # Get closest point-point distances and indices with the number of num_nn_p2p of 2 times
        distances, indices = kdtree.query(query_point, k=num_nn_p2p+5)
        
        # Remove distances that are almost zero
        valid_indices = distances > 1e-6
        distances = distances[valid_indices]
        indices = indices[valid_indices]
        p2p_lst.append(connected2d_indices[indices[:num_nn_p2p]]) ## Align to total points indcies

    p2p_lst = np.array(p2p_lst, dtype=np.int32)
    print('p2p_lst shape:', p2p_lst.shape)
    return p2p_lst

def brute_force_attack_only_server(pts_query_mixedup, TP_num, TP_for_debugging, connected2d_indices, num_lattices_accumul, num_neighbors=100):
        
        lattice_keypoints = pts_query_mixedup

        # True points 개수
        num_clusters = TP_num

        # est_tp와 est_tp_index 리스트를 초기화합니다.
        est_tp = []
        est_tp_index = []
        connected2d_to_idx = {}
            
        p2p_nn_indices = calculate_closest_p2p_only_server(TP_for_debugging,  connected2d_indices, num_neighbors)

        # 각 클러스터에 대해 반복
        for i in range(num_clusters):
            ## 클러스터 i의 키포인트 개수
            num_lattice = num_lattices_accumul[i+1] - num_lattices_accumul[i]
            votes = np.zeros(num_lattice)  # 각 클러스터 내에서 num_lattice개의 keypoint에 대한 투표를 저장할 배열
            # i 클러스터의 keypoints (0, 1, 2, 3, 4, 5 인덱스)
            # cluster_i = lattice_keypoints[6*i : 6*(i+1)]
            cluster_i = lattice_keypoints[num_lattices_accumul[i] : num_lattices_accumul[i+1]]
            # 다른 클러스터들에 대해 반복
            for j in p2p_nn_indices[i]:
                if i == j:
                    continue  # 같은 클러스터는 건너뜁니다.
                # j 클러스터의 keypoints (6*j, 6*j+1, ..., 6*j+5 인덱스)
                # cluster_j = lattice_keypoints[6*j : 6*(j+1)]
                cluster_j = lattice_keypoints[num_lattices_accumul[j] : num_lattices_accumul[j+1]]
                # print('cluster_i shape:', cluster_i.shape)
                # print('cluster_j shape:', cluster_j.shape)
                # 클러스터 i의 모든 포인트와 클러스터 j의 모든 포인트 사이의 거리를 계산
                distances = np.linalg.norm(cluster_i[:, np.newaxis] - cluster_j, axis=2)  # (6, 6) 크기의 거리 배열
                # print('distances shape:', distances.shape)
                # cluster_i의 각 포인트에 대해 cluster_j와의 최소 거리와 그 인덱스를 찾음
                min_dist_for_each_point = np.min(distances, axis=1)  # 각 포인트별 최소 거리 (6개의 요소)
                min_idx_for_each_point = np.argmin(distances, axis=1)  # 각 포인트별 최소 거리의 인덱스 (6개의 요소)
                min_value = np.min(min_dist_for_each_point)
                # Find all indices where the value is within 2 px of the minimum value
                allowed_indices = np.where(min_dist_for_each_point <= min_value + 2)[0]
                votes[allowed_indices] += 1  # 해당 인덱스에 투표

            # votes 배열에서 가장 많이 투표된 인덱스를 찾습니다.
            # most_voted_idx = np.argmax(votes)
            # votes 배열에서 가장 많이 투표된 인덱스들을 찾습니다.
            most_voted_indices = np.flatnonzero(votes == votes.max())

            # 가장 많이 투표된 인덱스들 중 하나를 랜덤으로 선택합니다.
            most_voted_idx = np.random.choice(most_voted_indices)

            # est_tp.append(lattice_keypoints[6*i + most_voted_idx])  # 추정된 TP를 추가
            est_tp.append(lattice_keypoints[num_lattices_accumul[i] + most_voted_idx])  # 추정된 TP를 추가
            est_tp_index.append(most_voted_idx)  # 투표로 결정된 인덱스를 추가

        # est_tp 중 0이 아닌 값의 비율 계산
        est_tp = np.array(est_tp)  # 리스트를 numpy 배열로 변환
        matches = np.all(np.isclose(est_tp, TP_for_debugging, atol=1e-7), axis=1)  # 각 행이 같은지 비교 (허용 오차 1e-7)
        num_matches = np.sum(matches)
        match_ratio = num_matches / len(est_tp)
        print(f"recover TP: {num_matches}")
        print(f"recover FP: { len(est_tp)- num_matches}")
        print(f"est_tp와 keypoints가 같은 비율: {match_ratio}")

        return est_tp, match_ratio

def calculate_closest_lattice2p_only_server(pts_server, pts_lattice, lattice_TP_num, num_lattices_accumul,  num_neighbors):
    '''
    pts_server: 서버와 매칭되는 2D 포인트들 
    pts_lattice: lattice 포인트들 (격자 구조를 따라 배치된 위치 데이터) 
    lattice_TP_num: lattice points의 original keypoints 수
    num_lattices_accumul: lattice 각 cluster가 가지는 lattice points수를 누적
    '''
    
    num_nn_p2p = num_neighbors # used number of neighbors for reconstruction
    lattice_i_2p_lst = []
    
    ## Iterate for all lattice points!
    for i in tqdm(range(lattice_TP_num)):
        cluster_i = pts_lattice[num_lattices_accumul[i] : num_lattices_accumul[i+1]]
    
        # Get closest point-point distances and indices with the number of num_nn_p2p of 2 times
        distances = distance.cdist(pts_server, cluster_i)
        min_distances = distances.min(axis=1)
        closest_server_indices = np.argsort(min_distances)[:num_nn_p2p] ## pts_server와 lattice points간에는 overlap요소가 없어 1: 안해도 됨
        lattice_i_2p_lst.append(closest_server_indices) 
        
    lattice_i_2p_lst = np.array(lattice_i_2p_lst, dtype=np.int32)
    print('lattice_i_2p_lst shape:', lattice_i_2p_lst.shape)
    return lattice_i_2p_lst


def brute_force_attack_split_lattice_and_server(pts_server, pts_lattice, lattice_TP_num, lattice_TP_for_debugging,  num_lattices_accumul, num_neighbors=100):
        
        est_tp_lattice = []
        est_tp_index = []
        lattice_i_2p_lst = calculate_closest_lattice2p_only_server(pts_server, pts_lattice , lattice_TP_num, num_lattices_accumul, num_neighbors)
        
        ## 각 클러스터에 대해 반복
        for i in range(lattice_TP_num):
            ## 클러스터 i의 키포인트 개수
            num_lattice = num_lattices_accumul[i+1] - num_lattices_accumul[i]
            votes = np.zeros(num_lattice)  # 각 클러스터 내에서 num_lattice개의 keypoint에 대한 투표를 저장할 배열
        
            cluster_i = pts_lattice[num_lattices_accumul[i] : num_lattices_accumul[i+1]]
            
            ## 모든 Neighbor server-points에 대해 반복
            for j in lattice_i_2p_lst[i]:
                
                ## Server point
                cluster_j = pts_server[j]
                
                ## 모든 ith lattice points와 server 점간의 거리 계산
                distances = np.linalg.norm(cluster_i[:, np.newaxis] - cluster_j, axis=2) 
                
                ## distances중 최소 거리와 그 인덱스를 찾음
                min_dist_for_each_point = np.min(distances, axis=1)  # 각 포인트별 최소 거리 
                min_idx_for_each_point = np.argmin(distances, axis=1)  # 각 포인트별 최소 거리의 인덱스 
                min_value = np.min(min_dist_for_each_point)
                
                ## Find all indices where the value is within 2 px of the minimum value
                allowed_indices = np.where(min_dist_for_each_point <= min_value + 2)[0]
                votes[allowed_indices] += 1
                
            # votes 배열에서 가장 많이 투표된 인덱스들을 찾습니다.
            most_voted_indices = np.flatnonzero(votes == votes.max())
            # 가장 많이 투표된 인덱스들 중 하나를 랜덤으로 선택합니다.
            most_voted_idx = np.random.choice(most_voted_indices)
            # est_tp.append(pts_lattice[6*i + most_voted_idx])  # 추정된 TP를 추가
            est_tp_lattice.append(pts_lattice[num_lattices_accumul[i] + most_voted_idx])  # 추정된 TP를 추가
            est_tp_index.append(most_voted_idx)  # 투표로 결정된 인덱스를 추가
        
        # est_tp 중 0이 아닌 값의 비율 계산
        est_tp_lattice = np.array(est_tp_lattice)  # 리스트를 numpy 배열로 변환
        matches = np.all(np.isclose(est_tp_lattice, lattice_TP_for_debugging, atol=1e-7), axis=1)  # 각 행이 같은지 비교 (허용 오차 1e-7)
        num_matches = np.sum(matches)
        match_ratio = num_matches / len(est_tp_lattice)
        print(f"recover TP: {num_matches}")
        print(f"recover FP: { len(est_tp_lattice)- num_matches}")
        print(f"est_tp와 keypoints가 같은 비율: {match_ratio}")
        return est_tp_lattice, match_ratio
    
def calculate_closest_lattice2p_only_server_100_per_lattice(pts_server, pts_lattice,lattice_TP_num,lattice_TP_for_debugging, num_lattices_accumul,  num_neighbors):
    
    est_tp_lattice = []
    est_tp_index = []
    num_nn_p2p = num_neighbors # used number of neighbors for reconstruction
    kdtree = cKDTree(pts_server) ## 서버 points만 KDTree 만든다
    
    ## Iterate for all true points!
    for i in tqdm(range(lattice_TP_num)):
         
        cluster_i = pts_lattice[num_lattices_accumul[i] : num_lattices_accumul[i+1]]
        dist_votes = np.zeros(len(cluster_i))
        
        ## 모든 lattice point마다 Neighbor를 찾음
        for idx, (x,y) in enumerate(cluster_i):
            distances, indices = kdtree.query(np.array([x,y]), k=num_nn_p2p)
            assert distances[0] >1e-6, "warning!! -- calculate.py -- distances[0] <=1e-6"
            # dist_votes[idx] = distances[num_nn_p2p-1] ## 최대 거리를 사용
            dist_votes[idx] = np.mean(distances[:num_nn_p2p-1]) ## 평균 거리를 사용
     
        most_voted_indices = np.flatnonzero(dist_votes == dist_votes.min())
        most_voted_idx = np.random.choice(most_voted_indices)
        est_tp_lattice.append(pts_lattice[num_lattices_accumul[i] + most_voted_idx])  # 추정된 TP를 추가
        est_tp_index.append(most_voted_idx)

    est_tp_lattice = np.array(est_tp_lattice)
    matches = np.all(np.isclose(est_tp_lattice, lattice_TP_for_debugging, atol=1e-7), axis=1)  
    num_matches = np.sum(matches)
    match_ratio = num_matches / len(est_tp_lattice)

    print(f"recover TP: {num_matches}")
    print(f"recover FP: { len(est_tp_lattice)- num_matches}")
    print(f"est_tp와 keypoints가 같은 비율: {match_ratio}")
    
    return est_tp_lattice, match_ratio

def solve_instance_bfs(orig_points, obfuscated_points, width, height, num_grids_x, num_grids_y, grid_size, k, inlier_nn_ratio):
    """
    Parameters:
      orig_points: numpy array of shape (2, num_points)
      obfuscated_points: numpy array of shape (2, num_points) -> x,y 좌표가 모두 grid_size보다 작아야 함
      width, height: 전체 영역 크기
      num_grids_x, num_grids_y: 그리드 분할 개수
      k: 각 점에 대해 고려할 최근접 이웃의 수
      inlier_nn_ratio: 올바른 이웃 정보의 비율 (예, 0.8)
      
    Returns:
      recovered_points: numpy array of shape (2, num_points) with recovered coordinates.
    """
    num_points = orig_points.shape[1]
    permut_id = np.random.permutation(num_points)

    # --- 1. k-최근접 이웃 계산 ---
    # KDTree를 사용하여 orig_points의 전치 (num_points x 2)로부터 k+1개의 이웃 검색
    tree = cKDTree(orig_points.T)
    distances, knn = tree.query(orig_points.T, k=k+1)
    # 첫 번째 열(자기 자신)을 제거
    knn = knn[:, 1:]  # knn: (num_points, k)

    # --- 2. 확률적 노이즈 추가 ---
    outlier_nn_ratio = 1 - inlier_nn_ratio
    num_feats = knn.shape[0]  # num_points와 동일
    num_changed_ids = 0
    for i in range(num_feats):
        for j in range(k):
            if np.random.rand() < outlier_nn_ratio:
                knn[i, j] = np.random.randint(num_feats)
                num_changed_ids += 1
    print("Number of changed IDs after adding noise:", num_changed_ids)

    # --- 3. 첫 복원점 고정 ---
    '''
    Random choice of starting point_id
    '''
    # 여기서는 임의로 starting_id를 선택합니다.
    starting_id = np.random.choice(num_points)
    print('starting_id randomly chosen:', starting_id)
    '''
    Starting point_id as middle of image
    '''
    # obfuscated_points의 셀 중앙에 가장 가까운 점을 선택
    center_x, center_y = width / 2, height / 2
    # Create a KDTree for the obfuscated points
    kdtree = cKDTree(orig_points.T)
    # Define the center point
    center_point = np.array([center_x, center_y])
    # Query the KDTree to find the closest point to the center
    _, starting_id = kdtree.query(center_point)
    print('starting_id center closest point:', starting_id)

    # Initialize recovered_points with NaN values   
    recovered_points = np.full((2, num_points), np.nan)
    # Set the starting point to the original point
    recovered_points[:, starting_id] = orig_points[:, starting_id]

    # --- 4. 셀 그리드 생성 ---
    x = []
    y = []
    for i in range(num_grids_x):
        x.append(grid_size * i)
    for i in range(num_grids_y):
        y.append(grid_size * i)    
    
    # grid_x, grid_y: (num_grids_y, num_grids_x) 크기의 행렬 -> 4x6 cell이 5x7 cell이 됨    
    grid_x, grid_y = np.meshgrid(x[:num_grids_x], y[:num_grids_y])

    # --- 5. BFS를 통한 점 복원 ---
    queue = [starting_id]
    queue_position = 0

    while queue_position < len(queue):
        element = queue[queue_position]
        # 각 요소의 k 이웃에 대해
        for i in range(k):
            nn_id = int(knn[element, i])
            if nn_id not in queue: # 방문하지 않은 id만 복원
                # 복원할 이웃 nn_id에 대해,
                # 각 셀의 좌표 (grid_x, grid_y)에 obfuscated_points의 오프셋을 더해 lattice 후보 위치 생성
                XX = (grid_x + obfuscated_points[0, nn_id]).reshape(1, -1)
                YY = (grid_y + obfuscated_points[1, nn_id]).reshape(1, -1)
                nn_pos = np.vstack((XX, YY))  # shape: (2, num_cells)
                
                # Exhaustive search용 KDTree 생성 (각 후보 위치: nn_pos.T, shape: (num_cells, 2))
                tree_nn = cKDTree(nn_pos.T)
                
                # knn 행렬에서 nn_id가 등장하는 행의 인덱스를 찾습니다.
                idx_all = np.where(knn == nn_id)[0]
                unique_indices = np.unique(idx_all)
                
                # recovered_points의 해당 열이 NaN이 아닌 인덱스만 선택
                non_nan_indices = [idx for idx in unique_indices if not np.isnan(recovered_points[0, idx])]
                if len(non_nan_indices) == 0:
                    continue
                
                # 해당 인덱스에 해당하는 복원된 점들을 KDTree에 쿼리 (각 점: 2D)
                # query_points: 이미 이전에 복원된 점들의 좌표 (n,2)
                query_points = recovered_points[:, non_nan_indices].T  # shape: (n,2)
                
                # 각 쿼리 점에 대해 최근접 후보 위치의 인덱스를 구함
                _, idx_nn = tree_nn.query(query_points, k=1)
                
                # 다수결(mode)을 통해 후보 인덱스 결정
                mode_result = mode(idx_nn, axis=None, keepdims=True)
                chosen_idx = mode_result.mode[0]
                
                # nn_id의 복원 좌표를 결정: nn_pos의 열 chosen_idx
                recovered_points[:, nn_id] = nn_pos[:, chosen_idx]
                queue.append(nn_id)
        
        queue_position += 1

    return recovered_points

def solve_instance_bfs_gon(orig_points, obfuscated_points, width, height, num_grids_x, num_grids_y, k, inlier_nn_ratio):
    num_points = orig_points.shape[1]
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(orig_points.T)
    _, knn = nbrs.kneighbors(orig_points.T)

    outlier_nn_ratio = 1.0 - inlier_nn_ratio
    num_feats = knn.shape[0]
    for i in range(num_feats):
        for j in range(k):
            if np.random.rand() < outlier_nn_ratio:
                knn[i, j] = np.random.randint(num_feats)
    
    # --- 3. 첫 복원점 고정 ---
    '''
    Random choice of starting point_id
    '''
    # # 여기서는 임의로 starting_id를 선택합니다.
    # starting_id = np.random.choice(num_points)
    # print('starting_id randomly chosen:', starting_id)
    '''
    Starting point_id as middle of image
    '''
    # obfuscated_points의 셀 중앙에 가장 가까운 점을 선택
    center_x, center_y = width / 2, height / 2
    # Create a KDTree for the obfuscated points
    kdtree = cKDTree(orig_points.T)
    # Define the center point
    center_point = np.array([center_x, center_y])
    # Query the KDTree to find the closest point to the center
    _, starting_id = kdtree.query(center_point)
    print('starting_id center closest point:', starting_id)
    
    recovered_points = np.full((2, num_points), np.nan, dtype=float)
    recovered_points[:, starting_id] = orig_points[:, starting_id]
    
    # --- 4. 셀 그리드 생성 ---
    x = []
    y = []
    for i in range(num_grids_x):
        x.append(grid_size * i)
    for i in range(num_grids_y):
        y.append(grid_size * i)    
    
    # grid_x, grid_y: (num_grids_y, num_grids_x) 크기의 행렬 -> 4x6 cell이 5x7 cell이 됨    
    grid_x, grid_y = np.meshgrid(x[:num_grids_x], y[:num_grids_y])

    # --- 5. BFS를 통한 점 복원 ---
    queue = [starting_id]
    queue_history = [[starting_id]]  # 각 단계의 queue 기록
    queue_position = 0
    
    BFS_depth = 0
    while queue_position < len(queue):
        current_size = len(queue)
        new_added = []
        
        prev_added_nn_id = np.zeros(num_points, dtype=int)  # NN 카운트 추적용 배열
        # print("--------------")
        BFS_depth +=1
        for idx in range(queue_position, current_size):
            element = queue[idx]
            
            for i in range(k):
                nn_id = knn[element, i]
                prev_added_nn_id[nn_id] += 1  # NN 방문 횟수 증가
                
                if nn_id not in queue :
                    # if ((idx==1)and prev_added_nn_id[nn_id] < 2):
                    #     continue
                    # print("BFS_depth: ",BFS_depth,", nn_id:",nn_id,", NNcandidate:",prev_added_nn_id[nn_id])
                    if ((BFS_depth>1)and prev_added_nn_id[nn_id] < 2):
                        continue
                    XX = (grid_x + obfuscated_points[0, nn_id]).ravel()
                    YY = (grid_y + obfuscated_points[1, nn_id]).ravel()
                    nn_pos = np.vstack((XX, YY))
                    
                    tree_nn = cKDTree(nn_pos.T)
                    _, idx_nn = tree_nn.query(recovered_points[:, element], k=1)
                    recovered_points[:, nn_id] = nn_pos[:, idx_nn]
                    queue.append(nn_id)
                    new_added.append(nn_id)
        
        if new_added:
            queue_history.append(new_added.copy())
        queue_position = current_size
    
    visualize_bfs(orig_points, queue_history)
    visualize_recovered(orig_points, recovered_points, queue_history)
    return recovered_points