import os
import argparse
import ast
import sys
import numpy as np

from domain.pointcloud import PointCloud

from domain.olc2d import OLC2D

from domain.raycloud2Dplus import RayCloud2Dplus ## this is DCL 

from static import variable

import utils.colmap.read_write_model as read_model
from utils.pose.gon_evalute import evaluate
from pathlib import Path

cur_dir = os.path.abspath(os.path.dirname(__file__))

def str2bool(v):
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def arg_as_list(s):
    v = ast.literal_eval(s)
    if type(v) is not list:
        raise argparse.ArgumentTypeError("Argument \"%s\ is not a list" % (s))
    return v

def parseArgument(): 
    parser = argparse.ArgumentParser(description='Process Colmap Localization & Recover Images.')
    ## Alpha: chess, office, kingscollege, ["shopfacade", "oldhospital"]
    ## Golf: redkitchen, pumpkin, [stairs, heads], fire
    ## Echo: stmaryschurch, trinitygreatcourt, Energy[:7], Energy[7:]
    parser.add_argument('-d', '--dataset', type=arg_as_list,
                    help='Colmap dataset to run localization test. [gerrard_hall, graham_hall, person_hall, south_building]',
                    default=variable.SEVEN_DATASET) ## INTERNET_DATASET = ["Aachen","chess", "KingsCollege"] variable.SEVEN_DATASET
    # This code currently supports localization only.
    # Do NOT set recover, invsfm, or other inversion-related options to True.
    # Inversion support will be available soon.
    parser.add_argument('-e','--estimate', type = str2bool, default = True, help = 'estimate camera pose')
    parser.add_argument('-r','--recover', type = str2bool, default = False, help = 'recover images')
    parser.add_argument('-t','--test', type = str2bool, default = False, help = 'check the line, index consistency')
    parser.add_argument('-o','--onlyinv',type=str2bool,default= False, help = 'implement an inversion process only')
    parser.add_argument('-i','--invsfm', type = str2bool, default = False, help = 'reconstruct the images from point cloud')
    parser.add_argument('-g','--gpus',type=str,default='cuda:0',help='Choose among cpu, cuda:0~4')
    parser.add_argument('-v','--voxelsize',type=float,default='0.5',help='voxel size of ray cloud in meter')

    args = parser.parse_args()

    print("***********************************************")
    print("Running Localization with Colmap Dataset: ", args.dataset)
    print()

    return args.dataset, args.estimate, args.recover, args.invsfm, args.test, args.onlyinv, args.gpus
    # return args.dataset, args.estimate, args.recover, args.invsfm, args.test, args.onlyinv, args.gpus, args.voxelsize

def main():
    # dataset, estimate_pose, recover_pts, recon_img, test, onlyinv, device = parseArgument()
    datasets, estimate_pose, recover_pts, recon_img, test, onlyinv, device  = parseArgument()

    for dataset in datasets:
        print('Dataset:', dataset)
        variable.raise_errors(dataset)
        variable.CUDA = device

        instances = []
        for inst in variable.LINE_TYPE:
            ## 3D case
            if inst.lower() == "pc":
                instances.append(PointCloud(cur_dir, dataset))

            elif inst.lower() == "olc2d":
                instances.append(OLC2D(cur_dir, dataset))

            elif inst.lower() == "raycloud2dplus":
                instances.append(RayCloud2Dplus(cur_dir, dataset))

            else:
                raise Exception("Map type not supported", inst)

        if not onlyinv:
            for inst in instances:
                inst.makeLineCloud()

                # Sparsity only: noise level = 0
                # Noise only: sparisty level = 1
                # Sparsity & Noise: set any float to sparsity & noise level
                for sparsity_level in variable.SPARSITY_LEVEL:
                    inst.maskSparsity(sparsity_level)

                    ## For 2D experiments, load features from DB
                    if inst.map_type in ['Fullfeat','OLC2D', 'RayCloud2D', 'RayCloud2Dplus', 'FullfeatOri', 'FullfeatOriGon']:
                        inst.loadFeatures()

                    # Note that NOISE_LEVEL should have at least one value for this to run
                    # To turn off noise effect, erase other intensity levels, keeping only zero.
                    for noise_level in variable.NOISE_LEVEL:
                        if estimate_pose:
                            error_log = []                            

                            ### Only required for p2ori
                            if inst.map_type in ['LatticeOri', 'FullfeatOri', 'FullfeatOriGon', ]:
                                print('Initialize correspondence graph!')
                                inst.initializeCorrespondenceGraph()
                                print('Estimate normal vector of point cloud')
                                inst.initialize3DNormalVectors()

                            total_num_2d_pts = [] ## Only for getting number of 2D points
                            total_num_corrs = [] ## Only for getting number of correspondences

                            for qname in inst.queryNames:
                                try:
                                    if inst.map_type in ['PC']:
                                        inst.matchCorrespondences(qname)
                                    else:                                              
                                        inst.matchCorrespondences(qname, sparsity_level)
                                    inst.addNoise(noise_level)
                                    inst.estimatePose(qname)
                                except (ValueError, AttributeError, IndexError, RuntimeError) as e:
                                    # --- Record the query name and error message when an exception occurs ---
                                    error_info = {
                                        "qname": qname,
                                        "error_type": type(e).__name__,
                                        "error_message": str(e)
                                    }
                                    error_log.append(error_info)
                                    print(f"ERROR processing {qname}: {type(e).__name__} - {e}")
                                    pass # Continue with the next query
                            inst.savePose(sparsity_level, noise_level)
                            
                            # --- Save the error log file ---
                            if error_log:
                                log_path = Path(inst.output_path) / "PoseAccuracy"
                                # Add a subdirectory depending on whether refinement is enabled
                                if variable.REFINE_OPTION:
                                    log_path = log_path / "refined"
                                else:
                                    log_path = log_path / "notrefined"
                                
                                os.makedirs(log_path, exist_ok=True)
                                log_file_path = log_path / f"{inst.map_type}_{inst.dataset}_error_log.txt"
                                ###('output/cambridge/KingsCollege/PoseAccuracy/refined/OLC2D_KingsCollege_error_log.txt')

                                with open(log_file_path, "w") as f:
                                    f.write(f"Total errors: {len(error_log)}\n")
                                    f.write("="*40 + "\n")
                                    for error in error_log:
                                        f.write(f"Query Name: {error['qname']}\n")
                                        f.write(f"Error Type: {error['error_type']}\n")
                                        f.write(f"Message: {error['error_message']}\n")
                                        f.write("-" * 40 + "\n")
                                print(f"Error log saved to {log_file_path}")

                            # --- Evaluation stage ---
                            dataset_name = variable.getDatasetName(dataset)
                            if dataset_name == 'aachen':
                                print("Aachen dataset has no public GT for local evaluation. Skipping.")
                            else:
                                print(f"Evaluating results for {dataset}...")
                                # Build the result file path
                                if variable.REFINE_OPTION:
                                    results_subdir = "refined"
                                else:
                                    results_subdir = "notrefined"                                
                                results_dir = Path(inst.output_path) / "PoseAccuracy" / results_subdir
                                results_path = results_dir / f"{inst.map_type}_{inst.dataset}_poses.txt"

                                # set output path
                                eval_output_path = results_dir / f"{inst.map_type}_{inst.dataset}_evaluation.txt"

                                # set GT path
                                if dataset_name == '7scenes':
                                    gt_dir = Path(cur_dir, variable.DATASET_MOUNT,'../datasets', dataset_name,"7scenes_sfm_triangulated", inst.dataset, "sfm_gt")
                                    gt_poses_file = gt_dir / 'list_test.txt'
                                elif dataset_name == '12scenes':
                                    gt_dir = Path(cur_dir, variable.DATASET_MOUNT,'../datasets', dataset_name,"12scenes_sfm_triangulated", inst.dataset, "sfm_gt")
                                    gt_poses_file = gt_dir / 'list_test.txt'                                    
                                elif dataset_name == 'cambridge':
                                    # GT path for the Cambridge dataset
                                    gt_dir = Path(cur_dir, variable.DATASET_MOUNT, dataset_name, inst.dataset,"gt","empty_all")
                                    gt_poses_file = gt_dir / 'list_query.txt'
                                else:
                                    gt_dir = None

                                if gt_dir and results_path.exists() and gt_poses_file.exists():
                                    # Pass the output path to the evaluate function
                                    evaluate(gt_dir, results_path, gt_poses_file, eval_output_path)
                                else:
                                    print(f"Result or GT file not found for {dataset}. Skipping evaluation.")
                                    print(f" - Searched for results at: {results_path}")

                            
                            # Compute statistics and save the file only when total_num_corrs is not empty
                            if total_num_corrs:
                                print('#'*50)
                                print('Save number of 2D points')
                                save_err_folder = os.path.join(inst.output_path, 'NumQueryPoints')
                                os.makedirs(save_err_folder, exist_ok=True)
                                save_file_name = f"{inst.map_type}_numPts2D.txt"
                                save_fp = os.path.join(save_err_folder, save_file_name)
                                total_num_2d_pts = np.array(total_num_2d_pts)
                                total_num_corrs = np.array(total_num_corrs)
                                with open(save_fp, 'w', encoding='UTF-8') as f:
                                    f.write('MEAN TOTAL 2D POINTS: '+str(np.mean(total_num_2d_pts)) + 'MEAN TOTAL CORRESPONDENCES: ' + str(np.mean(total_num_corrs)) + '\n')
                                    f.write('MEADIAN TOTAL 2D POINTS: '+str(np.median(total_num_2d_pts)) + 'MEADIAN TOTAL CORRESPONDENCES: ' + str(np.median(total_num_corrs)) + '\n')
                                    f.write('NUM QUERY IMAGE: '+str(len(inst.queryNames)) + '\n')
                                    for i in range(len(total_num_2d_pts)):
                                        f.write(str(total_num_2d_pts[i]) + ' ' + str(total_num_corrs[i]) + '\n')
                                f.close()                            
                            
                        if recover_pts:
                            for esttype in variable.ESTIMATOR:
                                if inst.map_type in ['Fullfeat', 'OLC2D', 'RayCloud2D', 'RayCloud2Dplus', 'FullfeatOri', 'FullfeatOriGon']:
                                    print('Recover 2D points!')
                                    inst.recoverFeatures(inst.queryNames, esttype, sparsity_level, noise_level)

                                    if recon_img:
                                        print('#' * 50)
                                        print(f'{inst.map_type} - Recover Images from recovered 2D keypoints!')
                                        for sw in variable.SWAP_RATIO:
                                            recon_info = [sparsity_level, noise_level, esttype, sw, dataset]
                                            inst.reconFeaturetoImg(device, recon_info)

                                else:
                                    print('Recover 3D points!')
                                    inst.recoverPts(esttype, sparsity_level, noise_level)

                        if test:
                            for esttype in variable.ESTIMATOR:
                                inst.test(recover_pts,esttype)

        if onlyinv or recon_img:

            # Skip for 2D case
            if not onlyinv:
                if inst.map_type in ['Fullfeat', 'OLC2D', 'RayCloud2D', 'RayCloud2Dplus', 'FullfeatOri']:
                    continue

            for inst in instances:
                for sp in variable.SPARSITY_LEVEL:
                    for n in variable.NOISE_LEVEL:
                        for est in variable.ESTIMATOR:
                            for sw in variable.SWAP_RATIO:
                                if inst.map_type=='PC':
                                    est = 'noest'
                                inst.append_filenames(sp,n,est,sw)
                inst.checkexists()

                if inst.map_type in ['PPL', 'PPLplus']:
                    for esttype in variable.ESTIMATOR:
                        if esttype == 'OPT':
                            if onlyinv:
                                print('Should do -recover True!')
                                exit(0)
                            inst.reconImg2(device)
                        else:
                            inst.reconImg(device)
                else:
                    inst.reconImg(device)

# Sample Command
# python main.py -d gerrard_hall -e true -r false -t false
if __name__ == "__main__":
    main()
