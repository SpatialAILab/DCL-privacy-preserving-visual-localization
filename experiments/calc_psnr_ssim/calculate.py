import numpy as np
import math
import skimage
import os
import sys
from PIL import Image

curdir_new = os.path.dirname(os.path.abspath('__file__'))
# curdir_new = os.path.dirname(curdir_tmp1)
sys.path.append(curdir_new)
print(curdir_new)
from static import variable

#####################################################################################################################
def calculate_psnr(img1, img2):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mse = np.mean((img1 - img2)**2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(255. / math.sqrt(mse))

def cal_mae(img1, img2):
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    mae = np.mean(np.abs(img1-img2))
    return mae

def cal_psnr_ssim_mae(ori_img_dir, img_dir):
    ori_img = np.array(Image.open(ori_img_dir))
    img = np.array(Image.open(img_dir))
    psnr = calculate_psnr(ori_img, img)
    ssim = skimage.metrics.structural_similarity(ori_img, img, channel_axis=2, data_range=255)
    mae = cal_mae(ori_img, img)
    return psnr, ssim, mae
#####################################################################################################################
#####################################################################################################################
# Set scene
scene = 'stmaryschurch'
center_id = 0

# Load path
ouput_path = os.path.join(curdir_new, 'output', variable.getDatasetName(scene), scene, 'invsfmIMG(rebuttal)')
print(ouput_path)

pseudo_gt_folder = f'PC_{scene}_noest_sp1.0_n0.0_sw0.0_pseudoGT_center{center_id}'
Raycloud_folder = f'PC_{scene}_noest_sp1.0_n0.0_sw0.0_raycloud_center{center_id}'
Raycloud_voxel_folder = f'PC_{scene}_noest_sp1.0_n0.0_sw0.0_raycloud_voxelize_center{center_id}'

pseudo_gt_path = os.path.join(ouput_path, pseudo_gt_folder)
Raycloud_path = os.path.join(ouput_path, Raycloud_folder)
Raycloud_voxel_path = os.path.join(ouput_path, Raycloud_voxel_folder)

# print('pseudo_gt_path:', pseudo_gt_path)
# print('Raycloud_path:', Raycloud_path)
# print('Raycloud_voxel_path:', Raycloud_voxel_path)
#####################################################################################################################
#####################################################################################################################
# Set scene
pseudo_gt_lst = sorted(os.listdir(pseudo_gt_path))
Raycloud_lst = sorted(os.listdir(Raycloud_path))
Raycloud_voxel_lst = os.listdir(Raycloud_voxel_path)


print(f'center {center_id} pseudo_gt_lst:', len(pseudo_gt_lst))
print(f'center {center_id} Raycloud_lst:', len(Raycloud_lst))
print(f'center {center_id} Raycloud_voxel_lst:', len(Raycloud_voxel_lst))

#####################################################################################################################

#####################################################################################################################
results_raycloud = []
results_raycloud_voxel = []

print(os.path.join(pseudo_gt_path, pseudo_gt_lst[0]))

for i in range(len(pseudo_gt_lst)):
    
    psuedo_gt_img = os.path.join(pseudo_gt_path, pseudo_gt_lst[i])
    raycloud_img = os.path.join(Raycloud_path, Raycloud_lst[i])
    Ray_voxel_img = os.path.join(Raycloud_voxel_path, Raycloud_voxel_lst[i])

    results_raycloud.append(cal_psnr_ssim_mae(psuedo_gt_img, raycloud_img))    
    results_raycloud_voxel.append(cal_psnr_ssim_mae(psuedo_gt_img, Ray_voxel_img))    
    
mean_result_raycloud = np.mean(results_raycloud, axis=0)
mean_result_raycloud_voxel = np.mean(results_raycloud_voxel, axis=0)
print('mean_result_raycloud:', mean_result_raycloud)
print('mean_result_raycloud_voxel:', mean_result_raycloud_voxel)
