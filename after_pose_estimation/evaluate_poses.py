import argparse
from pathlib import Path
import numpy as np
import logging

# raycloud 폴더의 read_write_model.py에서 필요한 함수들을 가져옵니다.
from utils.colmap.read_write_model import read_images_binary, read_images_text, qvec2rotmat

# 로거 설정
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def evaluate(model_path, results_path, gt_list_file):
    """
    예측된 포즈와 Ground Truth 포즈를 비교하여 에러를 계산하고 출력합니다.

    Args:
        model_path (Path): GT 포즈와 이미지 정보가 담긴 COLMAP 모델 폴더 경로.
        results_path (Path): 포즈 추정 결과 txt 파일 경로.
        gt_list_file (Path): 평가할 이미지 목록이 담긴 txt 파일 경로.
    """
    # 1. 예측 포즈 로드
    predictions = {}
    with open(results_path, "r") as f:
        for data in f.read().rstrip().split("\n"):
            if not data:
                continue
            data = data.split()
            name = data[0]
            # 7scenes 데이터셋의 경우 GT와 이름 형식을 맞추기 위해 경로를 재구성
            if 'seq-' in name:
                 # 예: seq-01/frame-000000.color.png -> seq-01/frame-000000.color.png
                 pass
            else: # aachen
                 pass

            q, t = np.split(np.array(data[1:], float), [4])
            predictions[name] = (qvec2rotmat(q), t)

    # 2. GT 포즈 로드 (COLMAP 모델에서)
    try:
        images_gt = read_images_binary(model_path / "images.bin")
    except FileNotFoundError:
        logger.error(f"images.bin 파일을 찾을 수 없습니다: {model_path / 'images.bin'}")
        return

    name_to_gt_image = {image.name: image for image in images_gt.values()}

    # 3. 평가할 이미지 목록 로드
    with open(gt_list_file, "r") as f:
        test_names = f.read().rstrip().split("\n")

    # 4. 에러 계산
    errors_t = []
    errors_R = []
    for name in test_names:
        if name not in predictions:
            e_t = np.inf
            e_R = 180.0
        else:
            if name not in name_to_gt_image:
                logger.warning(f"GT 포즈를 찾을 수 없는 이미지: {name}")
                continue

            image_gt = name_to_gt_image[name]
            R_gt, t_gt = image_gt.qvec2rotmat(), image_gt.tvec
            R_pred, t_pred = predictions[name]

            # Translation error 계산
            e_t = np.linalg.norm(-R_gt.T @ t_gt + R_pred.T @ t_pred)

            # Rotation error 계산
            cos = np.clip((np.trace(R_gt.T @ R_pred) - 1) / 2, -1.0, 1.0)
            e_R = np.rad2deg(np.abs(np.arccos(cos)))

        errors_t.append(e_t)
        errors_R.append(e_R)

    errors_t = np.array(errors_t)
    errors_R = np.array(errors_R)

    # 5. 결과 출력
    med_t = np.median(errors_t)
    med_R = np.median(errors_R)
    out = f"Results for file {results_path.name}:"
    out += f"\nMedian errors: {med_t:.3f}m, {med_R:.3f}deg"

    out += "\nPercentage of test images localized within:"
    threshs_t = [0.01, 0.02, 0.03, 0.05, 0.25, 0.5, 5.0]
    threshs_R = [1.0, 2.0, 3.0, 5.0, 2.0, 5.0, 10.0]
    for th_t, th_R in zip(threshs_t, threshs_R):
        ratio = np.mean((errors_t < th_t) & (errors_R < th_R))
        out += f"\n\t{th_t*100:.0f}cm, {th_R:.0f}deg : {ratio*100:.2f}%"
    logger.info(out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('output/7scenes/pumpkin/PoseAccuracy/refined/PC_pumpkin_poses.txt'),
                        help='Path to the localization results .txt file')
    parser.add_argument('--gt_dir', type=Path, default=Path('/home/goni/Desktop/gon_local_pixloc_dataset/7scenes_reference_models/7scenes_reference_models/pumpkin/old_gt_refined'),
                        help='Path to the directory with GT poses') #sfm_gt  old_gt_triangulated  old_gt_test_refined old_gt_refined
    args = parser.parse_args()

    # 7scenes 데이터셋의 GT 목록 파일은 'list_test.txt' 입니다.
    # (필요시 다른 데이터셋의 목록 파일 이름으로 변경 가능)
    gt_poses_file = args.gt_dir / 'list_test.txt'
    if not gt_poses_file.exists():
        raise FileNotFoundError(f"GT pose list file not found at {gt_poses_file}")

    print(f"Evaluating {args.results.name}...")
    evaluate(args.gt_dir, args.results, gt_poses_file)