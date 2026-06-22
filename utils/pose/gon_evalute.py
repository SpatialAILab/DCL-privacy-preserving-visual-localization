import numpy as np
import logging
from pathlib import Path
from utils.colmap.read_write_model import read_images_text, qvec2rotmat, read_images_binary

# 로거 설정 (hloc의 logger와 유사하게)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate(gt_dir, results_path, gt_poses_file, eval_output_path):
    """
    예측된 포즈와 Ground Truth 포즈를 비교하여 에러를 계산하고 출력 및 저장합니다.

    Args:
        gt_dir (Path): Ground Truth 모델 폴더 경로 (images.txt 포함).
        results_path (Path): 포즈 추정 결과 파일 경로 (*_poses.txt).
        gt_poses_file (Path): 평가할 쿼리 이미지 목록 파일 (list_test.txt 등).
        eval_output_path (Path): 평가 결과를 저장할 .txt 파일 경로.
    """
    # 예측 포즈 로드
    predictions = {}
    with open(results_path, "r") as f:
        for data in f.read().rstrip().split("\n"):
            if not data:
                continue
            data = data.split()
            name = data[0]
            q, t = np.split(np.array(data[1:], float), [4])
            predictions[name] = (qvec2rotmat(q), t)

    # GT 모델의 images.txt 로드
    images_gt = read_images_binary(gt_dir / "images.bin") #for 7scenes
    # images_gt = read_images_text(gt_dir / "images.txt") #for cambridge
    name2id_gt = {image.name: i for i, image in images_gt.items()}

    # 평가할 테스트 이미지 목록 로드
    with open(gt_poses_file, "r") as f:
        test_names = [line.split(' ')[0] for line in f.read().rstrip().split("\n") if line]

    errors_t = []
    errors_R = []
    for name in test_names:
        if name not in predictions:
            e_t = np.inf
            e_R = 180.0
        else:
            if name not in name2id_gt:
                print(f"Warning: Query {name} not found in the GT model. Skipping.")
                continue

            image_gt = images_gt[name2id_gt[name]]
            R_gt, t_gt = image_gt.qvec2rotmat(), image_gt.tvec
            R_pred, t_pred = predictions[name]

            # 에러 계산
            e_t = np.linalg.norm(-R_gt.T @ t_gt + R_pred.T @ t_pred, axis=0)
            cos = np.clip((np.trace(np.dot(R_gt.T, R_pred)) - 1) / 2, -1.0, 1.0)
            e_R = np.rad2deg(np.abs(np.arccos(cos)))

        errors_t.append(e_t)
        errors_R.append(e_R)

    errors_t = np.array(errors_t)
    errors_R = np.array(errors_R)

    if not errors_t.size:
        logger.warning("Could not evaluate any poses.")
        return

    med_t = np.median(errors_t)
    med_R = np.median(errors_R)
    
    # 결과를 문자열로 생성
    out = f"Results for file {results_path.name}:\n"
    out += f"Median errors: {med_t:.3f}m, {med_R:.3f}deg\n"
    out += "\nPercentage of test images localized within:\n"
    
    threshs_t = [0.01, 0.02, 0.03, 0.05, 0.25, 0.5, 5.0]
    threshs_R = [1.0, 2.0, 3.0, 5.0, 2.0, 5.0, 10.0]
    for th_t, th_R in zip(threshs_t, threshs_R):
        ratio = np.mean((errors_t < th_t) & (errors_R < th_R))
        out += f"\t{th_t*100:.0f}cm, {th_R:.0f}deg : {ratio*100:.2f}%\n"
        
    logger.info(out)
    
    # 결과를 파일에 저장
    with open(eval_output_path, "w") as f:
        f.write(out)
    logger.info(f"Evaluation results saved to {eval_output_path}")