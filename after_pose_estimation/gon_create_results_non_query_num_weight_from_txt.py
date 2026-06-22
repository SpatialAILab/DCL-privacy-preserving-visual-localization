# file: generate_PC_evaluation.py

import os
import re
CAMBRIDGE_DATASET_LOWER = ["kingscollege","oldhospital", "shopfacade", "stmaryschurch", "greatcourt"]
CAMBRIDGE_DATASET = ["KingsCollege","OldHospital", "ShopFacade", "StMarysChurch", "GreatCourt"]

SEVEN_DATASET = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]

########################################
subdatasets = CAMBRIDGE_DATASET #SEVEN_DATASET CAMBRIDGE_DATASET
QUERY_TYPE = "RayCloud2Dplus" #"PC", "OLC2D", "RayCloud2Dplus"
########################################

if subdatasets == SEVEN_DATASET:
    base_path = "output/7scenes"
elif subdatasets == CAMBRIDGE_DATASET:
    base_path = "output/cambridge"
result_path = os.path.join(base_path, f"{QUERY_TYPE}_evaluation_non_query_num_weight.txt")

total_queries = 0
sum_median_translation_error = 0.0
sum_median_rotation_error = 0.0
valid_scene_count = 0

# 해당 퍼센트 조건들 순서대로
percent_labels = [
    "1cm, 1deg", "2cm, 2deg", "3cm, 3deg",
    "5cm, 5deg", "25cm, 2deg", "50cm, 5deg", "500cm, 10deg"
]
percent_sums = {label: 0.0 for label in percent_labels}

for folder in subdatasets:
    eval_path = os.path.join(base_path, folder, "PoseAccuracy", "refined", f"{QUERY_TYPE}_{folder}_evaluation.txt")

    if not os.path.exists(eval_path):
        continue


    # Evaluation 데이터 파싱
    with open(eval_path, "r") as f:
        content = f.read()

        # Median errors
        med_match = re.search(r"Median errors:\s*([\d.]+)m,\s*([\d.]+)deg", content)
        if not med_match:
            continue
        med_translation = float(med_match.group(1))
        med_rotation = float(med_match.group(2))

        # Percentages
        percent_matches = re.findall(r"([\d.]+)%", content)
        if len(percent_matches) < len(percent_labels):
            continue
        percent_values = [float(p) for p in percent_matches[:len(percent_labels)]]

    # 누적합 (단순합)
    valid_scene_count += 1
    sum_median_translation_error += med_translation
    sum_median_rotation_error += med_rotation
    for label, value in zip(percent_labels, percent_values):
        percent_sums[label] += value

# 평균 계산 (단순 평균)
if valid_scene_count > 0:
    avg_median_translation = sum_median_translation_error / valid_scene_count
    avg_median_rotation = sum_median_rotation_error / valid_scene_count
    avg_percentages = {
        label: percent_sums[label] / valid_scene_count for label in percent_labels
    }

    with open(result_path, "w") as f:
        f.write("Results (non query-weighted average) for all scenes:\n")
        f.write(f"Median errors: {avg_median_translation:.3f}m, {avg_median_rotation:.3f}deg\n\n")
        f.write("Percentage of test images localized within:\n")
        for label in percent_labels:
            f.write(f"\t{label} : {avg_percentages[label]:.2f}%\n")

    print(f"[✓] {QUERY_TYPE}_evaluation_non_query_num_weight.txt saved to: {result_path}")
else:
    print("[x] No valid data found to process.")

