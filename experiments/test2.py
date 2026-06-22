
import os
cur_dir = os.path.abspath(os.path.dirname(__file__))
print("Current file absolute path:", cur_dir)

txt_path = os.path.join(cur_dir, 'query_imgs.txt')
with open(txt_path, 'r') as file:
    lines = file.read().splitlines()

# 중복된 항목 찾기
duplicates = set([x for x in lines if lines.count(x) > 1])

if duplicates:
    print("중복된 항목:", duplicates)
else:
    print("중복된 항목이 없습니다.")


output_dir = os.path.join(cur_dir, '../output', '7scenes', 'pumpkin', 'invsfmIMG', 'Fullfeat_pumpkin_OPT_sp1.0_n0.0_sw0')
output_files = set(os.listdir(output_dir))

missing_files = [file for file in lines if file not in output_files]

if missing_files:
    print("누락된 파일 목록:", missing_files)
    print('len missing_files:', len(missing_files))
else:
    print("누락된 파일이 없습니다.")
