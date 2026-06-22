import numpy as np
import itertools

def find_smallest_angle_lines(lines, baseline):
    
    angles = []
    
    # Calculate angles for all lines
    for line in lines:
        cos_angle = np.dot(line, baseline) / (np.linalg.norm(line) * np.linalg.norm(baseline))
        # 부동소수점 연산 때문에 cos_angle이 1보다 약간 크게 계산될 수 있음. 이를 수정.
        cos_angle = min(1.0, max(cos_angle, -1.0))
        angle = np.arccos(cos_angle)
        angles.append(angle)
        
    # Find minimum angle
    min_angle = min(angles)
    
    # Find minimum indice (including if multi lines are minimum...)
    min_angle_indices = [i for i, angle in enumerate(angles) if angle == min_angle]
    
    # Find indices of mininum anlges
    return min_angle_indices


def find_smallest_angle_lines_multi(lines, threshold_ratio, center_pts, pts_to_center_indices):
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
        center1_idx = np.where(center_pts == center1)[0][0]
        center2_idx = np.where(center_pts == center2)[0][0]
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
    print('total lines shape:', lines.shape)
    print('rejected_indices_total shape:', rejected_indices_total.shape)
    print('#'*50)
    
    # Set
    rejection[rejected_indices_total] = 1
    
    return rejection
    