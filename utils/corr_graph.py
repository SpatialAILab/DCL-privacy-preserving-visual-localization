from collections import defaultdict
from typing import List, Tuple, Dict

# Correspondence class represents a 2D point correspondence between two images
# It stores the image_id and the index of the 2D point in that image
class Correspondence:
    def __init__(self, image_id: int, point2D_idx: int):
        self.image_id = image_id
        self.point2D_idx = point2D_idx

class CorrespondenceGraph:
    def __init__(self):
        # Store correspondences per image
        self.images = defaultdict(lambda: defaultdict(list))
        # Store number of correspondences between pairs of images
        self.image_pairs = defaultdict(int)

    def add_image(self, image_id: int, num_points2D: int):
        """ Add a new image to the correspondence graph """
        if image_id not in self.images:
            self.images[image_id] = defaultdict(list)

    def add_correspondences(self, image_id1: int, image_id2: int, matches: List[Tuple[int, int]]):
        """ Add correspondences between two images """
        for match in matches:
            point2D_idx1, point2D_idx2 = match
            self.images[image_id1][point2D_idx1].append(Correspondence(image_id2, point2D_idx2))
            self.images[image_id2][point2D_idx2].append(Correspondence(image_id1, point2D_idx1))
            self.image_pairs[(image_id1, image_id2)] += 1 ## (image_id1, image_id2)간의 대응관계가 늘어날 때마다 증가시킴

    def find_correspondences_between_images(self, image_id1: int, image_id2: int) -> List[Tuple[int, int]]:
        """ Find all correspondences between two images """
        matches = []
        if (image_id1, image_id2) not in self.image_pairs:
            return matches
        for point2D_idx1, corrs in self.images[image_id1].items():
            for corr in corrs:
                if corr.image_id == image_id2:
                    matches.append((point2D_idx1, corr.point2D_idx))
        return matches

    def find_most_correspondences_for_query(self, max_ref_id, query_id: int) -> Tuple[int, int]:
        """ Find the ref_id (image_id1) with the highest number of correspondences to the query_id (image_id2) 
        -> find_most_correspondences_for_query 함수는 특정 쿼리 이미지(query_id)에 대해 가장 많은 대응 관계를 가진 참조 이미지(ref_id)를 찾는 기능을 합니다.
        """
        max_matches = 0
        ref_id_with_max_matches = -1

        # Filter image_pairs to find pairs where image_id2 is the query_id
        for (image_id1, image_id2), match_count in self.image_pairs.items():
            if image_id1 <= max_ref_id:
                if image_id2 == query_id:
                    if match_count > max_matches:
                        max_matches = match_count
                        ref_id_with_max_matches = image_id1

        return ref_id_with_max_matches, max_matches
    
    
    def find_most_2_correspondences_for_query(self, max_ref_id, query_id: int) -> Tuple[int, int, int, int]:
        """ 
        Find the ref_id with the highest and second-highest number of correspondences to the query_id.
        Returns:
            ref_id_with_max_matches: ref_id with the highest match count
            max_matches: highest match count
            ref_id_second: ref_id with the second-highest match count
            second_max_matches: second-highest match count
        """
        max_matches = 0
        second_max_matches = 0
        ref_id_with_max_matches = -1
        ref_id_second = -1

        # Iterate over image_pairs to find pairs where image_id2 is the query_id
        for (image_id1, image_id2), match_count in self.image_pairs.items():
            if image_id1 <= max_ref_id:
                if image_id2 == query_id:
                    # Update max and second max matches
                    if match_count > max_matches:
                        second_max_matches = max_matches
                        ref_id_second = ref_id_with_max_matches

                        max_matches = match_count
                        ref_id_with_max_matches = image_id1
                    elif match_count > second_max_matches:
                        second_max_matches = match_count
                        ref_id_second = image_id1

        return ref_id_with_max_matches, max_matches, ref_id_second, second_max_matches    
                
def pair_id_to_image_pair(pair_id: int, kMaxNumImages: int) -> tuple:
    '''
    Colmap에서 읽어옴
    Id1 -> reference
    Id2 -> query
    '''
    image_id2 = pair_id % kMaxNumImages
    image_id1 = (pair_id - image_id2) // kMaxNumImages

    # Assertions for bounds checking (equivalent to CHECK_GE and CHECK_LT)
    assert image_id1 >= 0, "image_id1 must be non-negative"
    assert image_id2 >= 0, "image_id2 must be non-negative"
    assert image_id1 < kMaxNumImages, "image_id1 must be less than kMaxNumImages"
    assert image_id2 < kMaxNumImages, "image_id2 must be less than kMaxNumImages"

    return image_id1, image_id2