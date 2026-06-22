import numpy as np
import open3d as o3d
def id_ind_connect(pair_ind,ids):
    '''
    @pair_ind: For ULC, raycloud -> np.arange(num_pt)
    '''    
    ind_to_id=[]
    id_to_ind=[]
    for pind in pair_ind:
        ind_to_id_tmp = {}
        id_to_ind_tmp = {}
        for j,pt_id in enumerate(ids[pind]):
            ind_to_id_tmp[j] = pt_id
            id_to_ind_tmp[pt_id] = j
        ind_to_id.append(ind_to_id_tmp)
        id_to_ind.append(id_to_ind_tmp)
        
    return ind_to_id, id_to_ind