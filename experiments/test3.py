import numpy as np

sum_dist = np.array([2, 3, 1, 1, 5])

best_lattice_point = np.flatnonzero(sum_dist == sum_dist.min())

## Select one of true indices
print(sum_dist == sum_dist.min())
print(best_lattice_point)
best_idx = np.random.choice(best_lattice_point)
print(best_idx)