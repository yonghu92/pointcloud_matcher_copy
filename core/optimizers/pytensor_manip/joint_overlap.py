import pytensor.tensor as pt
import numpy as np
import pymc as pm

from typing import Optional, Tuple, Union
from core.optimizers.pytensor_manip.chamfer_distance import pytensor_chamfer_loss


def pytensor_joint_overlap_loss(pcd_array: list, chamfer_reduction="mean", decay_factor=0.5):
    N = len(pcd_array)
    loss_overlap = []

    for i in range(N):
        current_pcd = pcd_array[i]  # Shape (P, D)
        other_pcds = [pcd_array[j] for j in range(N) if j != i]  # Avoids concatenation overhead

        # Compute Chamfer distance iteratively
        chamfer_dist_sum = pytensor_chamfer_loss(
            current_pcd,
            pt.concatenate(other_pcds),
            single_directional=True,
            point_reduction=chamfer_reduction,
        )
        # Apply atan transformation
        loss_overlap.append(pt.arctan(1.0 / (chamfer_dist_sum * decay_factor)))

    return pt.stack(loss_overlap)
