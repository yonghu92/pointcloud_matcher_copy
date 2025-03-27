import torch
from typing import Optional, Tuple, Union

import numpy as np
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
import pytensor.tensor as pt


# PyTensor version of chamfer loss (for use within PyMC)
def pytensor_chamfer_loss(
    scene_pc,
    piece_pc,
    batch_reduction: Optional[str] = "mean",
    point_reduction: Optional[str] = "mean",
    norm: int = 2,
    single_directional: bool = False,
):
    """
    Calculate the Chamfer distance between two point clouds using PyTensor.

    Parameters:
    -----------
    scene_pc : pytensor.tensor
        The target point cloud, shape (n, 3)
    piece_pc : pytensor.tensor
        The source point cloud to be transformed, shape (m, 3)

    Returns:
    --------
    pytensor.tensor
        The mean minimum distance from piece_pc to scene_pc
    """
    # Calculate distances from each point in piece_pc to all points in scene_pc
    squared_dists = pt.sum(
        (piece_pc.reshape((-1, 1, 3)) - scene_pc.reshape((1, -1, 3))) ** 2, axis=2
    )

    # Find minimum distance for each point in piece_pc
    min_dists = pt.sqrt(pt.min(squared_dists, axis=1))

    if single_directional == False:
        return pt.mean(min_dists) + pytensor_chamfer_loss(
            piece_pc, scene_pc, batch_reduction, point_reduction, norm, single_directional=True
        )

    # Return mean distance
    return pt.mean(min_dists)
