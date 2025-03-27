import torch
import numpy as np
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
import pytensor.tensor as pt


# PyTensor rotation matrices
def pytensor_rotation_matrix_x(angle):
    """Create a rotation matrix for rotation around x-axis."""
    zeros = pt.zeros_like(angle)
    ones = pt.ones_like(angle)
    cos_a = pt.cos(angle)
    sin_a = pt.sin(angle)
    return pt.stack(
        [
            pt.stack([ones, zeros, zeros]),
            pt.stack([zeros, cos_a, -sin_a]),
            pt.stack([zeros, sin_a, cos_a]),
        ]
    ).dimshuffle(1, 0)


def pytensor_rotation_matrix_y(angle):
    """Create a rotation matrix for rotation around y-axis."""
    zeros = pt.zeros_like(angle)
    ones = pt.ones_like(angle)
    cos_a = pt.cos(angle)
    sin_a = pt.sin(angle)
    return pt.stack(
        [
            pt.stack([cos_a, zeros, sin_a]),
            pt.stack([zeros, ones, zeros]),
            pt.stack([-sin_a, zeros, cos_a]),
        ]
    ).dimshuffle(1, 0)


def pytensor_rotation_matrix_z(angle):
    """Create a rotation matrix for rotation around z-axis."""
    zeros = pt.zeros_like(angle)
    ones = pt.ones_like(angle)
    cos_a = pt.cos(angle)
    sin_a = pt.sin(angle)
    return pt.stack(
        [
            pt.stack([cos_a, -sin_a, zeros]),
            pt.stack([sin_a, cos_a, zeros]),
            pt.stack([zeros, zeros, ones]),
        ]
    ).dimshuffle(1, 0)


def pytensor_transform_pc(pc_input, tx, ty, tz, rx, ry, rz):
    """Transform a point cloud with PyTensor operations."""
    # Create translation vector
    translation = pt.stack([tx, ty, tz])

    # Create rotation matrices
    Rx = pytensor_rotation_matrix_x(rx)
    Ry = pytensor_rotation_matrix_y(ry)
    Rz = pytensor_rotation_matrix_z(rz)

    # Combine rotation matrices
    R = pt.dot(pt.dot(Rx, Ry), Rz)

    # Apply transformation
    centered_pc = pc_input - pt.mean(pc_input, axis=0)
    rotated_pc = pt.dot(centered_pc, R)
    transformed_pc = rotated_pc + translation

    return transformed_pc
