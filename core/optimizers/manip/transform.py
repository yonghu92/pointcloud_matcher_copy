import torch

from pytorch3d.transforms import Rotate, Translate, Scale, RotateAxisAngle


def old__transform_pc(
    pc, params, sz=1, fix_rotation_only_on_z=False, regress_only_rotation=False, device="cpu"
):
    # Extract parameters
    tx, ty, tz, rx, ry, rz = params
    # print(params)
    # Create transformation matrices
    # mean_pc = torch.mean(pc, 0)
    # mtx, mty, mtz = mean_pc

    mtx, mty, mtz = None, None, None

    if regress_only_rotation:
        mtx = tx.detach()
        mty = ty.detach()
        mtz = tz.detach()

    transf = (
        (
            (
                RotateAxisAngle(rz, axis="Z", degrees=False)
                .rotate_axis_angle(ry, axis="Y", degrees=False)
                .rotate_axis_angle(rx, axis="X", degrees=False)
                .translate(tx, ty, tz)
                .scale(sz, sz, sz)
            )
            if not fix_rotation_only_on_z
            else RotateAxisAngle(ry, axis="Y", degrees=False)
            .translate(tx, ty, tz)
            .scale(sz, sz, sz)
        )
        if not regress_only_rotation
        else (
            RotateAxisAngle(ry, axis="Y", degrees=False).translate(mtx, mty, mtz).scale(sz, sz, sz)
        )
    )

    # Apply transformations
    transformed_verts = transf.transform_points(pc).to(device)
    return transformed_verts


import torch

import torch


def transform_pc(pc, params, sz=1, fix_rotation_only_on_z=False, regress_only_rotation=False):
    # Extract parameters (assumed to require gradients)
    tx, ty, tz, rx, ry, rz = params

    # Translation vector (this keeps the gradients)
    translation = torch.stack([tx, ty, tz]).to(pc.device)

    # Helper function to ensure scalars are tensors
    def t(value):
        return torch.tensor(value, dtype=torch.float32, device=pc.device)

    # Rotation matrices with correct tensor handling
    def rotation_matrix_x(angle):
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        return torch.stack(
            [
                torch.stack([t(1), t(0), t(0)]),
                torch.stack([t(0), cos_a, -sin_a]),
                torch.stack([t(0), sin_a, cos_a]),
            ]
        ).to(pc.device)

    def rotation_matrix_y(angle):
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        return torch.stack(
            [
                torch.stack([cos_a, t(0), sin_a]),
                torch.stack([t(0), t(1), t(0)]),
                torch.stack([-sin_a, t(0), cos_a]),
            ]
        ).to(pc.device)

    def rotation_matrix_z(angle):
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        return torch.stack(
            [
                torch.stack([cos_a, -sin_a, t(0)]),
                torch.stack([sin_a, cos_a, t(0)]),
                torch.stack([t(0), t(0), t(1)]),
            ]
        ).to(pc.device)

    # Compute rotation matrix
    if fix_rotation_only_on_z:
        R = rotation_matrix_y(ry)
    else:
        R = rotation_matrix_x(rx) @ rotation_matrix_y(ry) @ rotation_matrix_z(rz)

    # If only regressing rotation, preserve translation and detach it
    if regress_only_rotation:
        translation = torch.stack([tx.detach(), ty.detach(), tz.detach()], device=pc.device)

    # Apply transformations: Rotation → Scaling → Translation
    transformed_pc = (pc @ R.T) * sz + translation

    return transformed_pc.to(pc.device)
