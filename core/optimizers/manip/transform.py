import torch


def transform_pc(pc, params, sz=1, fix_rotation_only_on_z=False, regress_only_rotation=False, centroid=None):
    # Extract parameters (assumed to require gradients)
    tx, ty, tz, rx, ry, rz = params

    # Translation vector (this keeps the gradients)
    translation = torch.stack([tx, ty, tz]).to(pc.device)

    # Helper function to ensure scalars are tensors
    def t(value):
        return torch.tensor(value, dtype=torch.float32, device=pc.device)

    # Rotation matrices with correct tensor handling
    def rotation_matrix_x(angle):
        cos_a, sin_a = torch.cos(angle).to(pc.device), torch.sin(angle).to(pc.device)
        return torch.stack(
            [
                torch.stack([t(1), t(0), t(0)]),
                torch.stack([t(0), cos_a, -sin_a]),
                torch.stack([t(0), sin_a, cos_a]),
            ]
        ).to(pc.device)

    def rotation_matrix_y(angle):
        cos_a, sin_a = torch.cos(angle).to(pc.device), torch.sin(angle).to(pc.device)
        return torch.stack(
            [
                torch.stack([cos_a, t(0), sin_a]),
                torch.stack([t(0), t(1), t(0)]),
                torch.stack([-sin_a, t(0), cos_a]),
            ]
        ).to(pc.device)

    def rotation_matrix_z(angle):
        cos_a, sin_a = torch.cos(angle).to(pc.device), torch.sin(angle).to(pc.device)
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
        translation = torch.stack([tx.detach(), ty.detach(), tz.detach()]).to(pc.device)

    if centroid is None:
        centroid = torch.Tensor([0.0, 0.0, 0.0]).to(pc.device)
    if not isinstance(pc, torch.Tensor):
        centroid = centroid.cpu().detach().numpy()
        R = R.cpu().detach().numpy()
        translation = translation.cpu().detach().numpy()
    # print(f"[*] centroid={pc.mean(dim=0, keepdim=True)}")
    # Apply rotation around centroid
    if regress_only_rotation:
    
        centered_pc = pc - centroid # Translate to origin
        rotated_pc = centered_pc @ R.T  # Rotate around Y (Z in your case)
        transformed_pc = rotated_pc + centroid + translation # Translate back to original position
    else:
        # Apply transformations: Rotation → Scaling → Translation
        transformed_pc = ((pc - centroid) @ R.T) * sz + translation + centroid
    if not isinstance(pc, torch.Tensor):
        return transformed_pc
        
    return transformed_pc.to(pc.device)

def transform_normals(normals, params, sz=1, fix_rotation_only_on_z=False, regress_only_rotation=False):
    # Extract rotation parameters
    _, _, _, rx, ry, rz = params

    # Helper function to ensure scalars are tensors
    def t(value):
        return torch.tensor(value, dtype=torch.float32, device=normals.device)

    # Rotation matrices
    def rotation_matrix_x(angle):
        cos_a, sin_a = torch.cos(angle).to(normals.device), torch.sin(angle).to(normals.device)
        return torch.stack(
            [
                torch.stack([t(1), t(0), t(0)]),
                torch.stack([t(0), cos_a, -sin_a]),
                torch.stack([t(0), sin_a, cos_a]),
            ]
        ).to(normals.device)

    def rotation_matrix_y(angle):
        cos_a, sin_a = torch.cos(angle).to(normals.device), torch.sin(angle).to(normals.device)
        return torch.stack(
            [
                torch.stack([cos_a, t(0), sin_a]),
                torch.stack([t(0), t(1), t(0)]),
                torch.stack([-sin_a, t(0), cos_a]),
            ]
        ).to(normals.device)

    def rotation_matrix_z(angle):
        cos_a, sin_a = torch.cos(angle).to(normals.device), torch.sin(angle).to(normals.device)
        return torch.stack(
            [
                torch.stack([cos_a, -sin_a, t(0)]),
                torch.stack([sin_a, cos_a, t(0)]),
                torch.stack([t(0), t(0), t(1)]),
            ]
        ).to(normals.device)

    # Compute rotation matrix
    if fix_rotation_only_on_z:
        R = rotation_matrix_y(ry)
    else:
        R = rotation_matrix_x(rx) @ rotation_matrix_y(ry) @ rotation_matrix_z(rz)

    # Transform normals using the rotation matrix
    transformed_normals = normals @ R.T

    return transformed_normals
