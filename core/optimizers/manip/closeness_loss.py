import torch


def closeness_loss(pcd1, pcd2, axis="Y"):
    """Minimizes the distance between 2 pointclouds

    Args:
        pcd1 (_type_): _description_
        pcd2 (_type_): _description_
        axis (str, optional): _description_. Defaults to "Y".

    Returns:
        _type_: _description_
    """
    if pcd1.dim() == 2:
        pcd1 = pcd1.unsqueeze(0)  # Add batch dim
    if pcd2.dim() == 2:
        pcd2 = pcd2.unsqueeze(0)  # Add batch dim
    # Extract z-coordinates (assuming they're in the 3rd dimension)
    if axis == "Z":
        z_coords_1 = pcd1[:, :, 2]  # Shape: (B, N)
        z_coords_2 = pcd2[:, :, 2]  # Shape: (B, M)
    elif axis == "Y":
        z_coords_1 = pcd1[:, :, 1]  # Shape: (B, N)
        z_coords_2 = pcd2[:, :, 1]  # Shape: (B, M)
    elif axis == "X":
        z_coords_1 = pcd1[:, :, 0]  # Shape: (B, N)
        z_coords_2 = pcd2[:, :, 0]  # Shape: (B, M)
    else:
        raise ValueError(f"Unsupported axis: {axis}")
    # Find max z in first point cloud for each batch
    max_z_1, max_indices_1 = z_coords_1.max(dim=1)  # Shapes: (B,), (B,)

    # Find min z in second point cloud for each batch
    min_z_2, min_indices_2 = z_coords_2.min(dim=1)  # Shapes: (B,), (B,)

    # Get the full points corresponding to max z and min z
    # First, create batch indices
    batch_size = pcd1.shape[0]
    batch_indices = torch.arange(batch_size, device=pcd1.device)

    # Get the points with max z from pcd1
    max_z_points = pcd1[batch_indices, max_indices_1]  # Shape: (B, 3)

    # Get the points with min z from pcd2
    min_z_points = pcd2[batch_indices, min_indices_2]  # Shape: (B, 3)

    # Calculate Euclidean distance between these points
    distances = torch.norm(max_z_points - min_z_points, dim=1)  # Shape: (B,)
    # print(f"{distances=} {distances.shape=}")
    return distances
