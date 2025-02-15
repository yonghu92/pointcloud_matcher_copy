import torch
from pytorch3d.ops import knn_points


def remove_table_from_scene(scene_pcd: torch.Tensor, table_pcd: torch.Tensor, threshold: float):
    """
    Removes points from the scene point cloud that are within a given threshold of the table point cloud.

    Args:
        scene_pcd (torch.Tensor): Scene point cloud of shape (N, 3).
        table_pcd (torch.Tensor): Table point cloud of shape (M, 3).
        threshold (float): Distance threshold for removal.

    Returns:
        torch.Tensor: The removed points.
        torch.Tensor: The remaining points.
    """
    # Ensure inputs are batched (1, N, 3) and (1, M, 3)
    scene_pcd = scene_pcd.unsqueeze(0) if scene_pcd.dim() == 2 else scene_pcd
    table_pcd = table_pcd.unsqueeze(0) if table_pcd.dim() == 2 else table_pcd

    # Compute nearest neighbor distances
    knn = knn_points(scene_pcd, table_pcd, K=1)
    distances = knn.dists.squeeze(0).squeeze(-1)  # Shape: (N,)

    # Mask to filter points
    mask = distances >= threshold
    remaining_pcd = scene_pcd[:, mask, :].squeeze(0)  # Points that remain
    removed_pcd = scene_pcd[:, ~mask, :].squeeze(0)  # Points that are removed

    return removed_pcd, remaining_pcd
