import torch

# from pytorch3d.ops import knn_points
from core.optimizers.manip.knn_points import knn_points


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


def remove_below_table_from_scene(
    scene_pcd: torch.Tensor, table_pcd: torch.Tensor, threshold: float
):
    """
    Removes points from the scene point cloud that are:
      - Within a given threshold distance from the table point cloud.
      - Below any point in the table point cloud.

    Args:
        scene_pcd (torch.Tensor): Scene point cloud of shape (N, 3).
        table_pcd (torch.Tensor): Table point cloud of shape (M, 3).
        threshold (float): Distance threshold for removal.

    Returns:
        torch.Tensor: The removed points.
        torch.Tensor: The remaining points.
    """
    if not isinstance(scene_pcd, torch.Tensor):
        scene_pcd  = torch.tensor(scene_pcd)
    if not isinstance(table_pcd, torch.Tensor):
        table_pcd  = torch.tensor(table_pcd)
    scene_pcd = scene_pcd.unsqueeze(0) if scene_pcd.dim() == 2 else scene_pcd  # (1, N, 3)
    table_pcd = table_pcd.unsqueeze(0) if table_pcd.dim() == 2 else table_pcd  # (1, M, 3)

    # Compute nearest neighbor distances
    knn = knn_points(scene_pcd, table_pcd, K=1)

    # Get nearest neighbor distances
    distances = knn[0].squeeze(0).squeeze(-1)  # Shape: (N,)
    too_close_mask = distances < threshold

    # Get the maximum z-value of the table (highest point)
    max_table_z = table_pcd[:, :, 1].max()  # Global max z

    # Identify points that are below the highest point of the table
    below_table_mask = scene_pcd.squeeze(0)[:, 1] < max_table_z

    # Final mask: remove points that satisfy either condition
    remove_mask = too_close_mask | below_table_mask

    # Separate remaining and removed points
    remaining_pcd = scene_pcd[:, ~remove_mask, :].squeeze(0)
    removed_pcd = scene_pcd[:, remove_mask, :].squeeze(0)

    return removed_pcd, remaining_pcd


def __remove_below_table_from_scene(
    scene_pcd: torch.Tensor, table_pcd: torch.Tensor, threshold: float
):
    """
    Removes points from the scene point cloud that are:
      - Within a given threshold distance from the table point cloud.
      - Below any point in the table point cloud.

    Args:
        scene_pcd (torch.Tensor): Scene point cloud of shape (N, 3).
        table_pcd (torch.Tensor): Table point cloud of shape (M, 3).
        threshold (float): Distance threshold for removal.

    Returns:
        torch.Tensor: The removed points.
        torch.Tensor: The remaining points.
    """
    scene_pcd = scene_pcd.unsqueeze(0) if scene_pcd.dim() == 2 else scene_pcd  # (1, N, 3)
    table_pcd = table_pcd.unsqueeze(0) if table_pcd.dim() == 2 else table_pcd  # (1, M, 3)

    # Compute nearest neighbor distances
    knn = knn_points(scene_pcd, table_pcd, K=1)

    # Print debugging info
    print(f"scene_pcd shape: {scene_pcd.shape}")  # Should be (1, N, 3)
    print(f"table_pcd shape: {table_pcd.shape}")  # Should be (1, M, 3)
    print(f"knn.idx shape: {knn.idx.shape}")  # Should be (1, N, 1)

    # Ensure knn.idx selects the right dimensions
    nearest_table_points = torch.gather(table_pcd, 1, knn.idx.expand(-1, -1, 3)).squeeze(
        0
    )  # Shape: (N, 3)

    print(f"nearest_table_points shape: {nearest_table_points.shape}")  # Should be (N, 3)

    # Compute the mask for removal:
    # 1. Points too close to the table (distance < threshold)
    distances = knn.dists.squeeze(0).squeeze(-1)  # Shape: (N,)
    too_close_mask = distances < threshold

    # 2. Points below the table (z_scene < z_nearest_table)
    below_table_mask = scene_pcd.squeeze(0)[:, 1] < nearest_table_points[:, 1]

    # Final mask: remove points that satisfy either condition
    remove_mask = too_close_mask | below_table_mask

    # Separate remaining and removed points
    remaining_pcd = scene_pcd[:, ~remove_mask, :].squeeze(0)
    removed_pcd = scene_pcd[:, remove_mask, :].squeeze(0)

    return removed_pcd, remaining_pcd
