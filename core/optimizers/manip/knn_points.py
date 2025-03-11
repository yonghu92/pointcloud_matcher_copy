import torch
from typing import Optional, Tuple, Union


def knn_points(
    p1: torch.Tensor, p2: torch.Tensor, K: int = 1, return_sorted: bool = True, norm: int = 2
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Find the K-Nearest Neighbors of each point in p1 in point cloud p2.

    Args:
        p1: FloatTensor of shape (N, P1, D) representing a batch of point clouds with
            P1 points in each batch element, batch size N and feature dimension D.
        p2: FloatTensor of shape (N, P2, D) representing a batch of point clouds with
            P2 points in each batch element, batch size N and feature dimension D.
        K: (int) number of nearest neighbors to find. Default: 1.
        return_sorted: (bool) If True, the distances are returned in ascending order.
        norm: (int) Type of distance, either 1 for L1 or 2 for L2 distance.

    Returns:
        A tuple of three tensors:
            - dists: FloatTensor of shape (N, P1, K) giving the squared distances
              (if norm=2) or L1 distances (if norm=1) of the K nearest neighbors.
            - idx: LongTensor of shape (N, P1, K) giving the indices of the K nearest
              neighbors from p2 for each point in p1.
            - knn: FloatTensor of shape (N, P1, K, D) giving the K nearest neighbors
              in p2 for each point in p1.
    """
    # Input validation
    if p1.dim() != 3 or p2.dim() != 3:
        raise ValueError("Input pointclouds must be of shape (N, P, D)")

    batch_size, p1_points, dim = p1.shape
    _, p2_points, _ = p2.shape

    if p1.shape[0] != p2.shape[0]:
        raise ValueError("Batch sizes of pointclouds must be equal")

    if p1.shape[2] != p2.shape[2]:
        raise ValueError("Feature dimensions of pointclouds must be equal")

    # Check K is valid
    if K > p2_points:
        warnings.warn(
            f"K = {K} is greater than the number of points in p2 = {p2_points}. "
            f"Setting K = {p2_points}"
        )
        K = p2_points

    # Compute pairwise distances
    if norm == 1:
        # L1 distance
        dists = torch.cdist(p1, p2, p=1)  # (N, P1, P2)
    elif norm == 2:
        # Squared L2 distance (PyTorch3D behavior)
        dists = torch.cdist(p1, p2, p=2)  # (N, P1, P2)
        if norm == 2:
            dists = dists**2  # Square for L2 to match PyTorch3D
    else:
        raise ValueError(f"Unsupported norm: {norm}. Use 1 for L1 norm or 2 for L2 norm")

    # Find K nearest neighbors
    dist_vals, idx = dists.topk(k=K, dim=2, largest=False, sorted=return_sorted)  # (N, P1, K)

    # Gather the K nearest neighbor points
    # Need to gather from p2 based on the indices in idx
    # Create batch indices that will be used to index into p2
    batch_indices = (
        torch.arange(batch_size, device=p1.device).view(-1, 1, 1).expand(-1, p1_points, K)
    )

    # Reshape for easier indexing
    p1_indices = torch.arange(p1_points, device=p1.device).view(1, -1, 1).expand(batch_size, -1, K)

    # Gather the nearest neighbor points
    knn_points = p2[batch_indices, idx]  # (N, P1, K, D)

    return dist_vals, idx, knn_points
