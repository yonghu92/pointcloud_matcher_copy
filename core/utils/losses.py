import torch
from core.optimizers.manip.knn_points import knn_points


def laplacian_loss(pcd1, pcd2, k=8):
    """
    Compute Laplacian loss between two point clouds using k-NN graph.

    Args:
        pcd1 (torch.Tensor): (B, N, 3) tensor for the first point cloud.
        pcd2 (torch.Tensor): (B, N, 3) tensor for the second point cloud.
        k (int): Number of neighbors for Laplacian computation.

    Returns:
        torch.Tensor: Scalar Laplacian loss.
    """
    assert pcd1.shape == pcd2.shape, "Point clouds must have the same shape"

    # Find k-nearest neighbors
    dists1, idx1, _ = knn_points(pcd1, pcd1, K=k + 1)  # (B, N, K+1)
    dists2, idx2, _ = knn_points(pcd2, pcd2, K=k + 1)

    # Get neighbor points (excluding self, so take [:, :, 1:])
    neighbors1 = torch.gather(
        pcd1, 1, idx1[:, :, 1:].unsqueeze(-1).expand(-1, -1, -1, 3)
    )  # (B, N, K, 3)
    neighbors2 = torch.gather(pcd2, 1, idx2[:, :, 1:].unsqueeze(-1).expand(-1, -1, -1, 3))

    # Compute Laplacian coordinates
    laplacian1 = pcd1 - neighbors1.mean(dim=2)  # (B, N, 3)
    laplacian2 = pcd2 - neighbors2.mean(dim=2)

    # Compute L2 loss
    loss = torch.nn.functional.mse_loss(laplacian1, laplacian2)

    return loss


import torch
from pytorch3d.ops import knn_points


def laplacian_loss_noneq(pcd1, pcd2, k=8, return_vectors=False):
    """
    Compute Laplacian loss between two point clouds of different sizes using nearest neighbors.

    Args:
        pcd1 (torch.Tensor): (B, N, 3) tensor for original point cloud.
        pcd2 (torch.Tensor): (B, M, 3) tensor for reconstructed point cloud.
        k (int): Number of neighbors for Laplacian computation.

    Returns:
        torch.Tensor: Scalar Laplacian loss.
    """
    # Ensure batch dimension exists
    if pcd1.dim() == 2:
        pcd1 = pcd1.unsqueeze(0)  # Add batch dim
    if pcd2.dim() == 2:
        pcd2 = pcd2.unsqueeze(0)  # Add batch dim
    B, N, _ = pcd1.shape
    B, M, _ = pcd2.shape

    # Find nearest neighbors from pcd1 to pcd2
    nn12 = knn_points(pcd1, pcd2, K=1).idx  # (B, N, 1)
    nn21 = knn_points(pcd2, pcd1, K=1).idx  # (B, M, 1)

    # Map pcd1 to its closest points in pcd2
    pcd1_matched = torch.gather(pcd2, 1, nn12.repeat(1, 1, 3))  # (B, N, 3)

    # Map pcd2 to its closest points in pcd1
    pcd2_matched = torch.gather(pcd1, 1, nn21.repeat(1, 1, 3))  # (B, M, 3)

    # Compute Laplacian coordinates
    def compute_laplacian(pcd, k):
        idx = knn_points(pcd, pcd, K=k + 1).idx[:, :, 1:]  # (B, N, K), remove self-index
        neighbors = torch.gather(
            pcd.unsqueeze(2).expand(-1, -1, k, -1), 1, idx.unsqueeze(-1).repeat(1, 1, 1, 3)
        )  # (B, N, K, 3)
        laplacian = pcd - neighbors.mean(dim=2)  # (B, N, 3)
        return laplacian

    laplacian1 = compute_laplacian(pcd1, k)
    laplacian2 = compute_laplacian(pcd2, k)

    # Compute L2 loss between Laplacian coordinates
    loss1 = torch.nn.functional.mse_loss(laplacian1, compute_laplacian(pcd1_matched, k))
    loss2 = torch.nn.functional.mse_loss(laplacian2, compute_laplacian(pcd2_matched, k))
    if return_vectors:
        return loss1, loss2
    return (loss1 + loss2) / 2  # Symmetric loss
