import torch
from typing import Optional, Tuple, Union


def chamfer_distance_top_1(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_reduction: Optional[str] = "mean",
    point_reduction: Optional[str] = "mean",
    norm: int = 2,
    single_directional: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Chamfer distance between two pointclouds x and y.

    Args:
        x: FloatTensor of shape (N, P1, D) representing a batch of point clouds
           with P1 points in each batch element, batch size N and feature dimension D.
        y: FloatTensor of shape (N, P2, D) representing a batch of point clouds
           with P2 points in each batch element, batch size N and feature dimension D.
        batch_reduction: Reduction operation to apply for the loss across the batch,
                        can be one of ["mean", "sum"] or None.
        point_reduction: Reduction operation to apply for the loss across the points,
                        can be one of ["mean", "sum", "max"] or None.
                        Using "max" leads to the Hausdorff distance.
        norm: int indicates the norm used for the distance. Supports 1 for L1 and 2 for L2.
        single_directional: If False (default), loss comes from both directions.
                           If True, loss is only from x to y.

    Returns:
        If point_reduction is not None:
            A scalar tensor giving the reduced Chamfer distance.
        If point_reduction is None and single_directional is True:
            A tensor of shape (N, P1) giving the unreduced forward loss.
        If point_reduction is None and single_directional is False:
            A 2-tuple containing tensors of shape (N, P1) and (N, P2) giving the
            unreduced forward and backward loss respectively.
    """
    # Check inputs
    if x.dim() != 3 or y.dim() != 3:
        raise ValueError("Input pointclouds must be of shape (N, P, D)")

    if x.shape[0] != y.shape[0]:
        raise ValueError("Batch sizes of pointclouds must be equal")

    if x.shape[2] != y.shape[2]:
        raise ValueError("Feature dimensions of pointclouds must be equal")

    # Compute pairwise distances
    if norm == 1:
        # L1 distance
        dist_xy = torch.cdist(x, y, p=1)  # (N, P1, P2)
    elif norm == 2:
        # Squared L2 distance (PyTorch3D behavior)
        dist_xy = torch.cdist(x, y, p=2) ** 2  # (N, P1, P2)
    else:
        raise ValueError(f"Unsupported norm: {norm}. Use 1 for L1 norm or 2 for L2 norm")

    # Forward direction: x -> y
    dist_xy_min, _ = dist_xy.min(dim=2)  # (N, P1)

    # Apply point reduction if specified
    if point_reduction == "mean":
        forward_loss = dist_xy_min.mean(dim=1)  # (N,)
    elif point_reduction == "sum":
        forward_loss = dist_xy_min.sum(dim=1)  # (N,)
    elif point_reduction == "max":
        # Hausdorff distance
        forward_loss = dist_xy_min.max(dim=1)[0]  # (N,)
    elif point_reduction == "min":
        # Hausdorff distance
        forward_loss = dist_xy_min.min(dim=1)[0]  # (N,)
    elif point_reduction is None:
        forward_loss = dist_xy_min  # (N, P1)
    else:
        raise ValueError(f"Unsupported point_reduction: {point_reduction}")

    # If single directional, only calculate x -> y
    if single_directional:
        loss = forward_loss
    else:
        # Backward direction: y -> x
        dist_yx_min, _ = dist_xy.min(dim=1)  # (N, P2)

        # Apply point reduction if specified
        if point_reduction == "mean":
            backward_loss = dist_yx_min.mean(dim=1)  # (N,)
        elif point_reduction == "sum":
            backward_loss = dist_yx_min.sum(dim=1)  # (N,)
        elif point_reduction == "max":
            # Hausdorff distance
            backward_loss = dist_yx_min.max(dim=1)[0]  # (N,)
        elif point_reduction == "min":
            # Hausdorff distance
            backward_loss = dist_xy_min.min(dim=1)[0]  # (N,)
        elif point_reduction is None:
            backward_loss = dist_yx_min  # (N, P2)
        else:
            raise ValueError(f"Unsupported point_reduction: {point_reduction}")

        # Combine losses
        if point_reduction is None:
            loss = (forward_loss, backward_loss)  # ((N, P1), (N, P2))
        else:
            loss = forward_loss + backward_loss  # (N,)

    # Apply batch reduction if specified
    if point_reduction is not None and batch_reduction is not None:
        if batch_reduction == "mean":
            loss = loss.mean()
        elif batch_reduction == "sum":
            loss = loss.sum()
        else:
            raise ValueError(f"Unsupported batch_reduction: {batch_reduction}")

    return loss


import torch
from typing import Optional, Tuple, Union


def chamfer_distance_top_k(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_reduction: Optional[str] = "mean",
    point_reduction: Optional[str] = "mean",
    norm: int = 2,
    k: int = 10,
    single_directional: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Chamfer distance between two point clouds x and y using the top-k closest neighbors.

    Args:
        x: FloatTensor of shape (N, P1, D) representing a batch of point clouds.
        y: FloatTensor of shape (N, P2, D) representing a batch of point clouds.
        batch_reduction: Reduction operation across the batch ("mean", "sum", or None).
        point_reduction: Reduction operation across the points ("mean", "sum", "max", or None).
        norm: 1 for L1 distance, 2 for squared L2 distance.
        k: Number of nearest neighbors to consider from y for each point in x.
        single_directional: If True, computes only x -> y distance.

    Returns:
        Scalar tensor or tuple of tensors containing Chamfer distances.
    """
    if x.dim() != 3 or y.dim() != 3:
        raise ValueError("Input point clouds must be of shape (N, P, D)")
    if x.shape[0] != y.shape[0]:
        raise ValueError("Batch sizes of point clouds must be equal")
    if x.shape[2] != y.shape[2]:
        raise ValueError("Feature dimensions of point clouds must be equal")

    # Compute pairwise distances
    dist_xy = torch.cdist(x, y, p=norm)  # (N, P1, P2)

    # Get top-k minimum distances
    dist_xy_topk, _ = torch.topk(dist_xy, k, dim=2, largest=False)  # (N, P1, k)

    # Average over k neighbors

    # dist_yx_mean = dist_xy_topk.mean(dim=2)
    dist_xy_mean = (
        dist_xy_topk.mean(dim=2) if norm == 1 else torch.sqrt(dist_xy_topk.mean(dim=2) ** 2)
    )  # (N, P1)

    # Apply point reduction
    if point_reduction == "mean":
        forward_loss = dist_xy_mean.mean(dim=1)
    elif point_reduction == "sum":
        forward_loss = dist_xy_mean.sum(dim=1)
    elif point_reduction == "max":
        forward_loss = dist_xy_mean.max(dim=1)[0]
    elif point_reduction is None:
        forward_loss = dist_xy_mean
    else:
        raise ValueError(f"Unsupported point_reduction: {point_reduction}")

    if single_directional:
        loss = forward_loss
    else:
        # Compute for y -> x as well
        dist_yx_topk, _ = torch.topk(dist_xy, k, dim=1, largest=False)  # (N, P2, k)
        dist_yx_mean = dist_yx_topk.mean(dim=2)  # (N, P2)

        if point_reduction == "mean":
            backward_loss = dist_yx_mean.mean(dim=1)
        elif point_reduction == "sum":
            backward_loss = dist_yx_mean.sum(dim=1)
        elif point_reduction == "max":
            backward_loss = dist_yx_mean.max(dim=1)[0]
        elif point_reduction is None:
            backward_loss = dist_yx_mean
        else:
            raise ValueError(f"Unsupported point_reduction: {point_reduction}")

        loss = (
            (forward_loss, backward_loss)
            if point_reduction is None
            else forward_loss + backward_loss
        )

    # Apply batch reduction
    if point_reduction is not None and batch_reduction is not None:
        if batch_reduction == "mean":
            loss = loss.mean()
        elif batch_reduction == "sum":
            loss = loss.sum()
        else:
            raise ValueError(f"Unsupported batch_reduction: {batch_reduction}")

    return loss


def chamfer_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_reduction: Optional[str] = "mean",
    point_reduction: Optional[str] = "mean",
    norm: int = 2,
    k: int = 1,
    single_directional: bool = False,
):
    if k == 1:
        return chamfer_distance_top_1(
            x, y, batch_reduction, point_reduction, norm, single_directional
        )
    else:
        return chamfer_distance_top_k(
            x, y, batch_reduction, point_reduction, norm, k, single_directional
        )
