import torch
from typing import Optional, Tuple, Union
import torch
from typing import Optional
import torch
from typing import Optional

def color_chamfer_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_reduction: Optional[str] = "mean",
    point_reduction: Optional[str] = "mean",
    D: int = 2,
    norm: int = 2,
    beta: float = 10.0,
    single_directional: bool = False,
) -> torch.Tensor:
    """
    Soft-weighted Chamfer distance for colors only: selects neighbors via smooth distance-based weights,
    then applies L2 (or p-norm) color differences, allowing gradients to flow into spatial coords.

    Args:
        x: (N, P1, D+C) source points (first D dims = spatial, last C = color)
        y: (N, P2, D+C) target points (same layout)
        batch_reduction: 'mean', 'sum', or None over batch
        point_reduction: 'mean', 'sum', 'max', 'var', or None over points
        D: spatial dimensions
        norm: p-norm for color difference (1 or 2)
        beta: softmax sharpness (higher -> more focus on nearest neighbors)
        single_directional: if True, only x->y; else average both directions

    Returns:
        scalar or per-batch loss depending on reductions
    """
    if x.shape[0] != y.shape[0]:
        raise ValueError("Batch sizes must match")
    if x.shape[2] != y.shape[2]:
        raise ValueError("Feature dimensions (spatial+color) must match")

    def compute_one_direction(src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        # split spatial and color
        src_pos, src_col = src[..., :D], src[..., D:]
        tgt_pos, tgt_col = tgt[..., :D], tgt[..., D:]

        # pairwise distances for weighting neighbors
        dist = torch.cdist(src_pos, tgt_pos, p=2)          # (N, P1, P2)
        weights = torch.softmax(-beta * dist, dim=-1)      # (N, P1, P2)

        # color differences between all pairs
        src_col_exp = src_col.unsqueeze(2).expand(-1, -1, tgt_col.shape[1], -1)  # (N, P1, P2, C)
        tgt_col_exp = tgt_col.unsqueeze(1).expand_as(src_col_exp)               # (N, P1, P2, C)
        col_diff = torch.norm(src_col_exp - tgt_col_exp, p=norm, dim=-1)        # (N, P1, P2)

        # weighted sum of color diffs
        loss_pt = (weights * col_diff).sum(dim=-1)  # (N, P1)

        # reduce over points
        if point_reduction == "mean":
            loss_N = loss_pt.mean(dim=1)
        elif point_reduction == "sum":
            loss_N = loss_pt.sum(dim=1)
        elif point_reduction == "max":
            loss_N = loss_pt.max(dim=1).values
        elif point_reduction == "var":
            loss_N = loss_pt.var(dim=1, unbiased=False)
        elif point_reduction is None:
            loss_N = loss_pt
        else:
            raise ValueError(f"Invalid point_reduction: {point_reduction}")

        return loss_N

    # compute directional losses
    loss_xy = compute_one_direction(x, y)
    if single_directional:
        loss = loss_xy
    else:
        loss_yx = compute_one_direction(y, x)
        loss = 0.5 * (loss_xy + loss_yx)

    # batch reduction
    if batch_reduction == "mean":
        return loss.mean()
    elif batch_reduction == "sum":
        return loss.sum()
    elif batch_reduction is None:
        return loss
    else:
        raise ValueError(f"Invalid batch_reduction: {batch_reduction}")
