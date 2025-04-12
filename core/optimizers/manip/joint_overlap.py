import torch
from typing import Optional, Tuple, Union
from core.optimizers.manip.chamfer_distance import chamfer_distance


def joint_overlap_loss_iterative(
    pcd_array: list[torch.Tensor], chamfer_reduction="mean", decay_factor=0.5
):
    N = len(pcd_array)
    device = pcd_array[0].device
    loss_overlap = torch.zeros(N, device=device)

    for i in range(N):
        current_pcd = pcd_array[i]  # Shape (1, P, D)

        # Process other point clouds in batches rather than concatenating
        chamfer_dist_sum = 0
        for j in range(N):
            if j != i:
                # Calculate Chamfer distance directly between pairs
                # This avoids the memory overhead of concatenating all other PCDs
                pair_dist = chamfer_distance(
                    current_pcd.unsqueeze(0),
                    pcd_array[j].unsqueeze(0),
                    single_directional=True,
                    point_reduction=chamfer_reduction,
                )
                chamfer_dist_sum += pair_dist

        # Apply atan transformation
        loss_overlap[i] = torch.atan(1.0 / (chamfer_dist_sum * decay_factor))

    return loss_overlap


def joint_overlap_loss_optim(
    pcd_array: list[torch.Tensor], chamfer_reduction="mean", decay_factor=0.5
):
    N = len(pcd_array)
    loss_overlap = torch.zeros(N, device=pcd_array[0].device)

    partial_sums = [0]

    for pcd in pcd_array:
        partial_sums = partial_sums + [partial_sums[-1] + pcd.shape[0]]

    all_pcds = torch.cat(pcd_array)

    for i in range(N):
        current_pcd = pcd_array[i]  # Shape (P, D)

        mask = torch.ones(all_pcds.shape[0], dtype=torch.bool)
        start, end = partial_sums[i], partial_sums[i + 1]

        mask[start:end] = False  # Set the rows to remove as False
        # Compute Chamfer distance iteratively
        chamfer_dist_sum = chamfer_distance(
            current_pcd.unsqueeze(0),
            all_pcds[mask].unsqueeze(0),
            single_directional=True,
            point_reduction=chamfer_reduction,
        )
        # Apply atan transformation
        loss_overlap[i] = torch.atan(1.0 / (chamfer_dist_sum * decay_factor))

    return loss_overlap


def joint_overlap_loss_optim_fast(pcd_array: list[torch.Tensor], decay_factor=0.5):
    N = len(pcd_array)
    device = pcd_array[0].device
    loss_overlap = torch.zeros(N, device=device)

    # Calculate offsets for each point cloud in the concatenated tensor
    offsets = [0]
    for pcd in pcd_array:
        offsets.append(offsets[-1] + pcd.shape[0])

    # Concatenate all point clouds once
    all_pcds = torch.cat(pcd_array)
    total_points = all_pcds.shape[0]

    # Create a mask tensor to track which points belong to which point cloud
    cloud_indices = torch.zeros(total_points, dtype=torch.long, device=device)
    for i in range(N):
        cloud_indices[offsets[i] : offsets[i + 1]] = i

    # Compute all pairwise distances in a single batch operation
    # Use a batched approach if memory allows
    batch_size = 10000  # Adjust based on available memory

    for i in range(N):
        current_pcd = pcd_array[i]
        num_points = current_pcd.shape[0]

        # Create mask for points not in the current point cloud
        other_points_mask = cloud_indices != i
        other_points = all_pcds[other_points_mask]

        # Compute Chamfer distance in batches if the point cloud is large
        if num_points > batch_size:
            min_dists = []
            for start_idx in range(0, num_points, batch_size):
                end_idx = min(start_idx + batch_size, num_points)
                batch = current_pcd[start_idx:end_idx]

                # Compute pairwise distances
                dists = torch.cdist(batch, other_points, p=2)
                min_dist_batch = torch.min(dists, dim=1)[0]
                min_dists.append(min_dist_batch)

            min_dists = torch.cat(min_dists)
            chamfer_dist = min_dists.mean()
        else:
            # Compute pairwise distances directly
            dists = torch.cdist(current_pcd, other_points, p=2)
            chamfer_dist = torch.min(dists, dim=1)[0].mean()

        # Apply atan transformation
        loss_overlap[i] = torch.atan(1.0 / (chamfer_dist * decay_factor))

    return loss_overlap


def joint_overlap_loss(pcd_array: list[torch.Tensor], chamfer_reduction="mean", decay_factor=0.5):
    N = len(pcd_array)
    loss_overlap = None
    for i in range(N):
        current_pcd = pcd_array[i]  # Shape (P, D)
        other_pcds = [pcd_array[j] for j in range(N) if j != i]  # Avoids concatenation overhead
        # print(f"{current_pcd.shape=}")
        # print(f"{[x.shape for x in other_pcds]}")
        # Compute Chamfer distance iteratively
        chamfer_dist_sum = chamfer_distance(
            current_pcd,
            torch.cat(other_pcds, dim=1),
            single_directional=True,
            point_reduction=chamfer_reduction,
            batch_reduction=None
        )
        _x = torch.atan(1.0 / (chamfer_dist_sum * decay_factor))
        # print(f"{_x=}")
        # Apply atan transformation
        if i == 0:
            loss_overlap = _x.to(pcd_array[0].device).unsqueeze(0)
        else:
            loss_overlap = torch.cat([loss_overlap, _x.unsqueeze(0)])

    return loss_overlap

def unbatched_joint_overlap_loss(pcd_array: list[torch.Tensor], chamfer_reduction="mean", decay_factor=0.5):
    N = len(pcd_array)
    loss_overlap = torch.zeros(N, device=pcd_array[0].device)

    for i in range(N):
        current_pcd = pcd_array[i]  # Shape (P, D)
        other_pcds = [pcd_array[j] for j in range(N) if j != i]  # Avoids concatenation overhead

        # Compute Chamfer distance iteratively
        chamfer_dist_sum = chamfer_distance(
            current_pcd.unsqueeze(0),
            torch.cat(other_pcds).unsqueeze(0),
            single_directional=True,
            point_reduction=chamfer_reduction,
        )
        # Apply atan transformation
        loss_overlap[i] = torch.atan(1.0 / (chamfer_dist_sum * decay_factor))

    return loss_overlap


# from pytorch3d.loss import chamfer_distance as pt3d_chamfer


# def loss_fn(mesh_points, point_cloud):
#     # mesh_points = obj_to_pkl2(mesh)
#     # print('MESH POINTS SHAPE:',mesh_points.shape)

#     distances, _ = pt3d_chamfer(
#         mesh_points.unsqueeze(0), point_cloud.unsqueeze(0), single_directional=True
#     )
#     return distances


# def old__joint_overlap_loss(pcd_array: list[torch.Tensor], decay_factor=0.5):
#     loss_decay_factor = decay_factor  # * (1 / (1 + 1 / (1 + epoch)))
#     loss_overlap = torch.stack(
#         [
#             torch.atan(
#                 1.0
#                 / (
#                     loss_fn(
#                         pcd_array[i],
#                         torch.cat(pcd_array[0:i] + pcd_array[i + 1 :]),
#                     )
#                     * loss_decay_factor
#                 )
#             )
#             # convert to negative positive
#             for i in range(len(pcd_array))
#         ]
#     )
#     return loss_overlap
