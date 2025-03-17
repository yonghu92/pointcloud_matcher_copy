import torch

def pairwise_distance(x, y, p=2):
    """Compute the pairwise L^p distance between point clouds x and y."""
    x_col = x.unsqueeze(1)  # (N, 1, D)
    y_row = y.unsqueeze(0)  # (1, M, D)
    return torch.cdist(x_col, y_row, p=p) ** p  # (N, M)

def sinkhorn_loss(x, y, epsilon=0.01, n_iter=50):
    """Compute Sinkhorn loss between two point clouds x and y."""
    cost_matrix = pairwise_distance(x, y)  # Compute cost matrix
    n, m = cost_matrix.shape
    
    # Uniform weights (assumes equal weight per point)
    a = torch.full((n,), 1.0 / n, device=x.device)
    b = torch.full((m,), 1.0 / m, device=y.device)

    # Initialize dual potentials
    u = torch.zeros_like(a)
    v = torch.zeros_like(b)

    # Sinkhorn iterations
    for _ in range(n_iter):
        u = -epsilon * (torch.logsumexp((-cost_matrix + v.view(1, -1)) / epsilon, dim=1)) + torch.log(a)
        v = -epsilon * (torch.logsumexp((-cost_matrix + u.view(-1, 1)) / epsilon, dim=0)) + torch.log(b)

    # Compute Sinkhorn divergence
    transport_cost = torch.sum(torch.exp((u.view(-1, 1) + v.view(1, -1) - cost_matrix) / epsilon) * cost_matrix)
    return transport_cost
