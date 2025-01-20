import trimesh
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch

import os


def scale_pointcloud(pointcloud, scale_factor):
    """
    Scales a point cloud by a given scaling factor.

    Args:
        pointcloud (torch.Tensor): Tensor of shape (N, 3), where N is the number of points in the cloud.
        scale_factor (float): The factor by which to scale the point cloud.

    Returns:
        torch.Tensor: Scaled point cloud.
    """
    return pointcloud * scale_factor


def visualize_pkl_tensor(points, show=False, filename="pc.png"):
    points = points.detach().numpy()
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 2], points[:, 1], s=1)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim(-150, 150)
    ax.set_ylim(-150, 150)
    ax.set_zlim(-150, 150)
    if show:
        plt.show()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_point_cloud(filename):
    # Implement this function to load your point cloud data
    # It should return a tensor of shape (N, 3) where N is the number of points
    point_cloud_data = np.loadtxt(filename)
    point_cloud_tensor = torch.tensor(point_cloud_data, dtype=torch.float32)

    return point_cloud_tensor


def obj_to_pkl_save(obj_path: str, pkl_path: str, disp=False):
    # Load the mesh file
    _mesh = trimesh.load(obj_path)
    mesh = _mesh.dump(concatenate=True)
    # Sample points from the mesh surface
    num_points = 10000  # TODO: AICI sa fie mai multe puncte.
    points, _ = trimesh.sample.sample_surface(mesh, num_points)

    # Optional: Visualize the point cloud
    if disp:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1)
        plt.show()
    # Optional: Save the point cloud to a .txt file
    np.savetxt(pkl_path, points)


import pyvista as pv  # Assuming pyvista or another point cloud tool if needed


def obj_to_torch_tensor_pointcloud(mesh_path, num_points=1.0, device=None, scale=1):
    """
    Convert an OBJ mesh file into a point cloud represented as a torch tensor.
    The number of points is determined by the specified density (points per unit surface area).

    Args:
        mesh_path (str): Path to the mesh file.
        density (float): Number of points per unit surface area.
        device (torch.device or str, optional): Device to place the tensor on (e.g., 'cpu', 'cuda').

    Returns:
        torch.Tensor: Point cloud as a torch tensor with shape (num_points, 3).
    """
    density = num_points / 10000.0
    # Load the mesh from the given file path
    mesh = trimesh.load(mesh_path)

    # Calculate the total surface area of the mesh
    surface_area = mesh.area

    # Determine the number of points to sample based on density
    num_points = int(surface_area * density)

    # Sample points from the surface of the mesh
    points, _ = trimesh.sample.sample_surface(mesh, num_points)

    # Return points as a torch tensor
    return torch.tensor(scale * points, dtype=torch.float32, requires_grad=True).to(device)
