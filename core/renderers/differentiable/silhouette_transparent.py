import torch
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from main import PROGRAM
from core.optimizers.priors import get_name_from_file

fixtures = [prior for prior in PROGRAM if prior.group == "Fixtures"]
fixtures_dict = {fixture.pc: fixture for fixture in fixtures}
fixtures = fixtures_dict
def sample_points_by_density(trimesh_mesh, density_per_unit_area: float):
    # Compute surface area of the mesh
    area = trimesh_mesh.area

    # Compute number of points to sample
    num_points = int(density_per_unit_area * area)

    # Sample the points
    sampled_points_np = trimesh_mesh.sample(num_points)

    # Convert to torch tensor
    sampled_points = torch.tensor(sampled_points_np, dtype=torch.float32)

    return sampled_points
def plot_3d_points(points, color='r', marker='o'):
    """
    Plots 3D points from a (N, 3) tensor or array.

    Args:
        points (torch.Tensor or np.ndarray): A (N, 3) tensor or array of 3D points.
        color (str): Color of the points.
        marker (str): Marker style for scatter plot.
    """
    if isinstance(points, torch.Tensor):
        points = points.detach().cpu().numpy()

    if points.shape[1] != 3:
        raise ValueError("Input tensor must have shape (N, 3)")

    x, y, z = points[:, 0], points[:, 2], points[:, 1]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, c=color, marker=marker)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.savefig("3dplotpcd.png", bbox_inches='tight', pad_inches=0)
import torch


import torch

def get_camera_matrix(position, target, up):
    # Z axis: from target to camera position
    z_axis = (position - target)
    z_axis = z_axis / torch.norm(z_axis)

    # X axis: perpendicular to up and z
    x_axis = torch.linalg.cross(up, z_axis, dim=0)
    x_axis = x_axis / torch.norm(x_axis)

    # Y axis: perpendicular to z and x
    y_axis = torch.linalg.cross(z_axis, x_axis, dim=0)

    # Rotation matrix from world to camera
    R = torch.stack([x_axis, y_axis, z_axis], dim=0)  # shape: [3, 3]
    return R

def get_perspective_projection_matrix(left, right, bottom, top, near, far):
    proj = torch.zeros(4, 4)
    proj[0, 0] = 2 * near / (right - left)
    proj[1, 1] = 2 * near / (top - bottom)
    proj[0, 2] = (right + left) / (right - left)
    proj[1, 2] = (top + bottom) / (top - bottom)
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -2 * far * near / (far - near)
    proj[3, 2] = -1
    return proj

def project_points(points_3d, camera_position, target, up, 
                   s=0.1, near=0.1, far=200.0, width=640, height=480):
    aspect = height / width

    # Step 1: Camera rotation (world to camera)
    R = get_camera_matrix(camera_position, target, up)
    # Step 2: Camera translation
    T = -R @ camera_position

    # Step 3: View matrix
    view_matrix = torch.eye(4)
    view_matrix[:3, :3] = R
    view_matrix[:3, 3] = T

    # Step 4: Perspective projection matrix
    left, right = -s, s
    bottom, top = -s * aspect, s * aspect
    proj_matrix = get_perspective_projection_matrix(left, right, bottom, top, near, far)

    # Step 5: Convert to homogeneous coordinates
    N = points_3d.shape[0]
    ones = torch.ones(N, 1)
    points_h = torch.cat([points_3d, ones], dim=1)

    # Step 6: Apply view and projection
    cam_space = (view_matrix @ points_h.T).T
    clip_space = (proj_matrix @ cam_space.T).T

    # Step 7: Perspective divide (NDC coordinates in [-1, 1])
    ndc = clip_space[:, :3] / clip_space[:, 3:4]

    # Step 8: Map NDC [-1, 1] → pixel coordinates
    u = (ndc[:, 0] + 1) * 0.5 * width
    v = (1 - (ndc[:, 1] + 1) * 0.5) * height  # Flip Y-axis for image space
    depth = ndc[:, 2]

    return u, v, depth


def pseudo_3d_renderer(mesh_infos, focal_length, image_size=(500, 500), return_image=True, samples_per_mesh=1000, scaling_factor=1.0,
                       camera_position=torch.tensor([0.0, 10.0, 0.0]), camera_target=torch.tensor([0.0, 0.0, 0.0]), camera_up=torch.tensor([0.0, 0.0, 1.0])):
    def get_rotation_matrix(params, use_y_only):
        rx, ry, rz = params
        if use_y_only:
            return torch.tensor([
                [torch.cos(ry), 0, torch.sin(ry)],
                [0, 1, 0],
                [-torch.sin(ry), 0, torch.cos(ry)]
            ], dtype=torch.float32)
        else:
            Rx = torch.tensor([
                [1, 0, 0],
                [0, torch.cos(rx), -torch.sin(rx)],
                [0, torch.sin(rx), torch.cos(rx)]
            ], dtype=torch.float32)

            Ry = torch.tensor([
                [torch.cos(ry), 0, torch.sin(ry)],
                [0, 1, 0],
                [-torch.sin(ry), 0, torch.cos(ry)]
            ], dtype=torch.float32)

            Rz = torch.tensor([
                [torch.cos(rz), -torch.sin(rz), 0],
                [torch.sin(rz), torch.cos(rz), 0],
                [0, 0, 1]
            ], dtype=torch.float32)

            return Rz @ Ry @ Rx

    
    image = torch.zeros(image_size[1], image_size[0], dtype=torch.float32)
    transformed_meshes = []
    sampled_points_all = None


    for mesh_path, params, use_y_only in mesh_infos:
        mesh = trimesh.load_mesh(mesh_path)
        mesh.vertices = mesh.vertices * scaling_factor
        
        # Center the mesh
        mesh.vertices = torch.Tensor(mesh.vertices) - torch.Tensor(mesh.vertices).mean(dim=0, keepdim=True)

        # Apply pose transformation
        mesh.vertices = fixtures.get(get_name_from_file(mesh_path), None)._external_transform(
            torch.Tensor(mesh.vertices).to("cpu"), params.squeeze(), 1.0
        )


        transformed_mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)
        sampled_points = torch.tensor(sample_points_by_density(transformed_mesh, density_per_unit_area=samples_per_mesh), dtype=torch.float32)

        transformed_meshes.append(transformed_mesh)
        try:
            sampled_points_all = torch.cat((sampled_points_all, sampled_points))
        except:
            sampled_points_all = sampled_points.to(sampled_points.device)

    combined_mesh = trimesh.util.concatenate(transformed_meshes)
    # Project
    u, v, z = project_points(sampled_points_all, camera_position, camera_target, camera_up, near=0.1, far = 200.0)
    u = torch.clamp(u, 0, image_size[0] - 1).long()
    v = torch.clamp(v, 0, image_size[1] - 1).long()
    apply_depth_to_image(image, u, v, z, radius=2)

    return image if return_image else None

def apply_depth_to_image(image, u, v, z, radius=2):
    h, w = image.shape
    mask = (z > 0) | (z < 0)
    u = u[mask]
    v = v[mask]
    z = z[mask]
    depth = 1.0 / z

    # Prepare neighborhood offsets
    offset_range = torch.arange(-radius, radius + 1, device=u.device)
    dy, dx = torch.meshgrid(offset_range, offset_range, indexing='ij')
    dx = dx.flatten()
    dy = dy.flatten()
    
    # Expand each point to a (2*radius + 1)^2 neighborhood
    u_expand = u.unsqueeze(1) + dx  # (N, K)
    v_expand = v.unsqueeze(1) + dy  # (N, K)
    
    # Flatten for indexing
    u_flat = u_expand.flatten()
    v_flat = v_expand.flatten()
    depth_flat = depth.unsqueeze(1).expand_as(u_expand).flatten()

    # Filter out-of-bounds coordinates
    valid = (u_flat >= 0) & (u_flat < w) & (v_flat >= 0) & (v_flat < h)
    u_flat = u_flat[valid]
    v_flat = v_flat[valid]
    depth_flat = depth_flat[valid]

    # Accumulate depth values (z-buffer max emulation: for simplicity, we'll sum)
    image.index_put_((v_flat, u_flat), depth_flat, accumulate=True)
