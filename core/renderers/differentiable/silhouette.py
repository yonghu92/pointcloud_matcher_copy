import torch
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from main import PROGRAM
from core.optimizers.priors import get_name_from_file

fixtures = [prior for prior in PROGRAM if prior.group == "Fixtures"]
fixtures_dict = {fixture.pc: fixture for fixture in fixtures}
fixtures = fixtures_dict

from dataclasses import dataclass
from numpy.typing import NDArray
import trimesh
import os
import matplotlib.pyplot as plt
import numpy as np
import pickle
from trimesh.parent import Geometry
from trimesh.visual import TextureVisuals, color
from typing import Any, Generic, TypeVar
from PIL import Image
from typing import Tuple

ResultOkType = TypeVar('ResultOkType')
ResultErrType = TypeVar('ResultErrType')

@dataclass
class Ok(Generic[ResultOkType]):
    content: ResultOkType

@dataclass
class Err(Generic[ResultErrType]):
    content: ResultErrType

Result = Ok[ResultOkType] | Err[ResultErrType]

def sample_points_normals_colors_by_density(trimesh_mesh, density_per_unit_area: int=1000) -> Result[dict[str, NDArray[np.float64] | trimesh.caching.TrackedArray], str]:
    mesh = trimesh_mesh.copy()
    if isinstance(mesh.visual, TextureVisuals):
        # converts visual to color visual
        mesh.visual = mesh.visual.to_color()

    if not isinstance(mesh.visual, color.ColorVisuals):
        # if conversion was not succesfull return
        return Err("mesh.visual not an instance of `color.ColorVisuals`. Object might not have material")

    # Sample surface points
    
    area = mesh.area

    # Compute number of points to sample
    num_points = int(density_per_unit_area * area)
    points, face_indices = trimesh.sample.sample_surface(mesh, num_points)

    # Get vertex colors from face indices
    if mesh.visual.kind == 'vertex' and mesh.visual.vertex_colors is not None:
        face_vertices = mesh.faces[face_indices]
        vertex_colors = mesh.visual.vertex_colors[face_vertices[:, 0]]
        colors = vertex_colors[:, :3] / 255.0  # Normalize to [0,1]
    else:
        # Default to gray if no color
        colors = np.full((num_points, 3), 0.5)

    # Compute normals from surface
    normals = mesh.face_normals[face_indices]


    # Save to .pkl file as a dictionary
    data: dict[str, NDArray[np.float64] | trimesh.caching.TrackedArray] = {
        "points": points,
        "colors": colors,
        "normals": normals
    }

    return Ok(data)

def sample_image_points(
    image_path: str,
    num_points: int = 10,
    return_colors: bool = True
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any] | None]:
    img = Image.open(image_path).convert("RGB")
    img_np = np.array(img)
    h, w, _ = img_np.shape

    # Sample pixel indices
    ys = np.random.randint(0, h, size=num_points)
    xs = np.random.randint(0, w, size=num_points)
    coords = np.stack([xs, ys], axis=1)  # (x, y)

    if return_colors:
        colors = img_np[ys, xs] / 255.0  # normalize RGB
        return coords.astype(np.int32), colors.astype(np.float32)

    return coords.astype(np.int32), None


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


def pseudo_3d_renderer(mesh_infos, focal_length, image_size=(500, 500), return_image=True, samples_per_mesh=10, scaling_factor=0.1,
                       camera_position=torch.tensor([0.0, 10.0, 0.0]), camera_target=torch.tensor([0.0, 0.0, 0.0]), camera_up=torch.tensor([0.0, 0.0, 1.0]), grayscale=False):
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

    if grayscale:
        image = torch.zeros(image_size[1], image_size[0], dtype=torch.float32)
    else:
        image = torch.zeros(image_size[1], image_size[0], 3, dtype=torch.float32)

    transformed_meshes = []
    sampled_points_all = None
    colors_all = None
    i = 0
    for mesh_path, params, use_y_only in mesh_infos:
        mesh = trimesh.load_mesh(mesh_path)
        mesh.vertices = mesh.vertices * scaling_factor

        # Center the mesh
        mesh.vertices = torch.Tensor(mesh.vertices) - torch.Tensor(mesh.vertices).mean(dim=0, keepdim=True)
        # Apply pose transformation


        transformed_mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)
        sampled_pnc = sample_points_normals_colors_by_density(transformed_mesh, density_per_unit_area=samples_per_mesh).content

        sampled_points = torch.tensor(sampled_pnc['points'], dtype=torch.float32)
        sampled_points = fixtures.get(get_name_from_file(mesh_path), None)._external_transform(
            sampled_points, params.squeeze(), 1.0
        )
        sampled_normals = torch.tensor(sampled_pnc['normals'], dtype=torch.float32)
        sampled_normals = fixtures.get(get_name_from_file(mesh_path), None)._external_transform_normals(
            sampled_normals, params.squeeze(), 1.0
        )

        sampled_pnc = torch.cat((sampled_points, torch.Tensor(sampled_pnc['colors']), sampled_normals), dim=1)
        transformed_meshes.append(transformed_mesh)
        if i > 0:
            sampled_points_all = torch.cat((sampled_points_all, sampled_pnc))
        else:
            sampled_points_all = sampled_pnc.to(sampled_pnc.device)
        i += 1
    combined_mesh = trimesh.util.concatenate(transformed_meshes)
    
    # Project
    print(f"{sampled_points_all.shape=}")
    
    u, v, z = project_points(sampled_points_all[:, :3], camera_position, camera_target, camera_up, near=0.1, far = 200.0)
    u = torch.clamp(u, 0, image_size[0] - 1)
    v = torch.clamp(v, 0, image_size[1] - 1)
    z = z * 0.1
    image_data = apply_depth_to_image(image, u, v, z, colors=sampled_points_all[:, 3:6], normals=sampled_points_all[:, 6:], radius=2)

    return image, image_data if return_image else None

import torch
import torch

def compute_lambertian_color(normal, albedo, light_dirs=torch.tensor([[0, 0, 1], [0, 1, 1], [1, 0, 0]], dtype=torch.float32), light_colors=None):
    """
    normal:      (B, 3) tensor
    albedo:      (B, 3) tensor
    light_dirs:  (L, 3) tensor
    light_colors:(L, 3) tensor or None
    returns:     (B, 3) tensor of colors
    """
    B = normal.shape[0]
    L = light_dirs.shape[0]

    # Normalize directions
    light_dirs = torch.nn.functional.normalize(light_dirs, dim=1)  # (L, 3)
    normal = torch.nn.functional.normalize(normal, dim=1)          # (B, 3)

    if light_colors is None:
        light_colors = torch.ones((L, 3), device=normal.device)

    # (B, L): dot(normal_b, light_l)
    dot_prods = torch.matmul(normal, light_dirs.T).clamp(min=0)  # (B, L)

    # Expand for broadcasting:
    # dot_prods: (B, L, 1)
    # light_colors: (1, L, 3)
    # albedo: (B, 1, 3)
    light_contribs = dot_prods.unsqueeze(-1) * light_colors.unsqueeze(0) * albedo.unsqueeze(1)  # (B, L, 3)

    # Sum over all lights
    final_color = light_contribs.sum(dim=1)  # (B, 3)

    return final_color.clamp(0, 1)


def apply_depth_to_image(image, u, v, z, colors, normals=None, radius=2, tolerance=1.0):
    h, w, c = image.shape
    device = u.device

    # Filter valid depths
    mask = (z > 0) 
    u = torch.floor(u)
    v = torch.floor(v)
    u, v, z = u[mask], v[mask], z[mask]
    if normals is not None:
        normals = normals[mask]
    if colors is not None:
        colors = colors[mask]
    depth = 1.0 / z

    # Quantize to tolerance grid
    u_grid = (u / tolerance).round()
    v_grid = (v / tolerance).round()
    key = v_grid * w + u_grid

    # Unique keys per spatial cell
    unique_keys, inverse_indices = torch.unique(key, return_inverse=True)
    num_keys = unique_keys.shape[0]

    # Get max depth per cell
    max_depth_per_key = torch.full((num_keys,), -float("inf"), device=device)
    max_depth_per_key = max_depth_per_key.scatter_reduce(
        0, inverse_indices, depth, reduce='amax', include_self=False
    )

    # Keep only points with max depth per cell
    keep_mask = depth == max_depth_per_key[inverse_indices]
    u = u[keep_mask]
    v = v[keep_mask]
    depth = depth[keep_mask]
    if colors is not None:
        colors = colors[keep_mask]
    if normals is not None:
        normals = normals[keep_mask]

    # Create offsets for neighborhood
    offset_range = torch.arange(-radius, radius + 1, device=device)
    dy, dx = torch.meshgrid(offset_range, offset_range, indexing="ij")
    dx = dx.flatten()
    dy = dy.flatten()

    u_expand = u.unsqueeze(1) + dx
    v_expand = v.unsqueeze(1) + dy
    depth_expand = depth.unsqueeze(1).expand_as(u_expand)

    u_flat = u_expand.flatten()
    v_flat = v_expand.flatten()

    # Mask valid coordinates
    valid_mask = (u_flat >= 0) & (u_flat < w) & (v_flat >= 0) & (v_flat < h)
    u_flat = u_flat[valid_mask]
    v_flat = v_flat[valid_mask]
    depth_flat = depth.unsqueeze(1).expand_as(u_expand).flatten()
    linear_idx = (v_flat * w + u_flat).long() # here not good for gradient
    # In-place accumulation on flattened image
    image_flat = image.view(-1, 3)
    depth_flat = depth_flat[valid_mask]
    # image_flat.index_add_(0, linear_idx, depth_flat)  # add the depth
    
    if colors is not None:
        # Ensure colors tensor is of shape [N, 3]
        if colors.dim() == 2 and colors.shape[1] == 3:
            # Expanding the color tensor only in the correct dimension (the first dimension)
            if normals is not None:
                normals = torch.nn.functional.normalize(normals, dim=1)
                print(f"{normals.shape=} \n{colors.shape=} \n{u_flat.shape} \n{v_flat.shape}\n\n")  
                # normals = torch.abs(normals)
                colors = compute_lambertian_color(normals, colors)

            color_expand = colors.unsqueeze(1)  # Shape [N, 1, 3]
            color_expand = color_expand.expand(-1, u_expand.shape[1], -1)  # Shape [N, 25, 3]
            color_flat = color_expand.flatten(0, 1)  # Flatten to shape [N * 25, 3]

            if colors is not None:
                color_flat = color_flat[valid_mask]
        else:
            raise ValueError("Colors tensor must have shape [N, 3] where N is the number of points.")
        print(f"{linear_idx=}\n{u=} \n{v=} \n{z=}")
        u0 = u_flat.floor()
        v0 = v_flat.floor()
        u1 = u0 + 1
        v1 = v0 + 1

        # Bilinear weights
        wu = u_flat - u0
        wv = v_flat - v0
        w00 = (1 - wu) * (1 - wv)
        w01 = wu * (1 - wv)
        w10 = (1 - wu) * wv
        w11 = wu * wv

        # Clamp and convert indices
        u0c = u0.clamp(0, w - 1).long()
        u1c = u1.clamp(0, w - 1).long()
        v0c = v0.clamp(0, h - 1).long()
        v1c = v1.clamp(0, h - 1).long()

        # Linear indices for the 4 neighbors
        idx00 = (v0c * w + u0c)
        idx01 = (v0c * w + u1c)
        idx10 = (v1c * w + u0c)
        idx11 = (v1c * w + u1c)

        # Prepare color values with weights
        val00 = color_flat * w00.unsqueeze(1) * depth_flat.unsqueeze(1)/ 255.0
        val01 = color_flat * w01.unsqueeze(1) * depth_flat.unsqueeze(1)/ 255.0
        val10 = color_flat * w10.unsqueeze(1) * depth_flat.unsqueeze(1) / 255.0
        val11 = color_flat * w11.unsqueeze(1) * depth_flat.unsqueeze(1) / 255.0

        # Accumulate into flattened image
        image_flat.index_add_(0, idx00, val00)
        image_flat.index_add_(0, idx01, val01)
        image_flat.index_add_(0, idx10, val10)
        image_flat.index_add_(0, idx11, val11)

def apply_depth_to_image_grayscale(image, u, v, z, colors=None, radius=2, tolerance=1.0):
    h, w = image.shape
    device = u.device

    u = torch.round(u)
    v = torch.round(v)

    
    # Filter valid depths
    mask = (z > 0) | (z < 0)
    u, v, z = u[mask], v[mask], z[mask]
    if colors is not None:
        colors = colors[mask]
    depth = 1.0 / z

    # Quantize to tolerance grid
    u_grid = (u / tolerance).round()
    v_grid = (v / tolerance).round()
    key = v_grid * w + u_grid

    # Unique keys per spatial cell
    unique_keys, inverse_indices = torch.unique(key, return_inverse=True)
    num_keys = unique_keys.shape[0]

    # Get max depth per cell
    max_depth_per_key = torch.full((num_keys,), -float("inf"), device=device)
    max_depth_per_key = max_depth_per_key.scatter_reduce(
        0, inverse_indices, depth, reduce='amax', include_self=False
    )

    # Keep only points with max depth per cell
    keep_mask = depth == max_depth_per_key[inverse_indices]
    u = u[keep_mask]
    v = v[keep_mask]
    depth = depth[keep_mask]

    # Create offsets for neighborhood
    offset_range = torch.arange(-radius, radius + 1, device=device)
    dy, dx = torch.meshgrid(offset_range, offset_range, indexing="ij")
    dx = dx.flatten()
    dy = dy.flatten()

    u_expand = u.unsqueeze(1) + dx
    v_expand = v.unsqueeze(1) + dy
    depth_expand = depth.unsqueeze(1).expand_as(u_expand)

    u_flat = u_expand.flatten()
    v_flat = v_expand.flatten()

    # Mask valid coordinates
    valid_mask = (u_flat >= 0) & (u_flat < w) & (v_flat >= 0) & (v_flat < h)
    u_flat = u_flat[valid_mask]
    v_flat = v_flat[valid_mask]
    depth_flat = depth.unsqueeze(1).expand_as(u_expand).flatten()

    # Convert to linear indices
    linear_idx = (v_flat * w + u_flat).long()

    # In-place accumulation on flattened image
    image_flat = image.view(-1)
    print(f"{depth_flat=}\n{depth_flat.shape=}")
    image_flat.index_add_(0, linear_idx, depth_flat) # add the colors as well

    # image is updated in-place


