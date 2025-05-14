import trimesh
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms
import torch
import matplotlib.pyplot as plt

def plot_sampled_pixels(samples: torch.Tensor, title, image_size=None):
    """
    Plots sampled (x, y, r, g, b) pixels.

    Args:
        samples (torch.Tensor): Tensor of shape (N, 5) with [x, y, r, g, b] per row.
        image_size (tuple, optional): (width, height) to set axis limits. If None, auto-scaled.
    """
    assert samples.shape[1] == 5, "Expected tensor shape (N, 5)"

    xs = samples[:, 0].cpu().numpy()
    ys = samples[:, 1].cpu().numpy()
    colors = samples[:, 2:5].cpu().numpy()

    plt.figure(figsize=(8, 8))
    plt.scatter(xs, ys, c=colors, s=1, marker='o')

    if image_size:
        W, H = image_size
        plt.xlim([0, W])
        plt.ylim([H, 0])  # (0, 0) at top-left, like image coordinates

    plt.axis('off')
    plt.gca().set_aspect('equal')
    plt.savefig(f'./renders/{title}.png')

def load_image_as_tensor(path: str) -> torch.Tensor:
    """
    Loads an image from the given path and converts it to a PyTorch tensor,
    preserving the original pixel dimensions.

    Args:
        path (str): Path to the image file.

    Returns:
        torch.Tensor: Image tensor with shape (C, H, W), pixel values in [0, 1].
    """
    image = Image.open(path).convert('RGB')      # Ensure 3 channels
    transform = transforms.ToTensor()            # Converts to tensor without resizing
    return transform(image)
import torch
import torch.nn.functional as F

def pick_random_rows(tensor: torch.Tensor, k: int, replace=False) -> torch.Tensor:
    """
    Randomly samples k rows from the input tensor, in a differentiable-compatible way.
    Gradients flow through selected values, but not through indices.

    Args:
        tensor (torch.Tensor): Input tensor of shape (N, D)
        k (int): Number of rows to sample
        replace (bool): Whether to sample with replacement

    Returns:
        torch.Tensor: Sampled rows, shape (k, D)
    """
    N = tensor.shape[0]
    if replace:
        indices = torch.randint(0, N, (k,), device=tensor.device)
    else:
        assert k <= N, "k must be <= N when sampling without replacement"
        indices = torch.randperm(N, device=tensor.device)[:k]
    return tensor[indices]


def sample_image_pixels(image_tensor: torch.Tensor, N: int) -> torch.Tensor:
    """
    Samples N (x, y) coordinates from the image using bilinear interpolation
    and returns a tensor of shape (N, 5) with columns [x, y, r, g, b].

    Args:
        image_tensor (torch.Tensor): Image tensor of shape (3, H, W) with values in [0, 1].
        N (int): Number of pixels to sample.

    Returns:
        torch.Tensor: Tensor of shape (N, 5) with columns [x, y, r, g, b].
    """
    C, H, W = image_tensor.shape
    assert C == 3, "Expected 3-channel RGB image"

    # Sample N (x, y) in image space [0, W), [0, H)
    xs = torch.rand(N) * (W - 1)
    ys = torch.rand(N) * (H - 1)

    # Normalize coordinates to [-1, 1] for grid_sample
    xs_norm = (xs / (W - 1)) * 2 - 1
    ys_norm = (ys / (H - 1)) * 2 - 1

    # Create grid of shape (1, N, 1, 2)
    grid = torch.stack([xs_norm, ys_norm], dim=1).view(1, N, 1, 2)

    # Prepare image for sampling: (1, C, H, W)
    image_tensor = image_tensor.unsqueeze(0)

    # Use bilinear interpolation
    sampled_rgb = F.grid_sample(image_tensor, grid, mode='bilinear', align_corners=True)
    sampled_rgb = sampled_rgb.view(3, N).transpose(0, 1)  # shape: (N, 3)

    # Stack result: (N, 5)
    return torch.cat([xs.unsqueeze(1), ys.unsqueeze(1), sampled_rgb], dim=1)


def get_source(piece, src="OBJ"):
    if src.lower() == "obj":
        return f"./small_model/blender_objects/{piece}-Obj.obj"
    elif src.lower() == "step":
        return f"./small_model/blender_objects/{piece}-Step.step"
    elif src.lower() == "bin":
        return f"./bin/blender_objects/{piece}.bin"
    elif src.lower() == "gltf":
        return f"./bin/blender_objects/{piece}.gltf"
    else:
        print("Only obj, step, bin, and gltf are supported.")


def get_sources(pieces, src="OBJ"):
    return [get_source(x, src) for x in pieces]


from main import PROGRAM
from core.optimizers.priors import get_name_from_file


def center_pcd(pc):
    centroid = pc.mean(dim=0, keepdim=True)
    return pc - centroid
    


def get_scene(scene, src="OBJ"):
    if src.lower() == "obj":
        return f"./small_model/target_scene/OBJ/{scene}.obj"
    elif src.lower() == "usdz":
        return f"./small_model/target_scene/USDZ/{scene}.usdz"
    else:
        print("Only obj, and usdz are supported.")


import torch
import ast
import re


# Load parameters from file
file_path = "./logs/log.txt"
import pickle as pk

with open("logs/log.txt", "rb") as f:
    params = pk.load(f)

# Extract the first set of transformation parameters
# Define paths to OBJ files (replace with your actual file paths)
srcs = list(params.keys())
print(f"Found srcs: {srcs}")

mesh_paths = get_sources(srcs)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mesh_infos_nofix = [(get_source(x), x, params[x][0].to(device)) for x in srcs]
mesh_infos = [(path, vals) for path, name, vals in mesh_infos_nofix ]
print(f"{mesh_infos=}")

from core.renderers.differentiable.silhouette import pseudo_3d_renderer, sample_points_normals_colors_by_density
focal_length = torch.tensor(2.0, requires_grad=True)

BASE_FOLDER = './renders/'
from main import PROGRAM
fixtures = [prior for prior in PROGRAM if prior.group == "Fixtures"]
fixtures_dict = {fixture.pc: fixture for fixture in fixtures}
fixtures = fixtures_dict

# differentiable renderer
import math
elevation = 45.0 * math.pi / 180.0  # 45 degrees in radians
distance = 20.0 

camera_position = torch.tensor([
    0.0,
    distance * math.sin(elevation),  # Y
    distance * math.cos(elevation)   # Z
], device=device, requires_grad=True)

import torch.optim as optim 
optimizer = optim.Adam([camera_position], lr = 0.1)
for i in range(250):
    image, image_data = pseudo_3d_renderer(
        mesh_infos=mesh_infos,
        focal_length=focal_length,
        fixtures=fixtures,
        image_size=(500, 500),
        return_image=True,
        samples_per_mesh=1000,
        scaling_factor=.1,
        camera_position=camera_position,
        camera_target=torch.tensor([0.0, 0.0, 0.0]), 
        camera_up=torch.tensor([0.0,1.0, 0.0]),
        device=device
    )
    if i == 0:
        plot_sampled_pixels(image_data.detach(), title='image_data_original')

    _image_data = pick_random_rows(image_data, 1000).to(device)
    target_image = load_image_as_tensor('./renders/scene_silhouette_render.png')
    target_image_data = sample_image_pixels(target_image, 10000).to(device)
    from core.optimizers.manip.color_chamfer_distance import color_chamfer_distance
    loss_ = color_chamfer_distance(_image_data.unsqueeze(0), target_image_data.unsqueeze(0))

    # print("\n---------------------")
    # print(f"{camera_position.grad=}")
    # print(f"{_image_data=}")]
    optimizer.zero_grad()
    loss_.backward()
    optimizer.step()

    # print("\n=====================")
    print(f"Epoch {i}: {camera_position=} {camera_position.grad=} loss={loss_.item()}")
    # print(f"\n+++++++++++++++\n{[(name, vals.grad) for name, vals in mesh_infos]=}\n\n") # Should be non-None and non-zero if gradient flows


    # print(f"{_image_data.shape=}\n{target_image_data.shape=}\n{image.shape=}\n{target_image.shape=}\n")


plot_sampled_pixels(image_data.detach(), title='image_data')
plot_sampled_pixels(target_image_data, title='target_image_data')
# Visualize the result
plt.figure()
plt.imshow(image.cpu().detach().numpy())
plt.axis("off")

plt.savefig(BASE_FOLDER+"fited_silhouette_render.png", bbox_inches='tight', pad_inches=0)
