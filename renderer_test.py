import trimesh
import numpy as np
import torch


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

mesh_infos_nofix = [(get_source(x), x, params[x][0].cpu()) for x in srcs]
mesh_infos = [(path, vals, name != 'MB4') for path, name, vals in mesh_infos_nofix ]
print(f"{mesh_infos=}")

from core.renderers.differentiable.silhouette import pseudo_3d_renderer
from core.renderers.renderer import render_scene_to_image, O3DCamera

focal_length = torch.tensor(2.0, requires_grad=True)

BASE_FOLDER = './renders/'
# non differentiable renderer
render_scene_to_image(mesh_infos, O3DCamera(position=[0,20.0,0], up=[0, 0, 1], target=[0,0,0]), output_image_path=BASE_FOLDER+'non_dif_render.png')

# differentiable renderer
import math
elevation = 45.0 * math.pi / 180.0  # 45 degrees in radians
distance = 20.0  # same as before

camera_position = torch.tensor([
    0.0,
    distance * math.sin(elevation),  # Y
    distance * math.cos(elevation)   # Z
], requires_grad=True)
image, *uvz = pseudo_3d_renderer(
    mesh_infos=mesh_infos,
    focal_length=focal_length,
    image_size=(500, 500),
    return_image=True,
    samples_per_mesh=1000,
    scaling_factor=0.1,
    camera_position=camera_position,
    camera_target=torch.tensor([0.0, 0.0, 0.0]), 
    camera_up=torch.tensor([0.0,1.0, 0.0])
)
print("\n---------------------")
print(f"{camera_position.grad=}")
image.sum().backward()
print("\n=====================")
print(f"{camera_position.grad=}")  # Should be non-None and non-zero if gradient flows
# Visualize the result
import matplotlib.pyplot as plt

plt.imshow(image.detach().numpy())
plt.axis("off")

plt.savefig(BASE_FOLDER+"silhouette_render.png", bbox_inches='tight', pad_inches=0)
