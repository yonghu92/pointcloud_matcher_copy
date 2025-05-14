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

# Extract the first set of transformation parameters
# Define paths to OBJ files (replace with your actual file paths)
srcs = list(['3DModel'])
print(f"Found srcs: {srcs}")

mesh_paths = get_sources(srcs)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

m_transf = torch.Tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

mesh_infos_nofix = [(get_source(x), x, m_transf.requires_grad_(True)) for x in srcs]
mesh_infos = [(path, vals.requires_grad_(True)) for path, name, vals in mesh_infos_nofix ]
print(f"{mesh_infos=}")

from core.renderers.differentiable.silhouette import pseudo_3d_renderer, sample_points_normals_colors_by_density
focal_length = torch.tensor(2.0, requires_grad=True)

BASE_FOLDER = './renders/'
from core.optimizers.priors import FixTransformPrior
PROGRAM = [FixTransformPrior('3DModel')]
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
], requires_grad=True)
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
    camera_up=torch.tensor([0.0,1.0, 0.0])
)
print("\n---------------------")
print(f"{camera_position.grad=}")
print(f"{image_data=}")
image_data.mean().backward()
print("\n=====================")
print(f"{camera_position.grad=}")
print(f"\n+++++++++++++++\n{[(name, vals.grad) for name, vals in mesh_infos]=}\n\n") # Should be non-None and non-zero if gradient flows
# Visualize the result
import matplotlib.pyplot as plt

plt.imshow(image.detach().numpy())
plt.axis("off")

plt.savefig(BASE_FOLDER+"scene_silhouette_render.png", bbox_inches='tight', pad_inches=0)
