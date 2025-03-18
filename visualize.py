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
def transform_combine_and_save(
    mesh_paths,
    fixtures: dict,
    params_list,
    output_path,
    device="cpu",
    fix_rotation_only_on_z=False,
    fix_table_object_z=False,
    table_object="MB4",
    scaling_factor=0.1,
):
    """
    Load, transform, combine multiple meshes, and save to an OBJ file.

    Args:
        mesh_paths (list of str): List of paths to mesh files (OBJ format).
        params_list (list of torch.Tensor): List of 1x6 tensors (tx, ty, tz, rx, ry, rz).
        output_path (str): Path to save the combined mesh as an OBJ file.
        device (str): Device to perform computation ('cpu' or 'cuda').
        fix_rotation_only_on_z (bool): if rotation for should be fixed for all outside of table obj
        fix_table_object_z (bool): same but for table
        table_object (str): name of the table object, dfacults fo "MB4"
        scaling_factor (float): the same scaling factor used in PointCloudOptimizerDigitalTwin.fit_*
    Returns:
        None
    """
    assert len(mesh_paths) == len(
        params_list
    ), "Number of meshes must match number of parameter sets."

    transformed_meshes = []

    # Scaling factor for meshes

    for mesh_path, params in zip(mesh_paths, params_list):
        # Load mesh
        mesh = trimesh.load_mesh(mesh_path)
        # mesh.vertices = center_pcd(torch.Tensor(mesh.vertices).to("cpu"))

        # Extract transformation parameters
        mesh.vertices = mesh.vertices * scaling_factor  # Get vertices tensor
        
        # Center the mesh
        mesh.vertices = torch.Tensor(mesh.vertices) - torch.Tensor(mesh.vertices).mean(dim=0, keepdim=True)

        # Apply rotations in Z-Y-X order and translation
        mesh.vertices = fixtures.get(get_name_from_file(mesh_path), None)._external_transform(
            torch.Tensor(mesh.vertices).to("cpu"), params.squeeze(), 1.0
        )

        mesh.vertices = torch.Tensor(mesh.vertices)

        # Scale the transformed vertices before storing them
        mesh.vertices /= scaling_factor * scaling_factor  # idk why:()
        mesh.vertices = torch.Tensor(mesh.vertices)

        transformed_mesh = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)

        # Store transformed mesh
        transformed_meshes.append(transformed_mesh)

    # Combine all transformed meshes into a single batch
    combined_mesh = trimesh.util.concatenate(transformed_meshes)

    # Unscale the combined mesh before saving

    # Save the combined mesh to an OBJ file
    combined_mesh.export(output_path)

    print(f"Combined mesh saved to {output_path}")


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

fixtures = [prior for prior in PROGRAM if prior.group == "Fixtures"]
fixtures_dict = {fixture.pc: fixture for fixture in fixtures}


def getTransformFunction(name):
    fixture_prior = fixtures_dict.get(name, None)
    return fixture_prior.apply()


# Load parameters from file
file_path = "./logs/log.txt"
import pickle as pk

with open("logs/log.txt", "rb") as f:
    params = pk.load(f)

# Extract the first set of transformation parameters
# Define paths to OBJ files (replace with your actual file paths)
srcs = list(params.keys())
print(f"Found srcs: {srcs}")
# srcs = ["MB4"]

mesh_paths = get_sources(srcs)
first_params = [params[x][0] for x in srcs]
print(f"{first_params=}")

# Call the function with the first set of params and mesh paths
output_path = "combined_transformed_mesh.obj"
__dev = torch.device("cpu" if torch.cuda.is_available() else "cpu")
transform_combine_and_save(
    mesh_paths, fixtures_dict, first_params, output_path, device=__dev, fix_rotation_only_on_z=True
)
