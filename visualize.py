from pytorch3d.io import load_objs_as_meshes, save_obj
from pytorch3d.transforms import RotateAxisAngle, Translate
from pytorch3d.structures import join_meshes_as_batch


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
        mesh = load_objs_as_meshes([mesh_path], device=device)

        # Extract transformation parameters
        tx, ty, tz, rx, ry, rz = params.squeeze().tolist()
        verts = mesh.verts_packed() * scaling_factor  # Get vertices tensor

        # Apply rotations in Z-Y-X order and translation
        transformed_verts = fixtures.get(get_name_from_file(mesh_path), None)._external_transform(
            verts, params.squeeze(), 1.0
        )

        # Scale the transformed vertices before storing them
        transformed_verts /= scaling_factor

        # Update mesh with transformed and scaled vertices
        transformed_mesh = mesh.offset_verts((transformed_verts - mesh.verts_packed()))

        # Store transformed mesh
        transformed_meshes.append(transformed_mesh)

    # Combine all transformed meshes into a single batch
    combined_mesh = join_meshes_as_batch(transformed_meshes)

    # Extract vertices and faces for saving
    combined_verts = combined_mesh.verts_packed()
    combined_faces = combined_mesh.faces_packed()

    # Unscale the combined mesh before saving
    combined_verts /= scaling_factor

    # Save the combined mesh to an OBJ file
    save_obj(output_path, combined_verts, combined_faces)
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
srcs = ["MB4", "CF125", "CP33", "PH1.5E"]
mesh_paths = get_sources(srcs)
first_params = [params[x][0] for x in srcs]
print(f"{first_params=}")

# Call the function with the first set of params and mesh paths
output_path = "combined_transformed_mesh.obj"
transform_combine_and_save(
    mesh_paths, fixtures_dict, first_params, output_path, device="cpu", fix_rotation_only_on_z=True
)
