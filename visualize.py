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


def transform_combine_and_save(
    mesh_paths,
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

        # Apply rotations in Z-Y-X order and translation
        transf = (
            (
                RotateAxisAngle(rz, axis="Z", degrees=False)
                .rotate_axis_angle(ry, axis="Y", degrees=False)
                .rotate_axis_angle(rx, axis="X", degrees=False)
                .translate(tx, ty, tz)
            )
            if (not fix_rotation_only_on_z or (table_object in mesh_path))
            else RotateAxisAngle(ry, axis="Y", degrees=False).translate(tx, ty, tz)
        )

        # Transform vertices
        verts = mesh.verts_packed() * scaling_factor  # Get vertices tensor
        transformed_verts = transf.transform_points(verts).to(device)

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


import torch
import ast
import re


def load_params_from_file(file_path):
    """Load transformation parameters from a text file and convert them to tensors."""
    with open(file_path, "r") as f:
        data = f.read()

    # Remove 'device='... occurrences (e.g., device='cuda:0' or device='cpu')
    data = re.sub(r",?\s*device=['\"]\w+[:\d]*['\"]", "", data)

    # Evaluate string with PyTorch tensor definition
    params_list = eval(data, {"tensor": torch.tensor})

    return params_list


# Load parameters from file
file_path = "./logs/log.txt"

params = load_params_from_file(file_path)

# Extract the first set of transformation parameters
first_params = [x[0] for x in params]
# Define paths to OBJ files (replace with your actual file paths)
mesh_paths = get_sources(["MB4", "CF125", "CP33", "PH1.5E"])

# Call the function with the first set of params and mesh paths
output_path = "combined_transformed_mesh.obj"
transform_combine_and_save(
    mesh_paths, first_params, output_path, device="cpu", fix_rotation_only_on_z=True
)
