import pyvista as pv
import trimesh


def center_obj_file(obj_file_path, suffix=""):
    # Load the OBJ file using PyVista
    mesh = pv.read(obj_file_path)

    # Calculate the center of the mesh
    center = mesh.center_of_mass()

    # Translate the mesh so that its center is at the origin
    mesh.translate(-center)

    # Save the centered mesh to a new file
    centered_obj_file = obj_file_path.replace(".obj", f"{suffix}.obj")
    mesh.save(centered_obj_file)

    print(f"Centered OBJ file saved to: {centered_obj_file}")
    return centered_obj_file


def scale_obj_file(input_obj_path, scale_factor, output_obj_path=None):
    """
    Scales the point cloud in an OBJ file and saves it to a new file.

    Args:
        input_obj_path (str): Path to the input OBJ file.
        output_obj_path (str): Path to the output OBJ file where the scaled mesh will be saved.
        scale_factor (float): The factor by which to scale the point cloud.
    """
    if output_obj_path is None:
        output_obj_path = input_obj_path
    # Load the OBJ file
    mesh = trimesh.load_mesh(input_obj_path)

    # Scale the mesh by the scale_factor
    mesh.apply_scale(scale_factor)

    # Save the scaled mesh to the output file
    mesh.export(output_obj_path)

    print(f"Scaled OBJ file saved to {output_obj_path}")
