import cadquery as cq
import pyvista as pv
import numpy as np
import os


def visualize_step_file(step_file_path: str):
    """
    Visualize a STEP file using CadQuery and PyVista.

    Parameters:
        step_file_path (str): Path to the STEP file to be visualized.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(step_file_path):
        raise FileNotFoundError(f"File not found: {step_file_path}")

    if not step_file_path.lower().endswith(".step") and not step_file_path.lower().endswith(".stp"):
        raise ValueError("The file must have a .step or .stp extension")

    # Load the STEP file with CadQuery
    shape = cq.importers.importStep(step_file_path)

    # Extract solids from the shape
    solids = shape.solids()
    if not solids:
        raise ValueError("No solids found in the STEP file")

    # Collect tessellated vertices and faces
    vertices = []
    faces = []

    for solid in solids:
        tess = solid.tessellate(0.5)  # Adjust precision as needed
        solid_vertices, solid_triangles = tess
        vertex_offset = len(vertices)  # Offset for face indices in case of multiple solids

        # Convert CadQuery Vector objects to plain tuples
        vertices.extend([(v.x, v.y, v.z) for v in solid_vertices])

        # Adjust triangle indices
        for triangle in solid_triangles:
            faces.append([3] + [index + vertex_offset for index in triangle])

    # Convert vertices to a NumPy array
    vertices = np.array(vertices, dtype=np.float32)

    # Convert faces to a flat NumPy array
    faces = np.hstack(faces).astype(np.int32)

    # Create a PyVista mesh
    mesh = pv.PolyData(vertices, faces)

    # Visualize the mesh with PyVista
    plotter = pv.Plotter()
    plotter.add_mesh(mesh, color="lightblue", show_edges=True)
    plotter.show()


def convert_step_to_obj(step_file_path: str, obj_file_path: str):
    """
    Converts a STEP file to an OBJ file.

    Parameters:
        step_file_path (str): Path to the input STEP file.
        obj_file_path (str): Path to the output OBJ file.

    Raises:
        FileNotFoundError: If the STEP file does not exist.
        ValueError: If no solids are found in the STEP file.
    """
    if not os.path.exists(step_file_path):
        raise FileNotFoundError(f"STEP file not found: {step_file_path}")

    if not step_file_path.lower().endswith(".step") and not step_file_path.lower().endswith(".stp"):
        raise ValueError("The file must have a .step or .stp extension")

    # Load the STEP file with CadQuery
    shape = cq.importers.importStep(step_file_path)

    # Extract solids from the shape
    solids = shape.solids()
    if not solids:
        raise ValueError("No solids found in the STEP file")

    # Collect tessellated vertices and faces
    vertices = []
    faces = []

    for solid in solids:
        tess = solid.tessellate(0.5)  # Adjust precision as needed
        solid_vertices, solid_triangles = tess
        vertex_offset = len(vertices)  # Offset for face indices in case of multiple solids

        # Convert CadQuery Vector objects to plain tuples
        vertices.extend([(v.x, v.y, v.z) for v in solid_vertices])

        # Adjust triangle indices (make sure they are 1-based)
        for triangle in solid_triangles:
            faces.append(
                [3] + [index + vertex_offset + 1 for index in triangle]
            )  # 1-based indexing

    # Convert vertices to a NumPy array
    vertices = np.array(vertices, dtype=np.float32)

    # Write to OBJ format
    with open(obj_file_path, "w") as obj_file:
        # Write vertices
        for vertex in vertices:
            obj_file.write(f"v {vertex[0]} {vertex[1]} {vertex[2]}\n")

        # Write faces
        for face in faces:
            obj_file.write(f"f {' '.join(map(str, face[1:]))}\n")  # Skip the '3' part of the face

    print(f"STEP file successfully converted to OBJ: {obj_file_path}")


# Example usage
if __name__ == "__main__":
    # Replace with the path to your STEP file
    step_file = "./small_model/blender_objects/CP33-Step.step"

    convert_step_to_obj(step_file, "./small_model/blender_objects/CP33-Obj.obj")
    # visualize_step_file(step_file)
