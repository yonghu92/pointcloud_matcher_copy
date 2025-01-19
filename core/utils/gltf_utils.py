import base64
import numpy as np
import pygltflib
import pyvista as pv
import os


def load_buffer(buffer, base_path):
    if buffer.uri.startswith("data:"):  # Embedded buffer
        header, encoded = buffer.uri.split(",", 1)
        return base64.b64decode(encoded)
    else:  # External buffer
        buffer_path = os.path.join(base_path, buffer.uri)
        with open(buffer_path, "rb") as f:
            return f.read()


def visualize_gltf(filepath):
    # Load the GLTF file
    gltf = pygltflib.GLTF2().load(filepath)
    print(f"Loaded GLTF file: {filepath}")

    base_path = os.path.dirname(filepath)
    meshes = []

    for mesh_index, mesh in enumerate(gltf.meshes):
        for primitive in mesh.primitives:
            if primitive.attributes.POSITION is not None:
                # Get the accessor and buffer view
                accessor = gltf.accessors[primitive.attributes.POSITION]
                buffer_view = gltf.bufferViews[accessor.bufferView]
                buffer = gltf.buffers[buffer_view.buffer]

                # Load the buffer
                buffer_data = load_buffer(buffer, base_path)

                # Extract vertices
                byte_offset = (buffer_view.byteOffset or 0) + (accessor.byteOffset or 0)
                byte_length = accessor.count * 12  # 3 floats of 4 bytes each
                vertices = np.frombuffer(
                    buffer_data[byte_offset : byte_offset + byte_length], dtype=np.float32
                ).reshape(-1, 3)

                # Create a PyVista mesh
                pv_mesh = pv.PolyData(vertices)
                meshes.append(pv_mesh)

    # Combine all meshes into a single one
    combined_mesh = pv.MultiBlock(meshes)

    # Visualize using PyVista
    plotter = pv.Plotter()
    plotter.add_mesh(combined_mesh, show_edges=True)
    plotter.add_axes()
    plotter.show()


if __name__ == "__main__":
    # Provide the path to your glTF file
    gltf_file = "./small_model/blender_objects/CP33.gltf"  # Replace with the actual path
    visualize_gltf(gltf_file)
