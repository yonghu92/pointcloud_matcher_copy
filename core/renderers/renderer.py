import open3d as o3d
import numpy as np
import math
import torch
from open3d.visualization import rendering

def create_transform_matrix(x, y, z, rx, ry, rz, fix_t=False):
    # Rotation matrices for each axis (XYZ order)
    Rx = np.array([[1, 0, 0],
                   [0, math.cos(rx), -math.sin(rx)],
                   [0, math.sin(rx), math.cos(rx)]])
    
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)],
                   [0, 1, 0],
                   [-math.sin(ry), 0, math.cos(ry)]])
    
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0],
                   [math.sin(rz), math.cos(rz), 0],
                   [0, 0, 1]])
    if fix_t:
        R = Ry
    else: 
        R = Rz @ Ry @ Rx  # ZYX rotation order
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T

def center_mesh(mesh):
    # Compute the centroid of the mesh (center of mass)
    vertices = np.asarray(mesh.vertices)
    centroid = np.mean(vertices, axis=0)

    # Create a transformation matrix to translate the centroid to the origin
    translation = np.eye(4)
    translation[:3, 3] = -centroid  # Move the centroid to the origin
    
    # Apply the translation
    mesh.transform(translation)
    return mesh

def apply_scaling(mesh, scaling_factor):
    # Scale the mesh vertices by the scaling factor
    vertices = np.asarray(mesh.vertices)
    mesh.vertices = o3d.utility.Vector3dVector(vertices * scaling_factor)
    return mesh

def get_default_camera_values(width=640, height=480, fx=525, fy=525, cx=320, cy=240):
    camera_intrinsics = o3d.camera.PinholeCameraIntrinsic()
    camera_intrinsics.set_intrinsics(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)
    camera_extrinsic = np.eye(4)  # or replace with your camera pose matrix
    return camera_intrinsics, camera_extrinsic

class O3DCamera:
    def __init__(self, position, proj='Perspective', target=[0,0,0], up=[0, 1, 0], camera_intrinsics=get_default_camera_values()[0], camera_extrinsic=get_default_camera_values()[1]):
        self.position = position
        self.target = target
        self.up = up
        self.camera_extrinsic = camera_extrinsic
        self.camera_intrinsics = camera_intrinsics
        self.proj = proj
    
    def get_projection(self):
        return rendering.Camera.Projection.Perspective if self.proj == 'Perspective' else rendering.Camera.Projection.Ortographic

    def get_intrinsics_exstinsics(self):
        return self.camera_intrinsics, self.camera_extrinsic
    
    def get_pos(self):
        return self.position, self.target, self.up

def render_scene(mesh_infos, camera: O3DCamera, scaling_factor=0.1):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=640, height=480)  # Ensure window size matches camera parameters
    
    for mesh_path, pose, fix_t in mesh_infos:
        print(f"Loading mesh from {mesh_path}")
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if mesh.is_empty():
            print(f"Failed to load mesh: {mesh_path}")
            continue
        mesh.compute_vertex_normals()

        # Center the mesh at the origin (based on centroid)
        mesh = center_mesh(mesh)
        
        # Apply scaling
        mesh = apply_scaling(mesh, scaling_factor)
        
        # Apply transformations (position, rotation)
        transform = create_transform_matrix(*pose, fix_t=fix_t)
        mesh.transform(transform)
        
        vis.add_geometry(mesh)
    
    # Set camera
    ctr = vis.get_view_control()
    cam = o3d.camera.PinholeCameraParameters()
    cam.intrinsic = camera.camera_intrinsics
    cam.extrinsic = camera.camera_extrinsic
    ctr.convert_from_pinhole_camera_parameters(cam)
    
    vis.run()
    vis.destroy_window()

def render_scene_to_image(mesh_infos, camera: O3DCamera, scaling_factor=0.1, output_image_path="output_image.png"):
    # Create an offscreen renderer with the specified width and height
    w, h = 640, 480
    render = rendering.OffscreenRenderer(w, h)
    
    for mesh_path, pose, fix_t in mesh_infos:
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if mesh.is_empty():
            continue
        mesh.compute_vertex_normals()

        mesh = center_mesh(mesh)
        mesh = apply_scaling(mesh, scaling_factor)
        transform = create_transform_matrix(*pose, fix_t=fix_t)
        mesh.transform(transform)
        
        material = rendering.MaterialRecord()
        material.base_color = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        material.shader = "defaultLit"
        render.scene.add_geometry(mesh_path, mesh, material)

    # Set camera parameters explicitly for perspective projection
    aspect = h / w
    s = 0.1  # Set a scaling factor for the frustum
    near, far = 0.1, 200

    # Manually set the projection matrix for perspective
    render.scene.camera.set_projection(
        camera.get_projection(),
        -s, s, -s * aspect, s * aspect, near, far
    )
    
    # Set camera position and target
    render.scene.camera.look_at(camera.target, camera.position, camera.up)
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
    render.scene.add_geometry("coord", coord_frame, o3d.visualization.rendering.MaterialRecord())

    # Set up lighting (sunlight example)
    render.scene.scene.set_sun_light([-1, -1, -1], [1.0, 1.0, 1.0], 100000)
    render.scene.scene.enable_sun_light(True)
    
    # Render the scene to an image
    img = render.render_to_image()
    
    # Save the image
    o3d.io.write_image(output_image_path, img)
    print(f"Image saved to {output_image_path}")