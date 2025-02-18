import os
import json
import torch
import numpy as np
from pytorch3d.io import load_objs_as_meshes, save_obj, load_obj
from pytorch3d.io.obj_io import _save, _Faces, _Aux
from pytorch3d.structures import join_meshes_as_scene, Meshes, join_meshes_as_batch
from pytorch3d.transforms import Rotate, Translate, Scale, RotateAxisAngle
import os
import torch.optim as optim

import warnings
from collections import namedtuple
from pathlib import Path
from typing import List, Optional
from pytorch3d.utils import ico_sphere
import numpy as np
import torch
from iopath.common.file_io import PathManager
from PIL import Image
from pytorch3d.common.datatypes import Device
from pytorch3d.io.mtl_io import load_mtl, make_mesh_texture_atlas
from pytorch3d.io.utils import _check_faces_indices, _make_tensor, _open_file, PathOrStr
from pytorch3d.renderer import TexturesAtlas, TexturesUV
from pytorch3d.structures import join_meshes_as_batch, Meshes
import os
import torch
import matplotlib.pyplot as plt
import pytorch3d
from pytorch3d.utils import ico_sphere
import numpy as np
from tqdm.notebook import tqdm
from rich import print
from rich.markdown import Markdown

# Util function for loading meshes
from pytorch3d.io import load_objs_as_meshes, save_obj
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.loss import (
    chamfer_distance,
    mesh_edge_loss,
    mesh_laplacian_smoothing,
    mesh_normal_consistency,
)
import cv2

# Data structures and functions for rendering
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    look_at_view_transform,
    FoVPerspectiveCameras,
    PointLights,
    DirectionalLights,
    Materials,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftPhongShader,
    SoftSilhouetteShader,
    SoftPhongShader,
    TexturesVertex,
    Textures,
)
from torchvision.utils import save_image
import torch
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.renderer import (
    PerspectiveCameras,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    BlendParams,
    HardPhongShader,
)
import math
from core.utils.pkl_utils import (
    obj_to_torch_tensor_pointcloud,
    visualize_pkl_tensor,
    scale_pointcloud,
)
from core.utils.mask_pointcloud_utils import remove_table_from_scene


def rotation_matrix_from_zxy_rad_torch(zxy_deg):
    """
    Generate a 3x3 rotation matrix from ZXY Euler angles in radians.

    Args:
        zxy_rad (torch.Tensor): The ZXY Euler angles in radians, with shape (3,) or (N, 3).

    Returns:
        torch.Tensor: The 3x3 rotation matrix, with shape (3, 3) or (N, 3, 3).
    """

    zxy_rad = torch.tensor(
        np.array(
            [math.radians(zxy_deg[0][0]), math.radians(zxy_deg[0][1]), math.radians(zxy_deg[0][2])]
        )
    )
    print(f"ZXY_RAD : {zxy_rad}")
    if zxy_rad.ndim == 1:
        zxy_rad = zxy_rad.unsqueeze(0)

    # Compute the individual rotation matrices
    z, x, y = zxy_rad.unbind(dim=-1)

    # Rotation matrix for rotation around Z axis
    Rz = torch.stack(
        [
            torch.cos(z),
            -torch.sin(z),
            torch.zeros_like(z),
            torch.sin(z),
            torch.cos(z),
            torch.zeros_like(z),
            torch.zeros_like(z),
            torch.zeros_like(z),
            torch.ones_like(z),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)

    # Rotation matrix for rotation around X axis
    Rx = torch.stack(
        [
            torch.ones_like(x),
            torch.zeros_like(x),
            torch.zeros_like(x),
            torch.zeros_like(x),
            torch.cos(x),
            -torch.sin(x),
            torch.zeros_like(x),
            torch.sin(x),
            torch.cos(x),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)

    # Rotation matrix for rotation around Y axis
    Ry = torch.stack(
        [
            torch.cos(y),
            torch.zeros_like(y),
            torch.sin(y),
            torch.zeros_like(y),
            torch.ones_like(y),
            torch.zeros_like(y),
            -torch.sin(y),
            torch.zeros_like(y),
            torch.cos(y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)

    # Combined rotation matrix
    R = torch.bmm(Rz, torch.bmm(Rx, Ry))

    if R.shape[0] == 1:
        R = R.squeeze(0)

    return R


class PointCloudOptimizerDigiTwin:
    def __init__(self, save_files=True):
        self.save_files = save_files
        # Setup
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
        print(device)

        # device: CPU/GPU
        self.device = device

    def loss_fn(self, mesh_points, point_cloud):
        # mesh_points = obj_to_pkl2(mesh)
        # print('MESH POINTS SHAPE:',mesh_points.shape)

        distances, _ = chamfer_distance(
            mesh_points.unsqueeze(0), point_cloud.unsqueeze(0), single_directional=True
        )
        return distances

    def loss_fn_bid(self, mesh_points, point_cloud):
        # mesh_points = obj_to_pkl2(mesh)
        # print('MESH POINTS SHAPE:',mesh_points.shape)

        distances, _ = chamfer_distance(mesh_points.unsqueeze(0), point_cloud.unsqueeze(0))
        return distances

    def check_(self, params, path, show_pkl=False):
        mesh = self.mesh_
        point_cloud = self.pc_
        transformed_mesh = self.transform_mesh(mesh, params)
        # salvezi meshu path.obj
        save_obj(
            f=f"{path}.obj",
            verts=transformed_mesh.verts_packed(),
            faces=transformed_mesh.faces_packed(),
        )
        # si pointlcoudul path.pkl
        np.savetxt(fname=f"{path}.pkl", X=point_cloud)
        print(
            Markdown(
                f"""# Saved PointCloud and OBJ
                            - {path}.obj
                            - {path}.pkl
                        """
            )
        )
        if show_pkl:
            visualize_pkl_tensor(point_cloud)

    def transform_mesh(self, mesh, params):
        # Extract parameters
        tx, ty, tz, rx, ry, rz = params
        # print(params)
        # Create transformation matrices
        transf = (
            RotateAxisAngle(rz, axis="Z", degrees=False)
            .rotate_axis_angle(ry, axis="Y", degrees=False)
            .rotate_axis_angle(rx, axis="X", degrees=False)
            .translate(tx, ty, tz)
        )

        verts = mesh.verts_packed()
        faces = mesh.faces_packed()
        # Apply transformations
        transformed_verts = transf.transform_points(verts)

        transformed_mesh = pytorch3d.structures.Meshes(
            verts=[transformed_verts.to(self.device)],
            faces=[faces.to(self.device)],
        )

        return transformed_mesh

    def transform_pc(self, pc, params, sz=1, fix_rotation_only_on_z=False):
        # Extract parameters
        tx, ty, tz, rx, ry, rz = params
        # print(params)
        # Create transformation matrices
        transf = (
            (
                RotateAxisAngle(rz, axis="Z", degrees=False)
                .rotate_axis_angle(ry, axis="Y", degrees=False)
                .rotate_axis_angle(rx, axis="X", degrees=False)
                .translate(tx, ty, tz)
                .scale(sz, sz, sz)
            )
            if not fix_rotation_only_on_z
            else RotateAxisAngle(ry, axis="Y", degrees=False)
            .translate(tx, ty, tz)
            .scale(sz, sz, sz)
        )

        # Apply transformations
        transformed_verts = transf.transform_points(pc).to(self.device)
        return transformed_verts

    def fit(
        self,
        obj_mesh_path,
        obj_target_scene_path,
        epochs=10,
        disp_=True,
        initial=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ):
        # Initialize mesh and point cloud

        mesh = load_objs_as_meshes([obj_mesh_path])  # Adjust based on your file format
        point_cloud = obj_to_torch_tensor_pointcloud(
            obj_target_scene_path
        )  # Adjust based on your data
        self.mesh_ = mesh
        self.pc_ = point_cloud

        # Set parameters
        rx, ry, rz = 246 - 360, 315 - 360, 175
        xdeg, ydeg, zdeg = rx * np.pi / 180, ry * np.pi / 180, rz * np.pi / 180

        self.mesh_pc_ = obj_to_torch_tensor_pointcloud(
            mesh_path=mesh, num_points=1000, device=self.device
        )
        # 0_0_2R330_334_325
        params = torch.tensor(initial, requires_grad=True)  # Initial position and rotation
        optimizer = optim.Adam([params], lr=1e-2)
        point_cloud_tensor = torch.tensor(point_cloud, dtype=torch.float32)

        for epoch in range(epochs):
            optimizer.zero_grad()

            # Transform the mesh using the current parameters
            transformed_mesh = self.transform_pc(self.mesh_pc_, params)
            # Calculate the loss
            loss = self.loss_fn(transformed_mesh, point_cloud_tensor)

            # Backpropagate
            loss.backward()
            optimizer.step()

            if epoch % 2 == 0:
                print(Markdown(f"- **Epoch** {epoch}, Loss: {loss.item()} | {params}"))

        if disp_:
            visualize_pkl_tensor(transformed_mesh)
            visualize_pkl_tensor(self.pc_)
            plt.show()

        return (params, loss)

    # def fit_batch(
    #     self,
    #     obj_mesh_path,
    #     obj_target_scene_path,
    #     epochs=10,
    #     disp_=True,
    #     initial_guesses_nr=20,
    #     initial_guesses=None,
    # ):
    #     # Load mesh and point cloud
    #     mesh = load_objs_as_meshes([obj_mesh_path])  # Adjust based on your file format
    #     point_cloud = obj_to_torch_tensor_pointcloud(
    #         obj_target_scene_path
    #     )  # Adjust based on your data

    #     self.mesh_ = mesh
    #     self.pc_ = point_cloud
    #     self.mesh_pc_ = obj_to_torch_tensor_pointcloud(
    #         mesh_path=mesh, num_points=1000, device=self.device
    #     )

    #     if initial_guesses == None:
    #         # Default initial guesses if none provided
    #         initial_guesses = torch.rand(6, initial_guesses_nr).T * 8 - 4  # AICI
    #         # Convert initial guesses to a tensor
    #         initial_guesses = torch.tensor(initial_guesses, requires_grad=True)
    #     else:
    #         initial_guesses = torch.tensor(initial_guesses, requires_grad=True)

    #     initial_guesses_nr = initial_guesses.shape[0]
    #     # Create an optimizer for all initial guesses
    #     optimizer = optim.Adam([initial_guesses], lr=1e-2)

    #     point_cloud_tensor = torch.tensor(point_cloud, dtype=torch.float32)

    #     # Store losses for each guess
    #     losses = []

    #     for epoch in range(epochs):
    #         optimizer.zero_grad()

    #         # Transform the mesh using the current parameters for all initial guesses
    #         transformed_meshes = []
    #         for params in initial_guesses:
    #             transformed_mesh = self.transform_pc(self.mesh_pc_, params)
    #             transformed_meshes.append(transformed_mesh)

    #         # Calculate the loss for each transformed mesh
    #         loss_batch = torch.stack(
    #             [self.loss_fn(tm, point_cloud_tensor) for tm in transformed_meshes]
    #         )
    #         total_loss = loss_batch.sum()  # Sum the losses for optimization

    #         # Backpropagate
    #         total_loss.backward()
    #         optimizer.step()

    #         if epoch % 2 == 0 and disp_:
    #             print(Markdown(f"- **Epoch** {epoch}, Total Loss: {total_loss.item()}"))

    #         losses.append(loss_batch.detach())

    #     # Convert losses to a tensor and select the best 5
    #     losses = torch.stack(losses).min(dim=0)[0]  # Min loss across epochs for each initial guess
    #     top_indices = torch.topk(losses, k=min(5, initial_guesses_nr), largest=False).indices

    #     # Get the top 5 parameters and their corresponding losses
    #     top_params = initial_guesses[top_indices]
    #     top_losses = losses[top_indices]

    #     # Output the results
    #     print(Markdown(f"- **Top 5 Initial Guesses with Minimum Losses:**"))
    #     for i, (params, loss) in enumerate(zip(top_params, top_losses)):
    #         print(Markdown(f"{i+1}: Loss: {loss.item()} | Params: {params.tolist()}"))

    #     if disp_:
    #         _transformed_mesh = self.transform_pc(self.mesh_pc_, top_params[0]).detach()
    #         visualize_pkl_tensor(_transformed_mesh)
    #         visualize_pkl_tensor(self.pc_)
    #         plt.show()

    #     return top_params, top_losses

    def fit_meshes(
        self,
        obj_mesh_paths,
        obj_target_scene_path,
        epochs=10,
        disp_=True,
        initial_guesses_nr=20,
        initial_guesses=None,
        separate_loss=True,
        density=100,
        scaling_factor=0.01,
    ):
        from pytorch3d.structures import Meshes, Pointclouds, join_meshes_as_scene
        from pytorch3d.loss import point_mesh_face_distance
        from pytorch3d.io import load_objs_as_meshes

        # Load target point cloud
        point_cloud = obj_to_torch_tensor_pointcloud(obj_target_scene_path, num_points=density)
        point_cloud = scaling_factor * point_cloud
        self.pc_ = point_cloud

        # Load meshes
        device = self.device
        self.meshes_ = [load_objs_as_meshes([m], device=device) for m in obj_mesh_paths]

        print(initial_guesses)
        if initial_guesses is None:
            initial_guesses = torch.cat(
                [
                    (torch.rand(3, initial_guesses_nr * len(self.meshes_)) * 1.0 - 0.5),
                    torch.rand(3, initial_guesses_nr * len(self.meshes_)) * 8.0 - 4.0,
                ]
            ).T.to(device)
        initial_guesses = torch.tensor(initial_guesses, requires_grad=True).to(device)

        initial_guesses_nr = int(initial_guesses.shape[0] / len(self.meshes_))
        optimizer = optim.Adam([initial_guesses], lr=1e-1)

        losses = []
        for epoch in range(epochs):
            optimizer.zero_grad()

            transformed_meshes = []
            mesh_batch_guesses = torch.split(
                initial_guesses, split_size_or_sections=initial_guesses_nr
            )
            print()

            for i, guess in enumerate(mesh_batch_guesses):
                for params in guess:
                    transformed_mesh = self.transform_mesh(
                        self.meshes_[i], params
                    )  # Apply transformation
                    transformed_meshes.append(transformed_mesh)

            transformed_meshes_2 = join_meshes_as_scene(transformed_meshes)
            pcl = Pointclouds([point_cloud])
            loss_mi = point_mesh_face_distance(transformed_meshes_2, pcl)
            loss_batch = torch.stack([loss_mi for tm in transformed_meshes])
            total_loss = loss_batch.sum() / len(transformed_meshes)

            total_loss.backward(retain_graph=True)
            optimizer.step()

            if epoch % 2 == 0 and disp_:
                print(f"- **Epoch {epoch}, Total Loss: {total_loss.item()}**")

            losses.append(loss_batch.detach())

        losses = torch.stack(losses).min(dim=0)[0]
        splt = torch.split(losses, split_size_or_sections=initial_guesses_nr)
        top_indices = [
            torch.topk(l, k=min(5, initial_guesses_nr), largest=False).indices for l in splt
        ]

        top_params = []
        top_losses = []
        for obi in range(len(top_indices)):
            a, b = [], []
            for index_i in range(len(top_indices[obi])):
                a.append(mesh_batch_guesses[obi].detach()[top_indices[obi][index_i]])
                b.append(splt[obi].detach()[top_indices[obi][index_i]])
            top_params.append(a)
            top_losses.append(b)

        return top_params, top_losses

    def fit_pointclouds(
        self,
        obj_mesh_paths,
        obj_target_scene_path,
        epochs=10,
        disp_=True,
        initial_guesses_nr=20,
        initial_guesses=None,
        separate_loss=True,
        density=100,
        scaling_factor=0.1,
        overlap=False,
        fix_rotation_only_on_z=False,
        lr=7 * 1e-2,
    ):
        # Load mesh and point cloud
        # Adjust based on your file format
        point_cloud = obj_target_scene_path

        if isinstance(obj_target_scene_path, str):
            point_cloud = obj_to_torch_tensor_pointcloud(
                obj_target_scene_path, num_points=density
            )  # Adjust based on your data
        self.mesh_nr_ = len(obj_mesh_paths)
        point_cloud = scaling_factor * point_cloud
        self.pc_ = point_cloud
        self.mesh_pcs_ = [
            obj_to_torch_tensor_pointcloud(
                mesh_path=m, num_points=density, device=self.device, scale=scaling_factor
            )
            for m in obj_mesh_paths
        ]

        # self.mesh_pcs_ = [x * scaling_factor for x in self.mesh_pcs_]

        print(initial_guesses)
        if initial_guesses == None:
            # Default initial guesses if none provided
            initial_guesses = torch.cat(
                [
                    (torch.rand(3, initial_guesses_nr * self.mesh_nr_) * 8.0 - 4.0),
                    torch.rand(3, initial_guesses_nr * self.mesh_nr_) * 8.0 - 4.0,
                ]
            ).T.to(
                self.device
            )  # AICI
            # Convert initial guesses to a tensor
            initial_guesses = torch.tensor(initial_guesses, requires_grad=True)
        else:
            initial_guesses = torch.tensor(initial_guesses, requires_grad=True)
        initial_size_guess = torch.tensor([1.0], requires_grad=True)
        initial_guesses_nr = int(initial_guesses.shape[0] / len(obj_mesh_paths))
        # Create an optimizer for all initial guesses
        optimizer = optim.Adam([initial_guesses], lr=lr)

        point_cloud_tensor = torch.tensor(point_cloud, dtype=torch.float32).to(self.device)

        # Store losses for each guess
        losses = []

        for epoch in range(epochs):
            optimizer.zero_grad()

            # Transform the mesh using the current parameters for all initial guesses
            transformed_meshes = []
            mesh_batch_guesses = torch.split(
                initial_guesses, split_size_or_sections=initial_guesses_nr
            )
            for i, guess in enumerate(mesh_batch_guesses):
                for params in guess:
                    transformed_mesh = self.transform_pc(
                        self.mesh_pcs_[i],
                        params,
                        1.0,
                        fix_rotation_only_on_z=fix_rotation_only_on_z,
                    )
                    transformed_meshes.append(transformed_mesh)

            # Calculate the loss for each transformed mesh
            # loss_batch = torch.stack(
            #     [self.loss_fn(tm, point_cloud_tensor) for tm in transformed_meshes]
            # )

            # total_loss = loss_batch.sum()  # Sum the losses for optimization

            loss_mi = self.loss_fn_bid(point_cloud_tensor, torch.cat(transformed_meshes))

            loss_decay_factor = 2.0
            loss_overlap = (
                torch.stack(
                    [
                        torch.atan(
                            1.0
                            / (
                                self.loss_fn(
                                    transformed_meshes[i],
                                    torch.cat(
                                        transformed_meshes[0:i] + transformed_meshes[i + 1 :]
                                    ),
                                )
                                * loss_decay_factor
                            )
                        )
                        # convert to negative positive
                        for i in range(len(transformed_meshes))
                    ]
                )
                if overlap
                else torch.tensor([0.0]).to(self.device)
            )

            loss_batch = (
                torch.stack(
                    [loss_mi + self.loss_fn(tm, point_cloud_tensor) for tm in transformed_meshes]
                )
                if separate_loss
                else torch.stack(
                    [self.loss_fn(tm, point_cloud_tensor) for tm in transformed_meshes]
                )
            )
            total_loss = (
                (loss_mi + loss_overlap.mean() if overlap else loss_batch.mean())
                if separate_loss
                else loss_batch.sum() / len(transformed_meshes)
            )

            # Backpropagate
            total_loss.backward()
            optimizer.step()

            if epoch % 2 == 0 and disp_:
                print(Markdown(f"- **Epoch** {epoch}, Total Loss: {total_loss.item()}"))

            losses.append(loss_batch.detach())

        # Convert losses to a tensor and select the best 5
        # return initial_guesses.detach().numpy(), losses
        losses = torch.stack(losses).min(dim=0)[0]  # Min loss across epochs for each initial guess
        splt = torch.split(losses, split_size_or_sections=initial_guesses_nr)
        print(splt)
        top_indices = [
            torch.topk(l, k=min(5, initial_guesses_nr), largest=False).indices for l in splt
        ]

        # Get the top 5 parameters and their corresponding losses

        print(top_indices)

        top_params = []
        top_losses = []
        for obi in range(0, len(top_indices)):
            a = []
            b = []
            for index_i in range(0, len(top_indices[obi])):
                a.append(((mesh_batch_guesses)[obi].detach())[top_indices[obi][index_i]])
                b.append(((splt)[obi].detach())[top_indices[obi][index_i]])
            top_params.append(a)
            top_losses.append(b)

        # top_params = [[mesh_batch_guesses[i][ti] for ti in top_indices] for i in range(0, self.mesh_nr_)]
        # top_losses = [[splt[i][ti] for ti in top_indices] for i in range(0, self.mesh_nr_)]

        # Output the results
        print(Markdown(f"- **Top 5 Initial Guesses with Minimum Losses:**"))
        for k in range(0, len(top_params)):
            for i, (params, loss) in enumerate(zip(top_params[k], top_losses[k])):
                print(
                    Markdown(
                        f'[{k}: {obj_mesh_paths[k].split("/")[-1]}] -> {i+1}: Loss: {loss.item()} | Params: {params.tolist()}'
                    )
                )

        print(Markdown(f"- *initial_size_guess* = {initial_size_guess}"))
        if self.save_files:
            _transformed_mesh = None

            for i in range(0, len(self.mesh_pcs_)):

                _transformed_mesh2 = self.transform_pc(self.mesh_pcs_[i], top_params[i][0]).detach()
                if _transformed_mesh is None:
                    _transformed_mesh = _transformed_mesh2
                else:
                    _transformed_mesh = torch.cat([_transformed_mesh, _transformed_mesh2])

            _transformed_mesh /= scaling_factor
            self.pc_ /= scaling_factor
            visualize_pkl_tensor(_transformed_mesh.cpu(), show=False)
            visualize_pkl_tensor(self.pc_.cpu(), show=False, filename="target.png")
            return top_params, top_losses

        return top_params, top_losses

    def fit_pointclouds_customloss1(
        self,
        obj_mesh_paths,
        obj_target_scene_path,
        epochs=10,
        disp_=True,
        initial_guesses_nr=20,
        initial_guesses=None,
        separate_loss=True,
        density=100,
        scaling_factor=0.01,
    ):
        # Load mesh and point cloud
        # Adjust based on your file format
        point_cloud = obj_to_torch_tensor_pointcloud(
            obj_target_scene_path, num_points=density
        )  # Adjust based on your data
        self.mesh_nr_ = len(obj_mesh_paths)
        point_cloud = scaling_factor * point_cloud
        self.pc_ = point_cloud
        self.mesh_pcs_ = [
            obj_to_torch_tensor_pointcloud(
                mesh_path=m, num_points=density, device=self.device, scale=scaling_factor
            )
            for m in obj_mesh_paths
        ]

        # self.mesh_pcs_ = [x * scaling_factor for x in self.mesh_pcs_]

        print(initial_guesses)
        if initial_guesses == None:
            # Default initial guesses if none provided
            initial_guesses = torch.cat(
                [
                    (torch.rand(3, initial_guesses_nr * self.mesh_nr_) * 8.0 - 4.0),
                    torch.rand(3, initial_guesses_nr * self.mesh_nr_) * 8.0 - 4.0,
                ]
            ).T.to(
                self.device
            )  # AICI
            # Convert initial guesses to a tensor
            initial_guesses = torch.tensor(initial_guesses, requires_grad=True)
        else:
            initial_guesses = torch.tensor(initial_guesses, requires_grad=True)

        initial_guesses_nr = int(initial_guesses.shape[0] / len(obj_mesh_paths))
        # Create an optimizer for all initial guesses
        optimizer = optim.Adam([initial_guesses], lr=1e-1)

        point_cloud_tensor = torch.tensor(point_cloud, dtype=torch.float32).to(self.device)

        # Store losses for each guess
        losses = []

        for epoch in range(epochs):
            optimizer.zero_grad()

            # Transform the mesh using the current parameters for all initial guesses
            transformed_meshes = []
            mesh_batch_guesses = torch.split(
                initial_guesses, split_size_or_sections=initial_guesses_nr
            )
            for i, guess in enumerate(mesh_batch_guesses):
                for params in guess:
                    transformed_mesh = self.transform_pc(self.mesh_pcs_[i], params)
                    transformed_meshes.append(transformed_mesh)

            # Calculate the loss for each transformed mesh
            # loss_batch = torch.stack(
            #     [self.loss_fn(tm, point_cloud_tensor) for tm in transformed_meshes]
            # )

            # total_loss = loss_batch.sum()  # Sum the losses for optimization

            def merge_lists(ls):
                return sum(ls, start=[])

            loss_mi = self.loss_fn_bid(point_cloud_tensor, torch.cat(transformed_meshes))
            loss_batch = torch.stack(
                [
                    loss_mi
                    + self.loss_fn(tm, point_cloud_tensor)
                    + self.loss_fn(
                        tm,
                        torch.cat(
                            merge_lists(
                                [
                                    transformed_meshes[0:i],
                                    [point_cloud_tensor],
                                    transformed_meshes[i + 1 :],
                                ]
                            )
                        ),
                    )
                    for i, tm in enumerate(transformed_meshes)
                ]
            )
            total_loss = loss_batch.sum() / len(transformed_meshes)

            # Backpropagate
            total_loss.backward()
            optimizer.step()

            # if epoch % 2 == 0 and disp_:
            print(Markdown(f"- **Epoch** {epoch}, Total Loss: {total_loss.item()}"))

            losses.append(loss_batch.detach())

        # Convert losses to a tensor and select the best 5
        # return initial_guesses.detach().numpy(), losses
        losses = torch.stack(losses).min(dim=0)[0]  # Min loss across epochs for each initial guess
        splt = torch.split(losses, split_size_or_sections=initial_guesses_nr)
        print(splt)
        top_indices = [
            torch.topk(l, k=min(5, initial_guesses_nr), largest=False).indices for l in splt
        ]

        # Get the top 5 parameters and their corresponding losses

        print(top_indices)

        top_params = []
        top_losses = []
        for obi in range(0, len(top_indices)):
            a = []
            b = []
            for index_i in range(0, len(top_indices[obi])):
                a.append(((mesh_batch_guesses)[obi].detach())[top_indices[obi][index_i]])
                b.append(((splt)[obi].detach())[top_indices[obi][index_i]])
            top_params.append(a)
            top_losses.append(b)

        # top_params = [[mesh_batch_guesses[i][ti] for ti in top_indices] for i in range(0, self.mesh_nr_)]
        # top_losses = [[splt[i][ti] for ti in top_indices] for i in range(0, self.mesh_nr_)]

        # Output the results
        print(Markdown(f"- **Top 5 Initial Guesses with Minimum Losses:**"))
        for k in range(0, len(top_params)):
            for i, (params, loss) in enumerate(zip(top_params[k], top_losses[k])):
                print(
                    Markdown(
                        f'[{k}: {obj_mesh_paths[k].split("/")[-1]}] -> {i+1}: Loss: {loss.item()} | Params: {params.tolist()}'
                    )
                )

        if self.save_files:
            _transformed_mesh = None

            for i in range(0, len(self.mesh_pcs_)):

                _transformed_mesh2 = self.transform_pc(self.mesh_pcs_[i], top_params[i][0]).detach()
                if _transformed_mesh is None:
                    _transformed_mesh = _transformed_mesh2
                else:
                    _transformed_mesh = torch.cat([_transformed_mesh, _transformed_mesh2])

            _transformed_mesh /= scaling_factor
            self.pc_ /= scaling_factor
            visualize_pkl_tensor(_transformed_mesh.cpu(), show=False)
            visualize_pkl_tensor(self.pc_.cpu(), show=False, filename="target.png")
            return top_params, top_losses

        return top_params, top_losses

    def fit_pieces(
        self,
        obj_mesh_paths,
        obj_target_scene_path,
        epochs=10,
        disp_=True,
        initial_guesses_nr=20,
        initial_guesses=None,
        separate_loss=True,
        density=100,
        table_mesh_path=None,
        scaling_factor=0.1,
        overlap=False,
        fix_rotation_only_on_z=False,
    ):
        torch.manual_seed(1234)  # for reproductability purposes

        if table_mesh_path == None:
            return None, None

        self.mesh_pcs_ = []

        top_table_params, top_table_losses = self.fit_pointclouds(
            [table_mesh_path],
            obj_target_scene_path,
            epochs=epochs,
            disp_=True,
            initial_guesses_nr=2,
            initial_guesses=initial_guesses,
            separate_loss=False,
            density=1000,
            scaling_factor=scaling_factor,
            # fix_rotation_only_on_z=True,
        )

        table_position_and_rotation = top_table_params[0][0]
        table_mesh = self.mesh_pcs_[0]

        target_point_cloud = obj_to_torch_tensor_pointcloud(
            obj_target_scene_path, num_points=density
        )  # Adjust based on your data
        target_point_cloud = scaling_factor * target_point_cloud

        fixed_transformed_table_pc = (
            self.transform_pc(table_mesh, table_position_and_rotation).detach() / scaling_factor
        )
        fixed_target_pointcloud = target_point_cloud / scaling_factor

        # Remove the close points of the table mesh from the target pointcloud scene

        _, target_pointcloud_filter_table = remove_table_from_scene(
            fixed_target_pointcloud.to(self.device), fixed_transformed_table_pc.to(self.device), 45
        )

        visualize_pkl_tensor(fixed_transformed_table_pc.cpu(), filename="1-pc.png")
        visualize_pkl_tensor(target_pointcloud_filter_table.cpu(), filename="1-target-no_table.png")
        visualize_pkl_tensor(fixed_target_pointcloud.cpu(), filename="1-target.png")

        # a = input("Should we continue? Check the files! (y/n): ")
        # if a == "n":
        #     return top_table_params, top_table_losses
        print(Markdown(f"**Continuing with fiting objects**"))

        top_params, top_losses = self.fit_pointclouds(
            obj_mesh_paths=obj_mesh_paths,
            obj_target_scene_path=target_pointcloud_filter_table,  # it will be multiplied by the scaling factor
            epochs=epochs,
            disp_=True,
            initial_guesses_nr=initial_guesses_nr,
            initial_guesses=initial_guesses,
            separate_loss=separate_loss,
            density=density,
            scaling_factor=scaling_factor,
            overlap=overlap,
            fix_rotation_only_on_z=fix_rotation_only_on_z,
            lr=1e-1,
        )

        top_params = top_table_params + top_params
        top_losses = top_table_losses + top_losses

        return top_params, top_losses
