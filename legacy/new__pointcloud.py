import os
import json
import torch
import numpy as np
import math
from core.utils.pkl_utils import (
    obj_to_torch_tensor_pointcloud,
    visualize_pkl_tensor,
    scale_pointcloud,
)
from core.utils.mask_pointcloud_utils import remove_table_from_scene, remove_below_table_from_scene
from core.utils.losses import laplacian_loss_noneq
from core.optimizers.manip import chamfer_distance, closeness_loss, joint_overlap_loss, transform_pc
import torch.optim as optim

from rich import print
from rich.markdown import Markdown


class PointCloudOptimizerDigiTwin:
    def __init__(
        self,
        save_files=True,
    ):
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
        distance = chamfer_distance(
            mesh_points.unsqueeze(0), point_cloud.unsqueeze(0), single_directional=True
        )
        return distance

    def loss_fn_laplacian(self, mesh_points, point_cloud, k=20):
        l = laplacian_loss_noneq(mesh_points, point_cloud, k=k)
        return l

    def loss_fn_bid(self, mesh_points, point_cloud):
        # mesh_points = obj_to_pkl2(mesh)
        # print("mesh_points SHAPE:", mesh_points.unsqueeze(0).shape, mesh_points.dim())
        # print("point_cloud SHAPE:", point_cloud.unsqueeze(0).shape, point_cloud.dim())

        distance = chamfer_distance(mesh_points.unsqueeze(0), point_cloud.unsqueeze(0))
        return distance

    def transform_pc(
        self, pc, params, sz=1, fix_rotation_only_on_z=False, regress_only_rotation=False
    ):
        # Apply transformations
        transformed_verts = transform_pc(
            pc,
            params,
            sz,
            fix_rotation_only_on_z,
            regress_only_rotation,
        )
        return transformed_verts

    def fit_pointclouds(
        self,
        obj_mesh_paths,
        obj_target_scene_path,
        epochs=10,
        disp_=True,
        initial_guesses_nr=20,
        initial_guesses=None,
        separate_loss=True,
        only_bidirectional=False,
        density=100,
        scaling_factor=0.1,
        overlap=False,
        fix_rotation_only_on_z=False,
        lr=7 * 1e-2,
        start_loss_decay_factor=0.5,
        overlap_spacing=1,
        add_laplacian=False,
        regress_only_rotation=False,
    ):
        print("-------------------\n")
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
            initial_guesses = sum(initial_guesses, start=[])
            print(initial_guesses)
            initial_guesses = torch.tensor(torch.stack(initial_guesses), requires_grad=True).to(
                self.device
            )
        initial_size_guess = torch.tensor([1.0], requires_grad=True)
        initial_guesses_nr = int(initial_guesses.shape[0] / len(obj_mesh_paths))

        print(initial_guesses)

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
                        regress_only_rotation=regress_only_rotation,
                    )
                    transformed_meshes.append(transformed_mesh)

            loss_bidirectional = self.loss_fn_bid(point_cloud_tensor, torch.cat(transformed_meshes))

            loss_decay_factor = start_loss_decay_factor  # * (1 / (1 + 1 / (1 + epoch)))
            loss_overlap = (
                (
                    joint_overlap_loss(
                        transformed_meshes, chamfer_reduction="mean", decay_factor=loss_decay_factor
                    )
                    if overlap
                    else torch.tensor([0.0]).to(self.device)
                )
                if epoch % overlap_spacing == 0
                else torch.tensor([0.0]).to(self.device)
            )

            loss_individual = torch.stack(
                [self.loss_fn(tm, point_cloud_tensor) for tm in transformed_meshes]
            )

            loss_laplacian_individual = (
                torch.stack(
                    [self.loss_fn_laplacian(tm, point_cloud_tensor) for tm in transformed_meshes]
                )
                if add_laplacian
                else torch.tensor([0.0]).to(self.device)
            )

            loss_batch = (
                torch.stack(
                    [
                        loss_bidirectional + self.loss_fn(tm, point_cloud_tensor)
                        for tm in transformed_meshes
                    ]
                )
                if separate_loss
                else torch.stack(
                    [self.loss_fn(tm, point_cloud_tensor) for tm in transformed_meshes]
                )
            )

            total_loss = (
                (
                    (
                        loss_individual.mean()
                        + (  ## here also loss_individual.mean() if no laplacian
                            (10.0 * loss_laplacian_individual.mean()) if add_laplacian else 0.0
                        )
                        + loss_overlap.mean()
                        if overlap
                        else loss_batch.mean()
                    )
                    if separate_loss
                    else loss_batch.sum() / len(transformed_meshes)
                )
                if not only_bidirectional
                else loss_bidirectional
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
        further_fit=False,
        fit_how_many=1,
    ):
        torch.manual_seed(1234)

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

        _, target_pointcloud_filter_table = remove_below_table_from_scene(
            fixed_target_pointcloud.to(self.device),
            fixed_transformed_table_pc.to(self.device),
            0.01,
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
            epochs=epochs if not further_fit else int(epochs / fit_how_many),
            disp_=True,
            initial_guesses_nr=initial_guesses_nr,
            initial_guesses=initial_guesses,
            separate_loss=separate_loss,
            density=density // 2,
            scaling_factor=scaling_factor,
            overlap=overlap,
            fix_rotation_only_on_z=fix_rotation_only_on_z,
            lr=1e-1,
        )

        if further_fit:
            for _ in range(fit_how_many - 1):

                top_params, top_losses = self.fit_pointclouds(
                    obj_mesh_paths=obj_mesh_paths,
                    obj_target_scene_path=target_pointcloud_filter_table,  # it will be multiplied by the scaling factor
                    epochs=epochs if not further_fit else int(epochs / (2 * fit_how_many)),
                    disp_=True,
                    initial_guesses=top_params,
                    separate_loss=separate_loss,
                    density=density,
                    scaling_factor=scaling_factor,
                    # overlap=overlap,
                    fix_rotation_only_on_z=fix_rotation_only_on_z,
                    lr=1e-1,
                    add_laplacian=False,
                    regress_only_rotation=True,
                )
                top_params, top_losses = self.fit_pointclouds(
                    obj_mesh_paths=obj_mesh_paths,
                    obj_target_scene_path=target_pointcloud_filter_table,  # it will be multiplied by the scaling factor
                    epochs=epochs if not further_fit else int(epochs / (2 * fit_how_many)),
                    disp_=True,
                    initial_guesses=top_params,
                    separate_loss=separate_loss,
                    density=density,
                    scaling_factor=scaling_factor,
                    overlap=overlap,
                    fix_rotation_only_on_z=fix_rotation_only_on_z,
                    lr=1.5 * 1e-1,
                    add_laplacian=False,
                )

        top_params = top_table_params + top_params
        top_losses = top_table_losses + top_losses

        return top_params, top_losses


# if __name__ == "__main__":

#     # scale_obj_file(
#     #     get_scene("3DModel"), scale_factor=1000, output_obj_path=get_scene("SCALED_SCENE")
#     # )
#     # exit(0)
#     just_piece_sources = get_sources(["CF125", "CP33", "PH1.5E"])
#     table_sources = get_sources(["MB4"])

#     piece_sources = get_sources(["CF125", "CP33", "MB4", "PH1.5E"])
#     target_scene_path = get_scene("SCALED_SCENE")
#     pco = PointCloudOptimizerDigiTwin()
#     params, loss = pco.fit_pieces(
#         table_mesh_path=table_sources[0],
#         obj_mesh_paths=just_piece_sources,
#         obj_target_scene_path=target_scene_path,
#         epochs=500,
#         initial_guesses_nr=5,
#         density=200,
#         separate_loss=True,
#         overlap=True,
#         fix_rotation_only_on_z=True,
#         further_fit=True,
#         fit_how_many=5,
#         use_lapl=True,
#     )
#     from rich import print

#     print(f"Found at {params}")
#     with open("logs/log.txt", "w+") as f:
#         f.write(f"{params}")
#     print(len(params), len(params[0]), len(params[0][0]))
#     import matplotlib.pyplot as plt

#     plt.show()

# if __name__ == "__main__":

#     # scale_obj_file(
#     #     get_scene("3DModel"), scale_factor=1000, output_obj_path=get_scene("SCALED_SCENE")
#     # )
#     # exit(0)
#     just_piece_sources = get_sources(["CF125", "CP33", "PH1.5E"])
#     table_sources = get_sources(["MB4"])

#     piece_sources = get_sources(["CF125", "CP33", "MB4", "PH1.5E"])
#     target_scene_path = get_scene("SCALED_SCENE")
#     pco = PointCloudOptimizerDigiTwin()
#     params, loss = pco.fit_pieces(
#         table_mesh_path=table_sources[0],
#         obj_mesh_paths=just_piece_sources,
#         obj_target_scene_path=target_scene_path,
#         epochs=500,
#         initial_guesses_nr=5,
#         density=1700,
#         separate_loss=True,
#         overlap=True,
#         fix_rotation_only_on_z=True,
#         further_fit=True,
#         fit_how_many=10,
#         # use_lapl=False,
#     )
#     from rich import print

#     print(f"Found at {params}")
#     with open("logs/log.txt", "w+") as f:
#         f.write(f"{params}")
#     print(len(params), len(params[0]), len(params[0][0]))
#     import matplotlib.pyplot as plt

#     plt.show()
