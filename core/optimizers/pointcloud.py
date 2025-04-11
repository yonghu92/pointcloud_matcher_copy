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
from core.optimizers.utils import tensor_from_srcs_positions
from core.optimizers.manip import chamfer_distance, closeness_loss, joint_overlap_loss, transform_pc
import torch.optim as optim

from rich import print
from rich.markdown import Markdown
from core.optimizers.priors import (
    PCDConfig,
    Environment,
    PriorInformation,
    IdenticalPrior,
    InclusionPrior,
    LaplacianInclusionPrior,
    OverlapDiscouragePrior,
    FixTransformPrior,
)
from typing import Dict
from core.optimizers.manip.transform import transform_pc


class PointCloudOptimizerDigiTwin:
    def __init__(
        self,
        env: Environment,
        save_files=True,
    ):
        self.save_files = save_files
        # device: CPU/GPU
        self.env = env

    def fit_pointclouds(self, priors: list[PriorInformation], disp_=True, batch_reduction="max"):
        print(Markdown("# Starting Optimizing!"))
        # Load mesh and point cloud
        # Adjust based on your file format

        # Set target of environment
        initial_guesses = self.env.config.initial_guesses
        self.mesh_nr_ = self.env.targeted_pieces_size
        initial_guesses_nr = self.env.config.initial_guesses_nr
        if initial_guesses is None:
            # Default initial guesses if none provided
            initial_guesses = torch.cat(
                [
                    (
                        torch.rand(3, self.env.config.initial_guesses_nr * self.mesh_nr_) * 0.5
                        - 0.25
                    ),
                    torch.rand(3, self.env.config.initial_guesses_nr * self.mesh_nr_) * 1.0 - 0.5,
                ]
            ).T.to(
                self.env.device
            )  # AICI
            # Convert initial guesses to a tensor
            initial_guesses = torch.tensor(initial_guesses, requires_grad=True)
        else:
            if isinstance(initial_guesses, dict):
                srcs = self.env.piece_targets
                initial_guesses = tensor_from_srcs_positions(srcs, initial_guesses)
            assert isinstance(initial_guesses, torch.Tensor), "Please use tensor initial guesses"
        initial_size_guess = torch.tensor([1.0], requires_grad=True).to(self.env.device)
        initial_guesses_nr = int(initial_guesses.shape[0] / self.env.targeted_pieces_size)
        self.env.config.initial_guesses_nr = initial_guesses_nr
        print(initial_guesses)

        self.env.refresh(self.env.config.refresh_target)
        point_cloud_tensor = torch.tensor(self.env.target, dtype=torch.float32).to(self.env.device)
        self.env.target = point_cloud_tensor
        self.pc_ = point_cloud_tensor
        # Create an optimizer for all initial guesses
        if self.env.config.optimize_zoom:
            optimizer = optim.Adam(
                [initial_guesses, initial_size_guess], lr=self.env.config.lr
            )  # , weight_decay=0.01)
        else:
            optimizer = optim.Adam([initial_guesses], lr=self.env.config.lr)  # , weight_decay=0.01)

        # Store losses for each guess
        losses = []

        self.mesh_pcs_ = [
            self.env.pcds[self.env.piece_targets[i]] for i in range(len(self.env.piece_targets))
        ]

        for epoch in range(self.env.config.epochs):

            optimizer.zero_grad()

            # Transform the mesh using the current parameters for all initial guesses
            self.env.transformed_targeted_pcds = {}
            self.env.eval()

            mesh_batch_guesses = torch.split(
                initial_guesses, split_size_or_sections=initial_guesses_nr
            )
            for i, guess in enumerate(mesh_batch_guesses):
                self.env.transformed_targeted_pcds[self.env.piece_targets[i]] = []

            for i, guess in enumerate(mesh_batch_guesses):
                transform_function = self.env.getTransformFunction(self.env.piece_targets[i])
                for params in guess:
                    transformed_mesh = transform_function(self.env, params, initial_size_guess)
                    self.env.transformed_targeted_pcds[self.env.piece_targets[i]].append(
                        transformed_mesh
                    )

            self.env.train()

            def get_batchable_lossstack_for_allgids():
                batchable_priors = [prior for prior in priors if prior.batched]
                if list(batchable_priors) == []:
                    return torch.tensor([0.0]).to(self.env.device)
                st = torch.stack([loss_.apply()(self.env) for loss_ in batchable_priors])
                if self.env.config.random_loss_select is None:
                    return st
                else:
                    indices = torch.randperm(st.size(0))[: self.env.config.random_loss_select]
                    return st[indices]

            def get_lossstack_by_id(_gid):
                unbatchable_priors = [prior for prior in priors if not prior.batched]
                print(f"{list(unbatchable_priors)=}")
                assert (
                    len(unbatchable_priors) == 0
                ), "Please batch your losses (make loss.batch = True in __init__ or use premade batched losses)"
                st = torch.stack([loss_.apply(_gid)(self.env) for loss_ in unbatchable_priors])
                if self.env.config.random_loss_select is None:
                    return st
                else:
                    indices = torch.randperm(st.size(0))[: self.env.config.random_loss_select]
                    return st[indices]

            my_batched_losses_for_all_ids = torch.sum(
                get_batchable_lossstack_for_allgids().to(self.env.device), 0
            )
            # print(f"{my_batched_losses_for_all_ids.shape=} {my_loss_tensor_by_guess_id.shape=}")

            my_loss_tensor_by_guess_id = my_batched_losses_for_all_ids / len(priors)

            if batch_reduction == "min":
                total_loss = torch.min(my_loss_tensor_by_guess_id)

            elif batch_reduction == "max":
                total_loss = torch.max(my_loss_tensor_by_guess_id)

            elif batch_reduction == "mean":
                total_loss = torch.mean(my_loss_tensor_by_guess_id)
            else:
                raise Exception("No such batch_reduction")
            # Backpropagate
            total_loss.backward()

            if epoch % 10 == 0 and disp_:
                print(
                    Markdown(
                        f"- **Epoch** {epoch}, Total Loss: {total_loss.item()}; sz={initial_size_guess}; {my_loss_tensor_by_guess_id=}"
                    )
                )

            batch_loss = my_loss_tensor_by_guess_id.detach()
            losses.append(batch_loss)

            if self.env.config.update_every is not None:
                if epoch % self.env.config.update_every == 0:
                    self.env.refresh(refresh_target=False)
                    if self.env.config.drop_max_loss_on_update:
                        with torch.no_grad():
                            pieces_nr = self.env.targeted_pieces_size
                            max_loss_idx = torch.argmax(batch_loss).to(self.env.device)
                            min_loss_idx = torch.argmin(batch_loss).to(self.env.device)

                            replace_indices = (
                                torch.arange(pieces_nr).to(self.env.device) * initial_guesses_nr
                                + max_loss_idx
                            ).to(self.env.device)
                            good_indices = (
                                torch.arange(pieces_nr).to(self.env.device) * initial_guesses_nr
                                + min_loss_idx
                            ).to(self.env.device)

                            print(f"{max_loss_idx=} {min_loss_idx=}")
                            print(f"{replace_indices=} {good_indices=}")

                            initial_guesses[replace_indices] = (
                                initial_guesses[good_indices]
                                + torch.rand(*initial_guesses[good_indices].shape).to(
                                    self.env.device
                                )
                                * 0.1
                                - 0.05
                            )
                    # argmax here
            optimizer.step()

            if self.env.config.break_on_threashold is not None:
                if len(losses) > 1:
                    if (
                        torch.abs(torch.min(losses[-1]) - torch.min(losses[-2]))
                    ) < self.env.config.break_on_threashold:
                        break

        print(" ----- DONE -----")
        # Convert losses to a tensor and select the best 5
        # return initial_guesses.detach().numpy(), losses
        # print(losses)
        if batch_reduction == "min":
            losses = torch.stack(losses).min(dim=0)[
                0
            ]  # Min loss across epochs for each initial guess
        elif batch_reduction == "max":
            losses = torch.stack(losses).min(dim=0)[
                0
            ]  # Min loss across epochs for each initial guess
        elif batch_reduction == "mean":
            losses = torch.stack(losses).min(dim=0)[
                0
            ]  # Min loss across epochs for each initial guess
        else:
            raise Exception("No such batch_reduction")
        top_indices = [
            torch.topk(losses, k=min(5, initial_guesses_nr), largest=False).indices
        ] * len(self.env.piece_targets)

        # Get the top 5 parameters and their corresponding losses

        # print(top_indices)

        top_params = []
        top_losses = []
        for obi in range(0, len(top_indices)):
            a = []
            b = []
            for guess in top_indices[obi]:
                a.append(((mesh_batch_guesses)[obi].detach())[guess])
                b.append(losses.detach()[guess])
            top_params.append(a)
            top_losses.append(b)

        # print(top_params, top_losses)

        # top_params = [[mesh_batch_guesses[i][ti] for ti in top_indices] for i in range(0, self.mesh_nr_)]
        # top_losses = [[splt[i][ti] for ti in top_indices] for i in range(0, self.mesh_nr_)]

        self.env.eval()
        # Output the results
        print(Markdown(f"- **Top 5 Initial Guesses with Minimum Losses:**"))
        for k in range(0, len(top_params)):
            for i, (params, loss) in enumerate(zip(top_params[k], top_losses[k])):
                print(
                    Markdown(
                        f"[{k}: {self.env.piece_targets[k]} -> {i+1}: Loss: {loss.item()} | Params: {params.tolist()}"
                    )
                )

        print(Markdown(f"- *initial_size_guess* = {initial_size_guess}"))
        # print(f"{top_indices[0][0]=}")

        for key, val in self.env.transformed_targeted_pcds.items():
            # print(key, val)
            self.env.transformed_targeted_pcds_best[key] = self.env.transformed_targeted_pcds[key][
                top_indices[0][0].item()
            ].detach()
        print(Markdown(f"- *top_params* = {top_params}"))
        if self.save_files:
            _transformed_mesh = None
            # print(f"{self.env.piece_targets}: {len(self.env.piece_targets)}")
            for i in range(len(self.env.piece_targets)):
                # print(f"{i=} asdfgtredcv")
                transform_function = self.env.getTransformFunction(self.env.piece_targets[i])
                _transformed_mesh2 = transform_function(self.env, top_params[i][0], 1.0).detach()
                if _transformed_mesh is None:
                    _transformed_mesh = _transformed_mesh2
                else:
                    _transformed_mesh = torch.cat([_transformed_mesh, _transformed_mesh2])

            _transformed_mesh /= self.env.config.scaling_factor
            self.pc_ /= self.env.config.scaling_factor
            visualize_pkl_tensor(_transformed_mesh.cpu(), filename="renders/lalalo.png")
            visualize_pkl_tensor(self.pc_.cpu(), filename="renders/target.png")
            self.env.set_top_params(top_params, top_losses=top_losses)
            return top_params, top_losses

        self.env.set_top_params(top_params, top_losses=top_losses)
        return top_params, top_losses

    def fit_pieces(self, priors: list[PriorInformation], batch_reduction="mean"):
        torch.manual_seed(1234)

        prior_array: list[list[PriorInformation]] = []
        prior_item: list[PriorInformation] = []

        for prior in priors:
            if prior.type == "Begin":
                prior_array.append(prior_item)
                prior_item = []
            else:
                prior_item.append(prior)

        prior_array.append(prior_item)
        prior_array = prior_array[1:]

        # print(f"{prior_array=}")

        for fit_iteration_priors in prior_array:
            losses = [x for x in fit_iteration_priors if x.group == "Losses"]
            fixtures = [x for x in fit_iteration_priors if x.group == "Fixtures"]
            fixtures_dict = {x.pc: x for x in fixtures}
            config = [x for x in fit_iteration_priors if x.group == "Config"]
            iterators = [x for x in fit_iteration_priors if x.group == "Iterators"]
            modifiers = [x for x in fit_iteration_priors if x.group == "Modifiers"]
            assert len(iterators) == 1, "Only one iterator per loop supported"
            iterator = iterators[0]

            iterator_targets = iterator.pcs if isinstance(iterator.pcs, list) else [iterator.pcs]
            self.env.target_pieces(iterator_targets)
            # print(f"{iterator_targets=}, {self.env.piece_targets}")
            self.env.update_fixtures(fixtures_dict)
            self.env.attach_config(PCDConfig())
            config[-1].apply()(self.env)  # get last config

            if self.env.config.is_piped():
                self.env.pipe_initial_guess()
                self.env.target = self.env.target * self.env.config.scaling_factor  # idk why:((((

            # print(self.env.pcds)
            # print(self.env.config.__dict__)
            # print(self.env.config.initial_guesses)
            top_params, top_losses = self.fit_pointclouds(losses, batch_reduction=batch_reduction)
            # print(f"{top_params=}")

            iterator.apply()(self.env, top_params[0][0])  # iterate to next environment

            for modif in modifiers:
                modif.apply()(self.env)  # apply modifiers

        return self.env.get_best_params(), self.env.get_best_losses()
