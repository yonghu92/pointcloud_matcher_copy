from __future__ import annotations

from core.utils.pkl_utils import (
    obj_to_torch_tensor_pointcloud,
    visualize_pkl_tensor,
    scale_pointcloud,
)
import torch
from core.optimizers.manip import chamfer_distance, joint_overlap_loss, closeness_loss
from core.utils.losses import laplacian_loss_noneq
from core.optimizers.manip import transform_pc, transform_normals

from core.optimizers.pytensor_manip import (
    pytensor_chamfer_loss,
    pytensor_transform_pc,
    pytensor_joint_overlap_loss,
)

import copy
from core.utils.mask_pointcloud_utils import remove_table_from_scene, remove_below_table_from_scene
from typing import Dict, Any
import trimesh

import pytensor.tensor as pt
import numpy as np


def get_name_from_file(file_path):
    return ".".join(file_path.split("/")[-1].split(".")[:-1])[:-4]


def stored(name: str):
    assert isinstance(name, str), "Please provide a string name to store"
    if name.startswith("stored::"):
        return name
    return "stored::" + name


def unstored(name: str):
    if name.startswith("stored::"):
        return name[8:]
    return name


class PCDConfig:
    def __init__(
        self,
        density=100,
        scaling_factor=0.1,
        lr=7 * 1e-2,
        initial_guesses: str | None | Any = None,
        initial_guesses_nr: int = 20,
        epochs=500,
        break_on_threashold=None,
        refresh_target=False,
        update_every=None,
        random_loss_select=None,
        drop_max_loss_on_update=False,
        optimize_zoom=False,
        draws=30,
        tune=30,
        optimizer="Adam",
        standardize_loss=False,
        chains=1,
    ):
        self.density = density
        self.scaling_factor = scaling_factor
        self.lr = lr
        self.initial_guesses = initial_guesses
        self.initial_guesses_nr = initial_guesses_nr
        self.epochs = epochs
        self.break_on_threashold = break_on_threashold
        self.refresh_target = refresh_target
        self.update_every = update_every
        self.random_loss_select = random_loss_select
        self.drop_max_loss_on_update = (drop_max_loss_on_update,)
        self.optimize_zoom = optimize_zoom
        self.draws = draws
        self.tune = tune
        self.optimizer = optimizer
        self.standardize_loss = standardize_loss
        self.chains = chains

    def is_piped(self):
        return self.initial_guesses == "piped"


class PriorInformation:
    def __init__(self, *args):
        self.type = None
        self.group = None
        self.batched = False
        pass

    def apply(self, *args):
        pass  # returns a function that returns float

    def __add__(self, other: PriorInformation | float):
        assert isinstance(other, PriorInformation) or isinstance(
            other, float
        ), "Please add by PriorInformation or float"
        if isinstance(other, PriorInformation):
            assert (
                other.group == "Losses"
            ), f"Only Losses or floats can be add, group={other.group} (type={other.type}) not supported "

        assert self.group == "Losses" and (
            isinstance(other, float) or other.group == "Losses"
        ), "Addition is only supported by 'Losses' priors or constants"
        return AbstractPriorLoss(params=[self, other], operation="sum")

    def __mul__(self, other: PriorInformation | float):
        assert isinstance(other, PriorInformation) or isinstance(
            other, float
        ), "Please multiply by PriorInformation or float"
        if isinstance(other, PriorInformation):
            assert (
                other.group == "Losses"
            ), f"Only Losses or floats can be multiplied, group={other.group} (type={other.type}) not supported "
        assert self.group == "Losses" and (
            isinstance(other, float) or other.group == "Losses"
        ), "Pow is only supported by 'Losses' priors or constants"
        return AbstractPriorLoss(params=[self, other], operation="mul")

    def __pow__(self, other: PriorInformation | float):
        assert isinstance(other, PriorInformation) or isinstance(
            other, float
        ), "Please pow by PriorInformation or float"
        if isinstance(other, PriorInformation):
            assert (
                other.group == "Losses"
            ), f"Only Losses or floats can be pow'd, group={other.group} (type={other.type}) not supported "

        assert self.group == "Losses" and (
            isinstance(other, float) or other.group == "Losses"
        ), "Pow is only supported by 'Losses' priors or constants"
        return AbstractPriorLoss(params=[self, other], operation="mul")


class AbstractPriorLoss(PriorInformation):
    def __init__(
        self,
        params: list[PriorInformation | float | torch.Tensor],
        operation,
        convert_constant_to_tensor: bool = True,
    ):
        self.type = "AbstractPriorLoss"
        self.group = "Losses"
        self.params = params
        assert all(
            (isinstance(param, float) or isinstance(param, torch.Tensor) or param.group == "Losses")
            for param in params
        ), "Operations are only supported by 'Losses' priors and constants or tensors"

        if all(param.batched for param in params if isinstance(param, PriorInformation)):
            self.batched = True
        else:
            self.batched = False
        self.operation = operation
        self.op_name = "Unnamed"
        if isinstance(operation, str):
            self.op_name = operation
            if operation == "sum":
                self.operation = lambda x, y: x + y
            elif operation == "diff":
                self.operation = lambda x, y: x - y
            elif operation == "pow":
                self.operation = lambda x, y: x**y
            elif operation == "mul":
                self.operation = lambda x, y: x * y
            elif operation == "exp":
                self.operation = lambda x: torch.exp(x)
            elif operation == "atan":
                self.operation = lambda x: torch.atan(x)
            elif operation == "mean":
                self.operation = lambda x: torch.mean(x)
            else:
                raise Exception(
                    "Only 'sum', 'diff', 'pow', 'exp', 'atan', 'mean' supported as stirngs, please use lambda for other operations"
                )
        self.convert_constant_to_tensor = convert_constant_to_tensor

    def apply(self, ind=None):
        def env_loss(env: "Environment"):
            def t(value, convert=True):
                if convert:
                    if env.backend == "pytensor":
                        return value
                    return torch.tensor(value, dtype=torch.float32, device=env.device)
                else:
                    return value

            env_loss_results = [
                (
                    param.apply(ind)(env)
                    if isinstance(param, PriorInformation)
                    else t(param, convert=self.convert_constant_to_tensor)
                )
                for param in self.params
            ]

            assert (
                len(env_loss_results) > 0
            ), f"Please provide params to operation {self.operation} {self.op_name}"

            if len(env_loss_results) == 1:
                return self.operation(env_loss_results[0])

            elif len(env_loss_results) == 2:
                return self.operation(env_loss_results[0], env_loss_results[1])

            else:
                assert (
                    self.convert_constant_to_tensor
                ), "Operations can be only applied to tensors, please set 'convert_constant_to_tensor' to true"
                return self.operation(torch.stack(env_loss_results))

        return env_loss


class Environment:
    def __init__(
        self,
        pcds: Dict[str, Any] = None,
        transform_fixtures: Dict[str, PriorInformation] = None,
        config: PCDConfig = None,
        device="cpu",
        backend="torch",
    ):
        self.mesh_paths = {}
        self.mesh_vertex_centroids = {}
        self.backend = backend

        self.pcds = pcds
        self.copy_of_pcds = copy.deepcopy(pcds)
        self.names = list(pcds.keys()) if pcds is not None else None
        self.device = device
        self.removed = {}
        self.paths = None
        self.target = None
        self.config = config if config else PCDConfig()
        self.transform_fixtures = transform_fixtures
        self.named_results = {}
        self.piece_targets = []
        self.results = {}
        self.stored_pcds = {}
        self.stored_params = {}
        self.loss_results = {}
        self.is_training = False
        self.transformed_targeted_pcds_best = {}

    def target_pieces(self, pcs):
        self.piece_targets = pcs

    def path_of(self, name):
        if isinstance(name, list):
            return [self.path_of(x) for x in name]
        return self.paths[name]

    def train(self):
        self.is_training = True

    def eval(self):
        self.is_training = False

    def __pcd_of(self, name, ind=None):
        if isinstance(name, list):
            return [self.__pcd_of(x, ind) for x in name]
        if self.is_training:
            # print("\n-Taking from transformed!\n")
            if isinstance(self.transformed_targeted_pcds[name], list):
                assert ind is not None
            return self.transformed_targeted_pcds[name][ind]
        else:
            # print("\n-Taking from base!\n")
            return self.pcds[name]

    def pcd_of_or_stored(self, name, ind=None):
        if isinstance(name, list):
            return [self.pcd_of_or_stored(x, ind) for x in name]
        if name.startswith("stored::"):
            name_ = unstored(name)
            # print(f"{self.stored_pcds.keys()=}")
            assert (
                name_ in self.stored_pcds.keys()
            ), f"{name_} not stored, please use Store(name) to store it"
            return self.stored_pcds[name_]
        else:
            return self.__pcd_of(name, ind)

    def pcd_of(self, name, ind=None):
        # return self.__pcd_of(name , ind)
        return self.pcd_of_or_stored(name, ind)

    def store(self, name, params=False):
        if name.startswith("stored::"):
            raise Exception(f"Already stored {name}!")
        self.stored_pcds[name] = self.transformed_targeted_pcds_best[name]
        if params:
            self.stored_params[name] = self.get_top_params_of_piece(name)
        print("self.stored_pcds:")
        print(self.stored_pcds)
        print()

    def attach_config(self, config: PCDConfig):
        self.config = config

    @property
    def size(self):
        return len(self.names)

    @property
    def targeted_pieces_size(self):
        return len(self.piece_targets)

    def update_fixtures(self, fixtures):
        self.transform_fixtures = fixtures

    @staticmethod
    def from_obj_paths(
        obj_mesh_paths: list[str],
        names: list[str] = None,
        pcd_config: PCDConfig = None,
        device="cpu",
    ):
        env = Environment(config=pcd_config)
        env.device = device
        if names is None:
            env.names = [get_name_from_file(x) for x in obj_mesh_paths]
        else:
            env.names = names

        env.paths = obj_mesh_paths
        return env

    def refresh(self, refresh_target=False):
        self.pcds = {
            get_name_from_file(m): obj_to_torch_tensor_pointcloud(
                mesh_path=m,
                num_points=self.config.density,
                device=self.device,
                scale=self.config.scaling_factor,
            )
            for m in self.paths
        }

        def center_pcd(pc, centroid=None):
            if centroid is None:
                centroid = pc.mean(dim=0, keepdim=True)
            return pc - centroid.to(pc.device)

        def get_centroid(pc):
            centroid = pc.mean(dim=0, keepdim=True)
            return centroid

        self.mesh_paths = {get_name_from_file(m): m for m in self.paths}
        meshes_uncentered = {
            name_: trimesh.load_mesh(mesh_path) for name_, mesh_path in self.mesh_paths.items()
        }
        meshes_centroids = {
            name_: self.config.scaling_factor * get_centroid(torch.Tensor(m.vertices))
            for name_, m in meshes_uncentered.items()
        }

        self.pcds = {k: center_pcd(p, meshes_centroids[k]) for k, p in self.pcds.items()}

        if refresh_target and isinstance(self.obj_target_scene_path, str):
            self.set_target(self.obj_target_scene_path)

        if self.backend == "pytensor":
            self.pcds = {k: v.detach().cpu().numpy() for k, v in self.pcds.items()}
        # for k, v in self.pcds.items():
        #     print(f"{k}: {v.shape}")

    def set_target(self, obj_target_scene_path: str):
        density = self.config.density
        scaling_factor = self.config.scaling_factor
        point_cloud = obj_target_scene_path

        if isinstance(obj_target_scene_path, str):
            point_cloud = obj_to_torch_tensor_pointcloud(
                obj_target_scene_path, num_points=density
            )  # Adjust based on your data
            point_cloud = scaling_factor * point_cloud
        self.target = point_cloud.to(self.device)
        self.obj_target_scene_path = (
            obj_target_scene_path if isinstance(obj_target_scene_path, str) else None
        )

        if self.backend == "pytensor":
            self.target = self.target.detach().cpu().numpy()

        return point_cloud.to(self.device)

    def getTransformFunction(self, name):
        fixture_prior = self.transform_fixtures.get(name, None)
        if fixture_prior is None:
            assert (
                fixture_prior is not None
            ), "Please specify the piece on which to apply the dfault transform fixture"
            fixture_prior = FixTransformPrior(name)

        return fixture_prior.apply()

    def remove_from_target(self, obj_name, obj_position_and_rotation):
        target_point_cloud = obj_to_torch_tensor_pointcloud(
            self.obj_target_scene_path, num_points=self.config.density
        )  # Adjust based on your data
        target_point_cloud = self.config.scaling_factor * target_point_cloud
        if self.backend == "pytensor":
            target_point_cloud = target_point_cloud.cpu().detach().numpy()
        old_backend = self.backend
        self.eval()
        self.backend = "torch"
        transform_function = self.getTransformFunction(obj_name)

        def try_detach(x):
            try:
                return x.detach()
            except:
                return x

        def try_to(x, dev):
            try:
                return x.to(dev)
            except:
                return x

        fixed_transformed_table_pc = (
            try_detach(transform_function(self, obj_position_and_rotation, 1.0))
            / self.config.scaling_factor
        )
        fixed_target_pointcloud = target_point_cloud / self.config.scaling_factor

        # Remove the close points of the table mesh from the target pointcloud scene
        _, target_pointcloud_filter_table = remove_below_table_from_scene(
            try_to(fixed_target_pointcloud, self.device),
            try_to(fixed_transformed_table_pc, self.device),
            0.01,
        )

        self.target = target_pointcloud_filter_table * self.config.scaling_factor
        self.removed[obj_name] = True
        self.backend = old_backend
        self.train()
        return target_pointcloud_filter_table

    def set_top_params(self, top_params, top_losses=None):
        self.top_params = top_params
        for piece, params in zip(self.piece_targets, top_params):
            self.results[piece] = params
            self.loss_results[piece] = top_losses

    # def set_target(self):
    #     return self.top_params

    def get_top_params_of_piece(self, piece):
        return self.top_params[piece]

    def pipe_initial_guess(self):
        self.config.initial_guesses = self.top_params

    def get_best_params(self, top=1):
        return {x: y[:top] for x, y in self.results.items()}

    def get_best_losses(self):
        return self.loss_results


class IdenticalPrior(PriorInformation):
    def __init__(self, *args, **kwargs):
        """IdenticalPrior

        args[0] -> list of pieces or the cat-ed tensor
        """
        self.type = "IdenticalPrior"
        self.group = "Losses"
        assert len(args) == 1
        assert isinstance(args[0], list)
        self.point_reduction = kwargs.get("point_reduction", "mean")

        self.chamfer_average_among = kwargs.get("chamfer_average_among", 1)
        self.pieces_name = args[0]
        self.batched = True

    def apply(self, ind=None):
        def env_loss(env: Environment):
            initial_guesses_nr = env.config.initial_guesses_nr
            return chamfer_distance(
                torch.stack([env.target] * initial_guesses_nr),
                torch.stack(
                    [
                        torch.cat(env.pcd_of(self.pieces_name, _i))
                        for _i in range(initial_guesses_nr)
                    ]
                ),
                point_reduction=self.point_reduction,
                k=self.chamfer_average_among,
                # single_directional=True,
                batch_reduction=None,
            )

        return env_loss


class ReverseInclusionPrior(PriorInformation):
    def __init__(self, *args, **kwargs):
        """ReverseInclusionPrior

        args[0] -> list of pieces or the cat-ed tensor
        """
        self.type = "ReverseInclusionPrior"
        self.group = "Losses"
        assert len(args) == 1
        assert isinstance(args[0], list)
        self.point_reduction = kwargs.get("point_reduction", "mean")

        self.chamfer_average_among = kwargs.get("chamfer_average_among", 1)
        self.pieces_name = args[0]
        self.batched = True

    def apply(self, ind=None):
        def env_loss(env: Environment):
            if env.backend == "pytensor":
                return self.pytensor_apply()(env)

            initial_guesses_nr = env.config.initial_guesses_nr
            return chamfer_distance(
                torch.stack([env.target] * initial_guesses_nr),
                torch.stack(
                    [
                        torch.cat(env.pcd_of(self.pieces_name, _i))
                        for _i in range(initial_guesses_nr)
                    ]
                ),
                point_reduction=self.point_reduction,
                k=self.chamfer_average_among,
                single_directional=True,
                batch_reduction=None,
            )

        return env_loss

    def pytensor_apply(self):
        def env_loss(env: Environment):
            assert env.backend == "pytensor", "Please use a pytensor env!"
            # assert len(self.pieces_name) == 1, "Please only use one piece for now!"

            return pytensor_chamfer_loss(
                env.target,
                pt.concatenate([piece for piece in env.pcd_of(self.pieces_name, 0)], axis=0),
                single_directional=True,
            )

        return env_loss


class ClosenessPrior(PriorInformation):
    def __init__(self, *args):
        """InclusionPrior

        args[0]: str | stored(str) -> piece_name
        args[1]: str | stored(str) -> target_name
        args[2]: str | stored(str) -> axis: "X" | "Y" | "Z"
        """
        self.type = "ClosenessPrior"
        self.group = "Losses"
        self.batched = True

        assert len(args) == 2 or len(args) == 3

        self.piece_name = args[0]
        self.target_name = args[1]
        self.axis = "Y" if len(args) == 2 else args[2]
        assert self.axis in ["X", "Y", "Z"]

    def apply(self, ind=None):
        def env_loss(env: Environment):
            initial_guesses_nr = env.config.initial_guesses_nr
            return closeness_loss(
                torch.stack([env.pcd_of(self.target_name, _i) for _i in range(initial_guesses_nr)]),
                torch.stack([env.pcd_of(self.piece_name, _i) for _i in range(initial_guesses_nr)]),
                axis=self.axis,
            )

        return env_loss


class InclusionPrior(PriorInformation):
    def __init__(self, *args, **kwargs):
        """InclusionPrior

        args[0] -> list of pieces
        point_reduction -> "mean" | "max" | "min"
        """
        self.type = "InclusionPrior"
        self.group = "Losses"
        self.batched = True

        assert len(args) == 1
        assert isinstance(args[0], list)

        self.chamfer_average_among = kwargs.get("chamfer_average_among", 1)

        self.pieces_name = args[0]
        self.point_reduction = kwargs.get("point_reduction", "mean")

    def apply(self, ind=None):
        def env_loss(env: Environment):
            if env.backend == "pytensor":
                return self.pytensor_apply()(env)
            initial_guesses_nr = env.config.initial_guesses_nr
            _x = torch.stack(
                [
                    chamfer_distance(
                        torch.stack(
                            [
                                env.pcd_of(piece_name, _i).to(env.device)
                                for _i in range(initial_guesses_nr)
                            ]
                        ),
                        torch.stack([env.target.to(env.device)] * initial_guesses_nr),
                        single_directional=True,
                        point_reduction=self.point_reduction,
                        k=self.chamfer_average_among,
                        batch_reduction=None,
                    )
                    for piece_name in self.pieces_name
                ]
            ).to(env.device)
            return torch.mean(_x, 0)

        return env_loss

    def pytensor_apply(self):
        def env_loss(env: Environment):
            assert env.backend == "pytensor", "Please use a pytensor env!"
            # assert len(self.pieces_name) == 1, "Please only use one piece for now!"
            return pt.stack(
                [
                    pytensor_chamfer_loss(env.target, piece, single_directional=True)
                    for piece in env.pcd_of(self.pieces_name, 0)
                ]
            ).mean()

        return env_loss


class LaplacianInclusionPrior(PriorInformation):
    def __init__(self, *args):
        """LaplacianInclusionPrior

        args[0] -> target pcd
        args[1] -> list of pieces of the cat-ed tensor
        """
        self.type = "LaplacianInclusionPrior"
        self.group = "Losses"
        assert len(args == 2)
        assert isinstance(args[1], list)

        self.target_name = args[0]
        self.pieces_name = args[1]

    def apply(self, ind=None):
        def env_loss(env: Environment):
            return torch.stack(
                [
                    laplacian_loss_noneq(
                        piece,
                        env.target,
                    )
                    for piece in env.pcd_of(self.pieces_name, ind)
                ]
            ).mean()

        return env_loss


class OverlapDiscouragePrior(PriorInformation):
    def __init__(self, *args):
        """IdenticalPrior

        args[0] -> list of pieces to discourage overlap on
        args[1] : str -> Optional (default "mean") -> chamfer_reduction
        args[2] : float -> Optional (sefault 0.5) -> loss_decay_factor
        """
        self.type = "OverlapDiscouragePrior"
        self.group = "Losses"
        self.batched = True
        assert len(args) <= 3 and len(args) > 0
        assert isinstance(args[0], list)
        if len(args) <= 1:
            self.chamfer_reduction = "mean"
        else:
            assert isinstance(args[1], str)
            self.chamfer_reduction = args[1]

        if len(args) <= 2:
            self.loss_decay_factor = 0.5
        else:
            assert isinstance(args[2], float)
            self.loss_decay_factor = args[2]

        self.pieces_name = args[0]

    def apply(self, ind=None):
        def env_loss(env: Environment):
            if env.backend == "pytensor":
                return self.pytensor_apply()(env)
            initial_guesses_nr = env.config.initial_guesses_nr
            return torch.mean(
                joint_overlap_loss(
                    [
                        torch.stack([env.pcd_of(pcname, _i) for _i in range(initial_guesses_nr)])
                        for pcname in self.pieces_name
                    ],
                    chamfer_reduction=self.chamfer_reduction,
                    decay_factor=self.loss_decay_factor,
                ),
                0,
            )

        return env_loss

    def pytensor_apply(self):
        def env_loss(env: Environment):
            assert env.backend == "pytensor", "Please use a pytensor env!"
            # assert len(self.pieces_name) == 1, "Please only use one piece for now!"
            return pytensor_joint_overlap_loss(
                env.pcd_of(self.pieces_name, 0),
                chamfer_reduction=self.chamfer_reduction,
                decay_factor=self.loss_decay_factor,
            ).mean()

        return env_loss


class FixTransformPrior(PriorInformation):
    def __init__(self, *args):
        self.type = "FixTransformPrior"
        self.group = "Fixtures"

        assert len(args) <= 3
        assert isinstance(args[0], str)
        self.pc = args[0]

        if len(args) <= 1:
            self.axis = "None"
        else:
            self.axis = args[1]

        if len(args) <= 2:
            self.regress_only_rotation = False
        else:
            self.regress_only_rotation = args[2]

        if self.axis == "Z":
            self.real_axis = "Y"
        elif self.axis == "Y":
            self.real_axis = "Z"
        else:
            self.real_axis = "X"

        assert self.axis == "Z" or self.axis == "None", "For now only Z-Fixture is supported"
        assert self.real_axis == "Y" or self.axis == "None", "For now only Z-Fixture is supported"

    def apply(self):
        def env_transform(env: Environment, params, sz):
            # print(f"\n\n{env.is_training=}\n\n")
            # print(f"{env.pcd_of(self.pc)=}")
            if env.backend == "pytensor":
                return self.pytensor_apply()(env, params, sz)
            return transform_pc(
                env.pcd_of(self.pc),
                params,
                sz,
                fix_rotation_only_on_z=(self.real_axis == "Y"),
                regress_only_rotation=self.regress_only_rotation,
            )

        return env_transform

    def pytensor_apply(self):
        def env_transform(env: Environment, params, sz=None):
            assert env.backend == "pytensor", "Please use a pytensor env!"
            tx, ty, tz, rx, ry, rz = params
            return pytensor_transform_pc(env.pcd_of(self.pc), tx, ty, tz, rx, ry, rz)

        return env_transform
    def _external_transform_normals(self, pc, params, sz):
        return transform_normals(
            pc,
            params,
            sz,
            fix_rotation_only_on_z=(self.real_axis == "Y"),
            regress_only_rotation=self.regress_only_rotation,
        )

    def _external_transform(self, pc, params, sz):
        return transform_pc(
            pc,
            params,
            sz,
            fix_rotation_only_on_z=(self.real_axis == "Y"),
            regress_only_rotation=self.regress_only_rotation,
        )


class FitAndRemovePrior(PriorInformation):
    def __init__(self, *args):
        self.type = "FitAndRemovePrior"
        self.group = "Iterators"

        assert len(args) == 1
        assert isinstance(args[0], str)
        self.pcs = args[0]

    def apply(self):
        def env_transform(env: Environment, params):
            env.remove_from_target(self.pcs, params)
            visualize_pkl_tensor(
                env.target.cpu() / env.config.scaling_factor, filename="renders/1-target-no_table.png"
            )

        return env_transform


class FitAndDontRemovePrior(PriorInformation):
    def __init__(self, *args):
        self.type = "FitAndDontRemovePrior"
        self.group = "Iterators"

        assert len(args) == 1
        assert isinstance(args[0], list) or isinstance(args[0], str)
        self.pcs = args[0]
        if isinstance(self.pcs, str):
            self.pcs = [args[0]]

    def apply(self):
        def env_transform(env: Environment, params):
            pass

        return env_transform


class SetConfig(PriorInformation):
    def __init__(self, **kwargs):
        self.type = "SetConfig"
        self.group = "Config"
        self.args = dict(kwargs)

    def apply(self):
        def env_transform(env: Environment):
            env.config.initial_guesses = self.args.get("initial_guesses", None)
            env.config.lr = self.args.get("lr", 7 * 1e-2)
            env.config.density = self.args.get("density", 100)
            env.config.scaling_factor = self.args.get("scaling_factor", 0.1)
            env.config.epochs = self.args.get("epochs", 500)
            env.config.initial_guesses_nr = self.args.get("initial_guesses_nr", 500)
            env.config.break_on_threashold = self.args.get("break_on_threashold", None)
            env.config.refresh_target = self.args.get("refresh_target", False)
            env.config.update_every = self.args.get("update_every", None)
            env.config.random_loss_select = self.args.get("random_loss_select", None)
            env.config.optimize_zoom = self.args.get("optimize_zoom", False)
            env.config.draws = self.args.get("draws", 30)
            env.config.tune = self.args.get("tune", 30)
            env.config.optimizer = self.args.get("optimizer", "Adam")
            env.config.standardize_loss = self.args.get("standardize_loss", False)
            env.config.chains = self.args.get("chains", 1)

        return env_transform


class Begin(PriorInformation):
    def __init__(self, *args, **kwargs):
        self.type = "Begin"
        self.group = "Blocks"
        self.args = dict(kwargs)

    def apply(self):
        def env_transform(env: Environment):
            pass

        return env_transform


# -----------


class Store(PriorInformation):
    def __init__(self, *args):
        self.type = "Store"
        self.group = "Modifiers"
        assert len(args) == 1
        self.names = args[0] if isinstance(args[0], list) else [args[0]]

    def apply(self):
        def env_transform(env: Environment):
            for name in self.names:
                print(f"Storing: {name}")
                env.store(name)

        return env_transform


# from functools import partial
# class ForAll:
#     def __init__(self, pieces, prior):
#         self.pieces = pieces
#         self.prior = prior

#     def run(self):
#         return [self.prior(piece) for piece in self.pieces]
