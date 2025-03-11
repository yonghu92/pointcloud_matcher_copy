from core.utils.step_utils import convert_step_to_obj, visualize_step_file
from core.utils.obj_utils import center_obj_file, scale_obj_file
from core.utils.pkl_utils import obj_to_torch_tensor_pointcloud, visualize_pkl_tensor
from pytorch3d.loss import (
    chamfer_distance,
    mesh_edge_loss,
    mesh_laplacian_smoothing,
    mesh_normal_consistency,
)
from core.optimizers.manip.joint_overlap import (
    old__joint_overlap_loss,
    joint_overlap_loss,
    joint_overlap_loss_iterative,
    joint_overlap_loss_optim,
    joint_overlap_loss_optim_fast,
)
from core.optimizers.manip.chamfer_distance import chamfer_distance as MY_chamfer_loss
from core.optimizers.manip.knn_points import knn_points as MY_knn_points
from pytorch3d.ops import knn_points
import time
import torch
from core.optimizers.manip.transform import transform_pc, old__transform_pc


def center_piece(piece):
    obj_path = f"./small_model/blender_objects/{piece}-Obj.obj"
    center_obj_file(obj_path)


def convert_piece(piece):
    step_path = f"./small_model/blender_objects/{piece}-Step.step"
    obj_path = f"./small_model/blender_objects/{piece}-Obj.obj"
    convert_step_to_obj(step_path, obj_path)


def check_pkl_converter(piece):
    obj_path = f"./small_model/blender_objects/{piece}-Obj.obj"
    tensor = obj_to_torch_tensor_pointcloud(obj_path, num_points=1000)
    print(tensor)
    tnz = tensor.detach().numpy()
    visualize_pkl_tensor(tnz)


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


def get_scene(scene, src="OBJ"):
    if src.lower() == "obj":
        return f"./small_model/target_scene/OBJ/{scene}.obj"
    elif src.lower() == "usdz":
        return f"./small_model/target_scene/USDZ/{scene}.usdz"
    else:
        print("Only obj, and usdz are supported.")


def get_scenes(scenes, src="OBJ"):
    return [get_scene(x, src) for x in scenes]


class Tests:

    def __init__(self, log_file=None):
        self.log_file = log_file

    def log(self, message):
        if self.log_file:
            with open(self.log_file, "r+") as f:
                print(message, file=f)
        else:
            print(message)

    def test_chamfer(self):
        source_a, source_b = get_sources(["CF125", "CP33"])

        pc_a = obj_to_torch_tensor_pointcloud(source_a, num_points=1000, scale=0.1)
        pc_b = obj_to_torch_tensor_pointcloud(source_b, num_points=1000, scale=0.1)

        my_loss = MY_chamfer_loss(pc_a.unsqueeze(0), pc_b.unsqueeze(0))
        pt3d_loss = chamfer_distance(pc_a.unsqueeze(0), pc_b.unsqueeze(0))
        self.log(f"{my_loss=}")
        self.log(f"{pt3d_loss=}")

    def test_knn(self):
        source_a, source_b = get_sources(["CF125", "CP33"])

        pc_a = obj_to_torch_tensor_pointcloud(source_a, num_points=1000, scale=0.1)
        pc_b = obj_to_torch_tensor_pointcloud(source_b, num_points=1000, scale=0.1)

        my_knn = MY_knn_points(pc_a.unsqueeze(0), pc_b.unsqueeze(0), K=20)
        pt3d_knn = knn_points(pc_a.unsqueeze(0), pc_b.unsqueeze(0), K=20)
        self.log(f"{my_knn=}")
        self.log(f"{pt3d_knn=}")

    def test_transform(self):
        source_a = get_source("CF125")
        pc_a = obj_to_torch_tensor_pointcloud(source_a, num_points=1000, scale=0.1)
        transf_tensor = torch.rand(6)
        pc_transf_old = old__transform_pc(pc_a, transf_tensor)
        pc_transf = transform_pc(pc_a, transf_tensor)
        self.log(torch.norm(pc_transf_old - pc_transf))

    def test_joint_overlap_loss(self):
        sources = get_sources(["CF125", "CP33", "MB4", "PH1.5E"])
        pcs = [obj_to_torch_tensor_pointcloud(src, num_points=1700, scale=0.01) for src in sources]

        TEST_ITERS = 500
        start = time.time()
        for _ in range(TEST_ITERS):
            my_joint_loss = joint_overlap_loss(pcs)
        end = time.time()
        print(f"SIMPLE {end - start} secnds.")
        self.log(f"{my_joint_loss=}")
        print()

        # start = time.time()
        # for _ in range(TEST_ITERS):
        #     my_joint_loss_iter = joint_overlap_loss_iterative(pcs)
        # end = time.time()
        # print(f"ITER {end - start} secnds.")
        # self.log(f"{my_joint_loss_iter=}")
        # print()

        # start = time.time()
        # for _ in range(TEST_ITERS):
        #     my_joint_loss_optim_fast = joint_overlap_loss_optim_fast(pcs)
        # end = time.time()
        # print(f"OPTIM-FAST {end - start} secnds.")
        # self.log(f"{my_joint_loss_optim_fast=}")
        # print()

        start = time.time()
        for _ in range(TEST_ITERS):
            my_joint_loss_optim = joint_overlap_loss_optim(pcs)
        end = time.time()
        print(f"OPTIM {end - start} secnds.")
        self.log(f"{my_joint_loss_optim=}")
        print()

        start = time.time()
        for _ in range(TEST_ITERS):
            pt3d_joint_loss = old__joint_overlap_loss(pcs)
        end = time.time()
        print(f"OPLD_PT3D {end - start} secnds.")
        self.log(f"{pt3d_joint_loss=}")
        print()


if __name__ == "__main__":
    tests = Tests()
    tests.test_transform()
