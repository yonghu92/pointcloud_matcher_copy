from core.utils.step_utils import convert_step_to_obj, visualize_step_file
from core.utils.obj_utils import center_obj_file, scale_obj_file
from core.utils.pkl_utils import obj_to_torch_tensor_pointcloud, visualize_pkl_tensor
import torch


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


from core.optimizers import PointCloudOptimizerDigiTwin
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

if __name__ == "__main__":

    # scale_obj_file(
    #     get_scene("3DModel"), scale_factor=1000, output_obj_path=get_scene("SCALED_SCENE")
    # )
    # exit(0)
    just_piece_sources = get_sources(["CF125", "CP33", "PH1.5E"])
    table_sources = get_sources(["MB4"])

    piece_sources = get_sources(["CF125", "CP33", "MB4", "PH1.5E"])
    target_scene_path = get_scene("SCALED_SCENE")
    pco = PointCloudOptimizerDigiTwin()
    params, loss = pco.fit_pieces(
        table_mesh_path=table_sources[0],
        obj_mesh_paths=just_piece_sources,
        obj_target_scene_path=target_scene_path,
        epochs=500,
        initial_guesses_nr=5,
        density=1700,
        separate_loss=True,
        overlap=True,
        fix_rotation_only_on_z=True,
        further_fit=True,
        fit_how_many=10,
        # use_lapl=False,
    )
    from rich import print

    print(f"Found at {params}")
    with open("logs/log.txt", "w+") as f:
        f.write(f"{params}")
    print(len(params), len(params[0]), len(params[0][0]))
    import matplotlib.pyplot as plt

    plt.show()
