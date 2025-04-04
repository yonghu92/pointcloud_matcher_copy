# from core.utils.step_utils import convert_step_to_obj
import os
import sys
os.environ["PYTENSOR_FLAGS"] = "mode='JAX',floatX=float32"
# run python3.11 -m pip install jax[gpu]
from core.utils.obj_utils import center_obj_file, scale_obj_file
from core.utils.pkl_utils import obj_to_torch_tensor_pointcloud, visualize_pkl_tensor
import torch
from core.optimizers.bayesian_pointcloud import (
    BayesianDigitalTwinOptimizer,
)

from core.optimizers.pointcloud import (
    PointCloudOptimizerDigiTwin,
)
from core.optimizers.priors import (
    PCDConfig,
    Environment,
    PriorInformation,
    IdenticalPrior,
    InclusionPrior,
    LaplacianInclusionPrior,
    OverlapDiscouragePrior,
    FixTransformPrior,
    SetConfig,
    FitAndDontRemovePrior,
    FitAndRemovePrior,
    Begin,
    Store,
    stored,
    ClosenessPrior,
    ReverseInclusionPrior,
)
import os

def center_piece(piece):
    obj_path = f"./small_model/blender_objects/{piece}-Obj.obj"
    center_obj_file(obj_path)


# def convert_piece(piece):
#     step_path = f"./small_model/blender_objects/{piece}-Step.step"
#     obj_path = f"./small_model/blender_objects/{piece}-Obj.obj"
#     convert_step_to_obj(step_path, obj_path)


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


from core.optimizers import BayesianDigitalTwinOptimizer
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

PCO_PROGRAM = [
    Begin("TABLE_FIT_BLOCK"),
    SetConfig(
        initial_guesses_nr=2,
        epochs=500,
        density=1500,
        # break_on_threashold=0.000001,
        refresh_target=True,
    ),
    FixTransformPrior("MB4"),
    InclusionPrior(["MB4"], chamfer_average_among=1),
    FitAndRemovePrior("MB4"),
    Store("MB4"),
    #### -------------------
    Begin("PIECE_FIT_BLOCK"),
    SetConfig(
        initial_guesses_nr=25,
        epochs=500,
        density=1500,
        # break_on_threashold=0.001,
        update_every=50,
        drop_max_loss_on_update=True,
        lr=1e-1,
        refresh_target=False,  # do not refresh target
        # random_loss_select=3,
        # optimize_zoom=True,
    ),
    FixTransformPrior("CF125", "Z", False),
    FixTransformPrior("CP33", "Z", False),
    FixTransformPrior("PH1.5E", "Z", False),
    InclusionPrior(["CF125", "CP33", "PH1.5E"], point_reduction="mean", chamfer_average_among=4)
    * 4.0,
    ReverseInclusionPrior(
        ["CF125", "CP33", "PH1.5E"], point_reduction="mean", chamfer_average_among=4
    )
    * 6.0,
    # ClosenessPrior("CF125", stored("MB4"), "Y") * 0.1,
    ClosenessPrior("PH1.5E", stored("MB4"), "Y") * 0.10,
    ClosenessPrior("CP33", "PH1.5E", "Y") * 0.10,
    OverlapDiscouragePrior(["CP33", "PH1.5E"], "mean", 0.2) * 1.0,
    # # OverlapDiscouragePrior(["PH1.5E", "CF125"], "mean", 0.2) * 2.0,
    FitAndDontRemovePrior(["CF125", "CP33", "PH1.5E"]),
]

def get_program(initial_guesses):
    PROGRAM = [
        Begin("TABLE_FIT_BLOCK"),
        SetConfig(
            initial_guesses_nr=1,
            initial_guesses = initial_guesses,
            density=500,
            # break_on_threashold=0.000001,
            tunes=100,
            draws=100,
            refresh_target=True,
            optimizer='NUTS',
            # standardize_loss=True
        ),
        FixTransformPrior("MB4"),
        InclusionPrior(["MB4"], chamfer_average_among=1),
        FitAndRemovePrior("MB4"),
        Store("MB4"),
        #### -------------------
        Begin("PIECE_FIT_BLOCK"),
        SetConfig(
            initial_guesses_nr=1,
            draws=100,
            tune=100,
            density=500,
            refresh_target=False,  # do not refresh target
            optimizer='NUTS',
            chains=1 # jax doesnot work w/ multiple chains
            # standardize_loss=True
        ),
        FixTransformPrior("CF125", "Z", False),
        FixTransformPrior("CP33", "Z", False),
        FixTransformPrior("PH1.5E", "Z", False),
        InclusionPrior(["CF125", "CP33", "PH1.5E"], point_reduction="mean", chamfer_average_among=4)
        * 4.0,
        ReverseInclusionPrior(
            ["CF125", "CP33", "PH1.5E"], point_reduction="mean", chamfer_average_among=4
        )
        * 6.0,
        FitAndDontRemovePrior(["CF125", "CP33", "PH1.5E"]),
    ]
    return PROGRAM
import pytensor
if __name__ == "__main__":

    # scale_obj_file(
    #     get_scene("3DModel"), scale_factor=1000, output_obj_path=get_scene("SCALED_SCENE")
    # )
    # # exit(0)
    # just_piece_sources = get_sources(["CF125", "CP33", "PH1.5E"])
    # table_sources = get_sources(["MB4"])

    piece_sources = get_sources(["CF125", "CP33", "MB4", "PH1.5E"])
    target_scene_path = get_scene("SCALED_SCENE")

    env_mc = Environment.from_obj_paths(piece_sources)
    env = Environment.from_obj_paths(piece_sources)
    env_mc.backend = "pytensor"


    # print(f"{torch.cuda.is_available()=}")
    # env.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env.set_target(target_scene_path)
    env_mc.set_target(target_scene_path)



    if len(sys.argv) > 0 and sys.argv[0] == "mps":
        env.device = torch.device("mps" if torch.mps.is_available() else "cpu")
    else:
        env.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    pco = PointCloudOptimizerDigiTwin(env=env)
    params, loss = pco.fit_pieces(PCO_PROGRAM)


    pco_mc = BayesianDigitalTwinOptimizer(env=env_mc)
    
    params_fin, loss_fin = pco_mc.fit_pieces(get_program(params))

    from rich import print
    import pickle as pk

    print(f"Found at {params}")
    with open("logs/log.txt", "wb+") as f:
        pk.dump(params_fin, f)
    import matplotlib.pyplot as plt

    plt.show()
