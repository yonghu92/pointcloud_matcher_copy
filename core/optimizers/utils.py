import torch

def __try_get(x):
    if isinstance(x, list):
        return x[0]
    return x

def __try_surround(x):
    if not isinstance(x[0], list):
        return [x]
    return x

def tensor_from_srcs_positions(srcs: list, initials_dict: dict, take: int=None):
    params = {x: __try_surround(y) for x, y in initials_dict.items()}
    if take == 1:
        first_params = [__try_get(params[x], 0) for x in srcs]
        initial_guesses = torch.Tensor(first_params)
    else:
        ordered_params = [params[k] for k in srcs]
        if take is None:
            all_params = sum(ordered_params, start=[])
        else:
            assert isinstance(take, int)
            all_params = sum([p[:take] for p in ordered_params], start=[])
        initial_guesses = torch.Tensor(all_params)
    return initial_guesses