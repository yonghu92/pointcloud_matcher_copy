import torch

def __try_get(x):
    if isinstance(x, list):
        print(f"is_list: {x}")
        return x[0]
    print(f"is_not_list: {x}")
    return x

def __try_surround(x):
    if not isinstance(x[0], list):
        return [x]
    return x

def tensor_from_srcs_positions(srcs: list, initials_dict: dict, take: int=None):
    print(f"{initials_dict=}")
    if take == 1:
        params = {x: y for x, y in initials_dict.items()}

        first_params = [__try_get(params[x]) for x in srcs]
        
        print(f"{first_params=}")
        initial_guesses = torch.stack(first_params)
    else:
        params = {x: __try_surround(y) for x, y in initials_dict.items()}
        ordered_params = [params[k] for k in srcs]
        if take is None:
            all_params = sum(ordered_params, start=[])
        else:
            assert isinstance(take, int)
            all_params = sum([p[:take] for p in ordered_params], start=[])
        initial_guesses = torch.stack(all_params)
    return initial_guesses