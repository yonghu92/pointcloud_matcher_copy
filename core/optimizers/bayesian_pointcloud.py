import torch
import pymc as pm
import numpy as np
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
import pytensor.tensor as pt
import arviz as az
from core.optimizers.utils import tensor_from_srcs_positions

def to_torch(tensor_var):
    """Convert PyMC TensorVariable to PyTorch tensor if needed."""
    if isinstance(tensor_var, torch.Tensor):  # Already a PyTorch tensor
        return tensor_var
    return torch.tensor(tensor_var, dtype=torch.float32)

class BayesianDigitalTwinOptimizer:
    def __init__(
        self,
        env: Environment,
        save_files=True,
    ):
        self.save_files = save_files
        self.env = env

    def fit_pointclouds(self, priors: list[PriorInformation], disp_=True, batch_reduction="max", draws=30, tune=30):
        initial_guesses = self.env.config.initial_guesses
        self.mesh_nr_ = self.env.targeted_pieces_size
        initial_guesses_nr = self.env.config.initial_guesses_nr
        if initial_guesses is None:
            # Default initial guesses if none provided
            initial_guesses = torch.cat(
                [
                    (torch.rand(3, self.env.config.initial_guesses_nr * self.mesh_nr_) * 0.5 - 0.25),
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
                initial_guesses = tensor_from_srcs_positions(srcs, initial_guesses, take=1)
            assert isinstance(initial_guesses, torch.Tensor), "Please use tensor initial guesses"
        initial_guesses = initial_guesses.detach().cpu().numpy()
        initial_size_guess = torch.tensor([1.0], requires_grad=True).to(self.env.device).detach().cpu().numpy()
        initial_guesses_nr = int(initial_guesses.shape[0] / self.env.targeted_pieces_size)
        self.env.config.initial_guesses_nr = initial_guesses_nr
        print(initial_guesses)
        assert initial_guesses_nr == 1, "MCMC does not use gradient based optimization, the initial guesses are cnverted to pymc params, so please only use on initial guess per piece, i.e. make sure the initial_guess_nr is set to 1"

        self.env.refresh(self.env.config.refresh_target)
        point_cloud_tensor = torch.tensor(self.env.target, dtype=torch.float32).to(self.env.device).detach().cpu().numpy()
        self.env.target = point_cloud_tensor
        self.pc_ = point_cloud_tensor


        self.mesh_pcs_ = [
            self.env.pcds[self.env.piece_targets[i]] for i in range(len(self.env.piece_targets))
        ]

        print(list(type(x) for x in self.env.piece_targets))
        print(list(type(self.env.pcds[x]) for x in self.env.piece_targets))



        def cumulative_loss(params, env):
            env.transformed_targeted_pcds = {}
            env.eval()

            for i in range(len(env.piece_targets)):
                transform_function = env.getTransformFunction(env.piece_targets[i])
                
                px, py, pz = params[2 * i]
                rx, ry, rz = params[2 * i + 1]
                transformed_mesh = transform_function(env, [px, py, pz, rx, ry, rz], initial_size_guess)
                env.transformed_targeted_pcds[env.piece_targets[i]] = [
                    transformed_mesh
                ]

            env.train()

            def get_lossstack_by_id(_gid):
                # here

                st = pt.stack([loss_.apply(_gid)(env) for loss_ in priors])
                if env.config.random_loss_select is None:
                    return st
                else:
                    assert False, "Random loss select not supported by the bayesian optimizer!"
                    return st[indices]

            my_loss_list_by_guess_id = [
                get_lossstack_by_id(guess_ind)  # here mean
                for guess_ind in range(initial_guesses_nr)
            ]

            my_loss_tensor_by_guess_id = pt.stack(my_loss_list_by_guess_id).mean(axis=1)

            if batch_reduction == "min":
                total_loss = pt.min(my_loss_tensor_by_guess_id)

            elif batch_reduction == "max":
                total_loss = pt.max(my_loss_tensor_by_guess_id)

            elif batch_reduction == "mean":
                total_loss = pt.mean(my_loss_tensor_by_guess_id)
            else:
                raise Exception("No such batch_reduction")
            return np.log(total_loss + 1e-7)
        
        # Run MCMC in PyMC
        with pm.Model() as model:
            params = []
            # Define priors (uniform between reasonable bounds)

            for obj_ind in range(len(self.env.piece_targets)):
                if initial_guesses is None:
                    params += [
                        pm.Uniform(f'position_{self.env.piece_targets[obj_ind]}', lower=-20.0, upper=20.0, shape=(3,)), 
                        pm.Uniform(f'rotation_{self.env.piece_targets[obj_ind]}', lower=-np.pi, upper=np.pi, shape=(3,))
                    ]
                else:
                    position_initial, rotation_initial = initial_guesses[obj_ind][:3], initial_guesses[obj_ind][3:]
                    print(f"{position_initial=} {rotation_initial=}")
                    params += [
                        pm.Uniform(f'position_{self.env.piece_targets[obj_ind]}', lower=position_initial-0.1, upper=position_initial+0.1, shape=(3,)), 
                        pm.Uniform(f'rotation_{self.env.piece_targets[obj_ind]}', lower=-np.pi, upper=np.pi, shape=(3,))
                    ]

            print(f"{params=}")
            loss_value = pm.Deterministic('loss_value', cumulative_loss(params, self.env))
            # Likelihood: minimize cumulative loss
            if self.env.config.standardize_loss:
                loss = pm.Potential('loss', -100 * loss_value / loss_value.std())
            else:
                loss = pm.Potential('loss', -100 * loss_value)
            
            # Sample using MCMC

            if self.env.config.optimizer == 'Metropolis':
                optim = pm.Metropolis()
            elif self.env.config.optimizer == 'NUTS':
                optim = pm.NUTS()
            else:
                assert not isinstance(self.env.config.optimizer, str), "Only Metropolis or NUTS supported for bayesian inference w/ pymc"
                optim = self.env.config.optimizer
            trace = pm.sample(draws=draws, tune=tune, chains=self.env.config.chains, 
                          step=optim,  # Use Metropolis for more stability
                          return_inferencedata=True)

            # Extract the posterior means
            result_summary = az.summary(trace)
            print(f"{result_summary['mean']=}\n{result_summary['mean'].__dict__=}")

            def get_best_params(src_name):
                tx, ty, tz = result_summary['mean'][f'position_{src_name}[0]'], result_summary['mean'][f'position_{src_name}[1]'], result_summary['mean'][f'position_{src_name}[2]']
                rx, ry, rz = result_summary['mean'][f'rotation_{src_name}[0]'], result_summary['mean'][f'rotation_{src_name}[1]'], result_summary['mean'][f'rotation_{src_name}[2]']
                return torch.tensor([tx, ty, tz, rx, ry, rz], dtype=torch.float32).unsqueeze(0)
            for key, val in self.env.transformed_targeted_pcds.items():
                self.env.transformed_targeted_pcds_best[key] = self.env.transformed_targeted_pcds[key][0]
            top_params = torch.stack([get_best_params(src_name) for src_name in self.env.piece_targets])
            self.env.set_top_params(top_params, top_losses=None)
            return top_params, None
        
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
            top_params, top_losses = self.fit_pointclouds(losses, batch_reduction=batch_reduction, draws=self.env.config.draws, tune=self.env.config.tune)
            print(f"{top_params=}")

            iterator.apply()(self.env, top_params[0][0])  # iterate to next environment

            for modif in modifiers:
                modif.apply()(self.env)  # apply modifiers

        return self.env.get_best_params(), self.env.get_best_losses()

                




