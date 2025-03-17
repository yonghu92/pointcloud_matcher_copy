import torch
import pymc as pm
import numpy as np

def generate_random_point_cloud(num_points=1000, range_min=-1, range_max=1):
    # Generate a random point cloud with `num_points` points
    # Points will be uniformly distributed within the [range_min, range_max] range
    pc = torch.rand(num_points, 3) * (range_max - range_min) + range_min
    return pc

def transform_pc(pc, params, sz=1, fix_rotation_only_on_z=False, regress_only_rotation=False, centroid=None):
    # Extract parameters (assumed to require gradients)
    tx, ty, tz, rx, ry, rz = params

    # Translation vector (this keeps the gradients)
    translation = torch.stack([tx, ty, tz]).to(pc.device)

    # Helper function to ensure scalars are tensors
    def t(value):
        return torch.tensor(value, dtype=torch.float32, device=pc.device)

    # Rotation matrices with correct tensor handling
    def rotation_matrix_x(angle):
        cos_a, sin_a = torch.cos(angle).to(pc.device), torch.sin(angle).to(pc.device)
        return torch.stack(
            [
                torch.stack([t(1), t(0), t(0)]),
                torch.stack([t(0), cos_a, -sin_a]),
                torch.stack([t(0), sin_a, cos_a]),
            ]
        ).to(pc.device)

    def rotation_matrix_y(angle):
        cos_a, sin_a = torch.cos(angle).to(pc.device), torch.sin(angle).to(pc.device)
        return torch.stack(
            [
                torch.stack([cos_a, t(0), sin_a]),
                torch.stack([t(0), t(1), t(0)]),
                torch.stack([-sin_a, t(0), cos_a]),
            ]
        ).to(pc.device)

    def rotation_matrix_z(angle):
        cos_a, sin_a = torch.cos(angle).to(pc.device), torch.sin(angle).to(pc.device)
        return torch.stack(
            [
                torch.stack([cos_a, -sin_a, t(0)]),
                torch.stack([sin_a, cos_a, t(0)]),
                torch.stack([t(0), t(0), t(1)]),
            ]
        ).to(pc.device)

    # Compute rotation matrix
    if fix_rotation_only_on_z:
        R = rotation_matrix_y(ry)
    else:
        R = rotation_matrix_x(rx) @ rotation_matrix_y(ry) @ rotation_matrix_z(rz)

    # If only regressing rotation, preserve translation and detach it
    if regress_only_rotation:
        translation = torch.stack([tx.detach(), ty.detach(), tz.detach()]).to(pc.device)

    if centroid is None:
        centroid = torch.Tensor([0.0, 0.0, 0.0]).to(pc.device)

    # Apply rotation around centroid
    if regress_only_rotation:
        centered_pc = pc - centroid  # Translate to origin
        rotated_pc = centered_pc @ R.T  # Rotate around Y (Z in your case)
        transformed_pc = rotated_pc + centroid + translation  # Translate back to original position
    else:
        # Apply transformations: Rotation → Scaling → Translation
        transformed_pc = ((pc - centroid) @ R.T) * sz + translation + centroid

    return transformed_pc.to(pc.device)


# PyMC model definition
def run_pymc_model():
    pc = generate_random_point_cloud()  # Generate random point cloud

    # PyMC model definition
    with pm.Model() as model:
        # Define the parameters with prior distributions
        tx = pm.Normal('tx', mu=0.0, sigma=1.0)
        ty = pm.Normal('ty', mu=0.0, sigma=1.0)
        tz = pm.Normal('tz', mu=0.0, sigma=1.0)
        rx = pm.Normal('rx', mu=0.0, sigma=1.0)
        ry = pm.Normal('ry', mu=0.0, sigma=1.0)
        rz = pm.Normal('rz', mu=0.0, sigma=1.0)
        
        # Create a list of the parameters
        params = [tx, ty, tz, rx, ry, rz]

        # Sample from the posterior
        trace = pm.sample(draws=1000)
        posterior_samples = trace.posterior
        # Get the posterior samples for each parameter
        tx_samples = posterior_samples['tx']
        ty_samples = posterior_samples['ty']
        tz_samples = posterior_samples['tz']
        rx_samples = posterior_samples['rx']
        ry_samples = posterior_samples['ry']
        rz_samples = posterior_samples['rz']

        # Select the last sample from the trace (you can change the index if needed)
        sample_idx = -1
        print(f"{tx_samples=}")
        chain_idx = 0  # Chain index
        draw_idx = 999  # Draw index (last one)

        # Access the sample at the specified chain and draw index
        tx_val = tx_samples.isel(chain=chain_idx, draw=draw_idx).item()
        ty_val = ty_samples.isel(chain=chain_idx, draw=draw_idx).item()
        tz_val = tz_samples.isel(chain=chain_idx, draw=draw_idx).item()
        rx_val = rx_samples.isel(chain=chain_idx, draw=draw_idx).item()
        ry_val = ry_samples.isel(chain=chain_idx, draw=draw_idx).item()
        rz_val = rz_samples.isel(chain=chain_idx, draw=draw_idx).item()


        # Convert to a tensor for the transform function
        params_tensor = torch.tensor([tx_val, ty_val, tz_val, rx_val, ry_val, rz_val], dtype=torch.float32)

        # Now you can transform the point cloud with the sampled parameters
        transformed_pc = transform_pc(pc, params_tensor)

        return transformed_pc

# Run the PyMC model and get the transformed point cloud
transformed_pc = run_pymc_model()

# Print transformed point cloud
print(transformed_pc)