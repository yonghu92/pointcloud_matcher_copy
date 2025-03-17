import numpy as np
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
import pytensor.tensor as pt

# Constants
DRAWS = 100
TUNE = 100

# Generate random point cloud
def generate_random_point_cloud(num_points=1000, range_min=-1, range_max=1):
    pc = np.random.uniform(range_min, range_max, (num_points, 3))
    return pc

# Chamfer loss function for numpy arrays (used for final evaluation)
def numpy_chamfer_loss(scene_pc, piece_pc):
    """
    Calculate the Chamfer distance between two point clouds using NumPy.
    
    Parameters:
    -----------
    scene_pc : numpy.ndarray
        The target point cloud, shape (n, 3)
    piece_pc : numpy.ndarray
        The source point cloud to be transformed, shape (m, 3)
        
    Returns:
    --------
    float
        The mean minimum distance from piece_pc to scene_pc
    """
    piece_pc = np.array(piece_pc, dtype=np.float64).reshape(-1, 3)
    scene_pc = np.array(scene_pc, dtype=np.float64).reshape(-1, 3)
    
    min_distances = []
    for p_point in piece_pc:
        squared_dists = np.sum((scene_pc - p_point)**2, axis=1)
        min_distances.append(np.sqrt(np.min(squared_dists)))
    
    return np.mean(min_distances)

# PyTensor version of chamfer loss (for use within PyMC)
def pytensor_chamfer_loss(scene_pc, piece_pc):
    """
    Calculate the Chamfer distance between two point clouds using PyTensor.
    
    Parameters:
    -----------
    scene_pc : pytensor.tensor
        The target point cloud, shape (n, 3)
    piece_pc : pytensor.tensor
        The source point cloud to be transformed, shape (m, 3)
        
    Returns:
    --------
    pytensor.tensor
        The mean minimum distance from piece_pc to scene_pc
    """
    # Calculate distances from each point in piece_pc to all points in scene_pc
    squared_dists = pt.sum((piece_pc.reshape((-1, 1, 3)) - scene_pc.reshape((1, -1, 3)))**2, axis=2)
    
    # Find minimum distance for each point in piece_pc
    min_dists = pt.sqrt(pt.min(squared_dists, axis=1))
    
    # Return mean distance
    return pt.mean(min_dists)

# PyTensor rotation matrices
def pytensor_rotation_matrix_x(angle):
    """Create a rotation matrix for rotation around x-axis."""
    zeros = pt.zeros_like(angle)
    ones = pt.ones_like(angle)
    cos_a = pt.cos(angle)
    sin_a = pt.sin(angle)
    return pt.stack([
        pt.stack([ones, zeros, zeros]),
        pt.stack([zeros, cos_a, -sin_a]),
        pt.stack([zeros, sin_a, cos_a])
    ]).dimshuffle(1, 0)

def pytensor_rotation_matrix_y(angle):
    """Create a rotation matrix for rotation around y-axis."""
    zeros = pt.zeros_like(angle)
    ones = pt.ones_like(angle)
    cos_a = pt.cos(angle)
    sin_a = pt.sin(angle)
    return pt.stack([
        pt.stack([cos_a, zeros, sin_a]),
        pt.stack([zeros, ones, zeros]),
        pt.stack([-sin_a, zeros, cos_a])
    ]).dimshuffle(1, 0)

def pytensor_rotation_matrix_z(angle):
    """Create a rotation matrix for rotation around z-axis."""
    zeros = pt.zeros_like(angle)
    ones = pt.ones_like(angle)
    cos_a = pt.cos(angle)
    sin_a = pt.sin(angle)
    return pt.stack([
        pt.stack([cos_a, -sin_a, zeros]),
        pt.stack([sin_a, cos_a, zeros]),
        pt.stack([zeros, zeros, ones])
    ]).dimshuffle(1, 0)

def pytensor_transform_pc(pc_input, tx, ty, tz, rx, ry, rz):
    """Transform a point cloud with PyTensor operations."""
    # Create translation vector
    translation = pt.stack([tx, ty, tz])
    
    # Create rotation matrices
    Rx = pytensor_rotation_matrix_x(rx)
    Ry = pytensor_rotation_matrix_y(ry)
    Rz = pytensor_rotation_matrix_z(rz)
    
    # Combine rotation matrices
    R = pt.dot(pt.dot(Rx, Ry), Rz)
    
    # Apply transformation
    centered_pc = pc_input - pt.mean(pc_input, axis=0)
    rotated_pc = pt.dot(centered_pc, R)
    transformed_pc = rotated_pc + translation
    
    return transformed_pc

def run_pymc_model(scene_pc, piece_pc, draws=DRAWS, tune=TUNE):
    """
    Run a PyMC model to find optimal transformation parameters.
    
    Parameters:
    -----------
    scene_pc : numpy.ndarray
        Target point cloud, shape (n, 3)
    piece_pc : numpy.ndarray
        Source point cloud to be transformed, shape (m, 3)
    draws : int
        Number of posterior samples to draw
    tune : int
        Number of tuning steps
        
    Returns:
    --------
    dict
        Dictionary with the optimal transformation parameters
    """
    # Convert inputs to numpy arrays with explicit dtype
    scene_pc_np = np.array(scene_pc, dtype=np.float64).reshape(-1, 3)
    piece_pc_np = np.array(piece_pc, dtype=np.float64).reshape(-1, 3)
    
    # Define the PyMC model
    with pm.Model() as model:
        # Priors for transformation parameters
        tx = pm.Uniform('tx', lower=-0.5, upper=0.5)
        ty = pm.Uniform('ty', lower=-0.5, upper=0.5)
        tz = pm.Uniform('tz', lower=-0.5, upper=0.5)
        rx = pm.Uniform('rx', lower=-np.pi, upper=np.pi)
        ry = pm.Uniform('ry', lower=-np.pi, upper=np.pi)
        rz = pm.Uniform('rz', lower=-np.pi, upper=np.pi)
        
        # Convert numpy arrays to PyTensor tensors for use within the model
        scene_pc_tensor = pt.as_tensor_variable(scene_pc_np)
        piece_pc_tensor = pt.as_tensor_variable(piece_pc_np)
        
        # Create a deterministic variable for the transformed point cloud
        transformed_pc = pm.Deterministic('transformed_pc', 
                                         pytensor_transform_pc(piece_pc_tensor, tx, ty, tz, rx, ry, rz))
        
        # Calculate the loss using a deterministic variable
        loss_value = pm.Deterministic('loss_value', 
                                     pytensor_chamfer_loss(scene_pc_tensor, transformed_pc))
        
        # Use the loss in a potential
        loss = pm.Potential('loss', -100 * loss_value)
        
        # Sample using a simplified sampler for debugging
        trace = pm.sample(draws=draws, tune=tune, chains=1, 
                          step=pm.Metropolis(),  # Use Metropolis for more stability
                          return_inferencedata=True)
    
    # Extract the posterior means
    result_summary = az.summary(trace)
    tx_mean = float(result_summary['mean']['tx'])
    ty_mean = float(result_summary['mean']['ty'])
    tz_mean = float(result_summary['mean']['tz'])
    rx_mean = float(result_summary['mean']['rx'])
    ry_mean = float(result_summary['mean']['ry'])
    rz_mean = float(result_summary['mean']['rz'])
    
    # Apply the optimal transformation using NumPy for final evaluation
    transformed_pc = np.dot(piece_pc_np - np.mean(piece_pc_np, axis=0), 
                           np.dot(np.dot(rotation_matrix_x(rx_mean), 
                                        rotation_matrix_y(ry_mean)), 
                                 rotation_matrix_z(rz_mean))) + np.array([tx_mean, ty_mean, tz_mean])
    
    # Calculate final loss
    final_loss = numpy_chamfer_loss(scene_pc_np, transformed_pc)
    
    return {
        'tx': tx_mean,
        'ty': ty_mean,
        'tz': tz_mean,
        'rx': rx_mean,
        'ry': ry_mean,
        'rz': rz_mean,
        'transformed_pc': transformed_pc,
        'final_loss': final_loss
    }

# NumPy rotation matrices for final evaluation
def rotation_matrix_x(angle):
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return np.array([
        [1, 0, 0],
        [0, cos_a, -sin_a],
        [0, sin_a, cos_a]
    ])

def rotation_matrix_y(angle):
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return np.array([
        [cos_a, 0, sin_a],
        [0, 1, 0],
        [-sin_a, 0, cos_a]
    ])

def rotation_matrix_z(angle):
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return np.array([
        [cos_a, -sin_a, 0],
        [sin_a, cos_a, 0],
        [0, 0, 1]
    ])

# Test the implementation
if __name__ == "__main__":
    # Create test point clouds with explicit float64 dtype
    scene_pc = np.array([[0.2008, -0.2993, 0.4006]], dtype=np.float64)
    piece_pc = np.array([[6.9910e-04, 9.3206e-04, 6.4151e-05]], dtype=np.float64)
    
    # Print initial loss
    initial_loss = numpy_chamfer_loss(scene_pc, piece_pc)
    print(f"Initial Chamfer loss: {initial_loss:.6f}")
    
    # Run optimization with reduced samples for testing
    try:
        results = run_pymc_model(scene_pc, piece_pc, draws=50, tune=50)
        
        # Print results
        print("\nOptimization Results:")
        print(f"Translation: tx={results['tx']:.4f}, ty={results['ty']:.4f}, tz={results['tz']:.4f}")
        print(f"Rotation: rx={results['rx']:.4f}, ry={results['ry']:.4f}, rz={results['rz']:.4f}")
        print(f"Final Chamfer loss: {results['final_loss']:.6f}")
    except Exception as e:
        print(f"Error during optimization: {e}")
        import traceback
        traceback.print_exc()