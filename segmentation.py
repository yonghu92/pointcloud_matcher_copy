import open3d as o3d
import numpy as np
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import SpectralClustering

def sample_pointcloud_from_obj(obj_file, num_points=10000):
    """
    Samples a point cloud from a 3D OBJ file.
    
    :param obj_file: Path to the OBJ file
    :param num_points: Number of points to sample
    :return: Open3D point cloud
    """
    mesh = o3d.io.read_triangle_mesh(obj_file)
    mesh.compute_vertex_normals()
    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    return pcd

def segment_pointcloud_graph(pcd, k=10, n_clusters=5):
    """
    Segments a point cloud using a Graph-based method.
    
    :param pcd: Open3D point cloud
    :param k: Number of nearest neighbors to construct the graph
    :param n_clusters: Number of clusters for segmentation
    :return: List of clusters (each cluster is a list of point indices)
    """
    points = np.asarray(pcd.points)
    
    # Build k-NN graph
    knn_graph = kneighbors_graph(points, k, mode='connectivity', include_self=True)
    
    # Apply Spectral Clustering
    clustering = SpectralClustering(n_clusters=n_clusters, affinity='precomputed', assign_labels='kmeans')
    labels = clustering.fit_predict(knn_graph)
    
    # Organize points into clusters
    clusters = [[] for _ in range(n_clusters)]
    for i, label in enumerate(labels):
        clusters[label].append(i)
    
    return clusters

def get_scene(scene, src="OBJ"):
    if src.lower() == "obj":
        return f"./small_model/target_scene/OBJ/{scene}.obj"
    elif src.lower() == "usdz":
        return f"./small_model/target_scene/USDZ/{scene}.usdz"
    else:
        print("Only obj, and usdz are supported.")

# Example usage
if __name__ == "__main__":
    obj_file = get_scene("SCALED_SCENE")  # Path to the OBJ file
    pcd = sample_pointcloud_from_obj(obj_file, num_points=25000)
    clusters = segment_pointcloud_graph(pcd, k=10, n_clusters=4)
    
    # Colorize and visualize clusters
    colors = np.random.rand(len(clusters), 3)
    points_colors = np.zeros((len(pcd.points), 3))
    for i, cluster in enumerate(clusters):
        points_colors[cluster] = colors[i]
    
    pcd.colors = o3d.utility.Vector3dVector(points_colors)
    o3d.visualization.draw_geometries([pcd])