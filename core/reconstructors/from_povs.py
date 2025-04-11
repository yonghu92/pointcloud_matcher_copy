# WIP Does not work!
import numpy as np
import cv2 as cv
import glob
import open3d as o3d
import matplotlib.pyplot as plt

# === Step 1: Load Images ===
image_paths = glob.glob('small_model/images/*')  # Change path
images = [cv.imread(path, cv.IMREAD_GRAYSCALE) for path in image_paths]

if len(images) < 2:
    print("❌ Need at least 2 images for feature matching!")
    exit()
else:
    print(len(images))

# === Step 2: Detect ORB Features ===
orb = cv.ORB_create(nfeatures=10000)
keypoints_list, descriptors_list = [], []

for img in images:
    keypoints, descriptors = orb.detectAndCompute(img, None)
    keypoints_list.append(keypoints)
    descriptors_list.append(descriptors)

# === Step 3: Match Features Across All Images ===
bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
matches_list = []

for i in range(len(images) - 1):
    for j in range(i + 1, len(images)):
        matches = bf.match(descriptors_list[i], descriptors_list[j])
        matches = sorted(matches, key=lambda x: x.distance)[:10000]  # Keep best 50 matches
        matches_list.append((i, j, matches))

# === Step 4: Estimate Camera Poses ===
camera_matrix = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)

R_matrices = [np.eye(3)]  # First camera at origin
t_vectors = [np.zeros((3, 1))]

for (i, j, matches) in matches_list:
    img1_pts = np.array([keypoints_list[i][m.queryIdx].pt for m in matches], dtype=np.float32)
    img2_pts = np.array([keypoints_list[j][m.trainIdx].pt for m in matches], dtype=np.float32)

    E, mask = cv.findEssentialMat(img1_pts, img2_pts, camera_matrix, method=cv.RANSAC, prob=0.999, threshold=1.0)
    _, R, t, mask = cv.recoverPose(E, img1_pts, img2_pts, camera_matrix)

    R_matrices.append(R)
    t_vectors.append(t)

# === Step 5: Triangulate 3D Points ===
def triangulate_points(P1, P2, pts1, pts2):
    points_4D = cv.triangulatePoints(P1, P2, pts1.T, pts2.T)
    return (points_4D[:3] / points_4D[3]).T  # Convert to 3D

P_matrices = [camera_matrix @ np.hstack((R, t)) for R, t in zip(R_matrices, t_vectors)]

img1_pts = np.array([keypoints_list[0][m.queryIdx].pt for m in matches_list[0][2]], dtype=np.float32)
img2_pts = np.array([keypoints_list[1][m.trainIdx].pt for m in matches_list[0][2]], dtype=np.float32)

points_3D = triangulate_points(P_matrices[0], P_matrices[1], img1_pts, img2_pts)

# === Step 6: Visualize Sparse 3D Point Cloud ===
point_cloud = o3d.geometry.PointCloud()
point_cloud.points = o3d.utility.Vector3dVector(points_3D)
o3d.visualization.draw_geometries([point_cloud])

print("✅ 3D Reconstruction Complete!")
