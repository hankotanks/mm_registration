import os
import numpy as np
import glob
import argparse
import open3d as o3d

parser = argparse.ArgumentParser()

parser.add_argument("path_clouds",
    type = str,
    help = "path to a .ply or a directory containing point clouds")

args = parser.parse_args()

if not os.path.exists(args.path_clouds):
    print(f"<path_clouds> did not exist: {args.path_clouds}")
    exit(1) 

path_clouds = sorted(glob.glob(os.path.join(args.path_clouds, "*.ply"))) if os.path.isdir(args.path_clouds) else [args.path_clouds]

pcd = o3d.geometry.PointCloud()
for path in path_clouds:
    print(f"Loading {path}")
    pcd += o3d.io.read_point_cloud(path)

print(f"Original: {len(pcd.points)} points")
pcd = pcd.voxel_down_sample(0.05)
print(f"Downsampled: {len(pcd.points)} points")

path_out = os.path.join(os.path.dirname(path_clouds[0]), "out.ply")

o3d.io.write_point_cloud(path_out, pcd)
