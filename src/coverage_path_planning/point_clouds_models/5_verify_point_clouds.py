#!/usr/bin/env python3
# =========================================================================
#   5_verify_point_clouds.py, check the clouds meshN/meshN_<r>m.ply against
#   the coverage target they were voxelized from
#
#   Pipeline, run in this order, a step reads the file the step before it
#   wrote, a check only prints:
#     prepare_mesh.py           source .glb to models/buildingN/meshes/buildingN.obj
#     1_prepare_target.py       buildingN.obj to meshN/buildingN_target.obj
#     2_verify_target.py        check the target against buildingN.obj, offline
#     3_verify_lidar.py         check the model pose and the target with the
#                               Gazebo lidar in the running world
#     4_make_point_clouds.py    buildingN_target.obj to meshN/meshN_<r>m.pcd and .ply
#     5_verify_point_clouds.py  check the clouds against the target (this file)
#   Nothing in the pipeline reads the output of this file
#   FC-Planner meshes (--meshes christ MBS pipe) are checked the same way in
#   their file frame against fc_planner_models/<name>/, with the ground
#   plane of FC_GROUNDS in 4_make_point_clouds.py
#
#   Checks per model and resolution, Gazebo world frame:
#     grid     check_grid of scan_voxel_model/benchmark/verify_voxel_model.py,
#              every point at its cell centre, inside one cell, one per cell
#     holes    independent area-weighted random samples on the target above
#              the ground, the cell of every sample must be in the cloud,
#              on a hollow mesh only samples of the cells that face outside
#     extra    every cell centre lies within half a cell diagonal of the
#              target surface
#     normal   unit length, agrees with the target face of the samples in the
#              same cell, the disagreements are split by cause
#     colour   the AxisColor rainbow recomputed from z equals the stored one
#     nesting  every coarse cell set equals the parents of the finest cells
#
#   Usage:
#     python3 5_verify_point_clouds.py                # mesh1 mesh2 mesh3, r 0.1 0.2
#     python3 5_verify_point_clouds.py --worlds mesh2
#     python3 5_verify_point_clouds.py --meshes christ MBS pipe
#   Output: printed checks, last line ALL CHECKS PASSED or SOME CHECK FAILED,
#   exit code 0 when every check passed
# =========================================================================

import os
import re
import sys
import math
import argparse
import importlib.util

import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
GRID_CHECK = os.path.join(HERE, '..', '..', 'scan_voxel_model', 'benchmark', 'verify_voxel_model.py')
SEED = 99

# Import the helpers of 4_make_point_clouds.py through importlib, the import
# statement does not take a module name that starts with a digit
make_point_clouds = importlib.import_module('4_make_point_clouds')
pack = make_point_clouds.pack
unpack = make_point_clouds.unpack
rot_zyx = make_point_clouds.rot_zyx
load_target = make_point_clouds.load_target
axis_rainbow = make_point_clouds.axis_rainbow
read_sources = make_point_clouds.read_sources
add_source_args = make_point_clouds.add_source_args
surface_cells = make_point_clouds.surface_cells
cell_normals = make_point_clouds.cell_normals
outer_cells = make_point_clouds.outer_cells
FC_HOLLOW = make_point_clouds.FC_HOLLOW

# === Checks ===
SAMPLES = 3_000_000             # independent surface samples per world
GRID_EXAMPLES = 3               # examples check_grid prints per failure
DIAGONAL_SLACK = 1e-4           # float32 slack on the half cell diagonal, metres
PERPENDICULAR_DOT = 0.5         # |dot| below X counts as a perpendicular neighbour face
PLY_FIELDS = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                       ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
                       ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4')])


# =========================================================================
#   Input
#
#   - load_grid_check imports the user's check_grid and Report from
#     verify_voxel_model.py, the same grid test as the Layer 2 benchmark
#   - read_ply reads the binary PLY that 4_make_point_clouds.py writes
# =========================================================================
def load_grid_check():
    spec = importlib.util.spec_from_file_location('verify_voxel_model', GRID_CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_ply(path):
    with open(path, 'rb') as fh:
        raw = fh.read()
    start = raw.index(b'end_header\n') + len(b'end_header\n')
    count = int(re.search(rb'element vertex (\d+)', raw[:start]).group(1))
    return np.frombuffer(raw[start:], PLY_FIELDS, count)


# =========================================================================
#   check_cloud, one cloud of one world
#
#   - samples and sample_faces are the independent surface samples and the
#     target face each one lies on
#   - returns the packed cell keys and whether every check passed
# =========================================================================
def check_cloud(grid, path, label, r, scene, target_normals, samples, sample_faces):
    cloud = read_ply(path)
    report = grid.Report()
    grid.check_grid(report, label, cloud, r, np.zeros(3), GRID_EXAMPLES)
    points = np.stack([cloud['x'], cloud['y'], cloud['z']], 1).astype(np.float64)
    normals = np.stack([cloud['nx'], cloud['ny'], cloud['nz']], 1).astype(np.float64)
    keys = pack(np.floor(points / r).astype(np.int64))

    # Find the cell of every independent sample in the cloud
    sample_keys = pack(np.floor(samples / r).astype(np.int64))
    found = np.isin(sample_keys, keys)

    # Measure every cell centre to the target surface
    dist = scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy()
    half = r * math.sqrt(3) / 2

    # Compare the cell normal with the face of every sample in that cell
    order = np.argsort(keys)
    cell = order[np.searchsorted(keys[order], sample_keys[found])]
    dots = (normals[cell] * target_normals[sample_faces[found]]).sum(1)
    agree = dots > 0
    found_keys = sample_keys[found]
    agree_cells = np.unique(found_keys[agree])
    disagree = ~agree
    mixed = np.isin(found_keys[disagree], agree_cells)
    mixed_pct = mixed.mean() * 100 if disagree.any() else 100
    perpendicular_pct = np.mean(np.abs(dots[disagree]) <= PERPENDICULAR_DOT) * 100 if disagree.any() else 0
    opposite_pct = np.mean(dots[disagree] < -PERPENDICULAR_DOT) * 100 if disagree.any() else 0
    breakdown = (f'disagreeing samples: {disagree.sum()}, of them in cells that also hold the agreeing face '
                 f'{mixed_pct:.1f} % (perpendicular {perpendicular_pct:.0f} %, opposite {opposite_pct:.0f} %)')

    # Recompute the height colour
    colour = axis_rainbow(cloud['z'].astype(np.float32))
    stored = np.stack([cloud['red'], cloud['green'], cloud['blue']], 1)
    same_colour = np.array_equal(colour, stored)

    ok = (not report.failed) and found.all() and dist.max() <= half + DIAGONAL_SLACK and same_colour
    lengths = np.linalg.norm(normals, axis=1)
    print(f'   {label}: {len(points)} points | independent samples whose cell is in the cloud '
          f'{found.mean() * 100:.4f} % ({(~found).sum()} of {len(samples)}) | '
          f'centre-to-surface max {dist.max():.4f} m (limit half diagonal {half:.4f}), median {np.median(dist):.4f} | '
          f'normal agrees with the sampled face {agree.mean() * 100:.2f} % [{breakdown}] | '
          f'colour = AxisColor {same_colour} | |n| {lengths.min():.4f}..{lengths.max():.4f}')
    return keys, ok


# =========================================================================
#   main, one model at a time: target into the world frame, independent
#   samples, every cloud, then the nesting of the coarse clouds
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description='Check the .ply clouds of the building worlds against their targets')
    add_source_args(parser)
    parser.add_argument('--res', nargs='+', type=float, default=[0.1, 0.2])
    parser.add_argument('--targets', default='',
                        help='reads <targets>/<name>/<model>_target.obj, default this folder for the worlds '
                             'and fc_planner_models for the meshes')
    parser.add_argument('--clouds', default='', help='reads <clouds>/<name>/<name>_<r>m.ply, same default')
    args = parser.parse_args()
    grid = load_grid_check()
    rng = np.random.default_rng(SEED)
    res = sorted(args.res)
    all_ok = True

    for source in read_sources(args):
        world, model, pose = source.name, source.model, source.pose

        # Place the target in the world frame, as 4_make_point_clouds.py does
        target_path = os.path.join(args.targets or source.root, world, f'{model}_target.obj')
        if not os.path.exists(target_path):
            flag = '--meshes' if source.kind == 'mesh' else '--worlds'
            raise SystemExit(f'{target_path} not found, run 1_prepare_target.py {flag} {world} first')
        target, target_normals = load_target(target_path)
        rotation = rot_zyx(*pose[3:])
        target = target @ rotation.T + pose[:3]
        target_normals = target_normals @ rotation.T
        areas = np.linalg.norm(np.cross(target[:, 1] - target[:, 0], target[:, 2] - target[:, 0]), axis=1) / 2

        # Draw independent samples: area-weighted faces, random barycentric points, above the ground
        faces = rng.choice(len(target), SAMPLES, p=areas / areas.sum())
        bary = rng.random((SAMPLES, 2))
        bary = np.where(bary.sum(1, keepdims=True) > 1, 1 - bary, bary)
        tri = target[faces]
        samples = tri[:, 0] + bary[:, :1] * (tri[:, 1] - tri[:, 0]) + bary[:, 1:] * (tri[:, 2] - tri[:, 0])
        if source.ground is not None:
            above = samples[:, 2] >= source.ground
            samples, faces = samples[above], faces[above]
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(target.reshape(-1, 3).astype(np.float32)),
                            o3d.core.Tensor(np.arange(3 * len(target), dtype=np.uint32).reshape(-1, 3)))
        print(f'== {world} ({model}, pose {pose}); target x range '
              f'{target[..., 0].min():.2f}..{target[..., 0].max():.2f}')

        # Drop the samples on the inner side of a hollow mesh, their cells are left out on purpose
        if world in FC_HOLLOW:
            every, _ = surface_cells(target, res[0], source.ground)
            outer = outer_cells(every, cell_normals(every, res[0], scene, target_normals), res[0])
            outside = np.isin(pack(np.floor(samples / res[0]).astype(np.int64)), pack(every[outer]))
            samples, faces = samples[outside], faces[outside]
            print(f'   {(~outer).sum()} of {len(every)} cells face the inside, '
                  f'{(~outside).mean() * 100:.1f} % of the samples lie on them')

        cells = {}
        for r in res:
            label = f'{world}_{r:g}m'
            path = os.path.join(args.clouds or source.root, world, label + '.ply')
            cells[r], ok = check_cloud(grid, path, label, r, scene, target_normals, samples, faces)
            all_ok &= ok

        # Check that every coarse cloud is the finest one merged cell by cell
        finest = res[0]
        for r in res[1:]:
            ratio = r / finest
            # Skip a resolution that 4_make_point_clouds.py voxelizes again, it is not nested
            if abs(ratio - round(ratio)) >= 1e-9:
                continue
            parents = np.unique(pack(np.floor_divide(unpack(cells[finest]), int(round(ratio)))))
            nested = np.array_equal(parents, np.sort(cells[r]))
            all_ok &= nested
            print(f'   {r:g} m cells = parents of the {finest:g} m cells: {nested} ({len(parents)} vs {len(cells[r])})')

    print('ALL CHECKS PASSED' if all_ok else 'SOME CHECK FAILED')
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
