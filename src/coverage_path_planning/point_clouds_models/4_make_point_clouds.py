#!/usr/bin/env python3
# =========================================================================
#   4_make_point_clouds.py, voxelize the coverage target of each building
#   world into point clouds: one point per surface voxel at the cell
#   centre, with the outward normal of the surface
#
#   Pipeline, run in this order, a step reads the file the step before it
#   wrote, a check only prints:
#     prepare_mesh.py           source .glb to models/buildingN/meshes/buildingN.obj,
#                               the render mesh Gazebo loads, one per model in the
#                               PX4 folder models/buildingN/scripts/
#     1_prepare_target.py       buildingN.obj to meshN/buildingN_target.obj, every
#                               visible surface once, outward normals, model frame
#     2_verify_target.py        check the target against buildingN.obj, offline
#     3_verify_lidar.py         check the model pose and the target with the
#                               Gazebo lidar in the running world
#     4_make_point_clouds.py    buildingN_target.obj to meshN/meshN_<r>m.pcd and .ply
#                               (this file)
#     5_verify_point_clouds.py  check the clouds against the target
#   This file reads only the target, so 1_prepare_target.py runs first, and
#   again after a change of buildingN.obj, a missing target stops this file
#   This file only voxelizes and never changes the mesh, so a wrong normal
#   comes from the target, not from here
#
#   FC-Planner meshes (--meshes christ MBS pipe) skip prepare_mesh.py and the
#   world: 1_prepare_target.py reads data/mesh/<name>.obj of FC-Planner, every
#   file lands in fc_planner_models/<name>/, the frame is the file frame of
#   the mesh, the frame of the FC-Planner clouds and launch files, and the
#   ground plane of each model comes from FC_GROUNDS
#
#   What it does per model:
#     frame      place the target with the <include> pose of the world:
#                Gazebo world frame, ENU, metres, take-off at the origin,
#                an FC-Planner mesh keeps its file frame
#     grid       the fixed grid of Layer 2 (scan_voxel_model): origin at
#                the world origin, edge r, index floor(p / r), point at the
#                cell centre i * r + r / 2
#     cells      every cell the surface passes through: a lattice of points
#                on each triangle, then the separating-axis triangle-box test
#                (Akenine-Moller) on the neighbours of every hit cell, so a
#                cell clipped at one corner is kept and a cell that only
#                touches the surface with one face is not
#     ground     cells under the ground or water plane are left out, z = 0
#                for the worlds, FC_GROUNDS for the FC-Planner meshes, a
#                model without ground keeps every cell
#     inside     cells that face the inside of a hollow mesh of FC_HOLLOW
#                are left out, the planner covers the outside only and
#                FC-Planner marks the same space as internal, a gap that is
#                open to the outside keeps its cells
#     nesting    a coarse r that is a whole multiple of the finest r is
#                merged from the finest cells, so the coarse cloud is the
#                fine one merged cell by cell
#     normal     outward normal of the target triangle nearest to the cell
#                centre, not a PCA estimate: PCA has no sign and bends at
#                edges and corners
#     colour     height colour of the RViz AxisColor display, same
#                arithmetic as axisRainbow() in voxmap_node.cpp
#
#   Why voxel cells with normals as the planning input:
#     same grid  Layer 2 maps the scanned surface on these exact cells, so
#                the flight check compares planned and scanned coverage cell
#                by cell, the planner optimizes what is measured
#     size       r sets the number of elements, deterministic and nested,
#                independent of how the modeller split the triangles, which
#                the small, medium and large set cover instances need
#     normal     places a viewpoint at p + d * n, checks the incidence angle
#                and rejects a camera behind the surface
#     not area   a cell clipped at a corner holds little surface, cells are
#                not equal-area units, weight a cell by its area when
#                coverage must be counted in square metres
#
#   Why not the input of SIP or FC-Planner:
#     SIP        every triangle is one element with exactly one viewpoint
#                (dualBarrierSampling in koptplanner plan.cpp), nothing is
#                selected, so it needs a coarse mesh of near-equal triangles
#                sized to its camera, building meshes mix tiny and huge ones
#     FC-Planner reads x y z points without normals, view directions point
#                out from the skeleton (cutting_plane_normals in
#                hcplanner.cpp), its visibility test (insideFOV + raycast)
#                has no incidence angle and no front or back side
#
#   Usage:
#     python3 4_make_point_clouds.py                  # mesh1 mesh2 mesh3, r 0.1 0.2
#     python3 4_make_point_clouds.py --worlds mesh2 --res 0.1
#     python3 4_make_point_clouds.py --meshes christ MBS pipe
#   Output: <out>/meshN/meshN_<r>m.pcd and .ply, same input gives the same bytes,
#     fc_planner_models/<name>/<name>_<r>m.pcd and .ply for an FC-Planner mesh
#     .pcd       binary, x y z rgb normal_x normal_y normal_z curvature
#                (pcl::PointXYZRGBNormal), FC-Planner reads it as pcl::PointXYZ
#     .ply       binary_little_endian, x y z float, red green blue uchar,
#                nx ny nz float
#     dense r    resolution of the Layer 2 lidar map, FC-Planner hcplanner/fullcloud
#     sparse r   FC-Planner rosa_main/pcd, input of the skeleton extraction
# =========================================================================

import os
import re
import math
import time
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import open3d as o3d
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PX4_GZ = '/home/thien/PX4-Autopilot/Tools/simulation/gz'
WORLDS = ('mesh1', 'mesh2', 'mesh3')

# === FC-Planner meshes ===
FC_MESHES = os.path.normpath(os.path.join(HERE, '..', '..', '_fc-planner_', 'FC-Planner', 'src',
                                          'hierarchical_coverage_planner', 'data', 'mesh'))
FC_OUT = os.path.normpath(os.path.join(HERE, '..', 'fc_planner_models'))
FC_GROUNDS = {'christ': -1.2718,        # bottom of the pedestal, the lowest vertex
              'MBS': -13.4546,          # bottom of the podium, the lowest vertex
              'pipe': None}             # free pipe junction, pipe.launch sets zGround false
FC_HOLLOW = ('pipe',)           # hollow meshes with a hole in the wall, only the outside is a target

# === Cell keys ===
KEY_OFFSET = 1 << 20            # shift that makes every cell index non-negative
KEY_BITS = 21                   # bits per axis in the packed int64 key
NEIGHBOURS = np.array([(i, j, k)
                       for i in (-1, 0, 1)
                       for j in (-1, 0, 1)
                       for k in (-1, 0, 1)
                       if (i, j, k) != (0, 0, 0)], np.int64)

# === Voxelization ===
LATTICE_DIV = 4                 # lattice step = r / X inside a triangle, half of it along the edges
MAX_LATTICE = 1_000_000         # split a triangle whose lattice would exceed X points
CHUNK = 2_000_000               # lattice points per chunk
TOUCH_EPS = 1e-9                # shrink of the cell half edge, so touching a face does not count

# === Outer side of a hollow mesh ===
WIDE_CLEARANCE = 3.0            # clearance of a wide space, safe_radius of the planner, metres
MIN_ROOM = 1.0                  # smallest enclosed wide space that counts as an inside, cubic metres
LOOK_AHEAD = 5                  # cells to look along the normal for the first free voxel
SLAB = 60                       # grid layers per block of the distance transform
SLAB_THREADS = 3                # blocks computed at the same time
OUTSIDE, INSIDE = 1, 2          # labels of a free voxel


# =========================================================================
#   Model sources
#
#   - Source is one model to normalize, kind world for a building world of
#     PX4, kind mesh for an FC-Planner mesh: folder and file prefix, model,
#     source mesh, source note, pose, ground plane z (None when the model
#     floats), default output root and the frame text of the cloud header
#   - add_source_args puts the options every step shares on a parser
#   - read_sources turns them into sources, the PX4 worlds when neither
#     --worlds nor --meshes is given, --ground overrides every model
# =========================================================================
Source = collections.namedtuple('Source', 'name model kind mesh note pose ground root frame')


def add_source_args(parser):
    parser.add_argument('--worlds', nargs='+', default=None,
                        help='PX4 worlds meshN, mesh1 mesh2 mesh3 when neither --worlds nor --meshes is given')
    parser.add_argument('--meshes', nargs='+', default=None,
                        help='FC-Planner meshes <mesh-dir>/<name>.obj, for example christ MBS pipe')
    parser.add_argument('--px4', default=PX4_GZ, help='folder with models/ and worlds/')
    parser.add_argument('--mesh-dir', default=FC_MESHES, help='folder of the FC-Planner meshes')
    parser.add_argument('--ground', default='',
                        help='z of the ground plane for every model, none for no ground, '
                             'default 0 for the worlds and FC_GROUNDS for the meshes')


def read_sources(args):
    meshes = args.meshes or []
    worlds = args.worlds or ([] if meshes else list(WORLDS))
    sources = []
    for world in worlds:
        model, pose = include_pose(os.path.join(args.px4, 'worlds', f'{world}.sdf'))
        mesh = os.path.join(args.px4, 'models', model, 'meshes', f'{model}.obj')
        pose_text = ' '.join(f'{v:g}' for v in pose)
        sources.append(Source(world, model, 'world', mesh, f'models/{model}/meshes/{model}.obj', pose, 0.0, HERE,
                              f'the world frame of {world}.sdf (pose {pose_text})'))
    for name in meshes:
        if name not in FC_GROUNDS and not args.ground:
            raise SystemExit(f'no ground known for {name}, pass --ground <z> or --ground none')
        sources.append(Source(name, name, 'mesh', os.path.join(args.mesh_dir, f'{name}.obj'),
                              f'FC-Planner data/mesh/{name}.obj', [0.0] * 6, FC_GROUNDS.get(name), FC_OUT,
                              f'the file frame of FC-Planner data/mesh/{name}.obj'))

    # Apply one ground to every model when --ground is given
    if args.ground:
        ground = None if args.ground == 'none' else float(args.ground)
        sources = [source._replace(ground=ground) for source in sources]
    return sources


# =========================================================================
#   World and target input
#
#   - include_pose reads the model name and the pose of the buildingN
#     include of a world file
#   - load_target reads the triangles and per-face normals of a target OBJ
#   - rot_zyx builds the rotation matrix of an SDF pose (roll, pitch, yaw)
# =========================================================================
def include_pose(world_sdf):
    with open(world_sdf) as fh:
        text = fh.read()
    for block in re.findall(r'<include>(.*?)</include>', text, re.S):
        uri = re.search(r'<uri>\s*model://(building\d+)\s*</uri>', block)
        if uri:
            pose = re.search(r'<pose>([^<]+)</pose>', block)
            values = [float(v) for v in pose.group(1).split()] if pose else [0.0] * 6
            return uri.group(1), values
    raise SystemExit(f'no model://buildingN include in {world_sdf}')


def load_target(obj_path):
    vertices, normals, faces, face_normal_ids = [], [], [], []
    with open(obj_path) as fh:
        for line in fh:
            if line.startswith('v '):
                vertices.append(line.split()[1:4])
            elif line.startswith('vn '):
                normals.append(line.split()[1:4])
            elif line.startswith('f '):
                corners = [item.split('/') for item in line.split()[1:4]]
                faces.append([int(corner[0]) for corner in corners])
                face_normal_ids.append(int(corners[0][-1]))
    triangles = np.array(vertices, float)[np.array(faces) - 1]
    face_normals = np.array(normals, float)[np.array(face_normal_ids) - 1]
    return triangles, face_normals


def rot_zyx(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


# =========================================================================
#   Cell keys
#
#   - pack turns integer cell indices (k, 3) into one int64 key per cell,
#     so sets of cells become sorted integer arrays for np.unique / np.isin
#   - unpack turns keys back into indices
# =========================================================================
def pack(index):
    shifted = index + KEY_OFFSET
    return (shifted[:, 0] << (2 * KEY_BITS)) | (shifted[:, 1] << KEY_BITS) | shifted[:, 2]


def unpack(key):
    mask = (1 << KEY_BITS) - 1
    return np.stack([(key >> (2 * KEY_BITS)) & mask, (key >> KEY_BITS) & mask, key & mask], 1) - KEY_OFFSET


# =========================================================================
#   Exact surface voxelization
#
#   - split_big cuts huge triangles into four until their lattice fits in
#     memory, the surface stays the same
#   - lattice_samples yields points on every triangle: an interior lattice
#     aligned with the longest edge, points along the edges and the vertices
#   - tri_box_overlap is the separating-axis test of a triangle against a
#     cube, row by row
#   - surface_cells returns every cell the surface passes through: cells
#     of the lattice points, plus neighbours the triangle-box test finds,
#     nothing under the ground plane, everything when ground is None
# =========================================================================
def split_big(triangles, step, max_points=MAX_LATTICE):
    done = []
    while len(triangles):
        # Measure the lattice of every triangle: longest edge times height, in steps
        edges = np.stack([triangles[:, 1] - triangles[:, 0],
                          triangles[:, 2] - triangles[:, 1],
                          triangles[:, 0] - triangles[:, 2]], 1)
        longest = np.linalg.norm(edges, axis=2).max(1)
        doubled_area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                               triangles[:, 2] - triangles[:, 0]), axis=1)
        height = doubled_area / longest
        big = np.ceil(longest / step) * np.ceil(height / step) > max_points
        done.append(triangles[~big])
        triangles = triangles[big]
        if len(triangles):
            # Split every big triangle into four at its edge midpoints
            a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            quarters = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
            triangles = np.concatenate([np.stack(quarter, 1) for quarter in quarters])
    return np.concatenate(done)


def lattice_samples(triangles, step, budget=CHUNK):
    # Put the longest edge first, its opposite angle is the largest
    edges = np.stack([triangles[:, 1] - triangles[:, 0],
                      triangles[:, 2] - triangles[:, 1],
                      triangles[:, 0] - triangles[:, 2]], 1)
    first = np.argmax(np.linalg.norm(edges, axis=2), axis=1)
    order = np.stack([first, (first + 1) % 3, (first + 2) % 3], 1)
    ordered = np.take_along_axis(triangles, order[:, :, None], axis=1)
    a, b, c = ordered[:, 0], ordered[:, 1], ordered[:, 2]

    # Build a frame per triangle: u along the longest edge, w across it in the plane
    base = np.linalg.norm(b - a, axis=1)
    u = (b - a) / base[:, None]
    plane_normal = np.cross(b - a, c - a)
    plane_normal /= np.linalg.norm(plane_normal, axis=1, keepdims=True)
    w = np.cross(plane_normal, u)
    height = np.einsum('ij,ij->i', c - a, w)
    apex_u = np.einsum('ij,ij->i', c - a, u)
    cols = np.maximum(np.ceil(base / step), 1).astype(np.int64)
    rows = np.maximum(np.ceil(height / step), 1).astype(np.int64)
    counts = cols * rows

    # Yield the interior lattice in chunks, cell-centred points kept when inside the triangle
    start = 0
    while start < len(triangles):
        stop = start + max(1, int(np.searchsorted(np.cumsum(counts[start:]), budget)))
        n = counts[start:stop]
        tri_id = np.repeat(np.arange(start, stop), n)
        q = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        x = (q // rows[tri_id] + 0.5) * step
        y = (q % rows[tri_id] + 0.5) * step

        # Allow division by zero for needle triangles, their edge points cover them
        with np.errstate(divide='ignore', invalid='ignore'):
            l2 = y / height[tri_id]
            l1 = (x - l2 * apex_u[tri_id]) / base[tri_id]
        inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1)
        tri_id, l1, l2 = tri_id[inside], l1[inside], l2[inside]
        yield a[tri_id] + l1[:, None] * (b[tri_id] - a[tri_id]) + l2[:, None] * (c[tri_id] - a[tri_id]), tri_id
        start = stop

    # Yield points every half step along the three edges, vertices included
    for p0, p1 in ((a, b), (b, c), (c, a)):
        segments = np.maximum(np.ceil(np.linalg.norm(p1 - p0, axis=1) / (step / 2)), 1).astype(np.int64)
        start = 0
        while start < len(triangles):
            stop = start + max(1, int(np.searchsorted(np.cumsum(segments[start:] + 1), budget)))
            n = segments[start:stop] + 1
            tri_id = np.repeat(np.arange(start, stop), n)
            t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / segments[tri_id]
            yield p0[tri_id] + t[:, None] * (p1[tri_id] - p0[tri_id]), tri_id
            start = stop


def tri_box_overlap(a, b, c, centre, half):
    v0, v1, v2 = a - centre, b - centre, c - centre
    overlap = np.ones(len(v0), bool)

    # Test the three cube face normals
    for k in range(3):
        low = np.minimum(np.minimum(v0[:, k], v1[:, k]), v2[:, k])
        high = np.maximum(np.maximum(v0[:, k], v1[:, k]), v2[:, k])
        overlap &= (low <= half) & (high >= -half)

    # Test the triangle plane
    normal = np.cross(v1 - v0, v2 - v0)
    overlap &= np.abs(np.einsum('ij,ij->i', normal, v0)) <= half * np.abs(normal).sum(1)

    # Test the nine axes made of a triangle edge crossed with a cube axis
    zero = np.zeros(len(v0))
    for e in (v1 - v0, v2 - v1, v0 - v2):
        axes = (np.stack([zero, e[:, 2], -e[:, 1]], 1),
                np.stack([-e[:, 2], zero, e[:, 0]], 1),
                np.stack([e[:, 1], -e[:, 0], zero], 1))
        for axis in axes:
            p0 = np.einsum('ij,ij->i', v0, axis)
            p1 = np.einsum('ij,ij->i', v1, axis)
            p2 = np.einsum('ij,ij->i', v2, axis)
            radius = half * np.abs(axis).sum(1)
            overlap &= (np.minimum(np.minimum(p0, p1), p2) <= radius) & (np.maximum(np.maximum(p0, p1), p2) >= -radius)
    return overlap


def surface_cells(triangles, r, ground=0.0):
    triangles = split_big(triangles, r / LATTICE_DIV)
    cell_lo = np.floor(triangles.min(1) / r).astype(np.int64)
    cell_hi = np.floor(triangles.max(1) / r).astype(np.int64)
    lowest_cell = math.floor(ground / r) if ground is not None else cell_lo[:, 2].min()
    lattice_keys, sat_keys = [], []
    for points, tri_id in lattice_samples(triangles, r / LATTICE_DIV):
        # Skip everything under the ground or water plane
        if ground is not None:
            above = points[:, 2] >= ground
            points, tri_id = points[above], tri_id[above]
        keys = pack(np.floor(points / r).astype(np.int64))
        hit = np.unique(keys)
        lattice_keys.append(hit)

        # Collect the neighbours of every (triangle, hit cell) pair that lie in the triangle's box
        pairs = np.unique(np.stack([tri_id, keys], 1), axis=0)
        pair_tri = np.repeat(pairs[:, 0], len(NEIGHBOURS))
        pair_cell = (unpack(pairs[:, 1])[:, None, :] + NEIGHBOURS[None]).reshape(-1, 3)
        in_box = (np.all((pair_cell >= cell_lo[pair_tri]) & (pair_cell <= cell_hi[pair_tri]), axis=1)
                  & (pair_cell[:, 2] >= lowest_cell))
        candidates = np.unique(np.stack([pair_tri[in_box], pack(pair_cell[in_box])], 1), axis=0)
        candidates = candidates[~np.isin(candidates[:, 1], hit)]

        # Keep the neighbours the triangle really crosses
        if len(candidates):
            tri = candidates[:, 0]
            cell = unpack(candidates[:, 1])
            crossed = tri_box_overlap(triangles[tri, 0], triangles[tri, 1], triangles[tri, 2],
                                      cell * r + r / 2.0, r / 2.0 - TOUCH_EPS)
            sat_keys.append(np.unique(candidates[crossed, 1]))
    lattice = np.unique(np.concatenate(lattice_keys))
    every = np.unique(np.concatenate([lattice] + sat_keys))

    # Return the cells and how many of them only the triangle-box test found
    return unpack(every), len(every) - len(lattice)


# =========================================================================
#   cell_normals, unit normal of the target triangle nearest to the centre
#   of every cell
# =========================================================================
def cell_normals(cells, r, scene, face_normals):
    centres = cells * r + r / 2.0
    closest = scene.compute_closest_points(o3d.core.Tensor(centres.astype(np.float32)))
    nearest = face_normals[closest['primitive_ids'].numpy().astype(np.int64)]
    return nearest / np.linalg.norm(nearest, axis=1, keepdims=True)


# =========================================================================
#   Outer side of a hollow mesh
#
#   - free_space_sides labels the free voxels around the cells: the wide
#     spaces, where a camera can stand, are split into the one around the
#     model and the enclosed ones, then both labels grow through the narrow
#     space one voxel layer at a time and meet in the holes of the wall
#   - outer_cells keeps a cell when the first free voxel along its normal
#     belongs to the outside, a cell at an inner corner has no free voxel
#     there and looks at the free neighbours on the side of its normal
#   - A gap that is open to the outside keeps its cells, the inner side of
#     the wall and faces buried under another part do not
# =========================================================================
def free_space_sides(cells, r):
    reach = math.ceil(WIDE_CLEARANCE / r)
    lowest = cells.min(0) - reach - 2
    shape = tuple(cells.max(0) + reach + 3 - lowest)
    occupied = np.zeros(shape, bool)
    occupied[tuple((cells - lowest).T)] = True

    # Find the wide space, block by block with the clearance as overlap
    wide = np.zeros(shape, bool)

    def measure(first):
        last = min(first + SLAB, shape[0])
        start = max(first - reach, 0)
        distance = ndimage.distance_transform_edt(~occupied[start:last + reach])
        wide[first:last] = distance[first - start:last - start] >= WIDE_CLEARANCE / r

    with ThreadPoolExecutor(SLAB_THREADS) as pool:
        list(pool.map(measure, range(0, shape[0], SLAB)))

    # Label the component of the grid corner as outside and every other room as inside
    component, _ = ndimage.label(wide)
    side_of = np.where(np.bincount(component.ravel()) * r ** 3 >= MIN_ROOM, np.uint8(INSIDE), np.uint8(0))
    side_of[component[0, 0, 0]] = OUTSIDE
    side_of[0] = 0
    sides = side_of[component]
    del component, wide

    # Grow both labels through the narrow space, the outside wins a tie
    label = sides.ravel()
    open_voxel = ~occupied.ravel()
    steps = [shape[1] * shape[2], shape[2], 1]
    narrow = np.flatnonzero(open_voxel & (label == 0))
    fronts = {}
    for side in (OUTSIDE, INSIDE):
        touches = np.zeros(len(narrow), bool)
        for step in steps:
            touches |= (label[narrow + step] == side) | (label[narrow - step] == side)
        fronts[side] = narrow[touches]
    while len(fronts[OUTSIDE]) or len(fronts[INSIDE]):
        for side, front in fronts.items():
            front = front[label[front] == 0]
            label[front] = side
            ahead = np.concatenate([front + step for step in steps] + [front - step for step in steps])
            fronts[side] = np.unique(ahead[open_voxel[ahead] & (label[ahead] == 0)])
    return sides, lowest


def outer_cells(cells, normals, r):
    sides, lowest = free_space_sides(cells, r)
    index = cells - lowest

    # Take the label of the first free voxel along the normal, past the cells of the same surface
    facing = np.zeros(len(cells), np.uint8)
    for distance in np.arange(1.0, LOOK_AHEAD + 0.5, 0.5):
        label = sides[tuple(np.floor(index + 0.5 + normals * distance).astype(np.int64).T)]
        first = (facing == 0) & (label > 0)
        facing[first] = label[first]

    # Let a cell at an inner corner ask its neighbours on the side of the normal
    corner = facing == 0
    for offset in NEIGHBOURS:
        in_front = corner & (normals @ offset > 0)
        facing[in_front & (sides[tuple((index + offset).T)] == OUTSIDE)] = OUTSIDE
    return facing == OUTSIDE


# =========================================================================
#   Colour and file output
#
#   - axis_rainbow is the RViz AxisColor rainbow on z over the z range of
#     the cloud, lowest red, highest magenta, float32 like RViz
#   - write_pcd writes a binary PCD readable as pcl::PointXYZRGBNormal
#   - write_ply writes a binary little-endian PLY with colour and normal
# =========================================================================
def _to_byte(channel):
    return np.floor(channel.astype(np.float32) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)


def axis_rainbow(z):
    z = z.astype(np.float32)
    z_min, z_max = z.min(), z.max()
    span = np.float32(max(float(z_max - z_min), 1e-3))
    value = np.clip(np.float32(1.0) - (z - z_min) / span, 0.0, 1.0).astype(np.float32)
    hue = value * np.float32(5.0) + np.float32(1.0)
    sector = np.floor(hue).astype(np.int32)
    frac = hue - sector.astype(np.float32)

    # Mirror the fraction on even sectors, as RViz does
    frac = np.where((sector & 1) == 0, np.float32(1.0) - frac, frac)
    rest = np.float32(1.0) - frac
    cases = [sector <= 1, sector == 2, sector == 3, sector == 4]
    red = np.select(cases, [rest, 0.0, 0.0, rest], 1.0)
    green = np.select(cases, [0.0, rest, 1.0, 1.0], rest)
    blue = np.select(cases, [1.0, 1.0, rest, 0.0], 0.0)
    return np.stack([_to_byte(red), _to_byte(green), _to_byte(blue)], 1)


def write_pcd(path, points, normals, rgb, comment):
    record = np.zeros(len(points), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<u4'),
                                          ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'), ('curvature', '<f4')])
    record['x'], record['y'], record['z'] = points[:, 0], points[:, 1], points[:, 2]

    # Pack colour as PCL does: alpha, red, green, blue in one uint32
    record['rgb'] = ((np.uint32(255) << 24) | (rgb[:, 0].astype(np.uint32) << 16)
                     | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2])
    record['nx'], record['ny'], record['nz'] = normals[:, 0], normals[:, 1], normals[:, 2]
    header = (f'# .PCD v0.7 - Point Cloud Data file format\n# {comment}\nVERSION 0.7\n'
              'FIELDS x y z rgb normal_x normal_y normal_z curvature\nSIZE 4 4 4 4 4 4 4 4\nTYPE F F F F F F F F\n'
              f'COUNT 1 1 1 1 1 1 1 1\nWIDTH {len(points)}\nHEIGHT 1\n'
              f'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA binary\n')
    with open(path, 'wb') as fh:
        fh.write(header.encode('ascii'))
        fh.write(record.tobytes())


def write_ply(path, points, normals, rgb, comment):
    record = np.zeros(len(points), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                                          ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
                                          ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4')])
    record['x'], record['y'], record['z'] = points[:, 0], points[:, 1], points[:, 2]
    record['red'], record['green'], record['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    record['nx'], record['ny'], record['nz'] = normals[:, 0], normals[:, 1], normals[:, 2]
    header = (f'ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex {len(points)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              'property float nx\nproperty float ny\nproperty float nz\nend_header\n')
    with open(path, 'wb') as fh:
        fh.write(header.encode('ascii'))
        fh.write(record.tobytes())


# =========================================================================
#   main, one model at a time: target into the world frame, cells at the
#   finest r, coarser r merged from them, normal and colour, both files
# =========================================================================
def main():
    parser = argparse.ArgumentParser(
        description='Voxelize the coverage targets of the building worlds into .pcd and .ply clouds')
    add_source_args(parser)
    parser.add_argument('--res', nargs='+', type=float, default=[0.1, 0.2])
    parser.add_argument('--targets', default='',
                        help='reads <targets>/<name>/<model>_target.obj written by 1_prepare_target.py, '
                             'default this folder for the worlds and fc_planner_models for the meshes')
    parser.add_argument('--out', default='', help='same default as --targets')
    args = parser.parse_args()
    res = sorted(args.res)
    finest = res[0]

    for source in read_sources(args):
        t0 = time.time()
        world, model, pose = source.name, source.model, source.pose
        out_dir = os.path.join(args.out or source.root, world)

        # Place the target in the world frame of meshN.sdf, an FC-Planner mesh keeps its file frame
        target_path = os.path.join(args.targets or source.root, world, f'{model}_target.obj')
        if not os.path.exists(target_path):
            flag = '--meshes' if source.kind == 'mesh' else '--worlds'
            raise SystemExit(f'{target_path} not found, run 1_prepare_target.py {flag} {world} first')
        triangles, face_normals = load_target(target_path)
        rotation = rot_zyx(*pose[3:])
        triangles = triangles @ rotation.T + pose[:3]
        face_normals = face_normals @ rotation.T

        # Voxelize once at the finest r, build the nearest-triangle lookup for normals
        fine_cells, sat_only = surface_cells(triangles, finest, source.ground)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(triangles.reshape(-1, 3).astype(np.float32)),
                            o3d.core.Tensor(np.arange(3 * len(triangles), dtype=np.uint32).reshape(-1, 3)))
        os.makedirs(out_dir, exist_ok=True)

        # Leave out the cells that face the inside of a hollow mesh
        crossed = len(fine_cells)
        if world in FC_HOLLOW:
            normals = cell_normals(fine_cells, finest, scene, face_normals)
            fine_cells = fine_cells[outer_cells(fine_cells, normals, finest)]

        for r in res:
            # Case A, r is a whole multiple of the finest r: merge parent cells, exact nesting
            ratio = r / finest
            if abs(ratio - round(ratio)) < 1e-9:
                cells = unpack(np.unique(pack(np.floor_divide(fine_cells, int(round(ratio))))))

            # Case B, any other r: voxelize again
            else:
                cells, _ = surface_cells(triangles, r, source.ground)
                if world in FC_HOLLOW:
                    cells = cells[outer_cells(cells, cell_normals(cells, r, scene, face_normals), r)]

            # Put the point at the cell centre, as Layer 2 gridToWorld does
            centres = cells * r + r / 2.0
            normals = cell_normals(cells, r, scene, face_normals)
            rgb = axis_rainbow(centres[:, 2].astype(np.float32))
            name = f'{world}_{r:g}m'
            ground_text = '' if source.kind == 'world' else (
                ', no ground plane' if source.ground is None else f', ground plane z {source.ground:g}')
            comment = (f'{world}: {model}_target.obj in {source.frame}{ground_text}, '
                       f'voxel {r:g} m cell centres, grid origin 0 0 0, normals point out, colour = height')
            write_pcd(os.path.join(out_dir, name + '.pcd'), centres, normals, rgb, comment)
            write_ply(os.path.join(out_dir, name + '.ply'), centres, normals, rgb, comment)
            lo, hi = centres.min(0), centres.max(0)
            print(f'{world}/{name}: {len(centres)} points, bounds {lo.round(2)} .. {hi.round(2)}')
        sat_pct = sat_only / crossed * 100
        print(f'{world}: {model}, {len(triangles)} target faces; '
              f'at {finest:g} m {sat_only} of {crossed} cells ({sat_pct:.1f} %) '
              f'are clipped too thinly for the lattice and come from the triangle-box test; {time.time() - t0:.1f} s')
        if world in FC_HOLLOW:
            inner = crossed - len(fine_cells)
            print(f'{world}: {inner} of {crossed} cells ({inner / crossed * 100:.1f} %) '
                  f'face the inside and are left out')


if __name__ == '__main__':
    main()
