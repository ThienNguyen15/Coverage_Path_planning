#!/usr/bin/env python3
# =========================================================================
#   1_prepare_target.py, turn the Gazebo mesh of a building into the coverage
#   target: every surface a camera can see, stored once, normal pointing
#   to the side it is seen from
#
#   Pipeline, run in this order, a step reads the file the step before it
#   wrote, a check only prints:
#     prepare_mesh.py           source .glb to models/buildingN/meshes/buildingN.obj,
#                               the render mesh Gazebo loads, one per model in the
#                               PX4 folder models/buildingN/scripts/
#     1_prepare_target.py       buildingN.obj to meshN/buildingN_target.obj, the
#                               normalized surface (this file)
#     2_verify_target.py        check the target against buildingN.obj, offline
#     3_verify_lidar.py         check the model pose and the target with the
#                               Gazebo lidar in the running world
#     4_make_point_clouds.py    buildingN_target.obj to meshN/meshN_<r>m.pcd and .ply
#     5_verify_point_clouds.py  check the clouds against the target
#   4_make_point_clouds.py has no input until this file has run, after a
#   change of buildingN.obj run this file again and every step after it
#   FC-Planner meshes (--meshes christ MBS pipe) are read straight from
#   data/mesh/<name>.obj of FC-Planner in their file frame, the target lands
#   in fc_planner_models/<name>/<name>_target.obj, the ground plane of each
#   model comes from FC_GROUNDS in 4_make_point_clouds.py, a model without
#   ground floats, cameras may pass under it
#
#   Why the render mesh cannot be the target:
#     winding      a file stores a triangle as three vertices a, b, c, the
#                  normal is (b - a) x (c - a), nothing forces it to point out
#     two-sided    viewers draw two-sided materials from both sides, so a
#                  reversed triangle looks right and nobody fixes it
#     back copies  Gazebo draws front faces only, so prepare_mesh.py adds a
#                  reversed copy of every face of a two-sided material, every
#                  such surface then has two opposite normals
#     hidden       floor slabs, caps under the next tier, bottoms on the
#                  ground and parts under water are never seen by any camera
#     thin parts   leaves, fins and railings are seen from both sides
#
#   Why the planner needs the target:
#     - a viewpoint at p + d * n lands inside the structure when n points in
#     - the front-side and incidence check rejects every outside camera of a
#       reversed face, so that face is never covered
#     - a hidden face or an inward copy is an element no viewpoint covers, so
#       the set cover "cover every element" has no solution
#
#   How export_target builds it:
#     merge        faces with the same three vertices are one surface
#     ray test     sample points on every face cast rays into both half
#                  spaces, a ray is open when it hits nothing, or when it lands
#                  on the ground after passing a spot above the ground with
#                  open sky where a camera can stand
#     dense pass   faces with no open ray are sampled again, more densely
#     fly-around   cameras on rings around the model, on a grid above it and at
#                  free points near the surface cast rays, a face hit at a usable
#                  angle counts as seen from that side
#     decide       drop the faces seen from neither side, wind every kept face so
#                  its normal points to the side seen from more of its sample
#                  points, ties go to the fly-around, then to the open rays
#     write        OBJ in the frame of the Gazebo mesh, vertices welded, one
#                  normal per face
#     No inside / outside test of a closed mesh (winding number, ray parity) and
#     no "away from the centre" rule: island and school meshes are open, and
#     courtyards, roofs and recesses break any centre rule
#
#   Why not done as SIP or FC-Planner:
#     SIP          takes normals from the vertex order as well, its benchmark
#                  meshes come cleaned and oriented, building meshes do not
#     FC-Planner   uses no surface normal, view directions point out from the
#                  skeleton, so it never asks which side of a face is outside
#
#   Usage:
#     python3 1_prepare_target.py                     # mesh1 mesh2 mesh3
#     python3 1_prepare_target.py --worlds mesh2
#     python3 1_prepare_target.py --meshes christ MBS pipe
#   Output: <out>/<world>/<model>_target.obj, the fixed seed gives the same file
# =========================================================================

import os
import time
import argparse
import importlib

import numpy as np
import open3d as o3d

# Import the source helpers of 4_make_point_clouds.py through importlib, the
# import statement does not take a module name that starts with a digit
make_point_clouds = importlib.import_module('4_make_point_clouds')
add_source_args = make_point_clouds.add_source_args
read_sources = make_point_clouds.read_sources
TITLES = {'building1': 'building1 (Sea Keep island)',
          'building2': 'building2 (school)',
          'building3': 'building3 (Petronas Twin Towers)',
          'christ': 'christ (FC-Planner, Christ the Redeemer)',
          'MBS': 'MBS (FC-Planner, Marina Bay Sands)',
          'pipe': 'pipe (FC-Planner, pipe junction)'}
SEED = 0

# === Ray test from the faces ===
SPACING = 0.1                   # one area sample per X by X metres of face
SAMPLE_CAP = 256                # at most X area samples per face
RAYS = 64                       # rays per sample point and side
DENSE_SPACING = 0.04            # spacing of the dense pass
DENSE_CAP = 1024
DENSE_RAYS = 96
MIN_COS = 0.1                   # rays and hits flatter than this cosine to the face are not used
RAY_OFFSET = 1e-3               # ray origins sit X metres off the face
CAMERA_HEIGHT = 0.5             # a camera spot is X metres above the ground with open sky
RAY_BATCH = 600000              # rays per raycast call

# Barycentric points every face gets: centroid and three points near the corners
FIXED_POINTS = [(1 / 3, 1 / 3), (0.05, 0.05), (0.9, 0.05), (0.05, 0.9)]

# Dense pass: corners, edge middles and centroid
DENSE_FIXED_POINTS = [(0.01, 0.01), (0.98, 0.01), (0.01, 0.98),
                      (0.495, 0.01), (0.495, 0.495), (0.01, 0.495),
                      (1 / 3, 1 / 3)]

# === Fly-around pass ===
RING_MARGINS = (3.0, 10.0)      # ring radius = horizontal half diagonal of the model + X
RING_BOTTOM = 1.0               # lowest ring X metres above the ground
RING_TOP = 15.0                 # highest ring below X metres over the top
RING_STEP = 2.0                 # metres between ring heights
RING_AZIMUTHS = 72
GRID_SIDE = 5                   # X by X cameras above the model
GRID_HEIGHT = 10.0              # metres above the top
FREE_TRIES = 80000              # random points tried as free cameras
FREE_BOX_LOW = [5, 5, 0]        # margin of the try box below the model box
FREE_BOX_GROW = [10, 10, 5]     # total growth of the try box
FREE_MIN_DIST = 1.0             # free camera distance to the nearest surface, metres
FREE_MAX_DIST = 8.0
FREE_DIRS = 64                  # directions of the open-space test
FREE_MIN_OPEN = 8               # open directions a free camera needs
FREE_CAP = 24000
EYE_RAYS = 3000                 # rays per fly-around camera
EYE_BATCH = 200                 # cameras per raycast call


# =========================================================================
#   Mesh input
#
#   - read_obj_triangles reads v and f lines of an OBJ into triangles in
#     file order, polygons are fanned
#   - merge_faces keeps one copy of every vertex set, in source winding, and
#     drops zero-area faces
# =========================================================================
def read_obj_triangles(path):
    vertices, faces = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('v '):
                vertices.append(line.split()[1:4])
            elif line.startswith('f '):
                # Convert 1-based and negative OBJ indices to 0-based
                ids = [int(item.split('/')[0]) for item in line.split()[1:]]
                ids = [i - 1 if i > 0 else len(vertices) + i for i in ids]
                faces.extend((ids[0], ids[k], ids[k + 1]) for k in range(1, len(ids) - 1))
    return np.array(vertices, float)[np.array(faces, np.int64)]


def merge_faces(triangles):
    # Round to the OBJ precision, keep the first face of every vertex set
    rounded = np.round(np.asarray(triangles, float), 4)
    first = {}
    for i, tri in enumerate(rounded):
        first.setdefault(tuple(sorted(map(tuple, tri))), i)
    faces = rounded[sorted(first.values())]

    # Drop zero-area faces, unit normals from the source winding
    cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    areas = np.linalg.norm(cross, axis=1) / 2
    keep = areas > 0
    return faces[keep], cross[keep] / (2 * areas[keep, None]), areas[keep]


# =========================================================================
#   VisibilityTest, which side of every face a camera can see
#
#   - holds the faces, their source normals and areas, a raycasting scene
#     of the faces (geometry 0) plus a large ground quad (geometry 1)
#   - ground_z None means the model floats: no ground quad, no height
#     limit, every ray that escapes is open
#   - side 0 is the side of the source normal, side 1 the reversed side
#   - one random generator, used in a fixed order, so a run is repeatable
# =========================================================================
class VisibilityTest:
    def __init__(self, faces, normals, areas, ground_z):
        # === Faces ===
        self.faces = faces
        self.normals = normals
        self.areas = areas
        self.ground_z = ground_z

        # === Scene ===
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(faces.reshape(-1, 3).astype(np.float32)),
                                 o3d.core.Tensor(np.arange(3 * len(faces), dtype=np.uint32).reshape(-1, 3)))
        if ground_z is not None:
            quad = np.array([[-1e4, -1e4, ground_z], [1e4, -1e4, ground_z],
                             [1e4, 1e4, ground_z], [-1e4, 1e4, ground_z]], np.float32)
            self.scene.add_triangles(o3d.core.Tensor(quad),
                                     o3d.core.Tensor(np.array([[0, 1, 2], [0, 2, 3]], np.uint32)))

        # === State ===
        self.rng = np.random.default_rng(SEED)

    # === Sampling ===
    def sample_points(self, face_ids, spacing, cap, fixed):
        # Give each face one point per spacing squared of area, capped, plus the fixed points
        counts = np.clip(np.ceil(self.areas[face_ids] / spacing ** 2).astype(int), 0, cap) + len(fixed)
        owner = np.repeat(face_ids, counts)
        bary = self.rng.random((len(owner), 2))
        bary = np.where(bary.sum(1, keepdims=True) > 1, 1 - bary, bary)

        # Put the fixed barycentric points first in every face's block
        start = np.cumsum(counts) - counts
        for j, point in enumerate(fixed):
            bary[start + j] = point
        tri = self.faces[owner]
        return owner, tri[:, 0] + bary[:, :1] * (tri[:, 1] - tri[:, 0]) + bary[:, 1:] * (tri[:, 2] - tri[:, 0])

    # === Ray tests ===
    def cast(self, origins, dirs):
        hit = self.scene.cast_rays(o3d.core.Tensor(np.concatenate([origins, dirs], 1).astype(np.float32)))
        return hit['t_hit'].numpy(), hit['geometry_ids'].numpy(), hit['primitive_ids'].numpy()

    def camera_spot(self, origins, dirs):
        # Find the point camera height above the ground on each falling ray
        drop = origins[:, 2] - (self.ground_z + CAMERA_HEIGHT)
        falling = (drop > 0) & (dirs[:, 2] < 0)
        spot = origins + dirs * np.where(falling, drop / np.maximum(-dirs[:, 2], 1e-9), 0)[:, None]

        # Accept the spot when a vertical ray from it reaches the sky
        up = np.concatenate([spot, np.tile([0, 0, 1.0], (len(spot), 1))], 1).astype(np.float32)
        return falling & np.isinf(self.scene.cast_rays(o3d.core.Tensor(up))['t_hit'].numpy())

    def open_rays(self, owner, points, ray_count):
        # Spread ray_count directions evenly over the cap cos >= MIN_COS (golden angle spiral)
        i = np.arange(ray_count) + 0.5
        cap_z = MIN_COS + (1 - MIN_COS) * i / ray_count
        cap_r = np.sqrt(1 - cap_z * cap_z)
        angle = i * np.pi * (3 - 5 ** 0.5)
        cap_dirs = np.stack([cap_r * np.cos(angle), cap_r * np.sin(angle), cap_z], 1)
        open_count = np.zeros((len(owner), 2), int)
        step = max(1, RAY_BATCH // ray_count)

        for s0 in range(0, len(owner), step):
            normal = self.normals[owner[s0:s0 + step]]
            origin_on_face = points[s0:s0 + step]

            # Build a tangent frame per point, turned by a random angle so the spirals differ
            seed_axis = np.where(np.abs(normal[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
            t1 = np.cross(normal, seed_axis)
            t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
            t2 = np.cross(normal, t1)
            turn = self.rng.uniform(0, 2 * np.pi, (len(normal), 1))
            t1, t2 = np.cos(turn) * t1 + np.sin(turn) * t2, np.cos(turn) * t2 - np.sin(turn) * t1

            # Cast the same fan on the source side (column 0) and the reversed side (column 1)
            for col, side in ((0, 1.0), (1, -1.0)):
                dirs = (cap_dirs[None, :, :1] * t1[:, None] + cap_dirs[None, :, 1:2] * t2[:, None]
                        + cap_dirs[None, :, 2:] * (side * normal)[:, None])
                origins = origin_on_face + side * normal * RAY_OFFSET
                rays = np.concatenate([np.broadcast_to(origins[:, None], dirs.shape), dirs], -1)
                rays = rays.reshape(-1, 6).astype(np.float32)
                hit = self.scene.cast_rays(o3d.core.Tensor(rays))
                free = np.isinf(hit['t_hit'].numpy())

                # Count a ground landing as open only through a camera spot
                ground = np.flatnonzero(hit['geometry_ids'].numpy() == 1)
                if len(ground):
                    free[ground] = self.camera_spot(rays[ground, :3].astype(float), rays[ground, 3:].astype(float))
                above = origins[:, 2:3] > self.ground_z if self.ground_z is not None else True
                open_count[s0:s0 + len(normal), col] = (free.reshape(len(normal), ray_count) & above).sum(1)
        return open_count

    def open_space(self, origins, dirs):
        # Apply the same open test from a free point in space
        t_hit, geometry, _ = self.cast(origins, dirs)
        free = np.isinf(t_hit)
        if self.ground_z is None:
            return free
        ground = np.flatnonzero(geometry == 1)
        if len(ground):
            free[ground] = self.camera_spot(origins[ground], dirs[ground])
        return free & (origins[:, 2] > self.ground_z)

    # === Fly-around ===
    def fly_around(self):
        faces, areas, ground_z = self.faces, self.areas, self.ground_z
        floating = ground_z is None
        lo = faces.reshape(-1, 3).min(0)
        hi = faces.reshape(-1, 3).max(0)
        if not floating:
            lo[2] = max(lo[2], ground_z)
        centre = (lo + hi) / 2
        top = hi[2]
        radius = np.linalg.norm((hi - lo)[:2]) / 2

        # Place ring cameras around the model and a grid of cameras above it, and below a floating model
        bottom = lo[2] - RING_TOP if floating else ground_z + RING_BOTTOM
        grid_heights = (top + GRID_HEIGHT, lo[2] - GRID_HEIGHT) if floating else (top + GRID_HEIGHT,)
        rings = [[centre[0] + rr * np.cos(a), centre[1] + rr * np.sin(a), z]
                 for rr in (radius + RING_MARGINS[0], radius + RING_MARGINS[1])
                 for z in np.arange(bottom, top + RING_TOP, RING_STEP)
                 for a in np.linspace(0, 2 * np.pi, RING_AZIMUTHS, endpoint=False)]
        rings += [[centre[0] + fx * (hi[0] - lo[0]), centre[1] + fy * (hi[1] - lo[1]), height]
                  for height in grid_heights
                  for fx in np.linspace(-0.5, 0.5, GRID_SIDE)
                  for fy in np.linspace(-0.5, 0.5, GRID_SIDE)]
        rings = np.array(rings)

        # Pick free cameras: random points at a usable distance from the surface, open to the sky
        sphere = self.rng.normal(size=(FREE_DIRS, 3))
        sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
        box_low = np.array(FREE_BOX_LOW, float)
        box_grow = np.array(FREE_BOX_GROW, float)
        if floating:
            # Open the try box under a floating model by the horizontal margin
            box_low[2] = box_low[0]
            box_grow[2] += box_low[0]
        tries = lo - box_low + self.rng.random((FREE_TRIES, 3)) * (hi - lo + box_grow)
        if not floating:
            tries[:, 2] = np.maximum(tries[:, 2], ground_z + CAMERA_HEIGHT)
        dist = self.scene.compute_distance(o3d.core.Tensor(tries.astype(np.float32))).numpy()
        tries = tries[(dist >= FREE_MIN_DIST) & (dist <= FREE_MAX_DIST)]
        open_dirs = self.open_space(np.repeat(tries, FREE_DIRS, 0), np.tile(sphere, (len(tries), 1)))
        free_eyes = tries[open_dirs.reshape(len(tries), FREE_DIRS).sum(1) >= FREE_MIN_OPEN][:FREE_CAP]

        # Cast rays from every camera, count usable hits per face and side
        hits = np.zeros((len(faces), 2), int)
        for eyes, aim_at_surface in ((rings, True), (free_eyes, False)):
            for s0 in range(0, len(eyes), EYE_BATCH):
                origins = np.repeat(eyes[s0:s0 + EYE_BATCH], EYE_RAYS, 0)

                # Case A, ring and grid cameras aim at area-weighted random surface points
                if aim_at_surface:
                    target = self.rng.choice(len(faces), len(origins), p=areas / areas.sum())
                    bary = self.rng.random((len(origins), 2))
                    bary = np.where(bary.sum(1, keepdims=True) > 1, 1 - bary, bary)
                    tri = faces[target]
                    on_surface = (tri[:, 0] + bary[:, :1] * (tri[:, 1] - tri[:, 0])
                                  + bary[:, 1:] * (tri[:, 2] - tri[:, 0]))
                    dirs = on_surface - origins

                # Case B, free cameras look in random directions
                else:
                    dirs = self.rng.normal(size=origins.shape)
                dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                t_hit, geometry, primitive = self.cast(origins, dirs)
                on_face = np.isfinite(t_hit) & (geometry == 0)
                face_id = primitive.astype(np.int64)[on_face]
                cos = (self.normals[face_id] * dirs[on_face]).sum(1)
                usable = np.abs(cos) >= MIN_COS
                np.add.at(hits, (face_id[usable], (cos[usable] > 0).astype(int)), 1)
        return hits, len(rings) + len(free_eyes)


# =========================================================================
#   export_target, merge, test, decide and write one target OBJ
#
#   - triangles: (n, 3, 3) in the model frame, back copies allowed
#   - a face is kept when a ray from it is open on some side, or when the
#     fly-around saw it, the others cannot be seen and have no outside
#   - the kept face is wound towards the side seen from more of its sample
#     points (the visible share of its area), ties go to the fly-around hits,
#     then to the open rays, a face only the fly-around saw takes its side
#   - returns the per-face arrays for inspection and plots
# =========================================================================
def _back_wins(score, tie_break):
    # Choose the reversed side when it scores more, use tie_break on equal scores
    return (score[:, 1] > score[:, 0]) | ((score[:, 1] == score[:, 0]) & tie_break)


def export_target(triangles, path, title, ground_z=0.0, source=''):
    faces, normals, areas = merge_faces(triangles)
    test = VisibilityTest(faces, normals, areas, ground_z)

    # Run the ray test on every face: open rays and sample points that see out, per side
    open_rays = np.zeros((len(faces), 2), int)
    open_points = np.zeros((len(faces), 2), int)
    owner, points = test.sample_points(np.arange(len(faces)), SPACING, SAMPLE_CAP, FIXED_POINTS)
    counts = test.open_rays(owner, points, RAYS)
    np.add.at(open_rays, owner, counts)
    np.add.at(open_points, owner, (counts > 0).astype(int))
    n_samples = len(owner)

    # Run the dense pass on faces without any open ray
    unseen = np.flatnonzero(open_rays.sum(1) == 0)
    owner, points = test.sample_points(unseen, DENSE_SPACING, DENSE_CAP, DENSE_FIXED_POINTS)
    counts = test.open_rays(owner, points, DENSE_RAYS)
    np.add.at(open_rays, owner, counts)
    np.add.at(open_points, owner, (counts > 0).astype(int))
    n_dense = len(owner)

    # Run the fly-around pass
    seen_hits, n_eyes = test.fly_around()

    # Decide keep, side and thin parts
    rescued = (open_rays.sum(1) == 0) & (seen_hits.sum(1) > 0)
    keep = (open_rays.sum(1) > 0) | rescued
    flip = np.where(open_rays.sum(1) > 0,
                    _back_wins(open_points, _back_wins(seen_hits, open_rays[:, 1] > open_rays[:, 0])),
                    seen_hits[:, 1] > seen_hits[:, 0])
    both = (open_rays > 0).all(1) | ((open_rays.sum(1) == 0) & (seen_hits > 0).all(1))

    # Wind the kept faces, weld vertices at the OBJ precision
    out_tri = faces.copy()
    out_tri[flip] = out_tri[flip][:, ::-1]
    out_tri = out_tri[keep]
    out_normals = np.where(flip[:, None], -normals, normals)[keep]
    welded, inverse = np.unique(out_tri.reshape(-1, 3), axis=0, return_inverse=True)
    face_vertex = inverse.reshape(-1, 3) + 1
    lo, hi = out_tri.reshape(-1, 3).min(0), out_tri.reshape(-1, 3).max(0)
    kept_both = (both & keep).sum()

    with open(path, 'w') as fh:
        fh.write(f'# {title}: coverage target, from point_clouds_models/1_prepare_target.py ({source}). '
                 f'Same frame as the source mesh (Z up, metres).\n'
                 f'# outer surface only, each surface once, normals point out; '
                 f'{keep.sum()} faces, {keep.sum() - kept_both} seen from one side,\n'
                 f'# {kept_both} thin parts seen from both sides (normal to the more open side), '
                 f'{flip[keep].sum()} flipped vs the source winding;\n'
                 f'# dropped {(~keep).sum()} faces nobody can see '
                 f'({areas[~keep].sum():.1f} of {areas.sum():.1f} m2). area {areas[keep].sum():.1f} m2,\n'
                 f'# bounds {lo.round(3).tolist()} .. {hi.round(3).tolist()}\n'
                 f'# visibility test: {n_samples} sample points x {RAYS} rays per side, '
                 f'dense pass {n_dense} points x {DENSE_RAYS} rays,\n'
                 f'# fly-around pass {n_eyes} viewpoints x {EYE_RAYS} rays '
                 f'({rescued.sum()} faces kept that only it saw)\n')
        fh.writelines('v %.4f %.4f %.4f\n' % tuple(p) for p in welded)
        fh.writelines('vn %.4f %.4f %.4f\n' % tuple(v) for v in out_normals)
        fh.writelines('f %d//%d %d//%d %d//%d\n' % (a, i + 1, b, i + 1, c, i + 1)
                      for i, (a, b, c) in enumerate(face_vertex))
    dropped_pct = areas[~keep].sum() / areas.sum() * 100
    print(f'{os.path.basename(path)}: {keep.sum()} faces '
          f'({kept_both} seen from both sides, {flip[keep].sum()} flipped), '
          f'{len(welded)} vertices, area {areas[keep].sum():.0f} m2; '
          f'dropped {(~keep).sum()} unseen faces = {dropped_pct:.1f} % of the area; '
          f'{n_samples} + {n_dense} sample points, {n_eyes} viewpoints rescued {rescued.sum()} faces '
          f'({areas[rescued].sum():.1f} m2)')
    return dict(U=faces, n=normals, area=areas, Ef=open_rays, Pf=open_points, Vf=seen_hits,
                keep=keep, flip=flip, both=both, rescued=rescued)


# =========================================================================
#   main, one model at a time: read the Gazebo mesh of the world or the
#   FC-Planner mesh, write <out>/<name>/<model>_target.obj
# =========================================================================
def main():
    parser = argparse.ArgumentParser(
        description='Turn the Gazebo mesh of each building world into its coverage target OBJ')
    add_source_args(parser)
    parser.add_argument('--out', default='',
                        help='writes <out>/<name>/<model>_target.obj, default this folder for the worlds '
                             'and fc_planner_models for the meshes')
    args = parser.parse_args()

    for source in read_sources(args):
        t0 = time.time()
        world, model = source.name, source.model
        triangles = read_obj_triangles(source.mesh)
        os.makedirs(os.path.join(args.out or source.root, world), exist_ok=True)
        target_path = os.path.join(args.out or source.root, world, f'{model}_target.obj')
        source_note = f'input {source.note}, {len(triangles)} faces'
        if source.kind == 'mesh':
            source_note += ', no ground plane' if source.ground is None else f', ground plane z {source.ground:g}'
        export_target(triangles, target_path, TITLES.get(model, model), ground_z=source.ground, source=source_note)
        print(f'{world}: {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
