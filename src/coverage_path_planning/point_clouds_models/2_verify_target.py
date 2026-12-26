#!/usr/bin/env python3
# =========================================================================
#   2_verify_target.py, check the coverage target meshN/buildingN_target.obj
#   offline against the Gazebo mesh it was made from
#
#   Pipeline, run in this order, a step reads the file the step before it
#   wrote, a check only prints:
#     prepare_mesh.py           source .glb to models/buildingN/meshes/buildingN.obj
#     1_prepare_target.py       buildingN.obj to meshN/buildingN_target.obj
#     2_verify_target.py        check the target against buildingN.obj, offline
#                               (this file)
#     3_verify_lidar.py         check the model pose and the target with the
#                               Gazebo lidar in the running world
#     4_make_point_clouds.py    buildingN_target.obj to meshN/meshN_<r>m.pcd and .ply
#     5_verify_point_clouds.py  check the clouds against the target
#   Nothing in the pipeline reads the output of this file, 3_verify_lidar.py
#   checks the same target with the Gazebo lidar
#   An FC-Planner mesh (--meshes christ MBS pipe) takes the place of the
#   Gazebo mesh, file frame, ground plane from FC_GROUNDS in
#   4_make_point_clouds.py, a model without ground gets viewpoints under it
#   as well
#
#   Checks per model, model frame, ground plane z = 0 for the worlds:
#     C1   every target face is a face of the Gazebo mesh, no duplicates,
#          stored normal = winding normal, unique surfaces = target + dropped
#     C2   far views: rings around the model and grids above it, rays aimed
#          at the surface, counts the rays on dropped faces and the target
#          hits whose normal faces the camera, then tests every target face
#          seen only from behind
#     C2b  close views: free points near the surface, open to the sky,
#          random directions, same counts
#     C3   camera on the normal: line of sight and clearance of a camera at
#          p + d * n, the same with flipped normals as the control
#     C4   renders: target faces green when the normal faces the camera, red
#          when it faces away, share of red pixels per view
#   The open-sky test repeats the camera-spot rule of 1_prepare_target.py in
#   this file, so the check does not run the code it checks
#
#   Usage:
#     python3 2_verify_target.py                       # mesh1 mesh2 mesh3
#     python3 2_verify_target.py --worlds mesh1 --ring-step 1.5 --azimuths 96
#     python3 2_verify_target.py --renders /tmp/target_renders
#     python3 2_verify_target.py --meshes christ MBS pipe
#   Output: printed checks, PNG views and a contact sheet when --renders is set
# =========================================================================

import os
import argparse
import importlib

import numpy as np
import open3d as o3d
from PIL import Image

SEED = 47

# Import the source helpers of 4_make_point_clouds.py through importlib, the
# import statement does not take a module name that starts with a digit
make_point_clouds = importlib.import_module('4_make_point_clouds')
add_source_args = make_point_clouds.add_source_args
read_sources = make_point_clouds.read_sources

# === Open sky ===
SKY_DIRS = 64                   # directions of the open-sky test of a viewpoint
SKY_MIN_OPEN = 8                # open directions a viewpoint needs
CAMERA_HEIGHT = 0.5             # a ray landing on the ground is open through a spot X metres up
RAY_OFFSET = 1e-3               # ray origins sit X metres off the face
RAY_BATCH = 600000              # rays per raycast call
MIN_COS = 0.1                   # hits flatter than this cosine are grazing
STEEP_COS = 0.5

# === Far views ===
RING_MARGINS = (3, 8, 20)       # ring radius = horizontal half diagonal of the model + X
RING_BOTTOM = 1.0
RING_OVER_TOP = 20              # highest ring X metres over the top
GRID_HEIGHTS = (10, 30)         # grids X metres over the top
GRID_SIDE = 7
MIN_CLEARANCE = 1.0             # viewpoints closer than X metres to the mesh are rejected
EVIDENCE_HITS = 3               # a dropped face hit by at least X rays is clearly visible
HEMI_RAYS = 2048                # rays per side from a face seen only from behind
HEMI_MIN_COS = 0.02

# === Close views ===
CLOSE_COUNT = 4000
CLOSE_TRIES = 4                 # random points tried per close viewpoint
CLOSE_BOX_LOW = [5, 5, 0]       # margin of the try box below the model box
CLOSE_BOX_GROW = [10, 10, 5]    # total growth of the try box
CLOSE_LOWEST = 0.5
CLOSE_MIN_DIST = 1.0            # distance of a close viewpoint to the surface, metres
CLOSE_MAX_DIST = 6.0
CLOSE_RANGE = 25                # hits farther than X metres are ignored
CLOSE_BATCH = 150

# === Camera on the normal ===
NORMAL_SAMPLES = 300000
DISTANCES = (1, 2, 4, 8)
CAMERA_CLEARANCE = 0.5
CAMERA_MIN_Z = 0.3

# === Renders ===
RENDER_WIDTH = 1600
RENDER_HEIGHT = 1000
RENDER_FOV = 0.62               # half width of the image plane at distance one
SIDE_AZIMUTHS = (-135, -45, 45, 135)
SIDE_MARGIN = 12                # side views X metres outside the half diagonal
SIDE_EYE_HEIGHT = 0.55          # eye height as a share of the model height
SIDE_LOOK_HEIGHT = 0.35
TOP_MARGIN = 10
TOP_RISE = 25                   # top view X metres over the top
TOP_LOOK_HEIGHT = 0.2
FRONT_RGB = (40, 170, 70)
BACK_RGB = (225, 40, 40)
GROUND_RGB = (215, 215, 205)
SHEET_TILE = (800, 500)


# =========================================================================
#   Mesh input and ray casting
#
#   - load_obj reads triangles in file order and, when the file has vn
#     lines, the normal of the first corner of every face
#   - surface_keys gives every triangle a key of its sorted vertices at the
#     OBJ precision, a face and its reversed copy share one key
#   - make_scene builds a raycasting scene of the faces (geometry 0) and a
#     large ground quad at the ground z (geometry 1), no quad when the
#     ground is None
# =========================================================================
def load_obj(path):
    vertices, normals, faces, face_normal_ids = [], [], [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('v '):
                vertices.append(line.split()[1:4])
            elif line.startswith('vn '):
                normals.append(line.split()[1:4])
            elif line.startswith('f '):
                corners = [item.split('/') for item in line.split()[1:4]]
                faces.append([int(corner[0]) for corner in corners])
                face_normal_ids.append(int(corners[0][-1]) if corners[0][-1] else 0)
    triangles = np.array(vertices, float)[np.array(faces) - 1]
    if not normals:
        return triangles, None
    return triangles, np.array(normals, float)[np.array(face_normal_ids) - 1]


def surface_keys(triangles):
    return [tuple(sorted(map(tuple, tri))) for tri in np.round(triangles, 4)]


def triangle_areas(triangles):
    return np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) / 2


def make_scene(triangles, ground_z=0.0):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(triangles.reshape(-1, 3).astype(np.float32)),
                        o3d.core.Tensor(np.arange(3 * len(triangles), dtype=np.uint32).reshape(-1, 3)))
    if ground_z is not None:
        ground = np.array([[-1e4, -1e4, ground_z], [1e4, -1e4, ground_z],
                           [1e4, 1e4, ground_z], [-1e4, 1e4, ground_z]], np.float32)
        scene.add_triangles(o3d.core.Tensor(ground), o3d.core.Tensor(np.array([[0, 1, 2], [0, 2, 3]], np.uint32)))
    return scene


def cast(scene, origins, dirs):
    hit = scene.cast_rays(o3d.core.Tensor(np.concatenate([origins, dirs], 1).astype(np.float32)))
    return (hit['t_hit'].numpy(), hit['geometry_ids'].numpy(),
            hit['primitive_ids'].numpy().astype(np.int64), hit['primitive_normals'].numpy())


# =========================================================================
#   TargetCheck, every check of one target against its Gazebo mesh
#
#   - unique holds one copy of every Gazebo surface, a target face is one
#     of them, the others are the dropped faces
#   - ground_z None means the model floats: no ground quad, rings and grids
#     reach under the model, base is the floor of every height rule
#   - one random generator, used in a fixed order, so a run is repeatable
# =========================================================================
class TargetCheck:
    def __init__(self, gazebo_mesh, target, target_normals, seed, ground_z=0.0):
        # === Meshes ===
        self.gazebo_mesh = gazebo_mesh
        self.target = target
        self.target_normals = target_normals
        self.ground_z = ground_z
        first = {}
        for i, key in enumerate(surface_keys(gazebo_mesh)):
            first.setdefault(key, i)
        self.unique = gazebo_mesh[sorted(first.values())]
        self.areas = triangle_areas(self.unique)
        self.scene = make_scene(self.unique, ground_z)

        # === Target lookup ===
        target_ids = {key: i for i, key in enumerate(surface_keys(target))}
        unique_keys = surface_keys(self.unique)
        self.in_target = np.array([key in target_ids for key in unique_keys])
        self.target_id = np.array([target_ids.get(key, -1) for key in unique_keys])

        # === Bounds ===
        self.lo = self.unique.reshape(-1, 3).min(0)
        self.hi = self.unique.reshape(-1, 3).max(0)
        if ground_z is not None:
            self.lo[2] = max(self.lo[2], ground_z)
        self.base = self.lo[2] if ground_z is None else ground_z
        self.centre = (self.lo + self.hi) / 2
        self.top = self.hi[2]
        self.radius = np.linalg.norm((self.hi - self.lo)[:2]) / 2

        # === State ===
        self.rng = np.random.default_rng(seed)
        self.sphere = None
        self.seen_far = None

    # === Helpers ===
    def open_space(self, origins, dirs):
        # Count a ray as open when it escapes, or lands on the ground through a camera spot open to the sky
        t_hit, geometry, _, _ = cast(self.scene, origins, dirs)
        free = np.isinf(t_hit)
        if self.ground_z is None:
            return free
        ground = np.flatnonzero(geometry == 1)
        if len(ground):
            drop = origins[ground, 2] - (self.ground_z + CAMERA_HEIGHT)
            falling = (drop > 0) & (dirs[ground, 2] < 0)
            reach = np.where(falling, drop / np.maximum(-dirs[ground, 2], 1e-9), 0)
            spot = origins[ground] + dirs[ground] * reach[:, None]
            up = np.tile([0, 0, 1.0], (len(ground), 1))
            free[ground] = falling & np.isinf(cast(self.scene, spot, up)[0])
        return free & (origins[:, 2] > self.ground_z)

    def surface_points(self, mask, count):
        # Draw area-weighted random points on the faces in mask
        faces = np.flatnonzero(mask)
        faces = self.rng.choice(faces, count, p=self.areas[faces] / self.areas[faces].sum())
        bary = self.rng.random((count, 2))
        bary = np.where(bary.sum(1, keepdims=True) > 1, 1 - bary, bary)
        tri = self.unique[faces]
        return faces, tri[:, 0] + bary[:, :1] * (tri[:, 1] - tri[:, 0]) + bary[:, 1:] * (tri[:, 2] - tri[:, 0])

    def classify(self, primitive, hit_normals, dirs):
        # Split hits into target faces with a facing flag and dropped faces with their incidence cosine
        on_target = self.in_target[primitive]
        facing = np.zeros(len(primitive), bool)
        stored = self.target_normals[self.target_id[primitive[on_target]]]
        facing[on_target] = (stored * dirs[on_target]).sum(1) < 0
        drop_cos = np.abs((hit_normals[~on_target] * dirs[~on_target]).sum(1)).astype(np.float32)
        return facing, drop_cos

    # === Checks ===
    def structure(self):
        target_keys = surface_keys(self.target)
        gazebo_keys = set(surface_keys(self.gazebo_mesh))
        winding = np.cross(self.target[:, 1] - self.target[:, 0], self.target[:, 2] - self.target[:, 0])
        winding /= np.linalg.norm(winding, axis=1, keepdims=True)
        dropped_pct = self.areas[~self.in_target].sum() / self.areas.sum() * 100
        print(f'C1 Gazebo mesh {len(self.gazebo_mesh)} faces; target {len(self.target)} faces, '
              f'all in the Gazebo mesh {all(key in gazebo_keys for key in target_keys)}, '
              f'duplicates {len(target_keys) - len(set(target_keys))}, '
              f'min dot(vn, winding) {(winding * self.target_normals).sum(1).min():.4f}; '
              f'unique surfaces {len(self.unique)} = target {self.in_target.sum()} + '
              f'dropped {(~self.in_target).sum()} ({dropped_pct:.1f} % of the area)')

    def far_views(self, ring_step, azimuths, rays):
        lo, hi, centre, top = self.lo, self.hi, self.centre, self.top

        # Place rings of viewpoints around the model and grids above it, and below a floating model
        floating = self.ground_z is None
        bottom = lo[2] - RING_OVER_TOP if floating else self.ground_z + RING_BOTTOM
        grid_heights = [top + rise for rise in GRID_HEIGHTS]
        if floating:
            grid_heights += [lo[2] - rise for rise in GRID_HEIGHTS]
        eyes = []
        for margin in RING_MARGINS:
            ring = self.radius + margin
            for z in np.arange(bottom, top + RING_OVER_TOP + 1e-6, ring_step):
                turn = self.rng.uniform(0, 2 * np.pi / azimuths)
                for a in np.linspace(0, 2 * np.pi, azimuths, endpoint=False) + turn:
                    eyes.append([centre[0] + ring * np.cos(a), centre[1] + ring * np.sin(a), z])
        for height in grid_heights:
            for fx in np.linspace(-0.5, 0.5, GRID_SIDE):
                for fy in np.linspace(-0.5, 0.5, GRID_SIDE):
                    eyes.append([centre[0] + fx * (hi[0] - lo[0]), centre[1] + fy * (hi[1] - lo[1]), height])
        eyes = np.array(eyes)

        # Keep viewpoints open to the sky and clear of the mesh
        self.sphere = self.rng.normal(size=(SKY_DIRS, 3))
        self.sphere /= np.linalg.norm(self.sphere, axis=1, keepdims=True)
        open_dirs = self.open_space(np.repeat(eyes, SKY_DIRS, 0), np.tile(self.sphere, (len(eyes), 1)))
        sky = open_dirs.reshape(len(eyes), SKY_DIRS).sum(1) >= SKY_MIN_OPEN
        clear = self.scene.compute_distance(o3d.core.Tensor(eyes.astype(np.float32))).numpy() >= MIN_CLEARANCE
        rejected = (~(sky & clear)).sum()
        eyes = eyes[sky & clear]

        # Aim rays at area-weighted surface points, keep the faces they hit first
        step = max(1, RAY_BATCH // rays)
        hit_faces, hit_facing, hit_drop_cos = [], [], []
        for s0 in range(0, len(eyes), step):
            batch = eyes[s0:s0 + step]
            _, aim = self.surface_points(np.ones(len(self.unique), bool), len(batch) * rays)
            origins = np.repeat(batch, rays, 0)
            dirs = aim - origins
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            t_hit, geometry, primitive, hit_normals = cast(self.scene, origins, dirs)
            on_face = np.isfinite(t_hit) & (geometry == 0)
            facing, drop_cos = self.classify(primitive[on_face], hit_normals[on_face], dirs[on_face])
            hit_faces.append(primitive[on_face].astype(np.int32))
            hit_facing.append(facing)
            hit_drop_cos.append(drop_cos)
        faces = np.concatenate(hit_faces).astype(np.int64)
        facing = np.concatenate(hit_facing)
        drop_cos = np.concatenate(hit_drop_cos)

        # Report rays on dropped faces, split by angle and by evidence
        areas = self.areas
        seen = np.zeros(len(self.unique), bool)
        seen[faces] = True
        dropped = ~self.in_target[faces]
        drop_faces, drop_counts = np.unique(faces[dropped], return_counts=True)
        median_hits = np.median(drop_counts) if len(drop_counts) else 0
        max_hits = drop_counts.max() if len(drop_counts) else 0
        grazing_pct = np.mean(drop_cos < MIN_COS) * 100 if len(drop_cos) else 0
        steep_pct = np.mean(drop_cos > STEEP_COS) * 100 if len(drop_cos) else 0
        print(f'C2 {len(eyes)} outside viewpoints ({rejected} rejected: inside or < 1 m from the mesh), '
              f'{len(faces)} rays hit the structure, {seen.sum()} distinct faces')
        print(f'   rays on dropped faces {dropped.mean() * 100:.4f} % ({len(drop_faces)} faces, '
              f'{areas[drop_faces].sum():.2f} m2, hits per face median {median_hits:.0f}, max {max_hits}); '
              f'of those rays grazing > 84 deg: {grazing_pct:.1f} %, steeper than 60 deg incidence: {steep_pct:.1f} %')
        usable = faces[dropped][drop_cos >= MIN_COS]
        usable_seen = np.zeros(len(self.unique), bool)
        usable_seen[usable] = True
        usable_hits = np.bincount(usable, minlength=len(self.unique))
        pinhole = (usable_hits > 0) & (usable_hits < EVIDENCE_HITS)
        evident = usable_hits >= EVIDENCE_HITS
        print(f'   dropped faces seen at a usable angle (incidence < 84 deg): {usable_seen.sum()} faces, '
              f'{areas[usable_seen].sum():.2f} m2; by 1-2 rays only (pinhole) {areas[pinhole].sum():.2f} m2, '
              f'by >= 3 rays {evident.sum()} faces {areas[evident].sum():.2f} m2')

        # Report the target area seen and which side of every target face was seen
        target_area = areas[self.in_target].sum()
        seen_pct = areas[seen & self.in_target].sum() / target_area * 100
        dropped_seen = areas[seen & ~self.in_target].sum()
        print(f'   target area seen from these viewpoints {seen_pct:.1f} %; '
              f'dropped area seen {dropped_seen:.2f} m2 of {areas[~self.in_target].sum():.0f} m2')
        target_hits = faces[~dropped]
        target_facing = facing[~dropped]
        front = np.bincount(target_hits[target_facing], minlength=len(self.unique)) > 0
        back = np.bincount(target_hits[~target_facing], minlength=len(self.unique)) > 0
        back_only = ~front & back
        print(f'   hits whose normal faces the camera {target_facing.mean() * 100:.3f} %; target faces seen: '
              f'front only {(front & ~back).sum()}, back only {back_only.sum()} ({areas[back_only].sum():.2f} m2), '
              f'both {(front & back).sum()} ({areas[front & back].sum():.2f} m2)')
        self.back_only(np.flatnonzero(back_only))
        self.seen_far = seen

    def back_only(self, faces):
        if not len(faces):
            return

        # Fan rays over both hemispheres of every face seen only from behind
        normals = self.target_normals[self.target_id[faces]]
        centres = self.unique[faces].mean(1)
        i = np.arange(HEMI_RAYS) + 0.5
        cap_z = HEMI_MIN_COS + (1 - HEMI_MIN_COS) * i / HEMI_RAYS
        cap_r = np.sqrt(1 - cap_z * cap_z)
        angle = i * np.pi * (3 - 5 ** 0.5)
        fan = np.stack([cap_r * np.cos(angle), cap_r * np.sin(angle), cap_z], 1)
        t1 = np.cross(normals, np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(normals, t1)
        open_count = []
        for side in (1.0, -1.0):
            dirs = (fan[None, :, :1] * t1[:, None] + fan[None, :, 1:2] * t2[:, None]
                    + fan[None, :, 2:] * (side * normals)[:, None]).reshape(-1, 3)
            origins = np.repeat(centres + side * normals * RAY_OFFSET, HEMI_RAYS, 0)
            open_count.append(self.open_space(origins, dirs).reshape(len(faces), HEMI_RAYS).sum(1))

        # Case A, open on both sides: a thin part, the normal sits on the more open side
        # Case B, open only behind: the stored normal is wrong
        front, behind = open_count
        thin = (front > 0) & (behind > 0)
        front_only = (front > 0) & (behind == 0)
        behind_only = (front == 0) & (behind > 0)
        neither = (front == 0) & (behind == 0)
        print(f'   back-only faces ({self.areas[faces].sum():.2f} m2): open on both sides (thin parts, normal on the '
              f'more open side) {thin.mean() * 100:.0f} %, normal side open only {front_only.mean() * 100:.0f} %, '
              f'open behind only {behind_only.mean() * 100:.0f} % ({self.areas[faces[behind_only]].sum():.3f} m2 = '
              f'really wrong), neither at the centroid {neither.mean() * 100:.0f} %')

    def close_views(self, rays):
        lo, hi = self.lo, self.hi

        # Pick close viewpoints: random points near the surface, open to the sky
        box_low = np.array(CLOSE_BOX_LOW, float)
        box_grow = np.array(CLOSE_BOX_GROW, float)
        if self.ground_z is None:
            # Open the try box under a floating model by the horizontal margin
            box_low[2] = box_low[0]
            box_grow[2] += box_low[0]
        tries = lo - box_low + self.rng.random((CLOSE_COUNT * CLOSE_TRIES, 3)) * (hi - lo + box_grow)
        if self.ground_z is not None:
            tries[:, 2] = np.maximum(tries[:, 2], self.ground_z + CLOSE_LOWEST)
        open_dirs = self.open_space(np.repeat(tries, SKY_DIRS, 0), np.tile(self.sphere, (len(tries), 1)))
        sky = open_dirs.reshape(len(tries), SKY_DIRS).sum(1) >= SKY_MIN_OPEN
        dist = self.scene.compute_distance(o3d.core.Tensor(tries.astype(np.float32))).numpy()
        eyes = tries[sky & (dist >= CLOSE_MIN_DIST) & (dist <= CLOSE_MAX_DIST)][:CLOSE_COUNT]

        # Cast random directions, keep hits within range
        hit_faces, hit_facing, hit_drop_cos = [], [], []
        for s0 in range(0, len(eyes), CLOSE_BATCH):
            origins = np.repeat(eyes[s0:s0 + CLOSE_BATCH], rays, 0)
            dirs = self.rng.normal(size=(len(origins), 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            t_hit, geometry, primitive, hit_normals = cast(self.scene, origins, dirs)
            on_face = np.isfinite(t_hit) & (geometry == 0) & (t_hit < CLOSE_RANGE)
            facing, drop_cos = self.classify(primitive[on_face], hit_normals[on_face], dirs[on_face])
            hit_faces.append(primitive[on_face].astype(np.int32))
            hit_facing.append(facing)
            hit_drop_cos.append(drop_cos)
        faces = np.concatenate(hit_faces).astype(np.int64)
        facing = np.concatenate(hit_facing)
        drop_cos = np.concatenate(hit_drop_cos)

        # Report the same counts as the far views
        areas = self.areas
        dropped = ~self.in_target[faces]
        usable = faces[dropped][drop_cos >= MIN_COS]
        usable_seen = np.zeros(len(self.unique), bool)
        usable_seen[usable] = True
        seen = np.zeros(len(self.unique), bool)
        seen[faces] = True
        evident = np.bincount(usable, minlength=len(self.unique)) >= EVIDENCE_HITS
        target_area = areas[self.in_target].sum()
        print(f'    close views, dropped faces seen at a usable angle by >= 3 rays: {evident.sum()} faces, '
              f'{areas[evident].sum():.2f} m2')
        print(f'C2b {len(eyes)} close viewpoints (1-6 m from the surface, open to the sky), '
              f'{len(faces)} hits within 25 m: '
              f'on dropped faces {dropped.mean() * 100:.4f} % (at a usable angle: {usable_seen.sum()} faces, '
              f'{areas[usable_seen].sum():.2f} m2); normal faces the camera {facing[~dropped].mean() * 100:.3f} %; '
              f'target area seen {areas[seen & self.in_target].sum() / target_area * 100:.1f} %, together with C2 '
              f'{areas[(seen | self.seen_far) & self.in_target].sum() / target_area * 100:.1f} %')

    def normal_cameras(self):
        faces, points = self.surface_points(self.in_target, NORMAL_SAMPLES)
        normals = self.target_normals[self.target_id[faces]]
        print(f'C3 camera on the target normal (area-weighted, {NORMAL_SAMPLES} points): share with line of sight / '
              f'with line of sight + >= 0.5 m clearance + above ground')

        # Put a camera on the normal at every distance, test line of sight, height and clearance
        for label, sign in (('target normals', 1.0), ('flipped (control)', -1.0)):
            t_hit, _, _, _ = cast(self.scene, points + sign * normals * RAY_OFFSET, sign * normals)
            row = []
            for dist in DISTANCES:
                sight = t_hit >= dist
                camera = points + sign * normals * dist
                usable = sight & (camera[:, 2] > self.base + CAMERA_MIN_Z) if self.ground_z is not None else sight
                clear = usable.copy()
                if usable.any():
                    gap = self.scene.compute_distance(o3d.core.Tensor(camera[usable].astype(np.float32))).numpy()
                    clear[usable] = gap >= CAMERA_CLEARANCE
                row.append(f'{dist} m: {sight.mean() * 100:5.1f} / {clear.mean() * 100:5.1f} %')
            print(f'   {label:18s} ' + ',  '.join(row))

    def render(self, scene, eye, look):
        # Build one camera ray per pixel
        forward = look - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        half_height = RENDER_FOV * RENDER_HEIGHT / RENDER_WIDTH
        x, y = np.meshgrid(np.linspace(-RENDER_FOV, RENDER_FOV, RENDER_WIDTH),
                           np.linspace(half_height, -half_height, RENDER_HEIGHT))
        dirs = forward + x[..., None] * right + y[..., None] * up
        dirs = (dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)).reshape(-1, 3)

        # Colour target pixels by the side of the face, shade by the incidence
        t_hit, geometry, primitive, _ = cast(scene, np.broadcast_to(eye, dirs.shape), dirs)
        image = np.full((len(dirs), 3), 255, np.uint8)
        on_target = np.isfinite(t_hit) & (geometry == 0)
        image[np.isfinite(t_hit) & (geometry == 1)] = GROUND_RGB
        facing = (self.target_normals[primitive[on_target]] * dirs[on_target]).sum(1)
        colour = np.where((facing < 0)[:, None], np.array(FRONT_RGB), np.array(BACK_RGB))
        image[on_target] = (colour * (0.35 + 0.65 * np.abs(facing)[:, None])).astype(np.uint8)
        red_pct = (facing >= 0).mean() * 100 if on_target.any() else 0
        return image.reshape(RENDER_HEIGHT, RENDER_WIDTH, 3), red_pct

    def renders(self, out_dir, name):
        scene = make_scene(self.target, self.ground_z)
        centre, top, radius, base = self.centre, self.top, self.radius, self.base

        # Look at the model from four sides and from above, heights as shares of the model height over its base
        views = []
        for azimuth in SIDE_AZIMUTHS:
            a = np.radians(azimuth)
            eye = centre + np.array([np.cos(a), np.sin(a), 0]) * (radius + SIDE_MARGIN)
            eye[2] = base + (top - base) * SIDE_EYE_HEIGHT
            views.append((eye, centre + [0, 0, base + (top - base) * SIDE_LOOK_HEIGHT - centre[2]]))
        views.append((centre + np.array([-0.6, -0.8, 0]) * (radius + TOP_MARGIN) + [0, 0, top + TOP_RISE],
                      centre + [0, 0, base + (top - base) * TOP_LOOK_HEIGHT - centre[2]]))
        red, images = [], []
        for eye, look in views:
            image, red_pct = self.render(scene, eye, look)
            red.append(red_pct)
            images.append(image)
        print('C4 renders: share of visible target pixels whose normal faces away (red):',
              ', '.join(f'{r:.2f} %' for r in red))

        # Save the views and a contact sheet when a folder is given
        if not out_dir:
            return
        os.makedirs(out_dir, exist_ok=True)
        sheet = Image.new('RGB', (2 * SHEET_TILE[0], 3 * SHEET_TILE[1]), 'white')
        for k, image in enumerate(images):
            Image.fromarray(image).save(os.path.join(out_dir, f'{name}_view{k}.png'))
            tile = Image.fromarray(image).resize(SHEET_TILE)
            sheet.paste(tile, ((k % 2) * SHEET_TILE[0], (k // 2) * SHEET_TILE[1]))
        sheet.save(os.path.join(out_dir, f'{name}_sheet.png'))


# =========================================================================
#   main, one model at a time: Gazebo or FC-Planner mesh and target in the
#   model frame, then every check in order
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description='Check the coverage targets offline against their Gazebo meshes')
    add_source_args(parser)
    parser.add_argument('--targets', default='',
                        help='reads <targets>/<name>/<model>_target.obj, default this folder for the worlds '
                             'and fc_planner_models for the meshes')
    parser.add_argument('--ring-step', type=float, default=2.5, help='metres between ring heights')
    parser.add_argument('--azimuths', type=int, default=72, help='viewpoints per ring')
    parser.add_argument('--rays', type=int, default=4000, help='rays per viewpoint')
    parser.add_argument('--renders', default='', help='folder for the PNG views, none when empty')
    args = parser.parse_args()

    for source in read_sources(args):
        world, model = source.name, source.model
        target_path = os.path.join(args.targets or source.root, world, f'{model}_target.obj')
        if not os.path.exists(target_path):
            flag = '--meshes' if source.kind == 'mesh' else '--worlds'
            raise SystemExit(f'{target_path} not found, run 1_prepare_target.py {flag} {world} first')
        gazebo_mesh, _ = load_obj(source.mesh)
        target, target_normals = load_obj(target_path)
        check = TargetCheck(gazebo_mesh, target, target_normals, SEED, source.ground)
        print(f'== {model}')
        check.structure()
        check.far_views(args.ring_step, args.azimuths, args.rays)
        check.close_views(args.rays)
        check.normal_cameras()
        check.renders(args.renders, model)


if __name__ == '__main__':
    main()
