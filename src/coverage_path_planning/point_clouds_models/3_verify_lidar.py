#!/usr/bin/env python3
# =========================================================================
#   3_verify_lidar.py, check the model pose and the coverage target of one
#   building world with the simulated lidar of the running world
#
#   Pipeline, run in this order, a step reads the file the step before it
#   wrote, a check only prints:
#     prepare_mesh.py           source .glb to models/buildingN/meshes/buildingN.obj
#     1_prepare_target.py       buildingN.obj to meshN/buildingN_target.obj
#     2_verify_target.py        check the target against buildingN.obj, offline
#     3_verify_lidar.py         check the model pose and the target with the
#                               Gazebo lidar in the running world (this file)
#     4_make_point_clouds.py    buildingN_target.obj to meshN/meshN_<r>m.pcd and .ply
#     5_verify_point_clouds.py  check the clouds against the target
#   4_make_point_clouds.py places the target with the <include> pose of
#   meshN.sdf, this file checks that Gazebo shows buildingN.obj at that pose
#   before the clouds are made, a missing target stops this file
#
#   What it does:
#     pose     reads the model pose from the running world and prints it next
#              to the <include> pose
#     sites    lidar sites in front of the surface from several directions at
#              several heights, one above the top, and free points near the
#              surface that are open to the sky
#     capture  spawns a static full-circle gpu_lidar model at each site,
#              skips its first point cloud, keeps the next, removes the model
#     filter   keeps the returns in range, above the ground and the water and
#              near a face of buildingN.obj
#     nearest  a return lies on a face when it is within the tolerance, which
#              grows with the range like the rendered depth error, a return
#              off both the target and the dropped faces lies on no face of
#              buildingN.obj at the <include> pose
#     re-cast  casts the ray from the sensor to the return again on
#              buildingN.obj, a ray that ends at the measured range names the
#              exact face the lidar hit and the side it hit
#
#   Usage:
#     source <px4>/build/px4_sitl_default/rootfs/gz_env.sh
#     GZ_PARTITION=verify gz sim -s -r $PX4_GZ_WORLDS/mesh2.sdf &
#     GZ_PARTITION=verify python3 3_verify_lidar.py --world mesh2
#   A running PX4 simulation of the world works too, with its GZ_PARTITION
#   Output: printed checks, the spawned lidar models are removed again
# =========================================================================

import os
import sys
import math
import time
import argparse
import importlib
import threading

import numpy as np
import open3d as o3d
from gz.transport13 import Node
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.world_stats_pb2 import WorldStatistics
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.pointcloud_packed_pb2 import PointCloudPacked

HERE = os.path.dirname(os.path.abspath(__file__))
PX4_GZ = '/home/thien/PX4-Autopilot/Tools/simulation/gz'
SEED = 3

# Import the helpers of 4_make_point_clouds.py through importlib, the import
# statement does not take a module name that starts with a digit
make_point_clouds = importlib.import_module('4_make_point_clouds')
rot_zyx = make_point_clouds.rot_zyx
include_pose = make_point_clouds.include_pose

# === Lidar ===
LIDAR_H_SAMPLES = 900
LIDAR_V_SAMPLES = 181
LIDAR_H_HALF_ANGLE = 3.14159    # radians left and right of the front
LIDAR_V_HALF_ANGLE = 1.45       # radians above and below the horizon
LIDAR_MIN_RANGE = 0.2
LIDAR_MAX_RANGE = 100
LIDAR_RATE = 5                  # point clouds per second
CAPTURE_TIMEOUT = 30            # seconds to wait for one point cloud
SERVICE_TIMEOUT = 10000         # milliseconds per create or remove request
SETTLE_TIME = 3                 # seconds of pose and stats messages before the pose check

# === Returns ===
RETURN_MIN_RANGE = 0.25
RETURN_MAX_RANGE = 40
RETURN_MIN_Z = 0.3              # returns at or below X metres are ground, water or seabed
MODEL_DIST = 1.0                # returns farther than X metres from every face are not on the model
TOL_MIN = 0.05                  # on-face tolerance, metres
TOL_PER_METRE = 0.004           # tolerance growth per metre of range
MIN_COS = 0.1                   # usable incidence cosine of a view of a dropped face
INSPECTION_COS = 0.26           # incidence cosine of an inspection angle
EVIDENCE_RETURNS = 3            # a dropped face hit by at least X returns is clearly visible

# === Sites ===
SITE_STANDOFF = 12              # front sites X metres in front of the surface
SITE_HEIGHTS = (0.3, 0.65)      # front site heights as shares of the model height
SITE_AZIMUTHS = np.arange(0, 360, 45) + 10
SITE_FAR = 300                  # front sites search inward from X metres
ABOVE_RISE = 15                 # top site X metres over the top
CLOSE_SITES = 6
CLOSE_TRIES = 20000
CLOSE_BOX_LOW = [3, 3, 0]       # margin of the try box below the model box
CLOSE_BOX_GROW = [6, 6, 3]      # total growth of the try box
CLOSE_LOWEST = 1.0
CLOSE_MIN_DIST = 2              # distance of a close site to the mesh and the ground, metres
CLOSE_MAX_DIST = 5
SKY_DIRS = 64
SKY_MIN_OPEN = 16               # directions out of SKY_DIRS that must escape


# =========================================================================
#   Mesh input, ray casting and point cloud parsing
#
#   - load_obj reads triangles in file order and, when the file has vn
#     lines, the normal of the first corner of every face
#   - surface_keys gives every triangle a key of its sorted vertices at the
#     OBJ precision, a face and its reversed copy share one key
#   - make_scene builds a raycasting scene of the faces, with a large
#     ground quad at z = 0 when ground is set
#   - lidar_sdf is the static model that carries one gpu_lidar
#   - cloud_points reads x y z of a PointCloudPacked in the sensor frame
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


def make_scene(triangles, ground=False):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(triangles.reshape(-1, 3).astype(np.float32)),
                        o3d.core.Tensor(np.arange(3 * len(triangles), dtype=np.uint32).reshape(-1, 3)))
    if ground:
        quad = np.array([[-1e4, -1e4, 0], [1e4, -1e4, 0], [1e4, 1e4, 0], [-1e4, 1e4, 0]], np.float32)
        scene.add_triangles(o3d.core.Tensor(quad), o3d.core.Tensor(np.array([[0, 1, 2], [0, 2, 3]], np.uint32)))
    return scene


def closest_faces(scene, query):
    return scene.compute_closest_points(query)['primitive_ids'].numpy().astype(np.int64)


def lidar_sdf(name, xyz):
    return (f'<?xml version="1.0"?><sdf version="1.9"><model name="v_{name}"><static>true</static>'
            f'<pose>{xyz[0]} {xyz[1]} {xyz[2]} 0 0 0</pose><link name="l">'
            f'<sensor name="lidar" type="gpu_lidar"><topic>/verify/{name}</topic>'
            f'<update_rate>{LIDAR_RATE}</update_rate><always_on>1</always_on><lidar><scan>'
            f'<horizontal><samples>{LIDAR_H_SAMPLES}</samples><min_angle>{-LIDAR_H_HALF_ANGLE}</min_angle>'
            f'<max_angle>{LIDAR_H_HALF_ANGLE}</max_angle></horizontal>'
            f'<vertical><samples>{LIDAR_V_SAMPLES}</samples><min_angle>{-LIDAR_V_HALF_ANGLE}</min_angle>'
            f'<max_angle>{LIDAR_V_HALF_ANGLE}</max_angle></vertical></scan>'
            f'<range><min>{LIDAR_MIN_RANGE}</min><max>{LIDAR_MAX_RANGE}</max></range>'
            f'</lidar></sensor></link></model></sdf>')


def cloud_points(cloud):
    offsets = {field.name: field.offset for field in cloud.field}
    raw = np.frombuffer(cloud.data, np.uint8).reshape(-1, cloud.point_step)
    columns = [raw[:, offsets[axis]:offsets[axis] + 4].copy().view(np.float32)[:, 0] for axis in 'xyz']
    return np.stack(columns, 1).astype(float)


# =========================================================================
#   GazeboWorld, the running world over gz-transport
#
#   - keeps the latest pose of every model and the world statistics
#   - capture spawns one lidar model, returns its second point cloud and
#     removes the model again
# =========================================================================
class GazeboWorld:
    def __init__(self, world):
        # === Transport ===
        self.world = world
        self.node = Node()
        self.lock = threading.Lock()

        # === State ===
        self.poses = {}
        self.stats = []

        # === Subscribers ===
        self.node.subscribe(Pose_V, f'/world/{world}/pose/info', self._pose_cb)
        self.node.subscribe(WorldStatistics, f'/world/{world}/stats', self._stats_cb)

    # === Callbacks ===
    def _pose_cb(self, msg):
        with self.lock:
            for pose in msg.pose:
                self.poses[pose.name] = pose

    def _stats_cb(self, msg):
        with self.lock:
            self.stats.append((msg.sim_time.sec + msg.sim_time.nsec * 1e-9, time.time()))

    # === Services ===
    def call(self, service, request, request_type):
        ok, reply = self.node.request(f'/world/{self.world}/{service}', request, request_type, Boolean,
                                      SERVICE_TIMEOUT)
        return ok and reply.data

    def report_pose(self, model, pose):
        with self.lock:
            found = self.poses.get(model)
            stats = list(self.stats)
        if found is None:
            return False
        q = found.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        rtf = (stats[-1][0] - stats[0][0]) / (stats[-1][1] - stats[0][1]) if len(stats) > 1 else float('nan')
        print(f'{model} in {self.world}: pose ({found.position.x:.3f}, {found.position.y:.3f}, '
              f'{found.position.z:.3f}) yaw {yaw:.4f} (sdf {pose[0]} {pose[1]} {pose[2]} {pose[5]}), RTF {rtf:.3f}')
        return True

    def capture(self, name, xyz):
        got = {}

        def cloud_cb(msg):
            with self.lock:
                got['cloud'] = msg

        topic = f'/verify/{name}/points'
        self.node.subscribe(PointCloudPacked, topic, cloud_cb)
        remove = Entity()
        remove.name = f'v_{name}'
        remove.type = Entity.MODEL
        self.call('remove', remove, Entity)
        create = EntityFactory()
        create.sdf = lidar_sdf(name, xyz)
        create.allow_renaming = False
        self.call('create', create, EntityFactory)

        # Skip the first cloud, take the next
        cloud = None
        for _ in range(2):
            with self.lock:
                got.clear()
            t0 = time.time()
            while time.time() - t0 < CAPTURE_TIMEOUT:
                with self.lock:
                    if 'cloud' in got:
                        cloud = got['cloud']
                        break
                time.sleep(0.1)
        self.node.unsubscribe(topic)
        self.call('remove', remove, Entity)
        return cloud


# =========================================================================
#   LidarCheck, the meshes in the world frame and the sums over all sites
#
#   - mesh holds one copy of every surface of buildingN.obj, the target
#     faces are some of them, the others are the dropped faces
#   - pick_sites places the lidars, add_site classifies the returns of one
#     site, report prints the sums
# =========================================================================
class LidarCheck:
    def __init__(self, gazebo_mesh, target, target_normals, pose):
        rotation = rot_zyx(*pose[3:])
        offset = np.array(pose[:3], float)
        first = {}
        for i, key in enumerate(surface_keys(gazebo_mesh)):
            first.setdefault(key, i)
        unique = gazebo_mesh[sorted(first.values())]
        target_ids = {key: i for i, key in enumerate(surface_keys(target))}

        # === Gazebo mesh, one copy of every surface, world frame ===
        self.mesh = unique @ rotation.T + offset
        cross = np.cross(unique[:, 1] - unique[:, 0], unique[:, 2] - unique[:, 0])
        self.mesh_areas = np.linalg.norm(cross, axis=1) / 2
        self.target_id = np.array([target_ids.get(key, -1) for key in surface_keys(unique)])
        self.mesh_scene = make_scene(self.mesh)
        self.ground_scene = make_scene(self.mesh, ground=True)

        # === Target and dropped faces, world frame ===
        dropped = self.mesh[self.target_id < 0]
        self.target_normals = target_normals @ rotation.T
        self.target_scene = make_scene(target @ rotation.T + offset)
        self.dropped_scene = make_scene(dropped)
        cross = np.cross(dropped[:, 1] - dropped[:, 0], dropped[:, 2] - dropped[:, 0])
        self.dropped_areas = np.linalg.norm(cross, axis=1) / 2
        self.dropped_normals = cross / (2 * self.dropped_areas)[:, None]

        # === Bounds above the ground ===
        self.lo = self.mesh.reshape(-1, 3).min(0)
        self.hi = self.mesh.reshape(-1, 3).max(0)
        self.lo[2] = max(self.lo[2], 0)
        self.centre = (self.lo + self.hi) / 2
        self.top = self.hi[2]

        # === Sums over all sites ===
        self.sums = dict(returns=0, on_target=0, on_dropped=0, dropped_usable=0, off=0, facing=0, matched=0,
                         recast_target=0, recast_facing=0, recast_usable=0, recast_usable_facing=0)
        self.dropped_hits = {}
        self.behind_hits = {}

    def pick_sites(self, rng):
        lo, hi, centre, top = self.lo, self.hi, self.centre, self.top
        sites = []

        # Place front sites a standoff in front of the first surface seen from far outside
        pairs = [(a, share * top) for share in SITE_HEIGHTS for a in np.radians(SITE_AZIMUTHS)]
        for k, (a, height) in enumerate(pairs):
            outward = np.array([math.cos(a), math.sin(a), 0.0])
            start = np.array([centre[0], centre[1], height]) + outward * SITE_FAR
            ray = np.concatenate([start, -outward])[None].astype(np.float32)
            t_hit = self.mesh_scene.cast_rays(o3d.core.Tensor(ray))['t_hit'].numpy()[0]
            if np.isfinite(t_hit):
                sites.append((f'ring{k}', start - outward * (t_hit - SITE_STANDOFF)))
        sites.append(('above', centre + [0, 0, top + ABOVE_RISE - centre[2]]))

        # Pick close sites: random free points near the surface where enough directions escape
        sphere = rng.normal(size=(SKY_DIRS, 3))
        sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
        tries = lo - CLOSE_BOX_LOW + rng.random((CLOSE_TRIES, 3)) * (hi - lo + CLOSE_BOX_GROW)
        tries[:, 2] = np.maximum(tries[:, 2], CLOSE_LOWEST)
        dist = self.ground_scene.compute_distance(o3d.core.Tensor(tries.astype(np.float32))).numpy()
        tries = tries[(dist >= CLOSE_MIN_DIST) & (dist <= CLOSE_MAX_DIST)]
        rays = np.concatenate([np.repeat(tries, SKY_DIRS, 0), np.tile(sphere, (len(tries), 1))], 1)
        t_hit = self.ground_scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))['t_hit'].numpy()
        tries = tries[np.isinf(t_hit).reshape(len(tries), SKY_DIRS).sum(1) >= SKY_MIN_OPEN]
        for k, point in enumerate(tries[rng.choice(len(tries), CLOSE_SITES, replace=False)]):
            sites.append((f'close{k}', point))
        return sites

    def add_site(self, name, xyz, points):
        # Keep returns in range, above the ground and the water, near the model
        points = points[np.isfinite(points).all(1)]
        ranges = np.linalg.norm(points, axis=1)
        points = points[(ranges > RETURN_MIN_RANGE) & (ranges < RETURN_MAX_RANGE)] + xyz
        total = len(points)
        points = points[points[:, 2] > RETURN_MIN_Z]
        near = self.mesh_scene.compute_distance(o3d.core.Tensor(points.astype(np.float32))).numpy()
        points = points[near <= MODEL_DIST]
        query = o3d.core.Tensor(points.astype(np.float32))
        view = points - xyz
        measured = np.linalg.norm(view, axis=1)
        view /= measured[:, None]
        tol = np.maximum(TOL_MIN, TOL_PER_METRE * measured)

        # Case A, nearest face: on the target, only on a dropped face, or off both
        on_target = self.target_scene.compute_distance(query).numpy() <= tol
        on_dropped = (~on_target) & (self.dropped_scene.compute_distance(query).numpy() <= tol)
        off = ~(on_target | on_dropped)
        nearest_target = closest_faces(self.target_scene, query)[on_target]
        facing = (self.target_normals[nearest_target] * view[on_target]).sum(1) < 0
        nearest_dropped = closest_faces(self.dropped_scene, query)[on_dropped]
        dropped_cos = np.abs((self.dropped_normals[nearest_dropped] * view[on_dropped]).sum(1))
        for face in nearest_dropped[dropped_cos >= MIN_COS]:
            self.dropped_hits[face] = self.dropped_hits.get(face, 0) + 1
        usable_pct = np.mean(dropped_cos >= MIN_COS) * 100 if len(dropped_cos) else 0
        print(f'   {name:7s} at {xyz.round(1)}: {len(points):6d} of {total:6d} returns on the model; '
              f'on target {on_target.mean() * 100:6.2f} %, only on dropped faces {on_dropped.mean() * 100:5.3f} % '
              f'(usable angle {usable_pct:.0f} %), off both > tol {off.mean() * 100:5.2f} %; '
              f'target normal faces the lidar {facing.mean() * 100:6.2f} %')

        # Case B, exact face: re-cast the ray from the sensor to every return on buildingN.obj
        rays = np.concatenate([np.broadcast_to(xyz, view.shape), view], 1).astype(np.float32)
        hit = self.mesh_scene.cast_rays(o3d.core.Tensor(rays))
        t_hit = hit['t_hit'].numpy()
        matched = np.isfinite(t_hit) & (np.abs(t_hit - measured) <= tol)
        face = hit['primitive_ids'].numpy().astype(np.int64)[matched]
        in_target = self.target_id[face] >= 0
        cos_view = (self.target_normals[self.target_id[face[in_target]]] * view[matched][in_target]).sum(1)
        recast_facing = cos_view < 0
        usable = np.abs(cos_view) >= INSPECTION_COS
        for behind in face[in_target][usable & ~recast_facing]:
            self.behind_hits[behind] = self.behind_hits.get(behind, 0) + 1

        # Add the counts of this site to the sums
        counts = dict(returns=len(points), on_target=on_target.sum(), on_dropped=on_dropped.sum(),
                      dropped_usable=(dropped_cos >= MIN_COS).sum(), off=off.sum(), facing=facing.sum(),
                      matched=matched.sum(), recast_target=in_target.sum(), recast_facing=recast_facing.sum(),
                      recast_usable=usable.sum(), recast_usable_facing=(usable & recast_facing).sum())
        for key, value in counts.items():
            self.sums[key] += value

    def report(self, model):
        s = self.sums
        n = max(s['returns'], 1)

        # Case A, nearest face over all sites
        faces = np.array(list(self.dropped_hits), int)
        hits = np.array(list(self.dropped_hits.values()), int)
        dropped_area = self.dropped_areas[faces].sum() if len(faces) else 0
        evident_area = self.dropped_areas[faces[hits >= EVIDENCE_RETURNS]].sum() if len(faces) else 0
        facing_pct = s['facing'] / max(s['on_target'], 1) * 100
        print(f'   all {s["returns"]} returns: on target {s["on_target"] / n * 100:.3f} %, only on dropped faces '
              f'{s["on_dropped"] / n * 100:.4f} % (usable angle {s["dropped_usable"] / n * 100:.4f} %, '
              f'{len(faces)} faces {dropped_area:.2f} m2, by >= {EVIDENCE_RETURNS} returns {evident_area:.2f} m2), '
              f'off > tol {s["off"] / n * 100:.3f} %; normal faces the lidar {facing_pct:.3f} %')

        # Case B, exact face over all sites
        behind = np.array(list(self.behind_hits), int)
        behind_area = self.mesh_areas[behind].sum() if len(behind) else 0
        matched_pct = s['matched'] / n * 100
        target_pct = s['recast_target'] / max(s['matched'], 1) * 100
        facing_pct = s['recast_facing'] / max(s['recast_target'], 1) * 100
        usable_pct = s['recast_usable_facing'] / max(s['recast_usable'], 1) * 100
        max_angle = math.degrees(math.acos(INSPECTION_COS))
        print(f'{model}: {s["returns"]} returns, re-cast ray ends at the measured range for {matched_pct:.2f} %; '
              f'of those on target faces {target_pct:.3f} %')
        print(f'   target normal faces the lidar: {facing_pct:.3f} % of all hits, {usable_pct:.3f} % of hits at an '
              f'inspection angle (<= {max_angle:.0f} deg); faces hit from behind at an inspection angle: '
              f'{len(behind)} ({behind_area:.2f} m2)')


# =========================================================================
#   main, one world: meshes in the world frame, sites, the pose check, one
#   capture per site, then the sums
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description='Check the model pose and the target of a world with the lidar')
    parser.add_argument('--world', required=True, help='running world, e.g. mesh2')
    parser.add_argument('--px4', default=PX4_GZ, help='folder with models/ and worlds/')
    parser.add_argument('--targets', default=HERE, help='reads <targets>/<world>/<model>_target.obj')
    args = parser.parse_args()

    model, pose = include_pose(os.path.join(args.px4, 'worlds', f'{args.world}.sdf'))
    target_path = os.path.join(args.targets, args.world, f'{model}_target.obj')
    if not os.path.exists(target_path):
        raise SystemExit(f'{target_path} not found, run 1_prepare_target.py --worlds {args.world} first')
    gazebo_mesh, _ = load_obj(os.path.join(args.px4, 'models', model, 'meshes', f'{model}.obj'))
    target, target_normals = load_obj(target_path)
    check = LidarCheck(gazebo_mesh, target, target_normals, pose)
    sites = check.pick_sites(np.random.default_rng(SEED))

    # Read the model pose from the running world
    world = GazeboWorld(args.world)
    time.sleep(SETTLE_TIME)
    if not world.report_pose(model, pose):
        print(f'no {model} on /world/{args.world}/pose/info, start the world with the same GZ_PARTITION '
              f'({os.environ.get("GZ_PARTITION", "unset")})')
        sys.stdout.flush()
        os._exit(1)

    for name, xyz in sites:
        xyz = np.round(xyz, 3)
        cloud = world.capture(name, xyz)
        if cloud is None:
            print(f'   {name}: no data')
            continue
        check.add_site(name, xyz, cloud_points(cloud))
    check.report(model)

    # Leave without joining the transport threads, they keep the process alive
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
