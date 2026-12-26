#!/usr/bin/env python3
# =========================================================================
#   verify_voxel_model.py, check that an exported model is a proper voxel
#   model: every point of voxel_model.ply / voxel_model.pcd sits exactly at
#   the centre of one cell of the fixed voxel grid, and every cell holds
#   exactly one point.
#
#   Checks per model folder (models/<bag>/), for the PLY and the PCD:
#     files         voxel_model.ply, voxel_model.pcd, voxel_model.yaml present
#     ply header    binary, vertex x y z float32, red green blue uchar,
#                   log_odds float32, hit_count uint32
#     pcd header    binary, x y z rgb(packed) log_odds hit_count,
#                   WIDTH = POINTS, HEIGHT 1
#     count         ply = pcd = yaml voxels_exported <= voxels_total
#     finite        no NaN / Inf
#     centre        each point equals float32(centre of its cell), the
#                   centre computed as Layer 2 does (origin + i * res + res / 2)
#     in one cell   each point lies half a voxel from every face of its cell,
#                   so it belongs to exactly one cell
#     one per cell  number of distinct cell indices = number of points
#     ply == pcd    same points, same colours, same attributes, same order
#     colour        each voxel has the RViz AxisColor rainbow colour of its
#                   height (z_min red ... z_max magenta), recomputed here
#     attributes    export_min_log_odds <= log_odds <= clamp_max,
#                   hit_count >= 1, log_odds <= hit_count * prob_hit
#                   (misses only lower it, so more is unreachable)
#
#   Usage:
#     python3 verify_voxel_model.py                   # every models/<bag>/
#     python3 verify_voxel_model.py hk1 avia10hz      # by dataset name
#     python3 verify_voxel_model.py <model_dir>       # any folder with voxel_model.*
#   Exit code: 0 every check passed, 1 a check failed
# =========================================================================

import argparse
import sys
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / 'models'
FIELDS = ['x', 'y', 'z', 'log_odds', 'hit_count']
PLY_PROPS = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
             ('log_odds', 'f4'), ('hit_count', 'u4')]
PCD_FIELDS = ['x', 'y', 'z', 'rgb', 'log_odds', 'hit_count']

PLY_TYPES = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
             'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
             'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
             'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}
PCD_TYPES = {('F', '4'): 'f4', ('F', '8'): 'f8', ('U', '1'): 'u1', ('U', '2'): 'u2',
             ('U', '4'): 'u4', ('I', '1'): 'i1', ('I', '2'): 'i2', ('I', '4'): 'i4'}


class Report:
    def __init__(self):
        self.failed = False

    def check(self, ok, name, detail):
        print(f'  [{"PASS" if ok else "FAIL"}] {name:13s} {detail}')
        self.failed |= not ok
        return ok


# ---------------------------------------------------------------- readers

def read_yaml(path):
    meta = {}
    for line in path.read_text().splitlines():
        if ':' in line and not line.lstrip().startswith('#'):
            k, v = line.split(':', 1)
            meta[k.strip()] = v.strip().strip('"')
    origin = [float(t) for t in meta.get('grid_origin', '[0, 0, 0]').strip('[]').split(',')]
    return meta, float(meta['resolution']), np.array(origin, dtype=np.float64)


def read_ply(path):
    raw = path.read_bytes()
    end = raw.index(b'end_header') + len(b'end_header')
    end = raw.index(b'\n', end) + 1
    head = raw[:end].decode('ascii', errors='replace').splitlines()
    fmt, n, props, element = None, 0, [], None
    for line in head:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == 'format':
            fmt = tok[1]
        elif tok[0] == 'element':
            element = tok[1]
            if element == 'vertex':
                n = int(tok[2])
        elif tok[0] == 'property' and element == 'vertex':
            props.append((tok[-1], PLY_TYPES.get(tok[1], '?')))
    info = {'format': fmt, 'n': n, 'props': props}
    if fmt == 'ascii':
        cols = np.loadtxt(raw[end:].decode().splitlines(), max_rows=n, ndmin=2)
        data = np.zeros(n, dtype=[(name, t) for name, t in props])
        for k, (name, _) in enumerate(props):
            data[name] = cols[:, k]
        return info, data
    order = '<' if fmt == 'binary_little_endian' else '>'
    dtype = np.dtype([(name, order + t) for name, t in props])
    return info, np.frombuffer(raw, dtype=dtype, count=n, offset=end)


def read_pcd(path):
    raw = path.read_bytes()
    hdr, off = {}, 0
    while True:
        nl = raw.index(b'\n', off)
        tok = raw[off:nl].decode('ascii', errors='replace').split()
        off = nl + 1
        if tok and not tok[0].startswith('#'):
            hdr[tok[0]] = tok[1:]
            if tok[0] == 'DATA':
                break
    n = int(hdr['POINTS'][0])
    names, types = hdr['FIELDS'], [PCD_TYPES.get((t, s), '?') for t, s in zip(hdr['TYPE'], hdr['SIZE'])]
    counts = [int(c) for c in hdr.get('COUNT', ['1'] * len(names))]
    if hdr['DATA'][0] == 'binary':
        dtype = np.dtype([(name if name != '_' else f'_pad{k}', '<' + t, (c,) if c > 1 else ())
                          for k, (name, t, c) in enumerate(zip(names, types, counts))])
        data = np.frombuffer(raw, dtype=dtype, count=n, offset=off)
    elif hdr['DATA'][0] == 'ascii':
        cols = np.loadtxt(raw[off:].decode().splitlines(), max_rows=n, ndmin=2)
        data = np.zeros(n, dtype=[(name, t) for name, t in zip(names, types)])
        for k, name in enumerate(names):
            data[name] = cols[:, k]
    else:
        data = None                       # binary_compressed is not decoded here
    return hdr, data


# ---------------------------------------------------------------- checks

def axis_rainbow(z):
    """RViz AxisColor rainbow on z (bounds = z range of the model), the
    same arithmetic as axisRainbow() in voxmap_node.cpp, uint8 r g b"""
    z = z.astype(np.float32)
    z_min, z_max = z.min(), z.max()
    rng = np.float32(max(float(z_max - z_min), 1e-3))
    v = np.clip(np.float32(1.0) - (z - z_min) / rng, 0.0, 1.0).astype(np.float32)
    h = v * np.float32(5.0) + np.float32(1.0)
    i = np.floor(h).astype(np.int32)
    f = h - i.astype(np.float32)
    f = np.where((i & 1) == 0, np.float32(1.0) - f, f)
    n = np.float32(1.0) - f
    cond = [i <= 1, i == 2, i == 3, i == 4]
    r = np.select(cond, [n, 0.0, 0.0, n], 1.0)
    g = np.select(cond, [0.0, n, 1.0, 1.0], n)
    b = np.select(cond, [1.0, 1.0, n, 0.0], 0.0)
    to8 = lambda c: np.floor(c.astype(np.float32) * np.float32(255.0) + np.float32(0.5)).astype(np.int32)
    return np.stack([to8(r), to8(g), to8(b)], axis=1), float(z_min), float(z_max)


def pcd_colours(pcd):
    packed = np.ascontiguousarray(pcd['rgb']).view(np.uint32)
    return np.stack([(packed >> 16) & 0xFF, (packed >> 8) & 0xFF, packed & 0xFF], axis=1).astype(np.int32)


def check_grid(rep, label, cloud, res, origin, examples):
    """centre / in one cell / one per cell for one cloud"""
    p32 = np.stack([cloud['x'], cloud['y'], cloud['z']], axis=1).astype(np.float32)
    p = p32.astype(np.float64)
    idx = np.floor((p - origin) / res).astype(np.int64)
    centre = origin + idx * res + res / 2.0          # VoxelHashMap::gridToWorld
    centre32 = centre.astype(np.float32)

    # centre: bit-exact float32 of the cell centre, else within half a float32 ULP
    exact = np.all(p32 == centre32, axis=1)
    err = np.abs(p - centre)
    half_ulp = np.spacing(np.abs(centre32)).astype(np.float64) / 2.0
    within = np.all(err <= half_ulp * (1 + 1e-6) + 1e-12, axis=1)
    bad = np.flatnonzero(~within)
    detail = (f'{label}: {exact.sum()}/{len(p)} points bit-exact at their cell centre, '
              f'{within.sum()}/{len(p)} within half a float32 ULP | max |p - centre| '
              f'{err.max():.2e} m = {err.max() / res:.6f} voxel')
    rep.check(len(bad) == 0, 'centre', detail)
    for k in bad[:examples]:
        print(f'                  point {k}: {p[k]} -> cell {idx[k]}, centre {centre[k]}, '
              f'off by {(p[k] - centre[k])} m')

    # in one cell: distance from every face, a centred point is res / 2 away
    margin = np.minimum(p - (origin + idx * res), (origin + (idx + 1) * res) - p)
    tol = half_ulp + 1e-9
    inside = np.all(margin >= res / 2.0 - tol, axis=1)
    bad = np.flatnonzero(~inside)
    rep.check(len(bad) == 0, 'in one cell',
              f'{label}: closest point to a cell face is {margin.min() / res:.6f} voxel away '
              f'(centred = 0.5), {len(bad)} points off-centre toward a face')
    for k in bad[:examples]:
        print(f'                  point {k}: {p[k]} margin {margin[k] / res} voxel')

    # one per cell
    cells, inverse, counts = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    dup = np.flatnonzero(counts > 1)
    rep.check(len(dup) == 0, 'one per cell',
              f'{label}: {len(p)} points -> {len(cells)} distinct cells, '
              f'{len(dup)} cells hold more than one point')
    for c in dup[:examples]:
        members = np.flatnonzero(inverse.ravel() == c)
        print(f'                  cell {cells[c]}: {counts[c]} points, rows {members[:5].tolist()}')
    return idx


def verify(folder, args):
    print(f'\n=== {folder}')
    rep = Report()
    ply_path, pcd_path, yaml_path = (folder / f'voxel_model.{e}' for e in ('ply', 'pcd', 'yaml'))
    missing = [p.name for p in (ply_path, pcd_path, yaml_path) if not p.exists()]
    if not rep.check(not missing, 'files', 'ply, pcd, yaml present' if not missing
                     else f'missing {", ".join(missing)}'):
        return False

    meta, res, origin = read_yaml(yaml_path)
    exported = int(meta.get('voxels_exported', -1))
    total = int(meta.get('voxels_total', -1))
    min_lo = float(meta.get('export_min_log_odds', 'nan'))
    print(f'  grid: resolution {res} m, origin {origin.tolist()}, '
          f'{exported} voxels exported of {total}')

    info, ply = read_ply(ply_path)
    names = [n for n, _ in info['props']]
    ply_ok = (info['format'] in ('binary_little_endian', 'binary_big_endian')
              and info['props'] == PLY_PROPS)
    rep.check(ply_ok, 'ply header', f'format {info["format"]}, vertex {info["n"]}, '
              f'props {" ".join(f"{n}:{t}" for n, t in info["props"])}')

    hdr, pcd = read_pcd(pcd_path)
    # PCL writes the packed rgb as U (uint32), older writers as F, same 4 bytes
    pcd_ok = (hdr.get('DATA', ['?'])[0] == 'binary' and hdr.get('FIELDS') == PCD_FIELDS
              and hdr.get('TYPE', [''] * 6)[:3] == ['F', 'F', 'F'] and hdr.get('TYPE')[3] in ('U', 'F')
              and hdr.get('TYPE')[4:] == ['F', 'U'] and hdr.get('SIZE') == ['4'] * 6
              and hdr.get('HEIGHT') == ['1'] and hdr.get('WIDTH') == hdr.get('POINTS'))
    rep.check(pcd_ok and pcd is not None, 'pcd header',
              f'DATA {hdr.get("DATA")}, FIELDS {hdr.get("FIELDS")}, TYPE {hdr.get("TYPE")}, '
              f'WIDTH {hdr.get("WIDTH")} HEIGHT {hdr.get("HEIGHT")} POINTS {hdr.get("POINTS")}')
    if (pcd is None or not set(FIELDS + ['red', 'green', 'blue']) <= set(names)
            or not set(PCD_FIELDS) <= set(pcd.dtype.names)):
        rep.check(False, 'fields', 'x y z colour log_odds hit_count not readable, stopping here')
        return False

    rep.check(len(ply) == len(pcd) == exported and exported <= total, 'count',
              f'ply {len(ply)} = pcd {len(pcd)} = yaml voxels_exported {exported} '
              f'(<= voxels_total {total})')

    finite = all(np.isfinite(c[f]).all() for c in (ply, pcd) for f in ('x', 'y', 'z', 'log_odds'))
    print(f'  model: {len(ply)} voxels, bbox {np.ptp(ply["x"]):.1f} x {np.ptp(ply["y"]):.1f} x '
          f'{np.ptp(ply["z"]):.1f} m')
    rep.check(finite, 'finite', 'no NaN / Inf in x y z log_odds' if finite else 'NaN or Inf present')
    if not finite or len(ply) == 0:
        return not rep.failed

    idx_ply = check_grid(rep, 'ply', ply, res, origin, args.examples)
    check_grid(rep, 'pcd', pcd, res, origin, args.examples)

    ply_rgb = np.stack([ply['red'], ply['green'], ply['blue']], axis=1).astype(np.int32)
    pcd_rgb = pcd_colours(pcd)
    same_order = (all(np.array_equal(ply[f], pcd[f]) for f in FIELDS)
                  and np.array_equal(ply_rgb, pcd_rgb))
    if same_order:
        rep.check(True, 'ply == pcd', 'same points, same colours, same attributes, same order')
    else:
        a = np.lexsort(np.stack([ply['z'], ply['y'], ply['x']]))
        b = np.lexsort(np.stack([pcd['z'], pcd['y'], pcd['x']]))
        same_set = (all(np.array_equal(ply[f][a], pcd[f][b]) for f in FIELDS)
                    and np.array_equal(ply_rgb[a], pcd_rgb[b]))
        rep.check(same_set, 'ply == pcd', 'same points in a different order' if same_set
                  else 'PLY and PCD hold different points, colours or attributes')

    expected, z_min, z_max = axis_rainbow(ply['z'])
    diff = np.abs(ply_rgb - expected).max(axis=1)
    bad = np.flatnonzero(diff > 1)
    rep.check(len(bad) == 0, 'colour',
              f'{len(ply) - len(bad)}/{len(ply)} voxels have the AxisColor rainbow of their height '
              f'(z {z_min:.2f} m red .. {z_max:.2f} m magenta), {np.sum(diff == 0)} exact, '
              f'{np.sum(diff == 1)} off by 1/255')
    for k in bad[:args.examples]:
        print(f'                  voxel {idx_ply[k]} z {ply["z"][k]:.2f}: rgb {ply_rgb[k].tolist()}, '
              f'expected {expected[k].tolist()}')

    lo, hc = ply['log_odds'].astype(np.float64), ply['hit_count'].astype(np.int64)
    eps = 1e-5
    bad_lo = np.flatnonzero((lo < min_lo - eps) | (lo > args.clamp_max + eps))
    bad_hc = np.flatnonzero(hc < 1)
    unreachable = np.flatnonzero(lo > hc * args.prob_hit + eps)
    rep.check(len(bad_lo) == 0 and len(bad_hc) == 0 and len(unreachable) == 0, 'attributes',
              f'log_odds [{lo.min():.2f}, {lo.max():.2f}] in [{min_lo}, {args.clamp_max}]: '
              f'{len(bad_lo)} outside | hit_count [{hc.min()}, {hc.max()}]: {len(bad_hc)} < 1 | '
              f'log_odds > hit_count * {args.prob_hit}: {len(unreachable)}')
    for k in np.concatenate([bad_lo, bad_hc, unreachable])[:args.examples]:
        print(f'                  voxel {idx_ply[k]}: log_odds {lo[k]}, hit_count {hc[k]}')

    print(f'  RESULT: {"FAIL" if rep.failed else "PASS"}')
    return not rep.failed


def main():
    ap = argparse.ArgumentParser(description='Verify exported voxel models (one point per voxel, '
                                             'exactly at the voxel centre)')
    ap.add_argument('targets', nargs='*',
                    help='dataset names in models/ or model folders, default every models/<bag>/')
    ap.add_argument('--prob-hit', type=float, default=0.75, help='Layer 2 prob_hit (common.hpp)')
    ap.add_argument('--clamp-max', type=float, default=1.5, help='Layer 2 clamp_max (common.hpp)')
    ap.add_argument('--examples', type=int, default=5, help='offending rows printed per check')
    args = ap.parse_args()

    folders = []
    for t in args.targets or sorted(p.name for p in MODELS_DIR.iterdir() if p.is_dir()):
        folder = Path(t) if Path(t).is_dir() else MODELS_DIR / t
        folders.append(folder)
    if not folders:
        sys.exit(f'no model folder in {MODELS_DIR}')

    results = {f: verify(f, args) for f in folders}
    print('\n=== summary')
    for f, ok in results.items():
        print(f'  {"PASS" if ok else "FAIL"}  {f}')
    sys.exit(0 if all(results.values()) else 1)


if __name__ == '__main__':
    main()
