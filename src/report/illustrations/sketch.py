# =========================================================================
#   sketch.py, Excalidraw style drawing kit for the report illustrations
#
#   - Draws on a pixel canvas with y pointing down, like the Excalidraw
#     editor, and exports vector PDF files for LaTeX
#   - Reproduces the architect strokes of an Excalidraw export, rounded
#     boxes with the adaptive radius, triangle arrowheads and Excalifont
#   - Holds the blue, cyan and grey palette of the roadmap figure and the
#     geometry helpers shared by every figure
#
#   Usage:
#      from sketch import Sketch, INK, BLUE
# =========================================================================
import math
import heapq
import logging
from pathlib import Path
from collections import namedtuple
from itertools import permutations, combinations

import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator

matplotlib.use("Agg")

OUT_DIR = Path(__file__).resolve().parent
FONT_PATH = OUT_DIR / "fonts" / "Excalifont-Regular.ttf"

# === Palette of the roadmap figure, blue and cyan families with greys ===
INK = "#1e1e1e"
GREY_DARK = "#495057"
GREY = "#868e96"
GREY_LINE = "#adb5bd"
GREY_SOFT = "#e9ecef"
GREY_BG = "#f8f9fa"
WHITE = "#ffffff"
BLUE = "#1c7ed6"
BLUE_DARK = "#1864ab"
BLUE_MID = "#a5d8ff"
BLUE_LIGHT = "#e7f5ff"
CYAN = "#1098ad"
CYAN_DARK = "#0b7285"
CYAN_STRONG = "#15aabf"
CYAN_MID = "#99e9f2"
CYAN_SOFT = "#c5f6fa"
CYAN_LIGHT = "#e3fafc"

# === Further steps of the same families, for charts with several series ===
BLUE_8 = "#1971c2"
GREY_8 = "#343a40"
GREY_9 = "#212529"
GREY_GRID = "#dee2e6"

# === Canvas scale, one Excalidraw pixel at the 96 dpi of the editor ===
PX_PER_IN = 96.0
PT_PER_PX = 72.0 / 96.0
FULL_WIDTH = 1000

# === Type sizes in pixels, the figure is scaled to the text width ===
SIZE_TITLE = 21
SIZE_LABEL = 18
SIZE_NOTE = 16
SIZE_SMALL = 14

# === Excalidraw arrowhead, side length and half angle of the triangle ===
HEAD_SIZE = 15.0
HEAD_ANGLE = 25.0

_POLY_PATHS = {}
_FREE_PATHS = {}

plt.rcParams.update({
    "pdf.fonttype": 42,
    "mathtext.fontset": "cm",
    "lines.scale_dashes": False,
    "path.simplify": False,
})


# =========================================================================
#   Plane geometry, angles in degrees counter-clockwise on the page
#
#   - The page y axis points down, so unit(90) points up the page
# =========================================================================
def unit(deg):
    a = math.radians(deg)
    return np.array([math.cos(a), -math.sin(a)])


def angle_of(v):
    return math.degrees(math.atan2(-v[1], v[0]))


def rotate(v, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


def norm(v):
    return float(np.hypot(v[0], v[1]))


def vec(p):
    return np.asarray(p, float)


def lerp(p, q, t):
    return vec(p) + (vec(q) - vec(p)) * t


def angle_between(u, v):
    c = float(np.dot(u, v)) / (norm(u) * norm(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def closest_on_segment(p, a, b):
    p, a, b = vec(p), vec(a), vec(b)
    ab = b - a
    t = float(np.dot(p - a, ab) / np.dot(ab, ab))
    return a + ab * max(0.0, min(1.0, t))


def point_in_poly(p, poly):
    x, y = p
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y):
            if x1 + (y - y1) * (x2 - x1) / (y2 - y1) > x:
                inside = not inside
    return inside


def dist_to_boundary(p, poly):
    return min(norm(vec(p) - closest_on_segment(p, poly[i], poly[(i + 1) % len(poly)]))
               for i in range(len(poly)))


def project_to_convex(p, poly):
    # Return the nearest point of a convex polygon, the point itself when inside
    if point_in_poly(p, poly):
        return vec(p)
    edges = [closest_on_segment(p, poly[i], poly[(i + 1) % len(poly)])
             for i in range(len(poly))]
    return min(edges, key=lambda q: norm(q - vec(p)))


def seg_hits_poly(p, q, poly, steps=600):
    # Sample the open segment densely, enough for figures drawn in pixels
    key = id(poly)
    if key not in _POLY_PATHS:
        _POLY_PATHS[key] = (poly, MPath(np.asarray(poly, float)))
    t = np.linspace(0.0, 1.0, steps)[1:-1, None]
    pts = vec(p)[None, :] * (1.0 - t) + vec(q)[None, :] * t
    return bool(_POLY_PATHS[key][1].contains_points(pts).any())


def seg_hits_cell(p, q, x0, y0, size):
    # Clip the segment against the square with the Liang-Barsky slabs
    p, q = vec(p), vec(q)
    d = q - p
    t0, t1 = 0.0, 1.0
    for k, lo, hi in ((0, x0, x0 + size), (1, y0, y0 + size)):
        if abs(d[k]) < 1e-12:
            if not lo < p[k] < hi:
                return False
            continue
        ta, tb = (lo - p[k]) / d[k], (hi - p[k]) / d[k]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    return t1 - t0 > 1e-9


# =========================================================================
#   Combinatorial helpers, exact solvers small enough for a figure
# =========================================================================
def tour_length(points, order, closed=True):
    count = len(order) if closed else len(order) - 1
    return sum(norm(vec(points[order[i]]) - vec(points[order[(i + 1) % len(order)]]))
               for i in range(count))


def best_tour(points, start=0, cost=None):
    # Enumerate every order of the other nodes, exact for the small figures
    cost = cost or (lambda a, b: norm(vec(points[a]) - vec(points[b])))
    others = [i for i in range(len(points)) if i != start]
    best, best_len = None, math.inf
    for perm in permutations(others):
        if perm and perm[0] > perm[-1]:
            continue
        order = [start, *perm]
        length = sum(cost(order[i], order[(i + 1) % len(order)]) for i in range(len(order)))
        if length < best_len - 1e-9:
            best, best_len = order, length
    return best, best_len


def held_karp(cost, count, start=0):
    # Solve the closed tour exactly by dynamic programming over subsets
    others = [i for i in range(count) if i != start]
    index = {v: k for k, v in enumerate(others)}
    table = {(1 << index[v], v): (cost(start, v), start) for v in others}
    for size in range(2, len(others) + 1):
        for subset in combinations(others, size):
            mask = sum(1 << index[v] for v in subset)
            for v in subset:
                prev_mask = mask & ~(1 << index[v])
                table[(mask, v)] = min((table[(prev_mask, u)][0] + cost(u, v), u)
                                       for u in subset if u != v)
    full = (1 << len(others)) - 1
    length, last = min((table[(full, v)][0] + cost(v, start), v) for v in others)
    order, mask = [], full
    while last != start:
        order.append(last)
        _, prev = table[(mask, last)]
        mask &= ~(1 << index[last])
        last = prev
    return [start] + order[::-1], length


def best_open_path(points, first, last, middle):
    # Fix both ends and enumerate the order of the nodes in between
    best, best_len = None, math.inf
    for perm in permutations(middle):
        order = [first, *perm, last] if last is not None else [first, *perm]
        length = tour_length(points, order, closed=False)
        if length < best_len - 1e-9:
            best, best_len = order, length
    return best, best_len


def greedy_cover(cover_sets, universe):
    # Pick the largest gain, the smallest index on ties, as in the report
    left, chosen = set(universe), []
    while left:
        gains = [len(c & left) for c in cover_sets]
        j = max(range(len(cover_sets)), key=lambda k: (gains[k], -k))
        if gains[j] == 0:
            break
        chosen.append(j)
        left -= cover_sets[j]
    return chosen


def minimal_covers(cover_sets, universe, forced=()):
    # List every inclusion minimal family that covers the universe
    found = []
    free = [j for j in range(len(cover_sets)) if j not in forced]
    for size in range(len(free) + 1):
        for extra in combinations(free, size):
            pick = set(forced) | set(extra)
            if any(f <= pick for f in found):
                continue
            seen = set().union(*(cover_sets[j] for j in pick)) if pick else set()
            if universe <= seen:
                found.append(pick)
    return found


def nearest_neighbour(points, start=0, cost=None):
    # Build the tour that always moves to the closest node not visited yet
    cost = cost or (lambda a, b: norm(vec(points[a]) - vec(points[b])))
    order, left = [start], set(range(len(points))) - {start}
    while left:
        nxt = min(left, key=lambda j: (cost(order[-1], j), j))
        order.append(nxt)
        left.remove(nxt)
    return order


def two_opt(points, order):
    # Run first-improvement 2-opt with the loop order of the report
    tour, k = list(order), len(order)
    improved = True
    while improved:
        improved = False
        for i in range(k - 2):
            for j in range(i + 2, k):
                if i == 0 and j == k - 1:
                    continue
                a, b = vec(points[tour[i]]), vec(points[tour[i + 1]])
                c, e = vec(points[tour[j]]), vec(points[tour[(j + 1) % k]])
                if norm(a - c) + norm(b - e) - norm(a - b) - norm(c - e) < -1e-9:
                    tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                    improved = True
    return tour


def dda_cells(x, c, size, occupied, delta):
    # Walk the cells of the segment as in the 3D-DDA of the report, in 2D
    x, c = vec(x), vec(c)
    u = [int(math.floor(x[0] / size)), int(math.floor(x[1] / size))]
    g = [int(math.floor(c[0] / size)), int(math.floor(c[1] / size))]
    w = c - x
    step, t_max, t_delta = [0, 0], [math.inf, math.inf], [math.inf, math.inf]
    for a in range(2):
        if abs(w[a]) > 1e-12:
            step[a] = 1 if w[a] > 0 else -1
            face = (u[a] + (1 if step[a] > 0 else 0)) * size
            t_max[a] = (face - x[a]) / w[a]
            t_delta[a] = size / abs(w[a])
    cells, crossings = [], []
    while max(abs(u[0] - g[0]), abs(u[1] - g[1])) > delta:
        cells.append(tuple(u))
        if tuple(u) in occupied:
            return cells, crossings, True
        a = 0 if t_max[0] < t_max[1] else 1
        crossings.append((t_max[a], a))
        u[a] += step[a]
        t_max[a] += t_delta[a]
    return cells, crossings, False


def trim_polyline(pts, gap_a=0.0, gap_b=0.0):
    # Cut a length off both ends of a polyline, dropping repeated points
    pts = [vec(p) for p in pts]
    pts = [p for i, p in enumerate(pts) if i == 0 or norm(p - pts[i - 1]) > 1e-6]
    for _ in range(2):
        gap = gap_a
        while gap > 0 and len(pts) > 1:
            seg = norm(pts[1] - pts[0])
            if seg > gap + 1e-6:
                pts[0] = pts[0] + (pts[1] - pts[0]) / seg * gap
                break
            pts.pop(0)
            gap -= seg
        pts.reverse()
        gap_a, gap_b = gap_b, gap_a
    return pts


def box_offset(x0, x1, top, bottom, r):
    # Trace the offset of a box standing on the ground, rounded at both top corners
    rounded = [np.array([x0, top]) + unit(a) * r for a in np.linspace(180, 90, 16)] \
        + [np.array([x1, top]) + unit(a) * r for a in np.linspace(90, 0, 16)]
    return [np.array([x0 - r, bottom])] + rounded + [np.array([x1 + r, bottom])]


def box_distance(p, x0, x1, top, bottom):
    return norm(vec(p) - np.clip(vec(p), [x0, top], [x1, bottom]))


def outward_normal(poly, i):
    # Return the unit normal of edge i that points out of the polygon
    a, b = vec(poly[i]), vec(poly[(i + 1) % len(poly)])
    e = (b - a) / norm(b - a)
    n = np.array([e[1], -e[0]])
    if point_in_poly((a + b) / 2 + n * 0.5, poly):
        n = -n
    return n


def convex_corners(poly, gap):
    # Push every convex vertex outward along its bisector, waypoints around the polygon
    area = 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1]
                     - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
    out = []
    for i in range(len(poly)):
        a, b, c = vec(poly[i - 1]), vec(poly[i]), vec(poly[(i + 1) % len(poly)])
        e1, e2 = (b - a) / norm(b - a), (c - b) / norm(c - b)
        if (e1[0] * e2[1] - e1[1] * e2[0]) * area <= 0:
            continue
        n = outward_normal(poly, i - 1 if i > 0 else len(poly) - 1) + outward_normal(poly, i)
        out.append(b + n / norm(n) * gap * math.sqrt(2.0))
    return out


def free_path(p, q, poly, gap=12.0):
    # Find the shortest polyline around the polygon through its pushed corners
    key = (tuple(vec(p).round(6)), tuple(vec(q).round(6)), id(poly), gap)
    if key in _FREE_PATHS:
        return _FREE_PATHS[key]
    if not seg_hits_poly(p, q, poly, steps=240):
        _FREE_PATHS[key] = ([vec(p), vec(q)], norm(vec(q) - vec(p)))
        return _FREE_PATHS[key]
    nodes = [vec(p), vec(q)] + convex_corners(poly, gap)
    count = len(nodes)
    dist = [math.inf] * count
    parent = [None] * count
    dist[0] = 0.0
    heap = [(0.0, 0)]
    while heap:
        d_cur, i = heapq.heappop(heap)
        if i == 1:
            break
        if d_cur > dist[i]:
            continue
        for j in range(count):
            if j == i or seg_hits_poly(nodes[i], nodes[j], poly, steps=240):
                continue
            cand = d_cur + norm(nodes[j] - nodes[i])
            if cand < dist[j] - 1e-9:
                dist[j], parent[j] = cand, i
                heapq.heappush(heap, (cand, j))
    path, k = [], 1
    while k is not None:
        path.append(nodes[k])
        k = parent[k]
    _FREE_PATHS[key] = (path[::-1], dist[1])
    return _FREE_PATHS[key]


def astar_grid(free, start, goal):
    # Search the free cells with diagonal moves and the Euclidean heuristic
    moves = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    def h(q):
        return math.hypot(q[0] - goal[0], q[1] - goal[1])

    best = {start: 0.0}
    parent = {start: None}
    heap = [(h(start), 0.0, start)]
    while heap:
        _, g_cost, cur = heapq.heappop(heap)
        if cur == goal:
            path = [cur]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1]
        if g_cost > best[cur] + 1e-12:
            continue
        for dx, dy in moves:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt not in free:
                continue
            cand = g_cost + math.hypot(dx, dy)
            if cand < best.get(nxt, math.inf) - 1e-12:
                best[nxt] = cand
                parent[nxt] = cur
                heapq.heappush(heap, (cand + h(nxt), cand, nxt))
    return None


# =========================================================================
#   Sketch, one Excalidraw style canvas in pixels with y pointing down
#
#   - Every call stacks above the previous ones, like the scene order
#   - Rounded boxes use the adaptive Excalidraw radius
#   - Text uses Excalifont, math between dollars uses Computer Modern
# =========================================================================
class Sketch:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.fig = plt.figure(figsize=(width / PX_PER_IN, height / PX_PER_IN))
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")
        self.order = 0
        self.font = font_manager.FontProperties(fname=str(FONT_PATH))

    # === Scene order ===
    def _z(self):
        self.order += 1
        return self.order

    # === Paths ===
    def _patch(self, verts, codes, stroke, fill, sw, dash, join="round", alpha=1.0):
        path = MPath(np.asarray(verts, float), codes)
        patch = PathPatch(
            path,
            facecolor=fill if fill else "none",
            edgecolor=stroke if stroke else "none",
            linewidth=sw * PT_PER_PX if stroke else 0.0,
            joinstyle=join,
            capstyle="round",
            zorder=self._z(),
        )
        if fill and alpha < 1.0:
            patch.set_facecolor(matplotlib.colors.to_rgba(fill, alpha))
        if dash and stroke:
            patch.set_linestyle(self._dash(dash, sw))
        self.ax.add_patch(patch)

    @staticmethod
    def _dash(kind, sw):
        if kind == "dotted":
            return (0, (1.5 * PT_PER_PX, (6 + sw) * PT_PER_PX))
        return (0, (8 * PT_PER_PX, (8 + sw) * PT_PER_PX))

    @staticmethod
    def _radius(w, h, radius):
        if radius == "auto":
            m = min(w, h)
            return m * 0.25 if m <= 128 else 32.0
        return float(radius)

    # === Shapes ===
    def rect(self, x, y, w, h, stroke=INK, fill=None, sw=2.0, radius="auto", dash=None,
             alpha=1.0):
        r = min(self._radius(w, h, radius), w / 2, h / 2)
        if r <= 0:
            verts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
            codes = [MPath.MOVETO] + [MPath.LINETO] * 3 + [MPath.CLOSEPOLY]
        else:
            verts = [
                (x + r, y), (x + w - r, y), (x + w, y), (x + w, y + r),
                (x + w, y + h - r), (x + w, y + h), (x + w - r, y + h),
                (x + r, y + h), (x, y + h), (x, y + h - r),
                (x, y + r), (x, y), (x + r, y), (x + r, y),
            ]
            codes = [
                MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
                MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
                MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
                MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.CLOSEPOLY,
            ]
        self._patch(verts, codes, stroke, fill, sw, dash, alpha=alpha)

    def poly(self, pts, stroke=INK, fill=None, sw=2.0, closed=True, dash=None, join="round",
             alpha=1.0):
        pts = [tuple(p) for p in pts]
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1)
        if closed:
            pts.append(pts[0])
            codes.append(MPath.CLOSEPOLY)
        self._patch(pts, codes, stroke, fill if closed else None, sw, dash, join, alpha)

    def line(self, pts, stroke=INK, sw=2.0, dash=None):
        self.poly(pts, stroke=stroke, fill=None, sw=sw, closed=False, dash=dash)

    def curve(self, pts, stroke=INK, sw=2.0, dash=None, fill=None, closed=False, alpha=1.0):
        verts, codes = self._spline(pts, closed)
        if closed:
            verts.append(verts[0])
            codes.append(MPath.CLOSEPOLY)
        self._patch(verts, codes, stroke, fill, sw, dash, alpha=alpha)

    @staticmethod
    def _spline(pts, closed=False):
        # Convert the points to a Catmull-Rom curve as Excalidraw does for curved lines
        p = [vec(q) for q in pts]
        n = len(p)
        verts, codes = [p[0]], [MPath.MOVETO]
        count = n if closed else n - 1
        for i in range(count):
            p0 = p[(i - 1) % n] if (closed or i > 0) else p[i]
            p1, p2 = p[i % n], p[(i + 1) % n]
            p3 = p[(i + 2) % n] if (closed or i + 2 < n) else p2
            verts += [p1 + (p2 - p0) / 6.0, p2 - (p3 - p1) / 6.0, p2]
            codes += [MPath.CURVE4] * 3
        return verts, codes

    def circle(self, cx, cy, r, stroke=INK, fill=None, sw=2.0, dash=None, alpha=1.0):
        k = 0.5522847498 * r
        verts = [
            (cx + r, cy), (cx + r, cy + k), (cx + k, cy + r), (cx, cy + r),
            (cx - k, cy + r), (cx - r, cy + k), (cx - r, cy),
            (cx - r, cy - k), (cx - k, cy - r), (cx, cy - r),
            (cx + k, cy - r), (cx + r, cy - k), (cx + r, cy), (cx + r, cy),
        ]
        codes = [MPath.MOVETO] + [MPath.CURVE4] * 12 + [MPath.CLOSEPOLY]
        self._patch(verts, codes, stroke, fill, sw, dash, alpha=alpha)

    def ellipse(self, cx, cy, rx, ry, stroke=INK, fill=None, sw=2.0, dash=None, alpha=1.0):
        pts = [(cx + rx * math.cos(t), cy + ry * math.sin(t))
               for t in np.linspace(0, 2 * math.pi, 73)[:-1]]
        self.curve(pts, stroke=stroke, sw=sw, dash=dash, fill=fill, closed=True, alpha=alpha)

    def arc(self, cx, cy, r, a0, a1, stroke=INK, sw=1.5, dash=None):
        steps = max(8, int(abs(a1 - a0) / 3))
        pts = [(cx + r * math.cos(math.radians(a)), cy - r * math.sin(math.radians(a)))
               for a in np.linspace(a0, a1, steps)]
        self.line(pts, stroke=stroke, sw=sw, dash=dash)

    def sector(self, cx, cy, r0, r1, a0, a1, stroke=BLUE, fill=BLUE_LIGHT, sw=1.5, dash=None,
               alpha=1.0):
        steps = max(8, int(abs(a1 - a0) / 3))
        outer = [(cx + r1 * math.cos(math.radians(a)), cy - r1 * math.sin(math.radians(a)))
                 for a in np.linspace(a0, a1, steps)]
        if r0 > 0:
            inner = [(cx + r0 * math.cos(math.radians(a)), cy - r0 * math.sin(math.radians(a)))
                     for a in np.linspace(a1, a0, steps)]
        else:
            inner = [(cx, cy)]
        self.poly(outer + inner, stroke=stroke, fill=fill, sw=sw, dash=dash, alpha=alpha)

    # === Arrows ===
    def _head(self, tip, direction, color, size=HEAD_SIZE):
        d = vec(direction)
        d = d / norm(d)
        tip = vec(tip)
        back = -d * size
        left = tip + rotate(back, HEAD_ANGLE)
        right = tip + rotate(back, -HEAD_ANGLE)
        self.poly([tip, left, right], stroke=color, fill=color, sw=1.0)

    def arrow(self, pts, stroke=INK, sw=2.0, curved=False, start=False, end=True,
              dash=None, head=HEAD_SIZE):
        pts = [vec(p) for p in pts]
        length = sum(norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1))
        size = min(head, 0.5 * length)
        if curved and len(pts) > 2:
            verts, _ = self._spline(pts)
            d_end, d_start = verts[-1] - verts[-2], verts[0] - verts[1]
        else:
            d_end, d_start = pts[-1] - pts[-2], pts[0] - pts[1]
        # Stop the shaft inside the head so the round cap stays hidden
        trimmed = [p.copy() for p in pts]
        if end:
            trimmed[-1] = pts[-1] - d_end / norm(d_end) * size * 0.6
        if start:
            trimmed[0] = pts[0] - d_start / norm(d_start) * size * 0.6
        if curved and len(pts) > 2:
            self.curve(trimmed, stroke=stroke, sw=sw, dash=dash)
        else:
            self.line(trimmed, stroke=stroke, sw=sw, dash=dash)
        if end:
            self._head(pts[-1], d_end, stroke, size)
        if start:
            self._head(pts[0], d_start, stroke, size)

    def link(self, p, q, gap_p=0.0, gap_q=0.0, **kw):
        # Draw an arrow between the points, shortened at both ends
        p, q = vec(p), vec(q)
        d = (q - p) / norm(q - p)
        self.arrow([p + d * gap_p, q - d * gap_q], **kw)

    # === Text ===
    def text(self, x, y, s, size=SIZE_LABEL, color=INK, ha="left", va="baseline",
             rotation=0.0):
        self.ax.text(x, y, s, fontproperties=self.font, fontsize=size * PT_PER_PX,
                     color=color, ha=ha, va=va, rotation=rotation,
                     rotation_mode="anchor", zorder=self._z())

    def text_mid(self, x, y, s, size=SIZE_LABEL, color=INK, ha="center"):
        # Place the baseline so the capital letters sit centred on y
        self.text(x, y + 0.3 * size, s, size=size, color=color, ha=ha)

    def lines(self, x, y_top, rows, size=SIZE_NOTE, color=INK, ha="left", gap=1.25):
        for k, row in enumerate(rows):
            self.text(x, y_top + 0.78 * size + k * gap * size, row, size=size,
                      color=color, ha=ha)

    def text_width(self, s, size=SIZE_LABEL):
        # Measure the advance of the string in canvas pixels, math between dollars included
        path = TextPath((0, 0), s, size=size * PT_PER_PX, prop=self.font)
        return path.get_extents().width / PT_PER_PX

    # === Composite glyphs ===
    def panel(self, x, y, w, h, title, subtitle=None):
        self.rect(x, y, w, h, stroke=GREY_SOFT, fill=GREY_BG, sw=1.0)
        self.rect(x + 14, y + 15, 5, 22, stroke=BLUE, fill=BLUE, sw=1.0, radius=2.5)
        self.text(x + 28, y + 33, title, size=SIZE_TITLE)
        if subtitle:
            self.text(x + 28, y + 56, subtitle, size=SIZE_NOTE, color=GREY_DARK)

    def viewpoint(self, p, deg, kind="sampled", size=16.0, half=28.0):
        # Draw the camera position and a short wedge along its view direction
        styles = {
            "sampled": (BLUE, BLUE_LIGHT, BLUE, 1.5, None),
            "selected": (BLUE_DARK, BLUE_MID, BLUE_DARK, 2.0, None),
            "faded": (GREY_LINE, GREY_SOFT, GREY_LINE, 1.2, None),
            "rejected": (GREY, WHITE, GREY, 1.5, "dashed"),
        }
        stroke, fill, dot, sw, dash = styles[kind]
        p = vec(p)
        tip_l = p + unit(deg + half) * size * 1.5
        tip_r = p + unit(deg - half) * size * 1.5
        self.poly([p, tip_l, tip_r], stroke=stroke, fill=fill, sw=sw,
                  dash="dotted" if dash else None)
        self.circle(p[0], p[1], 4.5 if kind != "selected" else 5.5, stroke=dot,
                    fill=dot if kind != "rejected" else WHITE, sw=sw)

    def fov(self, p, deg, half, r0, r1, stroke=BLUE, fill=BLUE_LIGHT, sw=1.0, alpha=0.6,
            dash=None):
        self.sector(p[0], p[1], r0, r1, deg - half, deg + half, stroke=stroke, fill=fill,
                    sw=sw, alpha=alpha, dash=dash)

    def takeoff(self, p, label=r"$v_0$", side="right", size=SIZE_LABEL):
        p = vec(p)
        self.rect(p[0] - 7, p[1] - 7, 14, 14, stroke=INK, fill=INK, sw=1.0, radius=3)
        if not label:
            return
        offsets = {"right": (14, 0, "left"), "left": (-14, 0, "right"),
                   "above": (0, -20, "center"), "below": (0, 21, "center")}
        dx, dy, ha = offsets[side]
        self.text_mid(p[0] + dx, p[1] + dy, label, size=size, ha=ha)

    def cross(self, p, size=7.0, color=GREY_DARK, sw=2.0):
        x, y = p
        self.line([(x - size, y - size), (x + size, y + size)], stroke=color, sw=sw)
        self.line([(x - size, y + size), (x + size, y - size)], stroke=color, sw=sw)

    def check(self, p, size=7.0, color=CYAN_DARK, sw=2.2):
        x, y = p
        self.line([(x - size, y), (x - size * 0.3, y + size * 0.7), (x + size, y - size * 0.8)],
                  stroke=color, sw=sw)

    def normal(self, p, deg, length=34.0, color=CYAN_DARK, label=None, sw=1.8, head=11,
               label_gap=12):
        p = vec(p)
        q = p + unit(deg) * length
        self.arrow([p, q], stroke=color, sw=sw, head=head)
        if label:
            r = q + unit(deg) * label_gap
            self.text_mid(r[0], r[1], label, size=SIZE_LABEL, color=color)

    def chip(self, x, y, w, h, s, stroke=CYAN, fill=CYAN_SOFT, color=CYAN_DARK,
             size=SIZE_NOTE):
        self.rect(x, y, w, h, stroke=stroke, fill=fill, sw=1.2)
        self.text_mid(x + w / 2, y + h / 2, s, size=size, color=color)

    def badge(self, p, s, r=11.0, stroke=BLUE_DARK, fill=WHITE, color=BLUE_DARK,
              size=SIZE_SMALL, sw=1.5):
        self.circle(p[0], p[1], r, stroke=stroke, fill=fill, sw=sw)
        self.text_mid(p[0], p[1], s, size=size, color=color)

    def ground(self, x0, x1, y, label=None, hatch=True):
        self.line([(x0, y), (x1, y)], stroke=GREY_DARK, sw=2.0)
        if hatch:
            for x in np.arange(x0 + 6, x1, 14):
                self.line([(x, y + 2), (x - 9, y + 11)], stroke=GREY_LINE, sw=1.2)
        if label:
            self.text(x1 - 4, y + 26, label, size=SIZE_SMALL, color=GREY_DARK, ha="right")

    def dim(self, p, q, label, side=1.0, offset=0.0, color=GREY_DARK, size=SIZE_NOTE,
            label_gap=14.0, head=9.0):
        # Draw a dimension line with a head at each end and its label beside the middle
        p, q = vec(p), vec(q)
        d = (q - p) / norm(q - p)
        n = np.array([d[1], -d[0]]) * side
        a, b = p + n * offset, q + n * offset
        self.arrow([a, b], stroke=color, sw=1.2, start=True, head=head)
        m = (a + b) / 2 + n * label_gap
        self.text_mid(m[0], m[1], label, size=size, color=color)

    def angle(self, c, r, a0, a1, label=None, color=GREY_DARK, label_r=None, size=SIZE_NOTE,
              sw=1.3):
        self.arc(c[0], c[1], r, a0, a1, stroke=color, sw=sw)
        if label:
            mid = (a0 + a1) / 2
            q = vec(c) + unit(mid) * (label_r or r + 14)
            self.text_mid(q[0], q[1], label, size=size, color=color)

    def legend(self, x, y, items, size=SIZE_NOTE, gap=30):
        # Draw a glyph and a label per row, glyph drawers take the row centre
        for k, (draw, label) in enumerate(items):
            cy = y + k * gap
            draw(self, x + 14, cy)
            self.text_mid(x + 38, cy, label, size=size, color=INK, ha="left")

    # === Output ===
    def save(self, name, preview_dir=None):
        path = OUT_DIR / f"{name}.pdf"
        self.fig.savefig(path, format="pdf")
        if preview_dir:
            self.fig.savefig(Path(preview_dir) / f"{name}.png", format="png", dpi=110)
        plt.close(self.fig)
        return path


# =========================================================================
#   Chart, data axes drawn with the strokes of the illustrations
#
#   - Maps data to the canvas inside a plot box, each axis linear or log10
#   - Draws a light grid at the ticks, tick labels in Excalifont with the
#     powers of ten in Computer Modern, and the two axes as arrows
#   - Series are styled by a colour, a light fill, a mark shape and a dash
# =========================================================================
Style = namedtuple("Style", "color fill shape dash")


def mark(sk, p, shape, color, fill, r=4.5, sw=1.4):
    # Draw one data mark centred on p, a ring with a light fill
    x, y = float(p[0]), float(p[1])
    if shape == "circle":
        sk.circle(x, y, r, stroke=color, fill=fill, sw=sw)
    elif shape == "square":
        s = 0.9 * r
        sk.rect(x - s, y - s, 2 * s, 2 * s, stroke=color, fill=fill, sw=sw, radius=1.5)
    elif shape == "triangle":
        sk.poly([(x, y - 1.25 * r), (x + 1.15 * r, y + 0.8 * r), (x - 1.15 * r, y + 0.8 * r)],
                stroke=color, fill=fill, sw=sw)
    elif shape == "down":
        sk.poly([(x, y + 1.25 * r), (x + 1.15 * r, y - 0.8 * r), (x - 1.15 * r, y - 0.8 * r)],
                stroke=color, fill=fill, sw=sw)
    elif shape == "diamond":
        sk.poly([(x, y - 1.3 * r), (x + 1.3 * r, y), (x, y + 1.3 * r), (x - 1.3 * r, y)],
                stroke=color, fill=fill, sw=sw)


def glyph(sk, x, y, style, line=True):
    # Draw the legend glyph of a series, a short stroke through its mark
    if line:
        sk.line([(x - 13, y), (x + 13, y)], stroke=style.color, sw=2.2, dash=style.dash)
    mark(sk, (x, y), style.shape, style.color, style.fill)


def legend_row(sk, x, y, items, size=SIZE_NOTE, gap=22.0, line=True):
    # Lay out glyph and label pairs from left to right, the width of each label measured
    for style, label in items:
        glyph(sk, x + 14, y, style, line)
        sk.text_mid(x + 34, y, label, size=size, color=INK, ha="left")
        x += 34 + sk.text_width(label, size) + gap
    return x


def nice_ticks(lo, hi, count=4):
    # Return the round tick values that fall inside the range
    return [v for v in MaxNLocator(nbins=count, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
            if lo - 1e-9 <= v <= hi + 1e-9]


def decade_ticks(lo, hi):
    return [10.0 ** k for k in range(math.ceil(math.log10(lo) - 1e-9),
                                     math.floor(math.log10(hi) + 1e-9) + 1)]


def decade_label(v):
    return rf"$10^{{{int(round(math.log10(v)))}}}$"


class Chart:
    def __init__(self, sk, box, xlim, ylim, xlog=False, ylog=False):
        self.sk = sk
        self.x0, self.y0, self.w, self.h = box
        self.xlim, self.ylim = xlim, ylim
        self.xlog, self.ylog = xlog, ylog

    @staticmethod
    def _frac(v, lim, log):
        a, b = lim
        if log:
            v, a, b = math.log10(v), math.log10(a), math.log10(b)
        return (v - a) / (b - a)

    def px(self, x, y):
        return np.array([self.x0 + self._frac(x, self.xlim, self.xlog) * self.w,
                         self.y0 + self.h - self._frac(y, self.ylim, self.ylog) * self.h])

    def xpx(self, x):
        return self.x0 + self._frac(x, self.xlim, self.xlog) * self.w

    def ypx(self, y):
        return self.y0 + self.h - self._frac(y, self.ylim, self.ylog) * self.h

    def grid(self, xticks=(), yticks=(), xlabels=None, ylabels=None, xgrid=True):
        # Draw the grid lines first so every series stacks above them
        sk = self.sk
        bottom = self.y0 + self.h
        for v, s in zip(yticks, ylabels or [self._label(v, self.ylog) for v in yticks]):
            y = self.ypx(v)
            sk.line([(self.x0, y), (self.x0 + self.w, y)], stroke=GREY_GRID, sw=1.0)
            sk.text_mid(self.x0 - 9, y, s, size=SIZE_SMALL, color=GREY_DARK, ha="right")
        for v, s in zip(xticks, xlabels or [self._label(v, self.xlog) for v in xticks]):
            x = self.xpx(v)
            if xgrid:
                sk.line([(x, self.y0), (x, bottom)], stroke=GREY_GRID, sw=1.0)
            sk.text_mid(x, bottom + 19, s, size=SIZE_SMALL, color=GREY_DARK)

    @staticmethod
    def _label(v, log):
        return decade_label(v) if log else f"{v:g}"

    def axes(self, xlabel=None, ylabel=None, xarrow=True):
        # Draw both axes as arrows from the corner, the labels beside the tips
        sk = self.sk
        bottom = self.y0 + self.h
        if xarrow:
            sk.arrow([(self.x0, bottom), (self.x0 + self.w + 18, bottom)], stroke=GREY_DARK,
                     sw=1.5, head=10)
        else:
            sk.line([(self.x0, bottom), (self.x0 + self.w + 6, bottom)], stroke=GREY_DARK, sw=1.5)
        sk.arrow([(self.x0, bottom), (self.x0, self.y0 - 18)], stroke=GREY_DARK, sw=1.5, head=10)
        if xlabel:
            sk.text(self.x0 + self.w + 18, bottom + 46, xlabel, size=SIZE_NOTE, color=GREY_DARK,
                    ha="right")
        if ylabel:
            sk.text(self.x0 + 12, self.y0 - 10, ylabel, size=SIZE_NOTE, color=GREY_DARK)

    def path(self, xs, ys, style, sw=2.2):
        pts = [self.px(x, y) for x, y in zip(xs, ys)]
        if len(pts) > 1:
            self.sk.line(pts, stroke=style.color, sw=sw, dash=style.dash)

    def marks(self, xs, ys, style, r=4.5, sw=1.4, dx=0.0):
        for x, y in zip(xs, ys):
            p = self.px(x, y)
            mark(self.sk, (p[0] + dx, p[1]), style.shape, style.color, style.fill, r, sw)


def register_font():
    # Silence the low timestamp notes of the Computer Modern fonts of matplotlib
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    font_manager.fontManager.addfont(str(FONT_PATH))
