# =========================================================================
#   figures_intro.py, illustrations of chapter 1, the planning problem,
#   the five approaches of the taxonomy and the surface representations
#
#   - fig_problem shows the input and the output of the planning problem
#     on an isometric tower with real camera footprints
#   - One figure per approach: two-phase, SIP, HCPP, FC-Planner and the
#     joint formulations
#   - Every cover, footprint, region and tour is computed, not placed by
#     hand, so the drawings follow the definitions they illustrate
#
#   Usage:
#      imported by make_illustrations.py
# =========================================================================
import math
from itertools import permutations

import numpy as np

from sketch import (
    Sketch, FULL_WIDTH, SIZE_TITLE, SIZE_LABEL, SIZE_NOTE, SIZE_SMALL,
    INK, GREY_DARK, GREY, GREY_LINE, GREY_SOFT, WHITE,
    BLUE, BLUE_DARK, BLUE_MID, BLUE_LIGHT,
    CYAN, CYAN_DARK, CYAN_MID, CYAN_SOFT, CYAN_LIGHT,
    unit, angle_of, norm, vec, lerp, angle_between, closest_on_segment,
    point_in_poly, project_to_convex, seg_hits_poly, seg_hits_cell,
    best_tour, best_open_path, greedy_cover, minimal_covers, held_karp, outward_normal,
    free_path, trim_polyline,
)

ISO_COS = math.cos(math.radians(30.0))


# =========================================================================
#   Shared 2D scene, a rectangular building seen from above
#
#   - Boundary split into surface elements with outward normals
#   - Coverage test mirrors (R1) to (R3), a convex footprint needs no
#     occlusion test beyond the front facing condition
# =========================================================================
def building_elements(x0, y0, w, h, step):
    elems = []
    corners = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
    normals = [90.0, 0.0, -90.0, 180.0]
    for k in range(4):
        a, b = vec(corners[k]), vec(corners[(k + 1) % 4])
        count = max(1, int(round(norm(b - a) / step)))
        for i in range(count):
            elems.append((lerp(a, b, i / count), lerp(a, b, (i + 1) / count), normals[k]))
    return elems


def covers(p, deg, elem, half_fov=36.0, d_min=20.0, d_max=125.0, theta_max=60.0):
    a, b, n_deg = elem
    m = (a + b) / 2.0
    to_m = m - p
    dist = norm(to_m)
    if not d_min <= dist <= d_max:
        return False
    if angle_between(unit(deg), to_m) > half_fov:
        return False
    return angle_between(unit(n_deg), p - m) <= theta_max


def footprint_runs(covered, count):
    # Group the covered elements into runs that are contiguous on the boundary
    runs, run = [], []
    for k in range(count):
        if k in covered:
            run.append(k)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == count - 1:
        runs[0] = runs[-1] + runs[0]
        runs.pop()
    return runs


def gap_arrow(sk, p, q, gap_p=10.0, gap_q=10.0, **kw):
    sk.link(p, q, gap_p, gap_q, **kw)


# =========================================================================
#   Isometric projection of the tower in fig_problem
# =========================================================================
def iso_point(p, origin, scale):
    x, y, z = p
    return np.array([origin[0] + scale * ISO_COS * (x - y),
                     origin[1] + scale * (0.5 * (x + y) - z)])


def box_faces(lo, hi):
    # Return the faces seen from the viewer, front y, front x and top
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    face_y = [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]
    face_x = [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]
    top = [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    return face_y, face_x, top


def seg_hits_box(p, q, lo, hi, margin=0.0):
    # Clip the segment against the inflated box slabs
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    t0, t1 = 0.0, 1.0
    for k in range(3):
        lo_k, hi_k = lo[k] - margin, hi[k] + margin
        if abs(d[k]) < 1e-12:
            if not lo_k <= p[k] <= hi_k:
                return False
            continue
        ta, tb = (lo_k - p[k]) / d[k], (hi_k - p[k]) / d[k]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 > t1:
            return False
    return True


def face_footprint(cam, face, alpha_h, alpha_v):
    # Intersect the pinhole frustum with the face plane, clipped to the face
    axis, value, (a0, a1), (b0, b1) = face
    ia, ib = [i for i in range(3) if i != axis]
    dist = abs(cam[axis] - value)
    ha = dist * math.tan(math.radians(alpha_h / 2.0))
    hb = dist * math.tan(math.radians(alpha_v / 2.0))
    lo_a, hi_a = max(a0, cam[ia] - ha), min(a1, cam[ia] + ha)
    lo_b, hi_b = max(b0, cam[ib] - hb), min(b1, cam[ib] + hb)
    corners = []
    for ca, cb in ((lo_a, lo_b), (hi_a, lo_b), (hi_a, hi_b), (lo_a, hi_b)):
        p = [0.0, 0.0, 0.0]
        p[axis], p[ia], p[ib] = value, ca, cb
        corners.append(tuple(p))
    return corners


# =========================================================================
#   Chapter 1, the planning problem on an isometric tower
# =========================================================================
def fig_problem(preview):
    sk = Sketch(FULL_WIDTH, 500)
    scale = 26.5
    boxes = [((0.0, 0.0, 0.0), (6.0, 4.0, 5.0)), ((1.0, 0.5, 5.0), (4.0, 3.0, 8.0))]
    faces = {
        "base_x": (0, 6.0, (0.0, 4.0), (0.0, 5.0)),
        "base_y": (1, 4.0, (0.0, 6.0), (0.0, 5.0)),
        "upper_x": (0, 4.0, (0.5, 3.0), (5.0, 8.0)),
        "upper_y": (1, 3.0, (1.0, 4.0), (5.0, 8.0)),
        "upper_top": (2, 8.0, (1.0, 4.0), (0.5, 3.0)),
    }
    cams = [
        ((8.0, 2.0, 1.4), "base_x"), ((8.0, 2.0, 3.5), "base_x"),
        ((1.7, 6.0, 1.6), "base_y"), ((4.45, 6.0, 3.2), "base_y"),
        ((6.0, 1.75, 6.5), "upper_x"), ((2.5, 5.0, 6.5), "upper_y"),
        ((2.5, 1.75, 10.0), "upper_top"),
    ]
    v0 = (9.5, 6.5, 0.0)

    # Order the viewpoints by the shortest tour that clears both blocks
    nodes = [v0] + [c for c, _ in cams]

    def cost(a, b):
        p, q = np.array(nodes[a]), np.array(nodes[b])
        if any(seg_hits_box(p, q, lo, hi, margin=0.1) for lo, hi in boxes):
            return math.inf
        return float(np.linalg.norm(q - p))

    order, length = best_tour(nodes, 0, cost)
    assert math.isfinite(length), "the tour must clear the structure"

    # Fit the projected scene into the left part of the canvas
    pts3 = list(nodes)
    for lo, hi in boxes:
        pts3 += [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    raw = np.array([iso_point(p, (0.0, 0.0), scale) for p in pts3])
    origin = (290.0 - (raw[:, 0].min() + raw[:, 0].max()) / 2.0,
              255.0 - (raw[:, 1].min() + raw[:, 1].max()) / 2.0)

    def to_page(p):
        return iso_point(p, origin, scale)

    # Draw each block, then the footprints that lie on its faces
    prints = {k: face_footprint(c, faces[f], 75.0, 55.0) for k, (c, f) in enumerate(cams)}
    owners = [("base_x", "base_y"), ("upper_x", "upper_y", "upper_top")]
    for (lo, hi), owned in zip(boxes, owners):
        face_y, face_x, top = box_faces(lo, hi)
        sk.poly([to_page(p) for p in face_y], stroke=GREY_DARK, fill=GREY_SOFT, sw=1.8)
        sk.poly([to_page(p) for p in face_x], stroke=GREY_DARK, fill=GREY_LINE, sw=1.8)
        sk.poly([to_page(p) for p in top], stroke=GREY_DARK, fill=WHITE, sw=1.8)
        for k, (_, f) in enumerate(cams):
            if f in owned:
                sk.poly([to_page(p) for p in prints[k]], stroke=CYAN, fill=CYAN_SOFT, sw=1.5,
                        alpha=0.9)

    # Draw the frustum edges from every camera to its footprint corners
    for k, (c, _) in enumerate(cams):
        for corner in prints[k]:
            sk.line([to_page(c), to_page(corner)], stroke=BLUE_MID, sw=1.0)

    # Draw the tour, then the viewpoints with their visiting order
    page = [to_page(p) for p in nodes]
    for i in range(len(order)):
        a, b = order[i], order[(i + 1) % len(order)]
        gap_arrow(sk, page[a], page[b], 13.0 if a else 12.0, 13.0 if b else 12.0,
                  stroke=BLUE_DARK, sw=2.0, head=12)
    badge_side = {1: (22, 16), 2: (22, -16), 3: (-24, 14), 4: (-16, 22), 5: (24, -22),
                  6: (-24, -10), 7: (24, -8)}
    for rank, node in enumerate(order[1:], start=1):
        c, f = cams[node - 1]
        axis = faces[f][0]
        d = [0.0, 0.0, 0.0]
        d[axis] = 1.0 if faces[f][1] > c[axis] else -1.0
        tip = to_page(tuple(np.array(c) + np.array(d) * 0.6))
        deg = angle_of(tip - page[node])
        sk.viewpoint(page[node], deg, "selected", size=13.0)
        dx, dy = badge_side[node]
        sk.badge(page[node] + np.array([dx, dy]), str(rank), r=10.0, size=13)
    sk.takeoff(page[0], side="right")

    # Explain the input, the output and the goal beside the scene
    x_t = 590
    blocks = [
        ("Input", ["surface model of the structure,", "camera field of view and range,",
                   "safety distance"]),
        ("Output", ["ordered viewpoints, each a", "position and a camera direction"]),
        ("Goal", ["every visible surface point in an", "image, least flight and hover time"]),
    ]
    y = 46
    for title, rows in blocks:
        sk.text(x_t, y, title, size=SIZE_TITLE, color=BLUE_DARK)
        sk.lines(x_t, y + 8, rows, size=SIZE_NOTE)
        y += 30 + 20 * len(rows) + 18

    def glyph_structure(s, x, yy):
        s.rect(x - 11, yy - 8, 22, 16, stroke=GREY_DARK, fill=GREY_SOFT, sw=1.5, radius=2)

    def glyph_view(s, x, yy):
        s.viewpoint((x - 9, yy), 0.0, "selected", size=11.0)

    def glyph_print(s, x, yy):
        s.rect(x - 11, yy - 8, 22, 16, stroke=CYAN, fill=CYAN_SOFT, sw=1.5, radius=2)

    def glyph_tour(s, x, yy):
        s.arrow([(x - 13, yy), (x + 13, yy)], stroke=BLUE_DARK, sw=2.0, head=10)

    def glyph_takeoff(s, x, yy):
        s.takeoff((x, yy), label=None)

    sk.legend(x_t, y + 8, [
        (glyph_structure, "structure"),
        (glyph_view, "viewpoint, visiting order"),
        (glyph_print, "footprint of one image"),
        (glyph_tour, "tour"),
        (glyph_takeoff, r"take-off point $v_0$"),
    ])
    return sk


# =========================================================================
#   Chapter 1, two-phase approach: sampling, set cover, tour
# =========================================================================
def fig_two_phase(preview):
    sk = Sketch(FULL_WIDTH, 360)
    panel_w, gap, top = 300, 35, 10
    xs = [15, 15 + panel_w + gap, 15 + 2 * (panel_w + gap)]

    # Build the shared scene in panel coordinates
    bx, by, bw, bh = 95, 145, 110, 82
    elems = building_elements(bx, by, bw, bh, 28.0)
    cams = [
        ((108, 92), -90), ((152, 86), -95), ((196, 94), -90),
        ((118, 282), 90), ((176, 284), 95),
        ((40, 162), 0), ((44, 212), 5),
        ((262, 158), 180), ((258, 214), 178),
        ((52, 104), -42), ((252, 100), -140), ((250, 276), 140), ((54, 280), 40),
    ]
    cover_sets = [{k for k, e in enumerate(elems) if covers(vec(p), deg, e)} for p, deg in cams]
    universe = set(range(len(elems)))
    assert set().union(*cover_sets) == universe, "every surface element must be coverable"
    chosen = greedy_cover(cover_sets, universe)
    v0 = np.array([268.0, 300.0])
    pts = [v0] + [vec(cams[j][0]) for j in chosen]
    order, _ = best_tour(pts, 0)

    titles = [
        (r"(a) Sampled viewpoints $V$", "random, around the structure"),
        ("(b) Phase 1: set cover", r"$S \subseteq V$ by greedy or ILP"),
        ("(c) Phase 2: tour", r"over $S \cup \{v_0\}$, NN + 2-opt or LKH"),
    ]
    for idx, x in enumerate(xs):
        sk.panel(x, top, panel_w, 340, *titles[idx])
        off = np.array([x, top + 0.0])

        # Draw footprints of the chosen viewpoints under everything else
        if idx == 1:
            for j in chosen:
                p = vec(cams[j][0]) + off
                for run in footprint_runs(cover_sets[j], len(elems)):
                    chain = [elems[run[0]][0] + off] + [elems[k][1] + off for k in run]
                    sk.poly([p] + chain, stroke=BLUE, fill=BLUE_LIGHT, sw=1.0)

        sk.rect(x + bx, top + by, bw, bh, stroke=GREY_DARK, fill=GREY_SOFT, sw=2.0, radius=0)
        for a, b, _ in elems:
            sk.line([a + off, b + off], stroke=CYAN if idx == 0 else CYAN_DARK, sw=4.5)
            sk.circle(*(a + off), 2.2, stroke=WHITE, fill=WHITE, sw=0.5)

        if idx == 0:
            for p, deg in cams:
                sk.viewpoint(vec(p) + off, deg, "sampled")
            sk.text(x + bx + bw / 2, top + by + bh / 2 + 6, "structure", size=SIZE_NOTE,
                    color=GREY_DARK, ha="center")
            y_leg = top + 322
            sk.line([(x + 22, y_leg), (x + 46, y_leg)], stroke=CYAN, sw=4.5)
            sk.text_mid(x + 54, y_leg, "surface element", size=SIZE_SMALL, ha="left")
            sk.viewpoint((x + 178, y_leg), 0.0, "sampled", size=10.0)
            sk.text_mid(x + 204, y_leg, "viewpoint", size=SIZE_SMALL, ha="left")
        elif idx == 1:
            for j, (p, deg) in enumerate(cams):
                sk.viewpoint(vec(p) + off, deg, "selected" if j in chosen else "faded")
            sk.text(x + bx + bw / 2, top + by + bh / 2 + 6, f"|S| = {len(chosen)}",
                    size=SIZE_NOTE, color=GREY_DARK, ha="center")
            y_leg = top + 322
            sk.poly([(x + 22, y_leg), (x + 46, y_leg - 8), (x + 46, y_leg + 8)], stroke=BLUE,
                    fill=BLUE_LIGHT, sw=1.0)
            sk.text_mid(x + 54, y_leg, "footprint of a chosen viewpoint", size=SIZE_SMALL, ha="left")
        else:
            tour = [pts[k] + off for k in order] + [pts[order[0]] + off]
            for i in range(len(tour) - 1):
                gap_arrow(sk, tour[i], tour[i + 1], 9.0, 9.0, stroke=BLUE_DARK, sw=2.0, head=12)
            for j in chosen:
                sk.viewpoint(vec(cams[j][0]) + off, cams[j][1], "selected")
            sk.takeoff(v0 + off, side="right")
            y_leg = top + 322
            sk.arrow([(x + 22, y_leg), (x + 48, y_leg)], stroke=BLUE_DARK, sw=2.0, head=10)
            sk.text_mid(x + 56, y_leg, "tour", size=SIZE_SMALL, ha="left")
            sk.takeoff((x + 118, y_leg), label=None)
            sk.text_mid(x + 134, y_leg, r"take-off point $v_0$", size=SIZE_SMALL, ha="left")

    # Connect the panels with the grey flow arrows of the roadmap figure
    for k in range(2):
        x_a = xs[k] + panel_w + 6
        sk.arrow([(x_a, top + 170), (x_a + gap - 12, top + 170)], stroke=GREY, sw=2.0)
    return sk


# =========================================================================
#   Chapter 1, SIP: one viewpoint per element, resampled against the tour
#
#   - The region of an element is the slab between the two distance limits
#     cut by the incidence lines through both of its ends
#   - The quadratic program is a projection, the weighted mean of the two
#     tour neighbours and the old position onto the region
#   - The heading search follows the published code, a grid of headings
#     that keep the element in view, scored against the flight directions
# =========================================================================
SIP_D_MIN, SIP_D_MAX, SIP_THETA = 22.0, 70.0, 50.0
SIP_FOV, SIP_WEIGHT, SIP_YAW_STEP = 120.0, 1.0, math.degrees(0.2)


def sip_region(a, b, n_deg):
    # Intersect the distance slab with the incidence cones at both ends
    t = math.tan(math.radians(SIP_THETA))
    length = norm(b - a)
    along, out = (b - a) / length, unit(n_deg)
    assert length / (2.0 * t) < SIP_D_MIN, "the region must be a trapezoid"
    corners = ((SIP_D_MIN, length - SIP_D_MIN * t), (SIP_D_MIN, SIP_D_MIN * t),
               (SIP_D_MAX, SIP_D_MAX * t), (SIP_D_MAX, length - SIP_D_MAX * t))
    return [a + along * s + out * h for h, s in corners]


def sip_heading(g, elem, g_p, g_s):
    # Keep the element in view and turn the camera toward both flight directions
    a, b, _ = elem
    alpha_p, alpha_s = angle_of(g - g_p), angle_of(g_s - g)
    d_p, d_s = norm(g - g_p) + 1e-9, norm(g_s - g) + 1e-9

    def gap(x):
        x = abs(x) % 360.0
        return math.radians(min(x, 360.0 - x))

    best, best_cost = None, math.inf
    for psi in np.arange(-180.0, 180.0, SIP_YAW_STEP):
        if max(angle_between(unit(psi), a - g), angle_between(unit(psi), b - g)) > SIP_FOV / 2:
            continue
        cost = gap(psi - alpha_p) ** 2 / d_p + gap(psi - alpha_s) ** 2 / d_s
        if cost <= best_cost:
            best, best_cost = psi, cost
    assert best is not None, "some heading must keep the element in view"
    return best


def fig_sip(preview):
    sk = Sketch(FULL_WIDTH, 404)
    panel_w, gap, top = 300, 35, 10
    xs = [15, 15 + panel_w + gap, 15 + 2 * (panel_w + gap)]

    # Phase 1 puts each viewpoint on the normal of its element at mid range
    bx, by, bw, bh = 104, 162, 92, 70
    elems = building_elements(bx, by, bw, bh, 40.0)
    regions = [sip_region(a, b, n) for a, b, n in elems]
    d_mid = (SIP_D_MIN + SIP_D_MAX) / 2.0
    old = [(a + b) / 2.0 + unit(n) * d_mid for a, b, n in elems]
    assert all(point_in_poly(p, r) for p, r in zip(old, regions)), "the start must be admissible"
    v0 = np.array([262.0, 302.0])

    def solve(points):
        return held_karp(lambda i, j: norm(points[i] - points[j]), len(points))

    nodes_old = [v0] + old
    order_old, len_old = solve(nodes_old)

    # Phase 2 moves every viewpoint against its neighbours on the previous tour
    rank = {node: k for k, node in enumerate(order_old)}
    count = len(order_old)
    nbrs = [(nodes_old[order_old[rank[i + 1] - 1]], nodes_old[order_old[(rank[i + 1] + 1) % count]])
            for i in range(len(elems))]
    new = [project_to_convex((g_p + g_s + SIP_WEIGHT * old[i]) / (2.0 + SIP_WEIGHT), regions[i])
           for i, (g_p, g_s) in enumerate(nbrs)]
    heads = [sip_heading(new[i], elems[i], *nbrs[i]) for i in range(len(elems))]

    # Phase 3 solves the tour again on the moved viewpoints
    nodes_new = [v0] + new
    order_new, len_new = solve(nodes_new)

    # Keep the flying direction of the first tour so the panels compare directly
    def turn(nodes, order):
        pts = [nodes[k] for k in order]
        return sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))

    if turn(nodes_new, order_new) * turn(nodes_old, order_old) < 0:
        order_new = order_new[:1] + order_new[1:][::-1]
    drop = 100.0 * (len_old - len_new) / len_old
    assert drop > 0.0, "the example must shorten the tour"

    titles = [
        ("(a) Phase 1: initialise", "one viewpoint per element, first tour"),
        ("(b) Phase 2: resample", "QP toward the two tour neighbours"),
        ("(c) Phase 3: new tour", "new edge costs, LKH again"),
    ]
    hi = 0
    for idx, x in enumerate(xs):
        sk.panel(x, top, panel_w, 340, *titles[idx])
        off = np.array([x, top + 0.0])

        # Draw the region of the highlighted element or the previous tour underneath
        g_p, g_s = nbrs[hi]
        if idx == 1:
            sk.poly([p + off for p in regions[hi]], stroke=BLUE, fill=BLUE_LIGHT, sw=1.4,
                    dash="dashed")
            sk.line([g_p + off, old[hi] + off, g_s + off], stroke=GREY_LINE, sw=1.5, dash="dashed")
            sk.line([g_p + off, new[hi] + off, g_s + off], stroke=BLUE, sw=1.8)
        if idx == 2:
            ring = [nodes_old[k] + off for k in order_old + order_old[:1]]
            sk.line(ring, stroke=GREY_LINE, sw=1.5, dash="dashed")

        sk.rect(x + bx, top + by, bw, bh, stroke=GREY_DARK, fill=GREY_SOFT, sw=2.0, radius=0)
        for k, (a, b, _) in enumerate(elems):
            sk.line([a + off, b + off], stroke=CYAN_DARK if idx == 1 and k == hi else CYAN,
                    sw=6.0 if idx == 1 and k == hi else 4.5)
        for a, _, _ in elems:
            sk.circle(*(a + off), 2.2, stroke=WHITE, fill=WHITE, sw=0.5)

        y_leg = top + 322
        if idx == 0:
            tour = [nodes_old[k] + off for k in order_old + order_old[:1]]
            for i in range(len(tour) - 1):
                gap_arrow(sk, tour[i], tour[i + 1], 9.0, 9.0, stroke=BLUE_DARK, sw=2.0, head=12)
            for p, (_, _, n) in zip(old, elems):
                sk.viewpoint(p + off, n + 180.0, "sampled")
            sk.text(x + bx + bw / 2, top + by + bh / 2 + 6, "structure", size=SIZE_NOTE,
                    color=GREY_DARK, ha="center")
            sk.line([(x + 22, y_leg), (x + 46, y_leg)], stroke=CYAN, sw=4.5)
            sk.text_mid(x + 54, y_leg, "surface element", size=SIZE_SMALL, ha="left")
            sk.viewpoint((x + 178, y_leg), 0.0, "sampled", size=10.0)
            sk.text_mid(x + 204, y_leg, "viewpoint", size=SIZE_SMALL, ha="left")
        elif idx == 1:
            # Draw the previous positions last so no camera wedge hides them
            for i in range(len(elems)):
                sk.line([old[i] + off, new[i] + off], stroke=GREY_DARK, sw=1.2)
                sk.viewpoint(new[i] + off, heads[i], "selected")
            for p in old:
                sk.circle(*(p + off), 4.5, stroke=GREY_DARK, fill=WHITE, sw=1.4)
            for p, label, dx in ((g_p, r"$g_p$", -20), (g_s, r"$g_s$", 20)):
                sk.text_mid(p[0] + off[0] + dx, p[1] + off[1], label, size=SIZE_LABEL,
                            color=BLUE_DARK)
            sk.lines(x + 60, top + 92, ["admissible", "region"], size=SIZE_SMALL,
                     color=BLUE_DARK, ha="right")
            sk.circle(x + 30, y_leg, 4.5, stroke=GREY_DARK, fill=WHITE, sw=1.4)
            sk.text_mid(x + 42, y_leg, r"previous $g^{k-1}$", size=SIZE_SMALL, ha="left")
            sk.viewpoint((x + 158, y_leg), 0.0, "selected", size=10.0)
            sk.text_mid(x + 184, y_leg, r"resampled $g^{k}$", size=SIZE_SMALL, ha="left")
        else:
            tour = [nodes_new[k] + off for k in order_new + order_new[:1]]
            for i in range(len(tour) - 1):
                gap_arrow(sk, tour[i], tour[i + 1], 9.0, 9.0, stroke=BLUE_DARK, sw=2.0, head=12)
            for p in new:
                sk.circle(*(p + off), 5.5, stroke=BLUE_DARK, fill=BLUE_DARK, sw=2.0)
            sk.lines(x + bx + bw / 2, top + by + bh / 2 - 14,
                     ["tour", f"{drop:.0f} % shorter"], size=SIZE_SMALL, color=GREY_DARK,
                     ha="center")
            sk.arrow([(x + 22, y_leg), (x + 48, y_leg)], stroke=BLUE_DARK, sw=2.0, head=10)
            sk.text_mid(x + 56, y_leg, "new tour", size=SIZE_SMALL, ha="left")
            sk.line([(x + 150, y_leg), (x + 176, y_leg)], stroke=GREY_LINE, sw=1.5,
                    dash="dashed")
            sk.text_mid(x + 184, y_leg, "previous tour", size=SIZE_SMALL, ha="left")
        sk.takeoff(v0 + off, side="right")

    # Connect the phases, then loop from the new tour back to the resampling
    for k in range(2):
        x_a = xs[k] + panel_w + 6
        sk.arrow([(x_a, top + 170), (x_a + gap - 12, top + 170)], stroke=GREY, sw=2.0)
    y_loop = top + 362
    x_b, x_c = xs[1] + panel_w / 2, xs[2] + panel_w / 2
    sk.arrow([(x_c, top + 346), (x_c, y_loop), (x_b, y_loop), (x_b, top + 346)], stroke=GREY,
             sw=2.0)
    sk.text((x_b + x_c) / 2, y_loop + 22, r"repeat (b) and (c) for $N_{\max}$ iterations",
            size=SIZE_NOTE, color=GREY_DARK, ha="center")
    return sk


# =========================================================================
#   Chapter 1, HCPP: multi-resolution subspaces, their order, local paths
# =========================================================================
def reflex_vertices(poly):
    area = 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1]
                     - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
    out = []
    for i in range(len(poly)):
        a, b, c = vec(poly[i - 1]), vec(poly[i]), vec(poly[(i + 1) % len(poly)])
        e1, e2 = b - a, c - b
        if (e1[0] * e2[1] - e1[1] * e2[0]) * area < 0:
            out.append(b)
    return out


def clip_edge_to_cell(a, b, x0, y0, size):
    # Return the part of the edge inside the square, or None
    a, b = vec(a), vec(b)
    d = b - a
    t0, t1 = 0.0, 1.0
    for k, lo, hi in ((0, x0, x0 + size), (1, y0, y0 + size)):
        if abs(d[k]) < 1e-12:
            if not lo < a[k] < hi:
                return None
            continue
        ta, tb = (lo - a[k]) / d[k], (hi - a[k]) / d[k]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    if t1 - t0 < 1e-6:
        return None
    return a + d * t0, a + d * t1


def route_arrow(sk, route, gap_a=0.0, gap_b=0.0, **kw):
    # Draw a polyline route as a single arrow, trimmed at both ends
    pts = trim_polyline(route, gap_a, gap_b)
    if len(pts) > 1:
        sk.arrow(pts, **kw)


def fig_hcpp(preview):
    sk = Sketch(FULL_WIDTH, 400)
    pw, ph = 480, 380
    xs = [15, 505]
    building = [(100, 125), (200, 125), (200, 245), (280, 245), (280, 125), (380, 125),
                (380, 310), (100, 310)]
    notch = [(200, 125), (280, 125), (280, 245), (200, 245)]
    edges = [(building[i], building[(i + 1) % len(building)]) for i in range(len(building))]
    gx, gy, size, cols, rows = 30, 80, 140, 3, 2

    # Refine the coarse cells that reach the narrow notch, keep cells with surface
    cells = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = gx + c * size, gy + r * size
            fine = any(seg_hits_cell(notch[i], notch[(i + 1) % 4], x0, y0, size) for i in range(4))
            half = size / 2
            parts = [(x0 + i * half, y0 + j * half, half) for j in range(2) for i in range(2)] \
                if fine else [(x0, y0, size)]
            for px, py, ps in parts:
                pieces = [clip_edge_to_cell(a, b, px, py, ps) for a, b in edges]
                pieces = [(p, k) for k, p in enumerate(pieces) if p is not None]
                cells.append({"box": (px, py, ps), "fine": fine, "pieces": pieces})
    active = [c for c in cells if c["pieces"]]

    # Anchor each subspace in its free part and order the subspaces from v0
    for cell in active:
        px, py, ps = cell["box"]
        free = [np.array([px + i, py + j]) for i in np.arange(3, ps, 6) for j in np.arange(3, ps, 6)
                if not point_in_poly((px + i, py + j), building)]
        in_notch = [q for q in free if point_in_poly(q, notch)]
        if cell["fine"] and in_notch:
            free = in_notch
        mean = np.mean(free, axis=0)
        cell["anchor"] = min(free, key=lambda q: norm(q - mean))
    v0 = np.array([16.0, 360.0])
    anchors = [v0] + [c["anchor"] for c in active]

    def anchor_cost(a, b):
        return free_path(anchors[a], anchors[b], building, gap=11.0)[1]

    order, _ = held_karp(anchor_cost, len(anchors), 0)

    titles = [("(a) Upper level: subspaces", "multi-resolution cells, order fixed first"),
              ("(b) Lower level: local paths", "sampled in each cell, joined in order")]
    for idx, x in enumerate(xs):
        sk.panel(x, 10, pw, ph, *titles[idx])
        off = np.array([x, 10.0])
        if idx == 0:
            for cell in active:
                px, py, ps = cell["box"]
                sk.rect(px + off[0], py + off[1], ps, ps, stroke=None,
                        fill=CYAN_SOFT if cell["fine"] else BLUE_LIGHT, sw=0, radius=0)
        for cell in cells:
            px, py, ps = cell["box"]
            sk.rect(px + off[0], py + off[1], ps, ps, stroke=GREY_LINE, fill=None,
                    sw=1.0 if cell["fine"] else 1.3, radius=0,
                    dash="dotted" if cell["fine"] else "dashed")
        sk.poly([vec(p) + off for p in building], stroke=GREY_DARK, fill=GREY_SOFT, sw=2.0)
        for a, b in edges:
            sk.line([vec(a) + off, vec(b) + off], stroke=CYAN_DARK, sw=3.5)

        if idx == 0:
            for i in range(len(order)):
                a, b = order[i], order[(i + 1) % len(order)]
                route, _ = free_path(anchors[a], anchors[b], building, gap=11.0)
                route_arrow(sk, [r + off for r in route], 11.0 if a else 9.0, 11.0 if b else 9.0,
                            stroke=BLUE_DARK, sw=1.5, head=9)
            for rank, k in enumerate(order[1:], start=1):
                sk.badge(anchors[k] + off, str(rank), r=10.0, size=13)
            sk.takeoff(v0 + off, label=None)
            y_leg = 10 + 366
            sk.rect(x + 190, y_leg - 8, 16, 16, stroke=GREY_LINE, fill=BLUE_LIGHT, sw=1.0, radius=0)
            sk.text_mid(x + 214, y_leg, "coarse cell", size=SIZE_SMALL, ha="left")
            sk.rect(x + 318, y_leg - 8, 16, 16, stroke=GREY_LINE, fill=CYAN_SOFT, sw=1.0, radius=0)
            sk.text_mid(x + 342, y_leg, "fine cell", size=SIZE_SMALL, ha="left")
            continue

        # Sample viewpoints in front of the surface pieces of every cell
        groups = []
        for cell in active:
            views = []
            for (a, b), k in cell["pieces"]:
                n = outward_normal(building, k)
                count = max(1, int(math.ceil(norm(b - a) / 70.0)))
                for i in range(count):
                    views.append((lerp(a, b, (i + 0.5) / count) + n * 20.0, angle_of(-n)))
            groups.append(views)

        # Join the cells in the fixed order, each local path from its entry point
        path_pts, local_segments, junctions = [v0], [], []
        for k in order[1:]:
            pts_local = [v[0] for v in groups[k - 1]]
            prev = path_pts[-1]
            entry = min(range(len(pts_local)),
                        key=lambda i: free_path(prev, pts_local[i], building, gap=11.0)[1])
            rest = [i for i in range(len(pts_local)) if i != entry]
            seq, _ = best_open_path(pts_local, entry, None, rest)
            junctions.append((prev, pts_local[seq[0]]))
            local_segments += [(pts_local[seq[i]], pts_local[seq[i + 1]]) for i in range(len(seq) - 1)]
            path_pts += [pts_local[i] for i in seq]
        junctions.append((path_pts[-1], v0))
        for p, q in junctions:
            route, _ = free_path(p, q, building, gap=11.0)
            sk.line([r + off for r in route], stroke=BLUE, sw=1.6, dash="dashed")
        for p, q in local_segments:
            route, _ = free_path(p, q, building, gap=11.0)
            sk.line([r + off for r in route], stroke=BLUE_DARK, sw=2.2)
        for views in groups:
            for p, deg in views:
                sk.viewpoint(p + off, deg, "selected", size=9.0, half=30.0)
        sk.takeoff(v0 + off, label=None)
        y_leg = 10 + 366
        sk.line([(x + 250, y_leg), (x + 276, y_leg)], stroke=BLUE_DARK, sw=2.2)
        sk.text_mid(x + 284, y_leg, "in a cell", size=SIZE_SMALL, ha="left")
        sk.line([(x + 360, y_leg), (x + 386, y_leg)], stroke=BLUE, sw=1.6, dash="dashed")
        sk.text_mid(x + 394, y_leg, "join", size=SIZE_SMALL, ha="left")
    for x in xs:
        sk.text_mid(x + 30, 10 + 366, r"$v_0$", size=SIZE_LABEL, ha="left")
    return sk


# =========================================================================
#   Chapter 1, FC-Planner on a T-shaped structure seen in section
# =========================================================================
T_SHAPE = [(52, 132), (183, 132), (183, 170), (137, 170), (137, 295), (98, 295), (98, 170),
           (52, 170)]
T_JUNCTION = (117.5, 151.0)
T_BRANCHES = {
    "A": ((62.0, 151.0), T_JUNCTION),
    "B": (T_JUNCTION, (173.0, 151.0)),
    "C": (T_JUNCTION, (117.5, 285.0)),
}
T_ZONES = {
    "A": [(14, 96), (117.5, 96), (117.5, 151), (98, 170), (98, 214), (14, 214)],
    "B": [(117.5, 96), (221, 96), (221, 214), (137, 214), (137, 170), (117.5, 151)],
    "C": [(98, 170), (117.5, 151), (137, 170), (137, 214), (176, 214), (176, 338), (59, 338),
          (59, 214), (98, 214)],
}


def t_branch(p):
    # Assign a surface point to a branch with the cuts through the junction
    if p[1] > 170.0 + 1e-6:
        return "C"
    return "A" if p[0] < T_JUNCTION[0] else "B"


def perimeter_samples(poly, spacing, start_offset=0.0):
    out = []
    carry = start_offset
    for i in range(len(poly)):
        a, b = vec(poly[i]), vec(poly[(i + 1) % len(poly)])
        length = norm(b - a)
        s = carry
        while s < length - 1e-9:
            out.append((lerp(a, b, s / length), i))
            s += spacing
        carry = s - length
    return out


def t_visible(view, deg, sample, edge, d_max=90.0, half_fov=45.0, theta_max=60.0):
    to_s = sample - view
    if norm(to_s) > d_max or angle_between(unit(deg), to_s) > half_fov:
        return False
    if angle_between(outward_normal(T_SHAPE, edge), view - sample) > theta_max:
        return False
    return not seg_hits_poly(view, sample - to_s / norm(to_s) * 1.0, T_SHAPE, steps=160)


def fig_fcplanner(preview):
    sk = Sketch(FULL_WIDTH, 390)
    pw, ph, top = 235, 370, 10
    xs = [15 + k * (pw + 10) for k in range(4)]
    junction = vec(T_JUNCTION)
    dist = 36.0

    # Cast a ray per surface sample from the foot point on its branch
    samples = perimeter_samples(T_SHAPE, 22.0, 11.0)
    views = []
    for p, edge in samples:
        a, b = T_BRANCHES[t_branch(p)]
        foot = closest_on_segment(p, a, b)
        d = (p - foot) / norm(p - foot)
        views.append({"pos": p + d * dist, "deg": angle_of(-d), "target": p, "foot": foot,
                      "branch": t_branch(p), "pos0": p + d * dist, "deg0": angle_of(-d)})
    ray_count = len(views)

    # Count the fine samples each viewpoint sees, then prune by attraction
    fine = perimeter_samples(T_SHAPE, 4.0, 2.0)
    for v in views:
        v["sees"] = {k for k, (q, e) in enumerate(fine) if t_visible(v["pos"], v["deg"], q, e)}
    rank = sorted(range(len(views)), key=lambda j: (-len(views[j]["sees"]), j))
    alive, pulls = set(range(len(views))), []
    for pos, j in enumerate(rank):
        if j not in alive:
            continue
        caught = [i for i in rank[pos + 1:]
                  if i in alive and norm(views[i]["pos"] - views[j]["pos"]) <= 40.0]
        if not caught:
            continue
        # Pull the viewpoint towards the caught ones, weighted by what each sees
        group = [j] + caught
        weight = np.array([len(views[k]["sees"]) for k in group], float)
        views[j]["old"] = views[j]["pos"].copy()
        views[j]["pos"] = np.sum([views[k]["pos"] * w for k, w in zip(group, weight)], axis=0) \
            / weight.sum()
        heading = np.sum([unit(views[k]["deg"]) * w for k, w in zip(group, weight)], axis=0)
        views[j]["deg"] = angle_of(heading)
        views[j]["sees"] = {k for k, (q, e) in enumerate(fine)
                            if t_visible(views[j]["pos"], views[j]["deg"], q, e)}
        for i in caught:
            alive.discard(i)
            pulls.append((i, j))

    # Add a viewpoint for each sample left uncovered after the pruning
    extra = []
    for k in range(len(fine)):
        if any(k in views[j]["sees"] for j in alive):
            continue
        q, edge = fine[k]
        n = outward_normal(T_SHAPE, edge)
        views.append({"pos": q + n * dist, "deg": angle_of(-n), "target": q, "foot": None,
                      "branch": t_branch(q)})
        views[-1]["sees"] = {m for m, (r, e) in enumerate(fine)
                             if t_visible(views[-1]["pos"], views[-1]["deg"], r, e)}
        extra.append(len(views) - 1)
        alive.add(len(views) - 1)
    kept = sorted(alive)
    assert set().union(*(views[j]["sees"] for j in kept)) == set(range(len(fine)))

    # Plan the global order over the branch centres, then the local open paths
    v0 = np.array([26.0, 104.0])
    names = list("ABC")
    centres = {n: np.mean([views[j]["pos"] for j in kept if views[j]["branch"] == n], axis=0)
               for n in names}
    glob_order, _ = best_tour([v0] + [centres[n] for n in names], 0)
    seq_names = [names[k - 1] for k in glob_order[1:]]

    def route_len(p, q):
        return free_path(p, q, T_SHAPE, gap=10.0)[1]

    tour_pts, local_routes, joins = [v0], [], []
    for idx, name in enumerate(seq_names):
        members = [j for j in kept if views[j]["branch"] == name]
        prev = tour_pts[-1]
        nxt = centres[seq_names[idx + 1]] if idx + 1 < len(seq_names) else v0
        first = min(members, key=lambda j: route_len(prev, views[j]["pos"]))
        others = [j for j in members if j != first]
        last = min(others, key=lambda j: norm(views[j]["pos"] - nxt)) if others else None
        middle = [j for j in others if j != last]
        best, best_len = None, math.inf
        for perm in permutations(middle):
            seq = [first, *perm] + ([last] if last is not None else [])
            length = sum(route_len(views[seq[i]]["pos"], views[seq[i + 1]]["pos"])
                         for i in range(len(seq) - 1))
            if length < best_len - 1e-9:
                best, best_len = seq, length
        joins.append((prev, views[best[0]]["pos"]))
        local_routes += [(views[best[i]]["pos"], views[best[i + 1]]["pos"])
                         for i in range(len(best) - 1)]
        tour_pts += [views[j]["pos"] for j in best]
    joins.append((tour_pts[-1], v0))

    titles = [("(a) Skeleton", "split at the junction"), ("(b) Rays", "interior and viewpoints"),
              ("(c) Pruning", "attract weaker ones"), ("(d) Hierarchical tour", "ATSP, then local")]
    zone_fill = {"A": CYAN_LIGHT, "B": BLUE_LIGHT, "C": GREY_SOFT}
    badge_at = {"A": (32, 197), "B": (203, 197), "C": (159, 268)}
    for idx, x in enumerate(xs):
        sk.panel(x, top, pw, ph, *titles[idx])
        off = np.array([x, top], float)
        if idx in (0, 3):
            for name, poly in T_ZONES.items():
                sk.poly([vec(p) + off for p in poly], stroke=None, fill=zone_fill[name], sw=0)
        sk.poly([vec(p) + off for p in T_SHAPE], stroke=CYAN_DARK, fill=WHITE if idx == 0 else GREY_SOFT,
                sw=3.0)

        if idx == 0:
            for corner in ((98.0, 170.0), (137.0, 170.0), (117.5, 132.0)):
                sk.line([junction + off, vec(corner) + off], stroke=GREY_DARK, sw=1.3, dash="dashed")
            for a, b in T_BRANCHES.values():
                sk.line([vec(a) + off, vec(b) + off], stroke=INK, sw=2.2)
                for t_k in np.linspace(0.0, 1.0, 4)[:-1]:
                    q = lerp(b, a, 1.0 - t_k) if norm(vec(a) - junction) < 1e-6 else lerp(a, b, t_k)
                    sk.circle(q[0] + off[0], q[1] + off[1], 2.6, stroke=INK, fill=INK, sw=1.0)
            sk.circle(*(junction + off), 6.0, stroke=INK, fill=WHITE, sw=2.2)
            for name, p in badge_at.items():
                sk.badge(vec(p) + off, name, r=11.0, stroke=GREY_DARK, color=GREY_DARK, size=14)
            sk.text(x + pw / 2, top + 357, "junction of degree 3", size=SIZE_SMALL,
                    color=GREY_DARK, ha="center")
        elif idx == 1:
            for v in views[:ray_count]:
                sk.line([v["foot"] + off, v["target"] + off], stroke=GREY, sw=1.0, dash="dotted")
                sk.line([v["target"] + off, v["pos0"] + off], stroke=BLUE, sw=1.0)
            for v in views[:ray_count]:
                sk.viewpoint(v["pos0"] + off, v["deg0"], "sampled", size=8.0, half=30.0)
            sk.text(x + pw / 2, top + 357, f"{ray_count} rays, {ray_count} viewpoints",
                    size=SIZE_SMALL, color=GREY_DARK, ha="center")
        elif idx == 2:
            for i, j in pulls:
                gap_arrow(sk, views[i]["pos0"] + off, views[j]["pos"] + off, 6.0, 8.0,
                          stroke=GREY, sw=1.2, head=7)
            for i, _ in pulls:
                sk.viewpoint(views[i]["pos0"] + off, views[i]["deg0"], "faded", size=8.0, half=30.0)
            for j in kept:
                sk.viewpoint(views[j]["pos"] + off, views[j]["deg"], "selected", size=8.0, half=30.0)
            for j in extra:
                p = views[j]["pos"] + off
                sk.text_mid(p[0] + 11, p[1] - 11, "+", size=SIZE_LABEL, color=BLUE_DARK)
            sk.text(x + pw / 2, top + 357, f"{len(kept) - len(extra)} of {ray_count} kept, "
                    f"{len(extra)} added (+)", size=SIZE_SMALL, color=GREY_DARK, ha="center")
        else:
            for p, q in joins:
                route, _ = free_path(p, q, T_SHAPE, gap=10.0)
                sk.line([r + off for r in route], stroke=BLUE, sw=1.5, dash="dashed")
            for p, q in local_routes:
                route, _ = free_path(p, q, T_SHAPE, gap=10.0)
                sk.line([r + off for r in route], stroke=BLUE_DARK, sw=2.0)
            for j in kept:
                sk.viewpoint(views[j]["pos"] + off, views[j]["deg"], "selected", size=8.0, half=30.0)
            for name, p in badge_at.items():
                sk.badge(vec(p) + off, name, r=11.0, stroke=GREY_DARK, color=GREY_DARK, size=14)
            sk.takeoff(v0 + off, side="above", size=SIZE_NOTE)
            order_text = "order " + r" $\to$ ".join(seq_names)
            sk.text(x + pw / 2 + 14, top + 357, order_text, size=SIZE_SMALL, color=GREY_DARK,
                    ha="center")
    return sk


# =========================================================================
#   Chapter 1, joint optimisation: covering tour and TSP with neighbourhoods
# =========================================================================
def ellipse_point(c, rx, ry, t):
    return np.array([c[0] + rx * math.cos(t), c[1] + ry * math.sin(t)])


def best_touch(prev, nxt, c, rx, ry):
    # Minimise the detour through an ellipse, on the segment when it crosses
    s = np.linspace(0.0, 1.0, 401)[:, None]
    seg = vec(prev)[None, :] * (1.0 - s) + vec(nxt)[None, :] * s
    inside = ((seg[:, 0] - c[0]) / rx) ** 2 + ((seg[:, 1] - c[1]) / ry) ** 2 <= 1.0 + 1e-9
    if inside.any():
        idx = np.nonzero(inside)[0]
        return seg[(idx[0] + idx[-1]) // 2]
    t = np.linspace(0.0, 2.0 * math.pi, 1441)[:-1]
    ring = np.stack([c[0] + rx * np.cos(t), c[1] + ry * np.sin(t)], axis=1)
    cost = np.hypot(*(ring - vec(prev)).T) + np.hypot(*(ring - vec(nxt)).T)
    return ring[int(np.argmin(cost))]


def tspn_tour(centres, rx, ry):
    # Try every cyclic order, refine the touch points by coordinate descent
    best, best_len, best_pts = None, math.inf, None
    for perm in permutations(range(1, len(centres))):
        if perm[0] > perm[-1]:
            continue
        order = [0, *perm]
        pts = [vec(centres[k]) for k in order]
        for _ in range(30):
            for i in range(len(order)):
                pts[i] = best_touch(pts[i - 1], pts[(i + 1) % len(order)], centres[order[i]], rx, ry)
        length = sum(norm(pts[i] - pts[(i + 1) % len(pts)]) for i in range(len(pts)))
        if length < best_len - 1e-6:
            best, best_len, best_pts = order, length, pts
    return best, best_pts, best_len


def fig_joint(preview):
    sk = Sketch(FULL_WIDTH, 400)
    pw, ph = 480, 380
    xs = [15, 505]

    # Solve the covering tour exactly over the inclusion minimal covers
    cand = [(80, 272), (242, 158), (306, 135), (99, 214), (268, 257), (366, 253), (202, 217),
            (372, 114), (362, 187)]
    targets = [(393, 216), (269, 135), (294, 223), (64, 298), (120, 279), (227, 247), (357, 221),
               (338, 112), (297, 295), (100, 174)]
    radius = 56.0
    sets = [{i for i, w in enumerate(targets) if norm(vec(w) - vec(v)) <= radius} for v in cand]
    universe = set(range(len(targets)))
    best = None
    for pick in minimal_covers(sets, universe, forced=(0,)):
        nodes = sorted(pick)
        order, length = best_tour([cand[k] for k in nodes], 0)
        if best is None or length < best[2] - 1e-9:
            best = (nodes, [nodes[k] for k in order], length)
    visit, order, _ = best

    sk.panel(xs[0], 10, pw, ph, "(a) Covering tour", r"visit part of $V$, cover every $w \in W$")
    off = np.array([xs[0], 10.0])
    for k in visit:
        sk.circle(cand[k][0] + off[0], cand[k][1] + off[1], radius, stroke=BLUE_MID,
                  fill=BLUE_LIGHT, sw=1.0, alpha=0.6)
    tour = [vec(cand[k]) + off for k in order] + [vec(cand[order[0]]) + off]
    for i in range(len(tour) - 1):
        gap_arrow(sk, tour[i], tour[i + 1], 9.0, 9.0, stroke=BLUE_DARK, sw=2.0, head=11)
    for w in targets:
        sk.circle(w[0] + off[0], w[1] + off[1], 5.0, stroke=CYAN_DARK, fill=CYAN_MID, sw=1.5)
    for k, v in enumerate(cand):
        if k == 0:
            continue
        on = k in visit
        sk.rect(v[0] + off[0] - 6, v[1] + off[1] - 6, 12, 12, stroke=BLUE_DARK if on else GREY,
                fill=BLUE_DARK if on else WHITE, sw=1.5, radius=2)
    sk.takeoff(vec(cand[0]) + off, side="left")
    anchor = vec(cand[2])
    sk.dim(anchor + off, anchor + unit(30) * radius + off, r"$R$", side=1.0, label_gap=11.0, head=8)

    y_leg = 10 + 360
    sk.rect(xs[0] + 24, y_leg - 6, 12, 12, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.5, radius=2)
    sk.text_mid(xs[0] + 44, y_leg, r"visited, in $V$", size=SIZE_SMALL, ha="left")
    sk.rect(xs[0] + 168, y_leg - 6, 12, 12, stroke=GREY, fill=WHITE, sw=1.5, radius=2)
    sk.text_mid(xs[0] + 188, y_leg, r"not visited", size=SIZE_SMALL, ha="left")
    sk.circle(xs[0] + 304, y_leg, 5.0, stroke=CYAN_DARK, fill=CYAN_MID, sw=1.5)
    sk.text_mid(xs[0] + 318, y_leg, r"in $W$, to cover", size=SIZE_SMALL, ha="left")

    # Solve the TSP with neighbourhoods over translates of a single ellipse
    centres = [(95, 150), (215, 112), (355, 128), (418, 262), (262, 300), (118, 292)]
    rx, ry = 50.0, 28.0
    _, touch, _ = tspn_tour(centres, rx, ry)
    sk.panel(xs[1], 10, pw, ph, "(b) TSP with neighbourhoods", "one point in each region")
    off = np.array([xs[1], 10.0])
    for c in centres:
        sk.ellipse(c[0] + off[0], c[1] + off[1], rx, ry, stroke=BLUE, fill=BLUE_LIGHT, sw=1.5,
                   dash="dashed")
    loop = [p + off for p in touch] + [touch[0] + off]
    for i in range(len(loop) - 1):
        gap_arrow(sk, loop[i], loop[i + 1], 7.0, 7.0, stroke=BLUE_DARK, sw=2.0, head=11)
    for p in touch:
        sk.circle(p[0] + off[0], p[1] + off[1], 5.0, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.0)
    sk.ellipse(xs[1] + 30, y_leg, 14, 8, stroke=BLUE, fill=BLUE_LIGHT, sw=1.2, dash="dashed")
    sk.text_mid(xs[1] + 52, y_leg, "region, translates of one ellipse", size=SIZE_SMALL, ha="left")
    sk.circle(xs[1] + 318, y_leg, 5.0, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.0)
    sk.text_mid(xs[1] + 332, y_leg, "point on the tour", size=SIZE_SMALL, ha="left")
    return sk


# =========================================================================
#   Chapter 1, three representations of one surface in section
# =========================================================================
def profile_y(x):
    return 262.0 - 100.0 * math.exp(-((x - 140.0) / 55.0) ** 2) \
        - 34.0 * math.exp(-((x - 248.0) / 24.0) ** 2)


def fig_representations(preview):
    sk = Sketch(FULL_WIDTH, 330)
    pw, ph = 310, 310
    xs = [15, 345, 675]
    x_lo, x_hi = 24.0, 286.0
    dense = [np.array([x, profile_y(x)]) for x in np.linspace(x_lo, x_hi, 263)]
    body = dense + [np.array([x_hi, 300.0]), np.array([x_lo, 300.0])]
    titles = [("(a) Triangle mesh", "facets, normal from vertex order"),
              ("(b) Point cloud", "no adjacency between points"),
              ("(c) Surface voxels", "cells the surface crosses")]
    rng = np.random.default_rng(7)
    for idx, x in enumerate(xs):
        sk.panel(x, 10, pw, ph, *titles[idx])
        off = np.array([x, 10.0])
        sk.poly([p + off for p in body], stroke=None, fill=GREY_SOFT, sw=0)
        if idx == 0:
            knots = [24, 54, 84, 112, 140, 168, 196, 222, 248, 268, 286]
            verts = [np.array([k, profile_y(k)]) for k in knots]
            sk.line([v + off for v in verts], stroke=CYAN_DARK, sw=3.0)
            for a, b in zip(verts[:-1], verts[1:]):
                d = (b - a) / norm(b - a)
                sk.normal((a + b) / 2 + off, angle_of(np.array([d[1], -d[0]])), length=22, head=8,
                          sw=1.5)
            for v in verts:
                sk.circle(v[0] + off[0], v[1] + off[1], 3.6, stroke=INK, fill=WHITE, sw=1.5)
        elif idx == 1:
            arc = np.cumsum([0.0] + [norm(dense[i + 1] - dense[i]) for i in range(len(dense) - 1)])
            spots = (np.arange(38) + rng.uniform(0.15, 0.85, 38)) * arc[-1] / 38.0
            cloud = []
            for s in spots:
                i = min(int(np.searchsorted(arc, s)), len(dense) - 1)
                cloud.append(dense[i] + rng.normal(0.0, 1.5, 2))
            query = min(cloud, key=lambda q: abs(q[0] - 92.0))
            near = [q for q in cloud if norm(q - query) <= 30.0]
            mean = np.mean(near, axis=0)
            tangent = np.linalg.svd(np.array(near) - mean)[2][0]
            n = np.array([tangent[1], -tangent[0]])
            n = -n if n[1] > 0 else n
            sk.circle(query[0] + off[0], query[1] + off[1], 30.0, stroke=BLUE, fill=BLUE_LIGHT,
                      sw=1.2, alpha=0.6, dash="dashed")
            sk.line([mean - tangent * 40 + off, mean + tangent * 40 + off], stroke=GREY_DARK,
                    sw=1.2, dash="dashed")
            for q in cloud:
                sk.circle(q[0] + off[0], q[1] + off[1], 2.8, stroke=CYAN_DARK, fill=CYAN_DARK, sw=0.8)
            sk.normal(query + off, angle_of(n), length=40, head=9, sw=1.8, label=r"$\mathbf{n}$",
                      label_gap=12)
            sk.lines(x + 150, 10 + 236, ["neighbourhood,", "normal by PCA"], size=SIZE_SMALL,
                     color=GREY_DARK)
        else:
            cell = 22.0
            hit = set()
            for a, b in zip(dense[:-1], dense[1:]):
                for cx in range(int(min(a[0], b[0]) // cell) - 1, int(max(a[0], b[0]) // cell) + 2):
                    for cy in range(int(min(a[1], b[1]) // cell) - 1, int(max(a[1], b[1]) // cell) + 2):
                        if seg_hits_cell(a, b, cx * cell, cy * cell, cell):
                            hit.add((cx, cy))
            for gx_line in np.arange(cell, 300.0, cell):
                sk.line([(gx_line + off[0], 132 + off[1]), (gx_line + off[0], 300 + off[1])],
                        stroke=GREY_SOFT, sw=1.0)
            for gy_line in np.arange(cell * 6, 300.0, cell):
                sk.line([(cell + off[0], gy_line + off[1]), (13 * cell + off[0], gy_line + off[1])],
                        stroke=GREY_SOFT, sw=1.0)
            for cx, cy in sorted(hit):
                sk.rect(cx * cell + off[0], cy * cell + off[1], cell, cell, stroke=CYAN,
                        fill=CYAN_SOFT, sw=1.2, radius=0)
            sk.line([p + off for p in dense], stroke=GREY_DARK, sw=1.2)
            segs = list(zip(dense[:-1], dense[1:]))
            for cx, cy in sorted(hit):
                c = np.array([(cx + 0.5) * cell, (cy + 0.5) * cell])
                a, b = min(segs, key=lambda s: norm(closest_on_segment(c, *s) - c))
                d = (b - a) / norm(b - a)
                sk.normal(c + off, angle_of(np.array([d[1], -d[0]])), length=17, head=7, sw=1.4)
    return sk


FIGURES = {
    "problem": fig_problem,
    "two_phase": fig_two_phase,
    "sip": fig_sip,
    "hcpp": fig_hcpp,
    "fcplanner": fig_fcplanner,
    "joint": fig_joint,
    "representations": fig_representations,
}
