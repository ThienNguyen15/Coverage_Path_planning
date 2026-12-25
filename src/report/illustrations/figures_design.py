# =========================================================================
#   figures_design.py, illustrations of chapter 3, the steps of the method
#   and the data structures behind them
#
#   - Pipeline of the seven steps with its inputs and the two phases
#   - Normalisation of the mesh, the two-sided ray test and the voxels
#   - Viewpoint sampling, normal-offset with seeding and the rigid camera
#   - Occlusion test by DDA, greedy with a bucket queue, repair of a
#     blocked tour edge on the coarse grid and one 2-opt move
#
#   Usage:
#      imported by make_illustrations.py
# =========================================================================
import math

import numpy as np

from sketch import (
    Sketch, FULL_WIDTH, SIZE_LABEL, SIZE_NOTE, SIZE_SMALL,
    INK, GREY_DARK, GREY, GREY_LINE, GREY_SOFT, GREY_BG, WHITE,
    BLUE, BLUE_DARK, BLUE_MID, BLUE_LIGHT,
    CYAN, CYAN_DARK, CYAN_STRONG, CYAN_MID, CYAN_SOFT, CYAN_LIGHT,
    unit, angle_of, norm, vec, angle_between, closest_on_segment, point_in_poly,
    seg_hits_cell, seg_hits_poly, dist_to_boundary, dda_cells, astar_grid,
    box_offset, box_distance,
)


# =========================================================================
#   Chapter 3, pipeline of the proposed method
# =========================================================================
def icon_box(sk, x, y, kind):
    sk.rect(x, y, 46, 46, stroke=CYAN, fill=WHITE, sw=1.8)
    cx, cy = x + 23, y + 23
    if kind == "voxels":
        for dx, dy, fill in ((-9, 4, CYAN_STRONG), (3, 4, CYAN_MID), (-3, -8, CYAN_SOFT)):
            sk.rect(cx + dx - 6, cy + dy - 6, 12, 12, stroke=CYAN_DARK, fill=fill, sw=1.3, radius=2)
    elif kind == "sample":
        sk.line([(cx - 15, cy + 12), (cx + 15, cy + 12)], stroke=CYAN_DARK, sw=2.0)
        for dx, dy in ((-12, -10), (0, -14), (12, -8)):
            sk.line([(cx + dx, cy + dy), (cx + dx * 0.3, cy + 12)], stroke=CYAN, sw=1.2, dash="dotted")
            sk.circle(cx + dx, cy + dy, 3.4, stroke=CYAN_DARK, fill=CYAN_MID, sw=1.2)
    elif kind == "visibility":
        sk.poly([(cx - 15, cy), (cx + 12, cy - 11), (cx + 12, cy + 11)], stroke=CYAN_DARK,
                fill=CYAN_SOFT, sw=1.3)
        sk.circle(cx - 15, cy, 3.5, stroke=CYAN_DARK, fill=CYAN_DARK, sw=1.0)
        sk.line([(cx + 15, cy - 13), (cx + 15, cy + 13)], stroke=CYAN_DARK, sw=2.2)
    elif kind == "cover":
        for r in range(3):
            for c in range(3):
                on = (r + c) % 2 == 0
                sk.rect(cx - 15 + c * 10, cy - 15 + r * 10, 9, 9, stroke=CYAN_DARK,
                        fill=CYAN_STRONG if on else WHITE, sw=1.0, radius=1.5)
    elif kind == "distance":
        sk.rect(cx - 4, cy - 6, 8, 12, stroke=GREY_DARK, fill=GREY_SOFT, sw=1.0, radius=1)
        sk.arrow([(cx - 15, cy + 8), (cx - 6, cy - 12), (cx + 6, cy - 12), (cx + 15, cy + 8)],
                 stroke=CYAN_DARK, sw=1.6, curved=True, head=8)
    elif kind == "tour":
        pts = [(cx - 14, cy - 4), (cx - 3, cy - 14), (cx + 13, cy - 8), (cx + 11, cy + 10),
               (cx - 6, cy + 13)]
        sk.poly(pts, stroke=CYAN_DARK, fill=None, sw=1.6)
        for p in pts:
            sk.circle(p[0], p[1], 3.0, stroke=CYAN_DARK, fill=CYAN_MID, sw=1.0)
    elif kind == "evaluate":
        for k, h in enumerate((10, 18, 26)):
            sk.rect(cx - 14 + k * 10, cy + 13 - h, 8, h, stroke=CYAN_DARK,
                    fill=CYAN_MID if k < 2 else CYAN_STRONG, sw=1.0, radius=1.5)


def step_card(sk, x, y, w, h, step, title, rows, output, icon):
    sk.rect(x, y, w, h, stroke=CYAN, fill=CYAN_LIGHT, sw=2.0)
    icon_box(sk, x + 12, y + 12, icon)
    sk.text(x + 70, y + 28, f"STEP {step}", size=SIZE_SMALL, color=CYAN_DARK)
    sk.text(x + 70, y + 52, title, size=20)
    sk.line([(x + 12, y + 70), (x + w - 12, y + 70)], stroke=CYAN_MID, sw=1.0)
    sk.lines(x + 14, y + 76, rows, size=SIZE_NOTE)
    sk.chip(x + 10, y + h - 40, w - 20, 30, output)


def input_card(sk, x, y, w, title, rows, icon):
    sk.rect(x, y, w, 78, stroke=BLUE, fill=BLUE_LIGHT, sw=2.0)
    sk.rect(x + 8, y + 17, 44, 44, stroke=BLUE, fill=WHITE, sw=1.8)
    cx, cy = x + 30, y + 39
    if icon == "mesh":
        sk.poly([(cx - 14, cy + 11), (cx, cy - 14), (cx + 14, cy + 11)], stroke=BLUE,
                fill=BLUE_MID, sw=1.4)
        sk.line([(cx - 7, cy - 1.5), (cx + 7, cy - 1.5), (cx, cy + 11), (cx - 7, cy - 1.5)],
                stroke=BLUE, sw=1.2)
    elif icon == "camera":
        sk.rect(cx - 14, cy - 8, 22, 17, stroke=BLUE_DARK, fill=BLUE_MID, sw=1.4, radius=3)
        sk.poly([(cx + 8, cy), (cx + 15, cy - 7), (cx + 15, cy + 7)], stroke=BLUE_DARK,
                fill=BLUE_DARK, sw=1.0)
        sk.circle(cx - 3, cy + 0.5, 4.0, stroke=BLUE_DARK, fill=WHITE, sw=1.3)
    elif icon == "limits":
        sk.circle(cx, cy, 13, stroke=BLUE, fill=None, sw=1.4, dash="dotted")
        sk.circle(cx, cy, 5, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.0)
    sk.text(x + 62, y + 30, title, size=17, color=BLUE_DARK)
    sk.lines(x + 62, y + 38, rows, size=SIZE_SMALL + 1)


def fig_pipeline(preview):
    sk = Sketch(FULL_WIDTH, 640)
    card_w, card_h, gap = 224, 196, 22
    x0 = (FULL_WIDTH - 4 * card_w - 3 * gap) / 2
    xs = [x0 + k * (card_w + gap) for k in range(4)]
    y_in, y1, y2 = 12, 140, 400

    # Draw the inputs, every arrow ends at a step that reads the input
    input_card(sk, xs[0], y_in, card_w, "Mesh model", ["surface in triangles,", "watertight or not"], "mesh")
    input_card(sk, xs[1], y_in, card_w, "Safety limits",
               [r"$r_{\mathrm{safe}}$, ground $z_g + h_{\mathrm{safe}}$",
                r"pitch $[\varphi_{\min}, \varphi_{\max}]$"], "limits")
    input_card(sk, xs[2], y_in, card_w, "Camera",
               [r"FOV $\alpha_h \times \alpha_v$, range", r"$[d_{\min}, d_{\max}]$, $\theta_{\max}$"], "camera")
    for k in range(3):
        cx = xs[k] + card_w / 2
        sk.arrow([(cx, y_in + 80), (cx, y1 - 6)], stroke=BLUE, sw=1.5)
    sk.arrow([(xs[2] + 40, y_in + 80), (xs[1] + card_w - 40, y1 - 6)], stroke=BLUE, sw=1.5)

    # Frame both phases, the labels stay outside the frames
    sk.rect(xs[1] - 9, y1 - 14, 3 * card_w + 2 * gap + 18, card_h + 24, stroke=BLUE,
            fill=None, sw=1.5, dash="dashed")
    sk.text(xs[3] + card_w + 9, y1 - 22, "Phase 1: viewpoint set", size=SIZE_NOTE, color=BLUE_DARK,
            ha="right")
    sk.rect(xs[2] - 9, y2 - 10, 2 * card_w + gap + 18, card_h + 20, stroke=BLUE,
            fill=None, sw=1.5, dash="dashed")
    sk.text(xs[3] + card_w + 9, y2 + card_h + 30, "Phase 2: tour", size=SIZE_NOTE, color=BLUE_DARK,
            ha="right")

    steps_top = [
        (0, "Normalise", ["two-sided ray test,", "exact voxelisation"], r"voxel model $C$, normals", "voxels"),
        (1, "Sample", ["normal-offset, seeding,", r"reachable from $v_0$"], r"$V$, $N = \eta m$", "sample"),
        (2, "Visibility", ["spatial hashing,", "3D-DDA on a bit grid"], r"$A$ and $P^{\star}$", "visibility"),
        (3, "Set cover", ["greedy: full recompute,", "lazy or bucket queue,", "then pruning"], r"cover $S$", "cover"),
    ]
    for k, (step, title, rows, out, icon) in enumerate(steps_top):
        step_card(sk, xs[k], y1, card_w, card_h, step, title, rows, out, icon)
    for k in range(3):
        sk.arrow([(xs[k] + card_w + 3, y1 + 98), (xs[k + 1] - 3, y1 + 98)], stroke=GREY, sw=2.0)

    steps_bottom = [
        (3, 4, "Distances", [r"Euclid on $S \cup \{v_0\}$,", "repair with A* on a grid"], r"matrix $d$",
         "distance"),
        (2, 5, "Tour", ["nearest neighbour", "+ 2-opt, LKH"], r"permutation $\pi$", "tour"),
        (1, 6, "Evaluate", ["coverage and overlap,", "turns and flight time"], "metrics of the plan", "evaluate"),
    ]
    for col, step, title, rows, out, icon in steps_bottom:
        step_card(sk, xs[col], y2, card_w, card_h, step, title, rows, out, icon)
    sk.arrow([(xs[3] + card_w / 2, y1 + card_h + 3), (xs[3] + card_w / 2, y2 - 3)],
             stroke=GREY, sw=2.0)
    for col in (3, 2):
        sk.arrow([(xs[col] - 3, y2 + 98), (xs[col - 1] + card_w + 3, y2 + 98)], stroke=GREY, sw=2.0)

    # List the optima, bounds and published results each phase is measured against
    sk.rect(xs[0], y2, card_w, card_h, stroke=GREY_SOFT, fill=GREY_BG, sw=1.0)
    sk.text(xs[0] + 14, y2 + 30, "Reference values", size=17, color=GREY_DARK)
    sk.lines(xs[0] + 14, y2 + 42, [
        r"set cover: ILP optimum,",
        r"LP bound $\lceil \mathrm{OPT}_{\mathrm{LP}} \rceil$",
        r"tour: DFJ, Held-Karp,",
        r"MST lower bound",
        r"coverage: FC-Planner",
        r"published results",
    ], size=SIZE_SMALL + 1, color=GREY_DARK)
    return sk


# =========================================================================
#   Chapter 3, normalisation of the mesh, rays and voxels
# =========================================================================
def cross2(u, v):
    return u[0] * v[1] - u[1] * v[0]


def ray_hit(p, deg, segments):
    # Return the nearest point where the ray meets a segment, None when it escapes
    p, d = vec(p), unit(deg)
    best, hit = math.inf, None
    for a, b in segments:
        a, b = vec(a), vec(b)
        e = b - a
        den = cross2(d, e)
        if abs(den) < 1e-12:
            continue
        t = cross2(a - p, e) / den
        s = cross2(a - p, d) / den
        if 1e-6 < t < best and -1e-9 <= s <= 1.0 + 1e-9:
            best, hit = t, p + d * t
    return hit


def ray_is_open(p, deg, faces, ground):
    # Call a ray open when it escapes or lands on the ground with free space above
    hit = ray_hit(p, deg, faces + [ground])
    if hit is None:
        return True, None
    on_ground = abs(hit[1] - ground[0][1]) < 1e-6
    if on_ground and ray_hit(hit + np.array([0.0, -1e-3]), 90.0, faces) is None:
        return True, hit
    return False, hit


def segment_samples(a, b, step):
    a, b = vec(a), vec(b)
    length = norm(b - a)
    count = int((length - step / 2) // step) + 1
    return [a + (b - a) * (step / 2 + k * step) / length for k in range(count)]


def upward_normal(a, b):
    e = (vec(b) - vec(a)) / norm(vec(b) - vec(a))
    n = np.array([e[1], -e[0]])
    return n if n[1] < 0 else -n


def fig_normalisation(preview):
    sk = Sketch(FULL_WIDTH, 460)
    sk.panel(15, 10, 480, 440, "(a) Two-sided ray test", "open rays choose the side of the normal")
    ground = ((35.0, 360.0), (475.0, 360.0))
    left, right, roof, slab = 250.0, 430.0, 150.0, 255.0
    walls = [((left, roof), (left, 360.0)), ((right, roof), (right, 360.0)), ((left, roof), (right, roof))]
    floor = ((left, slab), (right, slab))
    faces = walls + [floor]

    # Draw the closed building and its interior floor, the floor is the removed face
    sk.ground(35, 475, 360.0)
    sk.line([(left, 360.0), (left, roof), (right, roof), (right, 360.0)], stroke=GREY_DARK, sw=3.0)
    sk.line([floor[0], floor[1]], stroke=GREY, sw=2.4, dash="dashed")
    sk.text_mid(372, 282, "removed", size=SIZE_SMALL, color=GREY_DARK, ha="left")

    # Shoot the rays of both half spaces from a wall sample and from a floor sample
    s1, s2 = np.array([left, 200.0]), np.array([340.0, slab])
    fans = [(s1, [130.0, 160.0, 200.0, 235.0]), (s1, [-55.0, -20.0, 20.0, 55.0]),
            (s2, [60.0, 90.0, 120.0]), (s2, [-60.0, -90.0, -120.0])]
    counts = []
    for p, degs in fans:
        opened = 0
        for deg in degs:
            ok, hit = ray_is_open(p, deg, faces, ground)
            opened += ok
            if ok and hit is None:
                sk.arrow([p, p + unit(deg) * 95], stroke=BLUE, sw=1.6, head=10)
            elif ok:
                sk.arrow([p, hit], stroke=BLUE, sw=1.6, head=10)
                sk.arrow([hit, hit + np.array([0.0, -46.0])], stroke=BLUE, sw=1.3, dash="dotted", head=8)
            else:
                sk.line([p, hit], stroke=GREY_LINE, sw=1.4)
                sk.circle(hit[0], hit[1], 3.0, stroke=GREY_DARK, fill=GREY_DARK, sw=1.0)
        counts.append(opened)
    assert counts == [4, 0, 0, 0], counts
    sk.text_mid(118, 200, "4 open", size=SIZE_SMALL, color=BLUE_DARK)
    sk.text_mid(395, 218, "0 open", size=SIZE_SMALL, color=GREY_DARK)

    # Turn the normal of the wall to the side with more open rays
    sk.arrow([s1, s1 + unit(0.0) * 44], stroke=GREY, sw=1.8, dash="dashed", head=9)
    sk.cross(s1 + unit(0.0) * 56, size=4.0)
    sk.normal(s1, 180.0, length=46, color=CYAN_DARK, sw=2.6, head=11)
    for p in (s1, s2):
        sk.circle(p[0], p[1], 4.0, stroke=INK, fill=WHITE, sw=1.6)

    # Explain the glyphs of the ray test
    rows = [(386, 40, "open ray"), (408, 40, "blocked ray, end marked"), (430, 40, "ground hit, free above"),
            (386, 272, "normal turned outward"), (408, 272, "normal of the mesh"),
            (430, 272, "face with no open ray")]
    for y, x, label in rows:
        sk.text_mid(x + 52, y, label, size=SIZE_SMALL, ha="left")
    sk.arrow([(40, 386), (76, 386)], stroke=BLUE, sw=1.6, head=9)
    sk.line([(40, 408), (72, 408)], stroke=GREY_LINE, sw=1.4)
    sk.circle(72, 408, 3.0, stroke=GREY_DARK, fill=GREY_DARK, sw=1.0)
    sk.arrow([(58, 440), (58, 422)], stroke=BLUE, sw=1.3, dash="dotted", head=7)
    sk.line([(44, 440), (72, 440)], stroke=GREY_DARK, sw=2.0)
    sk.arrow([(306, 386), (272, 386)], stroke=CYAN_DARK, sw=2.4, head=10)
    sk.arrow([(272, 408), (302, 408)], stroke=GREY, sw=1.8, dash="dashed", head=8)
    sk.cross((310, 408), size=3.5)
    sk.line([(272, 430), (308, 430)], stroke=GREY, sw=2.4, dash="dashed")

    # Voxelise a sharp edge, dense samples first, then the exact segment and cell test
    sk.panel(505, 10, 480, 440, "(b) Exact voxelisation", "dense samples, then the separating axis test")
    size, gx, gy, cols, rows_n = 30.0, 530.0, 92.0, 14, 9
    a, r, b = np.array([540.0, 347.0]), np.array([754.0, 168.0]), np.array([946.0, 300.0])
    segs = [(a, r), (r, b)]
    samples = segment_samples(a, r, 8.0) + segment_samples(r, b, 8.0)

    def cell_of(p):
        return int((p[0] - gx) // size), int((p[1] - gy) // size)

    by_sample = {cell_of(p) for p in samples}
    exact = {(i, j) for i in range(cols) for j in range(rows_n)
             if any(seg_hits_cell(p, q, gx + i * size, gy + j * size, size) for p, q in segs)}
    corner = exact - by_sample
    assert by_sample <= exact and len(corner) == 2, corner
    bottom = gy + rows_n * size
    sk.poly([a, r, b, (b[0], bottom), (a[0], bottom)], stroke=None, fill=GREY_SOFT, sw=0)
    for i, j in sorted(by_sample):
        sk.rect(gx + i * size, gy + j * size, size, size, stroke=CYAN, fill=CYAN_SOFT, sw=1.0, radius=0)
    for i in range(cols + 1):
        sk.line([(gx + i * size, gy), (gx + i * size, bottom)], stroke=GREY_LINE, sw=0.6)
    for j in range(rows_n + 1):
        sk.line([(gx, gy + j * size), (gx + cols * size, gy + j * size)], stroke=GREY_LINE, sw=0.6)
    for i, j in sorted(corner):
        sk.rect(gx + i * size, gy + j * size, size, size, stroke=CYAN_DARK, fill=CYAN_MID, sw=2.4, radius=0)
    sk.line([a, r, b], stroke=GREY_DARK, sw=2.2)
    for p in samples:
        sk.circle(p[0], p[1], 1.7, stroke=INK, fill=INK, sw=0.6)

    # Take each cell normal from the nearest segment, compare with the PCA fit at the edge
    ridge = cell_of(r)
    for i, j in sorted(exact):
        centre = np.array([gx + (i + 0.5) * size, gy + (j + 0.5) * size])
        p, q = min(segs, key=lambda s: norm(closest_on_segment(centre, s[0], s[1]) - centre))
        sk.arrow([centre, centre + upward_normal(p, q) * 17], stroke=CYAN_DARK, sw=1.5, head=7)
    inside = np.array([p for p in samples if cell_of(p) == ridge])
    spread = np.cov((inside - inside.mean(axis=0)).T)
    fit = np.linalg.eigh(spread)[1][:, 0]
    centre = np.array([gx + (ridge[0] + 0.5) * size, gy + (ridge[1] + 0.5) * size])
    assert angle_between(fit, unit(90)) < 25 or angle_between(fit, unit(-90)) < 25
    sk.arrow([centre - fit * 22, centre + fit * 22], stroke=GREY_DARK, sw=1.6, dash="dashed", start=True,
             head=7)

    # Explain the glyphs of the voxel test
    lx, rx = 528, 745
    sk.line([(lx, 386), (lx + 30, 386)], stroke=GREY_DARK, sw=2.0)
    for x in (lx + 7, lx + 15, lx + 23):
        sk.circle(x, 386, 1.7, stroke=INK, fill=INK, sw=0.6)
    sk.rect(lx + 6, 399, 18, 18, stroke=CYAN, fill=CYAN_SOFT, sw=1.0, radius=0)
    sk.rect(lx + 6, 421, 18, 18, stroke=CYAN_DARK, fill=CYAN_MID, sw=2.4, radius=0)
    sk.text_mid(lx + 42, 386, "samples on a triangle", size=SIZE_SMALL, ha="left")
    sk.text_mid(lx + 42, 408, "cell that holds a sample", size=SIZE_SMALL, ha="left")
    sk.text_mid(lx + 42, 430, "corner cut, found by SAT", size=SIZE_SMALL, ha="left")
    sk.arrow([(rx + 4, 396), (rx + 24, 380)], stroke=CYAN_DARK, sw=1.5, head=7)
    sk.text_mid(rx + 36, 386, "normal of nearest triangle", size=SIZE_SMALL, ha="left")
    sk.arrow([(rx + 14, 420), (rx + 14, 396 + 4)], stroke=GREY_DARK, sw=1.6, dash="dashed", start=True,
             head=6)
    sk.text_mid(rx + 36, 410, "PCA normal at the edge:", size=SIZE_SMALL, ha="left")
    sk.text_mid(rx + 36, 428, "bent, sign unknown", size=SIZE_SMALL, ha="left")
    return sk


# =========================================================================
#   Chapter 3, viewpoint sampling, normal-offset and the rigid camera
# =========================================================================
def fig_sampling(preview):
    sk = Sketch(FULL_WIDTH, 430)
    sk.panel(15, 10, 500, 410, "(a) Normal-offset with seeding",
             r"$\mathbf{x} = \mathbf{c}_i - d\,\mathbf{f}_0$, attempts until $p_i$ is seen")
    ground = 385.0
    block, pillar = (60.0, 200.0, 110.0), (340.0, 364.0, 305.0)
    r_safe, gamma, d_lo, d_hi = 24.0, 25.0, 90.0, 230.0
    c = np.array([block[1], 245.0])
    boxes = [block, pillar]
    pillar_poly = [(pillar[0], ground), (pillar[0], pillar[2]), (pillar[1], pillar[2]), (pillar[1], ground)]

    # Draw the structure with its offset by the safety distance and the sampled region
    for x0, x1, top in boxes:
        sk.line(box_offset(x0, x1, top, ground, r_safe), stroke=GREY, sw=1.2, dash="dashed")
        sk.rect(x0, top, x1 - x0, ground - top, stroke=GREY_DARK, fill=GREY_SOFT, sw=2.0, radius=0)
    sk.ground(30, 500, ground)
    sk.sector(c[0], c[1], d_lo, d_hi, -gamma, gamma, stroke=BLUE, fill=BLUE_LIGHT, sw=1.2, dash="dashed",
              alpha=0.85)
    sk.line([(c[0], c[1] - 20), (c[0], c[1] + 20)], stroke=CYAN_DARK, sw=5.0)
    sk.normal(c, 0.0, length=42, color=CYAN_DARK, sw=2.0, head=10)
    sk.text_mid(c[0] + 56, c[1], r"$\mathbf{n}_i$", size=SIZE_LABEL, color=CYAN_DARK)
    sk.text_mid(c[0] - 10, c[1], r"$\mathbf{c}_i$", size=SIZE_LABEL, color=CYAN_DARK, ha="right")
    sk.arc(c[0], c[1], 76, 0.0, gamma, stroke=GREY_DARK, sw=1.3)
    q = c + unit(gamma + 7) * 80
    sk.text_mid(q[0], q[1], r"$\gamma$", size=SIZE_NOTE, color=GREY_DARK)
    for d, label in ((d_lo, r"$d_{\mathrm{lo}}$"), (d_hi, r"$d_{\mathrm{hi}}$")):
        q = c + unit(-gamma) * d + unit(-gamma - 90) * 16
        sk.text_mid(q[0], q[1], label, size=SIZE_NOTE, color=BLUE_DARK)
    sk.dim((pillar[0], 352), (pillar[0] - r_safe, 352), r"$r_{\mathrm{safe}}$", side=1.0, label_gap=14.0,
           head=7)

    # Replay the attempts on the patch, each checked against the rules of the report
    attempts = [(-15.0, 155.0, "close"), (-21.0, 222.0, "occluded"), (10.0, 190.0, "seen")]
    for k, (a, d, want) in enumerate(attempts):
        x = c + unit(a) * d
        close = min(box_distance(x, b[0], b[1], b[2], ground) for b in boxes) < r_safe
        occluded = seg_hits_poly(x, c, pillar_poly)
        got = "close" if close else ("occluded" if occluded else "seen")
        assert got == want and not (close and occluded), (k, got)
        aim = angle_of(c - x)
        if want == "seen":
            sk.line([x, c], stroke=BLUE_DARK, sw=1.5, dash="dashed")
        elif want == "occluded":
            sk.line([x, c], stroke=GREY, sw=1.4, dash="dashed")
            t = next(s for s in np.linspace(0, 1, 400) if point_in_poly(x + (c - x) * s, pillar_poly))
            sk.cross(x + (c - x) * t, size=5.0, color=INK)
        sk.viewpoint(x, aim, "selected" if want == "seen" else "rejected", size=12.0, half=26.0)
        sk.badge(x + np.array([18.0, -17.0]), str(k + 1), r=10.0,
                 stroke=BLUE_DARK if want == "seen" else GREY_DARK,
                 color=BLUE_DARK if want == "seen" else GREY_DARK)

    # List the attempts in the order of the seeding pass
    notes = [r"too close to $C$, inside $r_{\mathrm{safe}}$", r"sight line to $\mathbf{c}_i$ blocked",
             r"$p_i$ seen: the seeding of $p_i$ stops"]
    for k, note in enumerate(notes):
        y = 92 + k * 22
        last = k == len(notes) - 1
        sk.badge((250, y), str(k + 1), r=9.0, stroke=BLUE_DARK if last else GREY_DARK,
                 color=BLUE_DARK if last else GREY_DARK)
        sk.text_mid(266, y, note, size=SIZE_SMALL, color=INK if last else GREY_DARK, ha="left")

    # Back a rigid camera off a flat roof, along the axis and along the clamped ray
    sk.panel(525, 10, 460, 410, "(b) Rigid camera on a flat roof",
             r"pitch fixed at $\varphi_0$, offset clamped to $\pm\beta$")
    c = np.array([905.0, 300.0])
    phi0, half_v, theta_max, d = -15.0, 29.0, 60.0, 230.0
    beta = 0.8 * half_v
    sk.ground(545, 975, ground)
    sk.rect(790, c[1], 185, ground - c[1], stroke=GREY_DARK, fill=GREY_SOFT, sw=2.0, radius=0)
    sk.line([(c[0] - 22, c[1]), (c[0] + 22, c[1])], stroke=CYAN_DARK, sw=5.0)
    for a, reach in ((90 - theta_max, 72.0), (90 + theta_max, 175.0)):
        sk.line([c, c + unit(a) * reach], stroke=GREY, sw=1.0, dash="dotted")
    q = c + unit(90 + theta_max) * 190
    sk.text_mid(q[0], q[1], r"$\theta_{\max}$", size=SIZE_NOTE, color=GREY_DARK)
    sk.normal(c, 90.0, length=44, color=CYAN_DARK, sw=2.0, head=10)

    x_axis = c - unit(phi0) * d
    x_clamp = c - unit(phi0 - beta) * d
    inc_axis = angle_between(unit(90), x_axis - c)
    inc_clamp = angle_between(unit(90), x_clamp - c)
    off = angle_between(unit(phi0), c - x_clamp)
    assert inc_axis > theta_max >= inc_clamp and off <= half_v + 1e-9
    assert abs(inc_axis - 75.0) < 0.05 and abs(inc_clamp - 51.8) < 0.05
    sk.line([x_axis, c], stroke=GREY, sw=1.4, dash="dashed")
    sk.line([x_clamp, x_clamp + unit(phi0) * 250], stroke=BLUE, sw=1.2, dash="dashed")
    sk.line([x_clamp, c], stroke=BLUE_DARK, sw=1.8)
    sk.fov(x_axis, phi0, half_v, 0.0, 58.0, stroke=GREY, fill=GREY_SOFT, sw=1.2, alpha=0.7)
    sk.fov(x_clamp, phi0, half_v, 0.0, 58.0, stroke=BLUE, fill=BLUE_MID, sw=1.2, alpha=0.6)
    sk.circle(x_axis[0], x_axis[1], 6.0, stroke=GREY_DARK, fill=WHITE, sw=1.8)
    sk.circle(x_clamp[0], x_clamp[1], 6.0, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.8)
    sk.angle(x_clamp, 84, phi0 - beta, phi0, r"$\beta$", color=BLUE_DARK, label_r=98)
    sk.angle(c, 70, 90, 90 + inc_axis, rf"${inc_axis:.0f}^\circ$", color=GREY_DARK, label_r=86)
    sk.angle(c, 40, 90, 90 + inc_clamp, rf"${inc_clamp:.1f}^\circ$", color=BLUE_DARK, label_r=56)

    # Explain both cameras beside them
    sk.cross((549, 306), size=5.0)
    sk.lines(561, 296, ["backed off along the axis,", r"incidence $> \theta_{\max}$"],
             size=SIZE_SMALL, color=GREY_DARK)
    sk.check((x_clamp[0] - 166, x_clamp[1] - 52))
    sk.lines(x_clamp[0] - 154, x_clamp[1] - 62, [r"pitch of $\mathbf{f}_0$ clamped to $\varphi_0 - \beta$,",
                                                   r"$\mathbf{c}$ off centre but in view"],
             size=SIZE_SMALL, color=INK)
    return sk


# =========================================================================
#   Chapter 3, occlusion test by DDA with the skip zone
# =========================================================================
def far_corner(x0, y0, size, p, q, inset=9.0):
    # Pick the inner corner of a cell farthest from the segment, a free spot for a number
    corners = [np.array([x0 + inset, y0 + inset]), np.array([x0 + size - inset, y0 + inset]),
               np.array([x0 + inset, y0 + size - inset]), np.array([x0 + size - inset, y0 + size - inset])]
    return max(corners, key=lambda k: norm(closest_on_segment(k, p, q) - k))


def fig_dda(preview):
    sk = Sketch(FULL_WIDTH, 430)
    sk.panel(15, 10, 970, 410, "Occlusion test by DDA",
             r"cells read while $\Vert \mathbf{u} - \mathbf{g} \Vert_\infty > \delta$, here $\delta = 2$")
    size, gx, gy, cols, rows = 36.0, 40.0, 80.0, 14, 9
    roof = {(i, 6) for i in range(2, 14)}
    target, delta = (9, 6), 2
    cam_l, c_l = np.array([1.5, 1.875]), np.array([target[0] + 0.5, target[1] + 0.5])

    def to_px(p):
        return np.array([gx + p[0] * size, gy + p[1] * size])

    # Walk the cells as the loop of the report does, the walk ends on entering the zone
    cells, crossings, blocked = dda_cells(cam_l, c_l, 1.0, roof, delta)
    assert not blocked and len(cells) == 10 and len(crossings) == 10
    w = c_l - cam_l
    stop = cells[-1]
    step_axis = crossings[-1][1]
    stop = (stop[0] + (1 if step_axis == 0 else 0), stop[1] + (1 if step_axis == 1 else 0))
    assert max(abs(stop[0] - target[0]), abs(stop[1] - target[1])) == delta
    cam, c = to_px(cam_l), to_px(c_l)

    zone = (target[0] - delta, target[1] - delta, 2 * delta + 1, 2 * delta + 1)
    sk.rect(gx + zone[0] * size, gy + zone[1] * size, zone[2] * size, zone[3] * size, stroke=None,
            fill=GREY_SOFT, sw=0, radius=0)
    for i, j in sorted(roof):
        sk.rect(gx + i * size, gy + j * size, size, size, stroke=CYAN, fill=CYAN_SOFT, sw=1.0, radius=0)
    for k, (i, j) in enumerate(cells):
        sk.rect(gx + i * size, gy + j * size, size, size, stroke=BLUE, fill=BLUE_LIGHT, sw=1.0, radius=0)
    for i in range(cols + 1):
        sk.line([(gx + i * size, gy), (gx + i * size, gy + rows * size)], stroke=GREY_LINE, sw=0.6)
    for j in range(rows + 1):
        sk.line([(gx, gy + j * size), (gx + cols * size, gy + j * size)], stroke=GREY_LINE, sw=0.6)
    sk.rect(gx + zone[0] * size, gy + zone[1] * size, zone[2] * size, zone[3] * size, stroke=GREY_DARK,
            fill=None, sw=1.6, radius=0, dash="dashed")
    sk.rect(gx + target[0] * size, gy + target[1] * size, size, size, stroke=CYAN_DARK, fill=CYAN_MID,
            sw=2.0, radius=0)

    # Mark the cells of the structure the ray crosses inside the zone, the loop never reads them
    unread = [cell for cell in sorted(roof) if cell != target
              and seg_hits_cell(cam_l, c_l, cell[0], cell[1], 1.0)]
    assert unread and all(max(abs(i - target[0]), abs(j - target[1])) <= delta for i, j in unread)
    for i, j in unread:
        sk.rect(gx + i * size + 3, gy + j * size + 3, size - 6, size - 6, stroke=CYAN_DARK, fill=None,
                sw=1.8, radius=0, dash="dashed")
    sk.rect(gx + stop[0] * size, gy + stop[1] * size, size, size, stroke=BLUE_DARK, fill=None, sw=3.0,
            radius=0)

    # Draw the ray, its face crossings and the cell numbers
    sk.line([cam, c], stroke=BLUE_DARK, sw=2.0)
    for k, (i, j) in enumerate(cells):
        q = far_corner(gx + i * size, gy + j * size, size, cam, c)
        sk.text_mid(q[0], q[1], str(k + 1), size=SIZE_SMALL, color=BLUE_DARK)
    for t, axis in crossings:
        q = cam + (c - cam) * t
        if axis == 0:
            sk.circle(q[0], q[1], 4.2, stroke=BLUE_DARK, fill=WHITE, sw=1.6)
        else:
            sk.rect(q[0] - 4, q[1] - 4, 8, 8, stroke=CYAN_DARK, fill=WHITE, sw=1.6, radius=0)
    sk.circle(cam[0], cam[1], 6.0, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.6)
    sk.text_mid(cam[0] - 14, cam[1], r"$\mathbf{x}$", size=SIZE_LABEL, color=BLUE_DARK, ha="right")
    sk.circle(c[0], c[1], 4.0, stroke=CYAN_DARK, fill=CYAN_DARK, sw=1.0)
    sk.text_mid(c[0] + 6, c[1] + 30, r"$\mathbf{c}$", size=SIZE_LABEL, color=CYAN_DARK)

    # Check that crossings of the same axis are evenly spaced along the ray
    xs_t = [t for t, axis in crossings if axis == 0]
    ys_t = [t for t, axis in crossings if axis == 1]
    assert all(abs((q - p) - 1.0 / abs(w[0])) < 1e-9 for p, q in zip(xs_t, xs_t[1:]))
    assert all(abs((q - p) - 1.0 / abs(w[1])) < 1e-9 for p, q in zip(ys_t, ys_t[1:]))

    # Explain the glyphs and the stop rule
    lx, y0 = 600, 104
    rows_text = [
        ("cell", "cell read by the loop, bit is 0"),
        ("x", r"crossing of a face $x = \mathrm{const}$, every $t^{\Delta}_x = \rho / |w_x|$"),
        ("y", r"crossing of a face $y = \mathrm{const}$, every $t^{\Delta}_y = \rho / |w_y|$"),
        ("zone", r"skip zone of $\mathbf{g}$: $\Vert \mathbf{u} - \mathbf{g} \Vert_\infty \leq \delta$"),
        ("stop", "first cell of the zone: the loop stops"),
        ("unread", r"cell of $C$ in the zone, never read"),
    ]
    for k, (kind, label) in enumerate(rows_text):
        y = y0 + k * 36
        if kind == "cell":
            sk.rect(lx, y - 12, 24, 24, stroke=BLUE, fill=BLUE_LIGHT, sw=1.0, radius=0)
            sk.text_mid(lx + 12, y, "k", size=SIZE_SMALL, color=BLUE_DARK)
        elif kind == "x":
            sk.circle(lx + 12, y, 4.2, stroke=BLUE_DARK, fill=WHITE, sw=1.6)
        elif kind == "y":
            sk.rect(lx + 8, y - 4, 8, 8, stroke=CYAN_DARK, fill=WHITE, sw=1.6, radius=0)
        elif kind == "zone":
            sk.rect(lx, y - 12, 24, 24, stroke=GREY_DARK, fill=GREY_SOFT, sw=1.4, radius=0, dash="dashed")
        elif kind == "stop":
            sk.rect(lx, y - 12, 24, 24, stroke=BLUE_DARK, fill=None, sw=3.0, radius=0)
        else:
            sk.rect(lx, y - 12, 24, 24, stroke=CYAN, fill=CYAN_SOFT, sw=1.0, radius=0)
            sk.rect(lx + 3, y - 9, 18, 18, stroke=CYAN_DARK, fill=None, sw=1.6, radius=0, dash="dashed")
        sk.text_mid(lx + 38, y, label, size=SIZE_SMALL, ha="left")
    sk.lines(lx, y0 + 6 * 36 + 4, [r"Each step moves along the axis with the smaller $t^{\max}_a$.",
                                   r"No read cell holds a bit, so (R4) holds for $\mathbf{c}$."],
             size=SIZE_SMALL, color=GREY_DARK, gap=1.45)
    return sk


# =========================================================================
#   Chapter 3, greedy set cover with a bucket queue
# =========================================================================
BUCKET_SETS = [{0, 1, 2}, {2, 3}, {3, 4}, {0, 1}, {4}]


def bucket_rounds(cover_sets, universe):
    # Replay the bucket queue of the report, a snapshot at the start of every round
    count = len(cover_sets)
    seen = {i: [j for j in range(count) if i in cover_sets[j]] for i in universe}
    gain = [len(cover_sets[j] & universe) for j in range(count)]
    buckets = {g: [] for g in range(max(gain) + 1)}
    for j in reversed(range(count)):
        buckets[gain[j]].insert(0, j)
    top, left, chosen, moved = max(gain), set(universe), [], set()
    states = []
    while left:
        while not buckets[top]:
            top -= 1
        pick = buckets[top][0]
        states.append(({g: list(b) for g, b in buckets.items()}, top, pick, set(moved), set(left), list(chosen)))
        buckets[top].pop(0)
        chosen.append(pick)
        moved = set()
        for i in sorted(cover_sets[pick] & left):
            left.discard(i)
            for j in seen[i]:
                if j in chosen:
                    continue
                buckets[gain[j]].remove(j)
                gain[j] -= 1
                buckets[gain[j]].insert(0, j)
                moved.add(j)
    states.append(({g: list(b) for g, b in buckets.items()}, top, None, set(moved), set(left), list(chosen)))
    return states


def name_set(prefix, items):
    if not items:
        return r"\emptyset"
    return r"\{" + ", ".join(f"{prefix}_{i + 1}" for i in sorted(items)) + r"\}"


def fig_bucket(preview):
    sk = Sketch(FULL_WIDTH, 400)
    universe = set().union(*BUCKET_SETS)
    states = bucket_rounds(BUCKET_SETS, universe)
    assert [s[2] for s in states] == [0, 2, None]
    assert states[1][0] == {3: [], 2: [2], 1: [1, 4], 0: [3]}
    assert states[2][0] == {3: [], 2: [], 1: [], 0: [4, 1, 3]}
    titles = [("(a) Round 1", r"$g_j = |\mathrm{cover}(j)|$, $\mathit{top} = \Delta = 3$"),
              ("(b) Round 2", r"after $v_1$: $v_4$ down twice, $v_2$ once"),
              ("(c) End", r"after $v_3$: $v_2$ and $v_5$ down to $B[0]$")]
    width, xs = 316.0, [15.0, 342.0, 669.0]
    for (buckets, top, pick, moved, left, chosen), (title, sub), x in zip(states, titles, xs):
        sk.panel(x, 10, width, 340, title, sub)
        for row, g in enumerate(sorted(buckets, reverse=True)):
            y = 112 + row * 44
            sk.text_mid(x + 92, y, rf"$B[{g}]$", size=SIZE_NOTE, color=GREY_DARK, ha="right")
            if g == top:
                sk.text_mid(x + 22, y, "top", size=SIZE_SMALL, color=BLUE_DARK, ha="left")
                sk.arrow([(x + 50, y), (x + 62, y)], stroke=BLUE_DARK, sw=1.6, head=7)
            items = buckets[g]
            if not items:
                sk.text_mid(x + 108, y, "empty", size=SIZE_SMALL, color=GREY, ha="left")
                continue
            sk.arrow([(x + 96, y), (x + 106, y)], stroke=GREY_DARK, sw=1.3, head=6)
            for k, j in enumerate(items):
                bx = x + 108 + k * 64
                if j == pick:
                    stroke, fill, color, sw = BLUE_DARK, BLUE_DARK, WHITE, 1.8
                elif j in moved:
                    stroke, fill, color, sw = CYAN_DARK, CYAN_SOFT, CYAN_DARK, 2.0
                else:
                    stroke, fill, color, sw = BLUE, BLUE_LIGHT, BLUE_DARK, 1.3
                sk.rect(bx, y - 15, 44, 30, stroke=stroke, fill=fill, sw=sw)
                sk.text_mid(bx + 22, y, rf"$v_{j + 1}$", size=SIZE_NOTE, color=color)
                if k:
                    sk.arrow([(bx - 18, y), (bx - 3, y)], stroke=GREY_DARK, sw=1.2, start=True, head=6)
        sk.text_mid(x + 22, 296, rf"$U = {name_set('p', left)}$", size=SIZE_NOTE, color=CYAN_DARK, ha="left")
        sk.text_mid(x + 22, 324, rf"$S = {name_set('v', chosen)}$", size=SIZE_NOTE, color=BLUE_DARK, ha="left")

    # Explain the colours of the nodes once for all panels
    sk.rect(160, 366, 30, 22, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.8)
    sk.text_mid(200, 377, r"head of $B[\mathit{top}]$, taken in this round", size=SIZE_SMALL, ha="left")
    sk.rect(520, 366, 30, 22, stroke=CYAN_DARK, fill=CYAN_SOFT, sw=2.0)
    sk.text_mid(560, 377, "moved down one list by the last update", size=SIZE_SMALL, ha="left")
    return sk


# =========================================================================
#   Chapter 3, repair of a blocked tour edge on the coarse grid
# =========================================================================
def fig_repair(preview):
    sk = Sketch(FULL_WIDTH, 430)
    sk.panel(15, 10, 970, 410, "Repair of a blocked tour edge",
             r"coarse grid of side $g$, a cell is free when its centre is at least $r_{\mathrm{path}}$ from $C$")
    g, gx, gy, cols, rows = 36.0, 40.0, 80.0, 17, 9
    building = [(250.0, 140.0), (300.0, 140.0), (300.0, 290.0), (460.0, 290.0), (460.0, 340.0),
                (250.0, 340.0)]
    r_path = g

    def centre(cell):
        return np.array([gx + (cell[0] + 0.5) * g, gy + (cell[1] + 0.5) * g])

    def cell_of(p):
        return int((p[0] - gx) // g), int((p[1] - gy) // g)

    free = {(i, j) for i in range(cols) for j in range(rows)
            if not point_in_poly(centre((i, j)), building) and dist_to_boundary(centre((i, j)), building) >= r_path}
    a, b = np.array([150.0, 262.0]), np.array([395.0, 215.0])
    assert seg_hits_poly(a, b, building)

    # Link each end to the nearest free cell of its block whose link is clear
    def link(p):
        home = cell_of(p)
        block = [cell for cell in free if abs(cell[0] - home[0]) <= 3 and abs(cell[1] - home[1]) <= 3
                 and not seg_hits_poly(p, centre(cell), building)]
        return min(block, key=lambda cell: (norm(centre(cell) - p), cell))

    start, goal = link(a), link(b)
    path = astar_grid(free, start, goal)
    assert path and all(cell in free for cell in path)
    pts = [a] + [centre(cell) for cell in path] + [b]
    for p, q in zip(pts, pts[1:]):
        assert not seg_hits_poly(p, q, building)
    length = sum(norm(q - p) for p, q in zip(pts, pts[1:])) / g
    straight = norm(b - a) / g

    # Shade the blocked cells and draw the structure
    for i in range(cols):
        for j in range(rows):
            fill = WHITE if (i, j) in free else GREY_SOFT
            sk.rect(gx + i * g, gy + j * g, g, g, stroke=GREY_LINE, fill=fill, sw=0.7, radius=0)
    home = cell_of(a)
    lo_i, lo_j = max(0, home[0] - 3), max(0, home[1] - 3)
    hi_i, hi_j = min(cols, home[0] + 4), min(rows, home[1] + 4)
    sk.rect(gx + lo_i * g, gy + lo_j * g, (hi_i - lo_i) * g, (hi_j - lo_j) * g, stroke=BLUE, fill=None,
            sw=1.6, radius=0, dash="dashed")
    sk.poly(building, stroke=GREY_DARK, fill=GREY_LINE, sw=2.0)
    sk.text_mid(380, 318, r"$C$", size=SIZE_LABEL, color=GREY_DARK)

    # Show why a cell next to the structure is blocked
    probe = (12, 5)
    assert probe not in free and not point_in_poly(centre(probe), building)
    q = centre(probe)
    sk.circle(q[0], q[1], r_path, stroke=GREY_DARK, fill=None, sw=1.2, dash="dashed")
    sk.circle(q[0], q[1], 2.6, stroke=GREY_DARK, fill=GREY_DARK, sw=1.0)
    sk.line([q, q + unit(30) * r_path], stroke=GREY_DARK, sw=1.2)
    sk.text_mid(q[0] + 36, q[1] - 30, r"$r_{\mathrm{path}}$", size=SIZE_NOTE, color=GREY_DARK, ha="left")

    # Draw the blocked edge, both links and the path found by A*
    sk.line([a, b], stroke=GREY, sw=1.8, dash="dashed")
    t = next(s for s in np.linspace(0, 1, 400) if point_in_poly(a + (b - a) * s, building))
    sk.cross(a + (b - a) * t, size=6.0, color=INK)
    sk.line([a, centre(start)], stroke=BLUE, sw=2.0)
    sk.line([centre(goal), b], stroke=BLUE, sw=2.0)
    sk.line([centre(cell) for cell in path], stroke=BLUE_DARK, sw=3.0)
    for cell in path:
        q = centre(cell)
        sk.circle(q[0], q[1], 3.0, stroke=BLUE_DARK, fill=WHITE, sw=1.4)
    for p, name, dx, dy, ha in ((a, r"$v_a$", -14.0, 0.0, "right"), (b, r"$v_b$", 12.0, 16.0, "left")):
        sk.circle(p[0], p[1], 6.5, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.6)
        sk.text_mid(p[0] + dx, p[1] + dy, name, size=SIZE_LABEL, color=BLUE_DARK, ha=ha)

    # Explain the glyphs and give both lengths
    lx, y0 = 690, 104
    rows_text = [
        ("free", r"free cell, centre $\geq r_{\mathrm{path}}$ from $C$"),
        ("blocked", "blocked cell"),
        ("block", r"block of $7 \times 7$ cells around $v_a$"),
        ("edge", "straight edge, blocked by $C$"),
        ("link", "link to the nearest free cell"),
        ("astar", "A* on free cells, eight neighbours"),
    ]
    for k, (kind, label) in enumerate(rows_text):
        y = y0 + k * 34
        if kind in ("free", "blocked"):
            sk.rect(lx, y - 11, 22, 22, stroke=GREY_LINE, fill=WHITE if kind == "free" else GREY_SOFT, sw=0.7,
                    radius=0)
        elif kind == "block":
            sk.rect(lx, y - 11, 22, 22, stroke=BLUE, fill=None, sw=1.6, radius=0, dash="dashed")
        elif kind == "edge":
            sk.line([(lx - 4, y), (lx + 26, y)], stroke=GREY, sw=1.8, dash="dashed")
            sk.cross((lx + 11, y), size=4.5, color=INK)
        elif kind == "link":
            sk.line([(lx - 4, y), (lx + 26, y)], stroke=BLUE, sw=2.0)
        else:
            sk.line([(lx - 4, y), (lx + 26, y)], stroke=BLUE_DARK, sw=3.0)
            sk.circle(lx + 11, y, 3.0, stroke=BLUE_DARK, fill=WHITE, sw=1.4)
        sk.text_mid(lx + 38, y, label, size=SIZE_SMALL, ha="left")
    sk.lines(lx, y0 + 6 * 34 + 2, [rf"straight: $L = {straight:.1f}\,g$, through $C$",
                                   rf"repaired: $L_{{\mathrm{{safe}}}} = {length:.1f}\,g$"],
             size=SIZE_NOTE, color=INK, gap=1.5)
    return sk


# =========================================================================
#   Chapter 3, one move of first-improvement 2-opt
# =========================================================================
def first_move(points, tour):
    # Scan the pairs in the loop order of the report and return the first improving pair
    k = len(tour)
    for i in range(k - 2):
        for j in range(i + 2, k):
            if i == 0 and j == k - 1:
                continue
            a, b = points[tour[i]], points[tour[i + 1]]
            c, e = points[tour[j]], points[tour[(j + 1) % k]]
            if norm(a - c) + norm(b - e) - norm(a - b) - norm(c - e) < -1e-9:
                return i, j
    return None


def fig_twoopt(preview):
    sk = Sketch(FULL_WIDTH, 390)
    radius = 104.0
    before = [0, 1, 2, 5, 4, 3, 6, 7]
    base = [unit(135 - 45 * k) * radius for k in range(8)]
    i, j = first_move(base, before)
    assert (i, j) == (2, 5)
    after = before[:i + 1] + before[i + 1:j + 1][::-1] + before[j + 1:]
    a, b, c, e = before[i], before[i + 1], before[j], before[(j + 1) % 8]
    role = {a: "a", b: "b", c: "c", e: "e"}

    def draw_tour(x, title, sub, tour, removed, added):
        sk.panel(x, 10, 310, 370, title, sub)
        mid = np.array([x + 155.0, 228.0])
        pts = [mid + p for p in base]
        for k in range(8):
            u, v = tour[k], tour[(k + 1) % 8]
            edge = {u, v}
            if edge in removed:
                sk.line([pts[u], pts[v]], stroke=GREY, sw=2.4, dash="dashed")
            elif edge in added:
                sk.line([pts[u], pts[v]], stroke=BLUE_DARK, sw=3.6)
            else:
                sk.line([pts[u], pts[v]], stroke=BLUE, sw=1.8)
        for k, p in enumerate(pts):
            out = mid + base[k] * (1.0 + 30.0 / radius)
            sk.circle(p[0], p[1], 6.0, stroke=BLUE_DARK, fill=INK if k == 0 else WHITE, sw=1.8)
            label = rf"$v_{k}$" if k not in role else rf"${role[k]} = v_{k}$"
            sk.text_mid(out[0], out[1], label, size=SIZE_NOTE, color=BLUE_DARK if k in role else GREY_DARK)

    removed = [{a, b}, {c, e}]
    added = [{a, c}, {b, e}]
    draw_tour(15, "(a) Before the move", r"edges $(a,b)$ and $(c,e)$ cross", before, removed, [])
    draw_tour(340, "(b) After the move", r"$(a,c)$ and $(b,e)$ replace them", after, [], added)

    # Show the tour array before and after the reversal and the gain of the move
    sk.panel(665, 10, 320, 370, "(c) The tour array", rf"$i = {i}$, $j = {j}$: reverse $\mathit{{tour}}[i+1..j]$")
    box, x0 = 30.0, 728.0
    for row, (tour, y) in enumerate(((before, 120.0), (after, 236.0))):
        sk.text_mid(678, y + box / 2, ("before", "after")[row], size=SIZE_SMALL, color=GREY_DARK, ha="left")
        for k, v in enumerate(tour):
            inside = i + 1 <= k <= j
            sk.rect(x0 + k * box, y, box, box, stroke=BLUE if not inside else CYAN_DARK,
                    fill=CYAN_SOFT if inside else WHITE, sw=1.2 if not inside else 1.8, radius=0)
            sk.text_mid(x0 + (k + 0.5) * box, y + box / 2, rf"$v_{v}$", size=SIZE_NOTE, color=BLUE_DARK)
            if row == 0:
                sk.text_mid(x0 + (k + 0.5) * box, y - 12, str(k), size=SIZE_SMALL, color=GREY)
                if v in role:
                    sk.text_mid(x0 + (k + 0.5) * box, y + box + 14, role[v], size=SIZE_NOTE, color=BLUE_DARK)
    sk.arrow([(x0 + (i + 1) * box + 6, 196), (x0 + (j + 1) * box - 6, 196)], stroke=CYAN_DARK, sw=1.6,
             start=True, head=8)
    sk.text_mid(x0 + (j + 1) * box + 8, 196, "reversed", size=SIZE_SMALL, color=CYAN_DARK, ha="left")
    pts = [vec(p) for p in base]
    d = {key: norm(pts[u] - pts[v]) / 10.0 for key, (u, v) in
         {"ac": (a, c), "be": (b, e), "ab": (a, b), "ce": (c, e)}.items()}
    gain = d["ac"] + d["be"] - d["ab"] - d["ce"]
    assert gain < -1e-9
    # Keep the printed terms and the printed total consistent after rounding
    shown = {key: round(value, 2) for key, value in d.items()}
    assert round(shown["ac"] + shown["be"] - shown["ab"] - shown["ce"], 1) == round(gain, 1)
    sk.lines(690, 296, [r"$d(a,c) + d(b,e) - d(a,b) - d(c,e)$",
                       rf"$= {d['ac']:.2f} + {d['be']:.2f} - {d['ab']:.2f} - {d['ce']:.2f}$",
                       rf"$\approx {gain:.1f} < -\varepsilon$"], size=SIZE_NOTE, color=INK, gap=1.35)
    return sk


FIGURES = {
    "pipeline": fig_pipeline,
    "normalisation": fig_normalisation,
    "sampling": fig_sampling,
    "dda": fig_dda,
    "bucket": fig_bucket,
    "repair": fig_repair,
    "twoopt": fig_twoopt,
}
