# =========================================================================
#   figures_model.py, illustrations of chapter 2, the definitions of the
#   problem and the reductions of the hardness proofs
#
#   - Patches from fine cells, the camera frame, the visibility rules and
#     the visibility matrix of a small scene
#   - The trade-off between the number of viewpoints and the tour length
#   - The two reductions, vertex cover to set cover and Hamiltonian cycle
#     to TSP with distances one and two
#
#   Usage:
#      imported by make_illustrations.py
# =========================================================================
import math

import numpy as np

from sketch import (
    Sketch, FULL_WIDTH, SIZE_LABEL, SIZE_NOTE, SIZE_SMALL,
    INK, GREY_DARK, GREY, GREY_LINE, GREY_SOFT, WHITE,
    BLUE, BLUE_DARK, BLUE_MID, BLUE_LIGHT,
    CYAN, CYAN_DARK, CYAN_MID, CYAN_SOFT, CYAN_LIGHT,
    unit, angle_of, norm, vec, angle_between, closest_on_segment, box_offset,
    seg_hits_cell, dda_cells, best_tour,
)


# =========================================================================
#   Chapter 2, fine cells grouped into patches
# =========================================================================
def dominant_axis(n):
    k = int(np.argmax(np.abs(n)))
    return k, 1 if n[k] > 0 else -1


def fig_patches(preview):
    sk = Sketch(FULL_WIDTH, 400)
    rho, kappa = 20.0, 4
    r = rho * kappa
    ground = 340.0
    dome_c, dome_r = np.array([240.0, ground]), 150.0
    plate = (490.0, 530.0, 145.0)

    # Collect the fine cells the dome and the plate cross, with the nearest normal
    faces = [((plate[0], ground), (plate[0], plate[2]), np.array([-1.0, 0.0])),
             ((plate[1], plate[2]), (plate[1], ground), np.array([1.0, 0.0])),
             ((plate[0], plate[2]), (plate[1], plate[2]), np.array([0.0, -1.0]))]
    cells = {}
    for ix in range(0, 33):
        for iy in range(0, 17):
            x0, y0 = ix * rho, iy * rho
            if y0 + rho > ground + 1e-9:
                continue
            corners = [np.array([x0, y0]), np.array([x0 + rho, y0]), np.array([x0, y0 + rho]),
                       np.array([x0 + rho, y0 + rho])]
            centre = np.array([x0 + rho / 2, y0 + rho / 2])
            d_min = norm(dome_c - np.clip(dome_c, [x0, y0], [x0 + rho, y0 + rho]))
            d_max = max(norm(dome_c - q) for q in corners)
            if d_min <= dome_r <= d_max and centre[1] < ground:
                n = (centre - dome_c) / norm(centre - dome_c)
                cells[(ix, iy)] = np.array([n[0], -n[1]])
            for a, b, n in faces:
                if seg_hits_cell(a, b, x0, y0, rho):
                    best = min(faces, key=lambda f: norm(closest_on_segment(centre, f[0], f[1]) - centre))
                    cells[(ix, iy)] = best[2] * np.array([1.0, -1.0])

    # Group the cells by coarse cell and dominant axis, average the normals
    patches = {}
    for (ix, iy), n in cells.items():
        key = (ix // kappa, iy // kappa, dominant_axis(n))
        patches.setdefault(key, []).append((ix, iy))
    tints = [CYAN_SOFT, CYAN_MID, BLUE_LIGHT, BLUE_MID]
    colour, keys = {}, sorted(patches, key=lambda k: (k[0], k[1], k[2]))
    for key in keys:
        used = set()
        for other, c in colour.items():
            touch = any(abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1
                        for a in patches[key] for b in patches[other])
            if touch:
                used.add(c)
        colour[key] = next(i for i in range(len(tints)) if i not in used)

    sk.panel(15, 10, 970, 380, r"Fine cells grouped into patches, $\kappa = 4$",
             "one patch per coarse cell and dominant axis")
    for ix in range(4, 29):
        sk.line([(ix * rho, 100), (ix * rho, ground)], stroke=GREY_SOFT, sw=1.0)
    for iy in range(5, 17):
        sk.line([(80, iy * rho), (560, iy * rho)], stroke=GREY_SOFT, sw=1.0)
    sk.poly([dome_c + unit(a) * dome_r for a in np.linspace(0, 180, 91)], stroke=None,
            fill=GREY_SOFT, sw=0)
    sk.rect(plate[0], plate[2], plate[1] - plate[0], ground - plate[2], stroke=None, fill=GREY_SOFT,
            sw=0, radius=0)
    for key, members in patches.items():
        for ix, iy in members:
            sk.rect(ix * rho, iy * rho, rho, rho, stroke=CYAN, fill=tints[colour[key]], sw=1.0, radius=0)
    for cx in range(1, 8):
        sk.line([(cx * r, 92), (cx * r, ground)], stroke=GREY_DARK, sw=1.3, dash="dashed")
    for cy in range(2, 5):
        sk.line([(72, cy * r), (568, cy * r)], stroke=GREY_DARK, sw=1.3, dash="dashed")
    sk.line([dome_c + unit(a) * dome_r for a in np.linspace(0, 180, 181)], stroke=GREY_DARK, sw=1.2)
    sk.poly([(plate[0], ground), (plate[0], plate[2]), (plate[1], plate[2]), (plate[1], ground)],
            stroke=GREY_DARK, fill=None, sw=1.2, closed=False)
    sk.ground(60, 590, ground)

    # Mark the representative cell and the mean normal of every patch
    for key, members in patches.items():
        centres = [np.array([(ix + 0.5) * rho, (iy + 0.5) * rho]) for ix, iy in members]
        mean_c = np.mean(centres, axis=0)
        rep = min(centres, key=lambda q: norm(q - mean_c))
        mean_n = np.mean([cells[m] for m in members], axis=0)
        mean_n = mean_n / np.linalg.norm(mean_n)
        sk.normal(rep, angle_of(np.array([mean_n[0], -mean_n[1]])), length=28, head=8, sw=1.6)
        sk.circle(rep[0], rep[1], 3.4, stroke=INK, fill=INK, sw=1.0)

    # Explain the symbols beside the scene
    x_t = 620
    sk.rect(x_t, 104, 20, 20, stroke=GREY_LINE, fill=WHITE, sw=1.0, radius=0)
    sk.text_mid(x_t + 32, 114, r"fine cell, side $\rho$", size=SIZE_NOTE, ha="left")
    sk.line([(x_t, 150), (x_t + 20, 150)], stroke=GREY_DARK, sw=1.3, dash="dashed")
    sk.text_mid(x_t + 32, 150, r"coarse cell, side $r = \kappa\rho$", size=SIZE_NOTE, ha="left")
    for k, tint in enumerate(tints[:3]):
        sk.rect(x_t + k * 6, 179 + k * 4, 12, 12, stroke=CYAN, fill=tint, sw=1.0, radius=0)
    sk.text_mid(x_t + 32, 190, r"patch $p_i$: same coarse cell,", size=SIZE_NOTE, ha="left")
    sk.text_mid(x_t + 32, 212, "same dominant axis", size=SIZE_NOTE, ha="left")
    sk.circle(x_t + 10, 246, 3.4, stroke=INK, fill=INK, sw=1.0)
    sk.text_mid(x_t + 32, 246, r"$\mathbf{c}_i$: cell nearest the centroid", size=SIZE_NOTE, ha="left")
    sk.arrow([(x_t + 2, 290), (x_t + 22, 274)], stroke=CYAN_DARK, sw=1.6, head=8)
    sk.text_mid(x_t + 32, 282, r"$\mathbf{n}_i$: mean normal, normalised", size=SIZE_NOTE, ha="left")
    sk.lines(x_t, 318, ["The plate is thinner than one coarse cell:",
                        r"its faces $-x$ and $+x$ form two patches,",
                        "so the mean normal never cancels"], size=SIZE_SMALL, color=GREY_DARK)
    sk.arrow([(x_t - 8, 330), (plate[1] + 14, 270)], stroke=GREY, sw=1.3, head=9, curved=True)
    return sk


# =========================================================================
#   Chapter 2, camera frame, pitch, yaw, field of view and safety limits
# =========================================================================
def sector_points(c, r0, r1, a0, a1, steps=72):
    outer = [vec(c) + unit(a) * r1 for a in np.linspace(a0, a1, steps)]
    inner = [vec(c) + unit(a) * r0 for a in np.linspace(a1, a0, steps)]
    return outer + inner


def clip_left_of(poly, x_max):
    # Keep the part of a polygon left of a vertical line, a single pass of Sutherland and Hodgman
    out = []
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        if p[0] <= x_max:
            out.append(p)
        if (p[0] <= x_max) != (q[0] <= x_max):
            out.append(p + (q - p) * (x_max - p[0]) / (q[0] - p[0]))
    return out


def fig_camera(preview):
    sk = Sketch(FULL_WIDTH, 400)
    sk.panel(15, 10, 560, 380, "(a) Side view", r"pitch $\varphi$, vertical field of view $\alpha_v$")
    ground, h_safe, r_safe = 352.0, 62.0, 40.0
    x0, x1, top = 335.0, 465.0, 110.0
    cam = np.array([125.0, 150.0])
    pitch, half_v, d_min, d_max = -20.0, 27.5, 70.0, 230.0

    # Check the viewpoint is valid and the frustum stays above the ground
    assert x0 - cam[0] >= r_safe and cam[1] <= ground - h_safe
    section = clip_left_of(sector_points(cam, d_min, d_max, pitch - half_v, pitch + half_v), x0)
    assert max(q[1] for q in section) < ground - 10
    seen = [q[1] for q in section if abs(q[0] - x0) < 1e-6]
    assert top < min(seen) < max(seen) < ground

    # Draw the structure, its offset by the safety distance and the height limit
    sk.line(box_offset(x0, x1, top, ground, r_safe), stroke=GREY, sw=1.3, dash="dashed")
    sk.rect(x0, top, x1 - x0, ground - top, stroke=GREY_DARK, fill=GREY_SOFT, sw=2.0, radius=0)
    sk.ground(40, 555, ground, label=r"ground $z_g$")
    sk.line([(40, ground - h_safe), (x0 - r_safe - 6, ground - h_safe)], stroke=GREY, sw=1.3,
            dash="dashed")
    sk.text(45, ground - h_safe - 8, r"$z_g + h_{\mathrm{safe}}$", size=SIZE_NOTE, color=GREY_DARK)
    sk.dim((x1, 200), (x1 + r_safe, 200), r"$r_{\mathrm{safe}}$", side=1.0, label_gap=15.0, head=8)

    # Draw the frustum section cut by the wall and the part of the wall in view
    sk.poly(section, stroke=BLUE, fill=BLUE_LIGHT, sw=1.2, alpha=0.7)
    sk.line([(x0, min(seen)), (x0, max(seen))], stroke=CYAN_DARK, sw=4.5)
    sk.line([cam, cam + unit(0) * 150], stroke=GREY, sw=1.2, dash="dotted")
    reach = (x0 - cam[0]) / math.cos(math.radians(pitch))
    assert reach < d_max
    sk.line([cam, cam + unit(pitch) * reach], stroke=BLUE_DARK, sw=1.2, dash="dashed")
    sk.angle(cam, 95, pitch, 0, r"$\varphi < 0$", color=GREY_DARK, label_r=120)
    sk.arc(cam[0], cam[1], 160, pitch - half_v, pitch + half_v, stroke=BLUE_DARK, sw=1.3)
    q = cam + unit(pitch - half_v / 2) * 140
    sk.text_mid(q[0], q[1], r"$\alpha_v$", size=SIZE_NOTE, color=BLUE_DARK)
    for d, label in ((d_min, r"$d_{\min}$"), (d_max, r"$d_{\max}$")):
        q = cam + unit(pitch - half_v) * d + unit(pitch - half_v - 90) * 16
        sk.text_mid(q[0], q[1], label, size=SIZE_NOTE, color=BLUE_DARK)
    sk.arrow([cam, cam + unit(pitch) * 52], stroke=INK, sw=2.0, head=10)
    sk.arrow([cam, cam + unit(pitch + 90) * 44], stroke=INK, sw=2.0, head=10)
    tip_f = cam + unit(pitch) * 54 + unit(pitch - 90) * 14
    tip_u = cam + unit(pitch + 90) * 56
    sk.text_mid(tip_f[0], tip_f[1], r"$q_f$", size=SIZE_LABEL)
    sk.text_mid(tip_u[0], tip_u[1], r"$q_u$", size=SIZE_LABEL)
    sk.rect(cam[0] - 9, cam[1] - 7, 18, 14, stroke=BLUE_DARK, fill=BLUE_MID, sw=1.6, radius=3)
    sk.text_mid(cam[0] - 16, cam[1], r"$\mathbf{x}$", size=SIZE_LABEL, color=BLUE_DARK, ha="right")

    # Draw the top view with the yaw and the horizontal field of view
    sk.panel(590, 10, 395, 380, "(b) Top view", r"yaw $\psi$, horizontal field of view $\alpha_h$")
    cam = np.array([700.0, 290.0])
    yaw, half_h = 32.0, 37.5
    sk.fov(cam, yaw, half_h, d_min, 200.0, stroke=BLUE, fill=BLUE_LIGHT, sw=1.2, alpha=0.7)
    sk.line([cam, cam + unit(yaw) * 210], stroke=BLUE_DARK, sw=1.2, dash="dashed")
    sk.line([cam, cam + unit(0) * 150], stroke=GREY, sw=1.2, dash="dotted")
    sk.angle(cam, 100, 0, yaw, r"$\psi$", color=GREY_DARK, label_r=118)
    sk.arc(cam[0], cam[1], 150, yaw - half_h, yaw + half_h, stroke=BLUE_DARK, sw=1.3)
    q = cam + unit(yaw + half_h / 2) * 130
    sk.text_mid(q[0], q[1], r"$\alpha_h$", size=SIZE_NOTE, color=BLUE_DARK)
    sk.arrow([cam, cam + unit(yaw) * 52], stroke=INK, sw=2.0, head=10)
    sk.arrow([cam, cam + unit(yaw + 90) * 44], stroke=INK, sw=2.0, head=10)
    tip_f = cam + unit(yaw) * 54 + unit(yaw - 90) * 15
    tip_l = cam + unit(yaw + 90) * 57
    sk.text_mid(tip_f[0], tip_f[1], r"$q_f$", size=SIZE_LABEL)
    sk.text_mid(tip_l[0], tip_l[1], r"$q_\ell$", size=SIZE_LABEL)
    sk.circle(cam[0], cam[1], 7.0, stroke=BLUE_DARK, fill=BLUE_MID, sw=1.6)
    base = np.array([622.0, 360.0])
    sk.arrow([base, base + np.array([46.0, 0.0])], stroke=GREY_DARK, sw=1.5, head=9)
    sk.arrow([base, base + np.array([0.0, -46.0])], stroke=GREY_DARK, sw=1.5, head=9)
    sk.text_mid(base[0] + 56, base[1], r"$x$", size=SIZE_NOTE, color=GREY_DARK, ha="left")
    sk.text_mid(base[0], base[1] - 58, r"$y$", size=SIZE_NOTE, color=GREY_DARK)
    return sk


# =========================================================================
#   Chapter 2, the visibility rules (R1) to (R4)
# =========================================================================
def fig_vis_rules(preview):
    sk = Sketch(FULL_WIDTH, 400)
    sk.panel(15, 10, 480, 380, "(a) Rules (R1) to (R3)", "distance, field of view, incidence")
    c = np.array([255.0, 330.0])
    theta, d_min, d_max, half = 60.0, 55.0, 185.0, 32.0

    # Shade the positions that satisfy the distance and incidence rules
    sk.rect(45, c[1], 420, 42, stroke=None, fill=GREY_SOFT, sw=0, radius=0)
    sk.line([(45, c[1]), (465, c[1])], stroke=GREY_DARK, sw=2.0)
    sk.sector(c[0], c[1], d_min, d_max, 90 - theta, 90 + theta, stroke=BLUE, fill=BLUE_LIGHT, sw=1.2,
              dash="dashed", alpha=0.8)
    for a in (90 - theta, 90 + theta):
        sk.line([c, c + unit(a) * (d_max + 16)], stroke=GREY, sw=1.0, dash="dotted")
    sk.angle(c, 80, 90, 90 + theta, r"$\theta_{\max}$", color=GREY_DARK, label_r=98)
    for d, a, label in ((d_min, 20.0, r"$d_{\min}$"), (d_max, 22.0, r"$d_{\max}$")):
        q = c + unit(a) * (d + 10)
        sk.text_mid(q[0], q[1], label, size=SIZE_NOTE, color=BLUE_DARK)
    sk.rect(c[0] - 9, c[1] - 9, 18, 18, stroke=CYAN_DARK, fill=CYAN_MID, sw=1.5, radius=0)
    sk.normal(c, 90, length=44, label=r"$\mathbf{n}$", label_gap=12)
    sk.text_mid(c[0] + 18, c[1] + 22, r"$\mathbf{c}$", size=SIZE_LABEL, color=CYAN_DARK, ha="left")

    # Place the example viewpoints, compute each rule and mark the verdict beside the name
    views = [
        (np.array([305.0, 215.0]), None, r"$v$", (0.0, -18.0, "center"), (17.0, 0.0)),
        (np.array([175.0, 195.0]), 150.0, r"$v'$", (0.0, 22.0, "center"), (17.0, 0.0)),
        (np.array([85.0, 285.0]), None, r"$v''$", (-14.0, 0.0, "right"), (0.0, -22.0)),
    ]
    expected = [(True, True, True), (True, False, True), (True, True, False)]
    for (p, deg, name, name_at, mark_at), want in zip(views, expected):
        aim = angle_of(c - p) if deg is None else deg
        r1 = d_min <= norm(c - p) <= d_max
        r2 = angle_between(unit(aim), c - p) <= half
        r3 = angle_between(unit(90), p - c) <= theta
        assert (r1, r2, r3) == want, name
        ok = r1 and r2 and r3
        sk.fov(p, aim, half, 0.0, 56.0, stroke=BLUE if ok else GREY, fill=BLUE_MID if ok else GREY_SOFT,
               sw=1.2, alpha=0.6)
        if ok:
            sk.line([p, c], stroke=BLUE_DARK, sw=1.4, dash="dashed")
        sk.circle(p[0], p[1], 6.0, stroke=BLUE_DARK if ok else GREY_DARK,
                  fill=BLUE_DARK if ok else WHITE, sw=1.8)
        sk.text_mid(p[0] + name_at[0], p[1] + name_at[1], name, size=SIZE_LABEL,
                    color=BLUE_DARK if ok else GREY_DARK, ha=name_at[2])
        mark = p + np.array(mark_at)
        if ok:
            sk.check(mark)
        else:
            sk.cross(mark, size=5.0)

    # Explain the marks in a key outside the admissible region
    key = [(True, r"$v$: all three hold"), (False, r"$v'$: fails (R2)"), (False, r"$v''$: fails (R3)")]
    for k, (ok, label) in enumerate(key):
        y = 100 + k * 24
        if ok:
            sk.check((352, y))
        else:
            sk.cross((352, y), size=5.0)
        sk.text_mid(366, y, label, size=SIZE_SMALL, color=GREY_DARK, ha="left")

    # Draw the occlusion rule on a grid with the skip zone of the target cell
    sk.panel(505, 10, 480, 380, "(b) Rule (R4)", r"no cell of $C$ on the segment, skip zone $\delta = 2$")
    size, gx, gy, cols, rows = 28.0, 527.0, 86.0, 15, 10
    roof = {(i, 8) for i in range(2, 15)}
    shelf = {(i, 4) for i in range(3, 8)} | {(3, 5)}
    occupied = roof | shelf
    target = (10, 8)
    delta = 2
    for i in range(cols + 1):
        sk.line([(gx + i * size, gy), (gx + i * size, gy + rows * size)], stroke=GREY_SOFT, sw=1.0)
    for j in range(rows + 1):
        sk.line([(gx, gy + j * size), (gx + cols * size, gy + j * size)], stroke=GREY_SOFT, sw=1.0)
    zone = (target[0] - delta, target[1] - delta, 2 * delta + 1, min(rows - (target[1] - delta),
                                                                     2 * delta + 1))
    sk.rect(gx + zone[0] * size, gy + zone[1] * size, zone[2] * size, zone[3] * size, stroke=GREY,
            fill=GREY_SOFT, sw=1.4, radius=0, dash="dashed")
    for i, j in sorted(occupied):
        sk.rect(gx + i * size, gy + j * size, size, size, stroke=CYAN, fill=CYAN_SOFT, sw=1.0, radius=0)
    sk.rect(gx + target[0] * size, gy + target[1] * size, size, size, stroke=CYAN_DARK, fill=CYAN_MID,
            sw=2.0, radius=0)
    c = np.array([gx + (target[0] + 0.5) * size, gy + (target[1] + 0.5) * size])

    # Walk both rays with the DDA of the report, in grid units
    rays = [(np.array([gx + 14.6 * size, gy + 5.2 * size]), r"$v_1$"),
            (np.array([gx + 0.8 * size, gy + 1.2 * size]), r"$v_2$")]
    for p, name in rays:
        local_p = (p - np.array([gx, gy])) / size
        local_c = (c - np.array([gx, gy])) / size
        cells, _, blocked = dda_cells(local_p, local_c, 1.0, occupied, delta)
        if blocked:
            hit = cells[-1]
            sk.rect(gx + hit[0] * size, gy + hit[1] * size, size, size, stroke=GREY_DARK, fill=GREY_LINE,
                    sw=2.0, radius=0)
        sk.line([p, c], stroke=GREY_DARK if blocked else BLUE_DARK, sw=2.0,
                dash="dashed" if blocked else None)
        sk.circle(p[0], p[1], 6.0, stroke=BLUE_DARK, fill=BLUE_DARK if not blocked else WHITE, sw=1.8)
        sk.text_mid(p[0], p[1] - 17, name, size=SIZE_LABEL, color=BLUE_DARK)
        if blocked:
            q = np.array([gx + (hit[0] + 0.5) * size, gy + (hit[1] + 0.5) * size])
            sk.cross(q, size=5.0, color=INK)
            sk.text_mid(gx + 8.2 * size, gy + 4.5 * size, "blocked", size=SIZE_SMALL, color=GREY_DARK,
                        ha="left")
        else:
            crossed = [cell for cell in roof if cell != target
                       and seg_hits_cell(local_p, local_c, cell[0], cell[1], 1.0)]
            for i, j in crossed:
                sk.rect(gx + i * size, gy + j * size, size, size, stroke=CYAN_DARK, fill=None, sw=2.0,
                        radius=0)
                sk.text_mid(gx + (i + 1.1) * size, gy + (j + 1.5) * size, "skipped", size=SIZE_SMALL,
                            color=GREY_DARK)
    sk.text_mid(gx + 8.1 * size, gy + 5.6 * size, "skip zone", size=SIZE_SMALL, color=GREY_DARK, ha="left")
    sk.text_mid(c[0], c[1] + size * 0.95, r"$\mathbf{c}$", size=SIZE_LABEL, color=CYAN_DARK)
    return sk


# =========================================================================
#   Chapter 2, visibility matrix of a small scene in section
# =========================================================================
MATRIX_CENTRE = np.array([250.0, 330.0])
MATRIX_RADIUS = 115.0
MATRIX_ANGLES = [165.0, 135.0, 105.0, 75.0, 45.0, 15.0]
MATRIX_VIEWS = [((77.0, 157.0), -45.0), ((250.0, 110.0), -100.6), ((411.0, 138.0), -154.5),
                ((96.0, 258.0), -13.0), ((376.0, 224.0), -164.1)]


def matrix_cover_sets(half=35.0, d_min=30.0, d_max=175.0, theta_max=60.0):
    # Compute A from the distance, view and incidence rules, the convex dome needs no occlusion test
    reps = [MATRIX_CENTRE + unit(a) * MATRIX_RADIUS for a in MATRIX_ANGLES]
    sets = []
    for p, deg in MATRIX_VIEWS:
        p = vec(p)
        seen = set()
        for i, (c, a) in enumerate(zip(reps, MATRIX_ANGLES)):
            d = c - p
            if d_min <= norm(d) <= d_max and angle_between(unit(deg), d) <= half \
                    and angle_between(unit(a), p - c) <= theta_max:
                seen.add(i)
        sets.append(seen)
    return reps, sets


def fig_matrix(preview):
    sk = Sketch(FULL_WIDTH, 400)
    reps, sets = matrix_cover_sets()
    assert sets == [{0, 1, 2}, {2, 3}, {3, 4}, {0, 1}, {4}], sets
    m, n = len(reps), len(sets)
    delta = max(len(s) for s in sets)
    nnz = sum(len(s) for s in sets)
    coverable = set().union(*sets)

    sk.panel(15, 10, 520, 380, "(a) Patches and viewpoints", "sight lines where the rules hold")
    off = np.array([15.0, 10.0])
    centre = MATRIX_CENTRE
    sk.poly([centre + unit(a) * MATRIX_RADIUS + off for a in np.linspace(0, 180, 91)], stroke=GREY_DARK,
            fill=GREY_SOFT, sw=2.0)
    sk.ground(off[0] + 30, off[0] + 500, centre[1] + off[1])
    for j, (p, deg) in enumerate(MATRIX_VIEWS):
        for i in sorted(sets[j]):
            sk.line([vec(p) + off, reps[i] + off], stroke=BLUE_MID, sw=1.2)
    for i, a in enumerate(MATRIX_ANGLES):
        arc = [centre + unit(t) * MATRIX_RADIUS + off for t in np.linspace(a - 14, a + 14, 15)]
        sk.line(arc, stroke=CYAN_DARK if i in coverable else GREY, sw=5.0)
        sk.circle(reps[i][0] + off[0], reps[i][1] + off[1], 3.6, stroke=INK, fill=WHITE, sw=1.4)
        q = centre + unit(a) * (MATRIX_RADIUS - 24) + off
        sk.text_mid(q[0], q[1], rf"$p_{i + 1}$", size=SIZE_NOTE,
                    color=CYAN_DARK if i in coverable else GREY_DARK)
    label_side = [(-16, -14, "right"), (0, -20, "center"), (16, -14, "left"), (-14, -14, "right"),
                  (16, -12, "left")]
    for j, (p, deg) in enumerate(MATRIX_VIEWS):
        sk.viewpoint(vec(p) + off, deg, "selected", size=13.0, half=30.0)
        dx, dy, ha = label_side[j]
        sk.text_mid(p[0] + off[0] + dx, p[1] + off[1] + dy, rf"$v_{j + 1}$", size=SIZE_LABEL,
                    color=BLUE_DARK, ha=ha)

    # Draw the matrix A with a row per patch and a column per viewpoint
    sk.panel(550, 10, 435, 380, r"(b) Visibility matrix $A$", r"$A_{ij} = 1$ when $v_j$ sees $p_i$")
    cell, x0, y0 = 38.0, 640.0, 118.0
    for j in range(n):
        sk.text_mid(x0 + (j + 0.5) * cell, y0 - 16, rf"$v_{j + 1}$", size=SIZE_LABEL, color=BLUE_DARK)
    for i in range(m):
        y = y0 + i * cell
        sk.text_mid(x0 - 16, y + cell / 2, rf"$p_{i + 1}$", size=SIZE_LABEL,
                    color=CYAN_DARK if i in coverable else GREY_DARK, ha="right")
        for j in range(n):
            on = i in sets[j]
            fill = CYAN_SOFT if on else (GREY_SOFT if i not in coverable else WHITE)
            sk.rect(x0 + j * cell, y, cell, cell, stroke=GREY_LINE, fill=fill, sw=1.0, radius=0)
            sk.text_mid(x0 + (j + 0.5) * cell, y + cell / 2, "1" if on else "0", size=SIZE_NOTE,
                        color=CYAN_DARK if on else GREY)
    widest = max(range(n), key=lambda j: (len(sets[j]), -j))
    sk.rect(x0 + widest * cell, y0, cell, m * cell, stroke=BLUE_DARK, fill=None, sw=2.2, radius=0)
    for j in range(n):
        sk.text_mid(x0 + (j + 0.5) * cell, y0 + m * cell + 18, str(len(sets[j])), size=SIZE_NOTE,
                    color=GREY_DARK)
    sk.text_mid(x0 - 16, y0 + m * cell + 18, r"$|\mathrm{cover}(j)|$", size=SIZE_SMALL, color=GREY_DARK,
                ha="right")
    unseen = [i for i in range(m) if i not in coverable]
    for i in unseen:
        sk.text_mid(x0 + n * cell + 12, y0 + (i + 0.5) * cell, r"$\notin P^{\star}$", size=SIZE_NOTE,
                    color=GREY_DARK, ha="left")
    sk.lines(x0 + n * cell + 12, y0 + 4, [rf"$\Delta = {delta}$", rf"$\mathrm{{nnz}} = {nnz}$",
                                          rf"$|P^{{\star}}| = {len(coverable)}$"], size=SIZE_NOTE,
             color=INK, gap=1.6)
    members = ", ".join(str(i + 1) for i in sorted(sets[widest]))
    sk.lines(x0 + n * cell + 12, y0 + 4 + 3 * 1.6 * SIZE_NOTE + 8,
             [rf"$\mathrm{{cover}}({widest + 1})$", rf"$= \{{{members}\}}$"], size=SIZE_NOTE,
             color=BLUE_DARK, gap=1.4)
    return sk


# =========================================================================
#   Chapter 2, fewer viewpoints against a shorter tour
# =========================================================================
WALL_X0, WALL_X1, WALL_Y, WALL_PARTS = 40.0, 270.0, 300.0, 6
WALL_SCALE = 10.0                               # pixels per metre
WALL_START = np.array([22.0, 282.0])
WALL_COVERS = {
    "A": [np.array([97.5, 140.3]), np.array([212.5, 140.3])],
    "B": [np.array([78.3, 239.4]), np.array([155.0, 239.4]), np.array([231.7, 239.4])],
}


def wall_elements(x0, x1, y, count):
    step = (x1 - x0) / count
    return [np.array([x0 + (k + 0.5) * step, y]) for k in range(count)]


def sees_wall(p, elem, half=25.0, d_max=200.0, theta_max=60.0):
    d = elem - p
    return norm(d) <= d_max and angle_between(unit(-90), d) <= half \
        and angle_between(unit(90), p - elem) <= theta_max


def wall_tours():
    # Check that both covers see the whole wall, then take the shortest tour of each
    elems = wall_elements(WALL_X0, WALL_X1, WALL_Y, WALL_PARTS)
    tours = {}
    for name, views in WALL_COVERS.items():
        seen = [{k for k, e in enumerate(elems) if sees_wall(v, e)} for v in views]
        assert set().union(*seen) == set(range(WALL_PARTS)), name
        order, length = best_tour([WALL_START] + views, 0)
        tours[name] = (order, length / WALL_SCALE, seen)
    return tours


def draw_wall_tour(sk, off, name, tour):
    # Draw what every viewpoint sees, the wall in its parts and the closed tour
    views = WALL_COVERS[name]
    order, _, seen = tour
    step = (WALL_X1 - WALL_X0) / WALL_PARTS
    for v, s in zip(views, seen):
        a = np.array([WALL_X0 + min(s) * step, WALL_Y])
        b = np.array([WALL_X0 + (max(s) + 1) * step, WALL_Y])
        sk.poly([v + off, a + off, b + off], stroke=BLUE, fill=BLUE_LIGHT, sw=1.0, alpha=0.8)
    sk.rect(WALL_X0 + off[0], WALL_Y + off[1], WALL_X1 - WALL_X0, 34, stroke=GREY_DARK,
            fill=GREY_SOFT, sw=1.8, radius=0)
    for k in range(WALL_PARTS):
        sk.line([(WALL_X0 + k * step + 3 + off[0], WALL_Y + off[1]),
                 (WALL_X0 + (k + 1) * step - 3 + off[0], WALL_Y + off[1])], stroke=CYAN_DARK, sw=4.5)
    pts = [WALL_START] + views
    loop = [pts[k] + off for k in order] + [pts[order[0]] + off]
    for i in range(len(loop) - 1):
        sk.link(loop[i], loop[i + 1], 9.0, 9.0, stroke=BLUE_DARK, sw=2.0, head=11)
    for v in views:
        sk.viewpoint(v + off, -90.0, "selected", size=12.0, half=25.0)
    sk.takeoff(WALL_START + off, side="above", size=SIZE_NOTE)


def fig_tradeoff(preview):
    sk = Sketch(FULL_WIDTH, 400)
    tours = wall_tours()
    l_a, l_b = tours["A"][1], tours["B"][1]
    assert l_a > l_b
    lam_star = l_a - l_b
    # Keep the printed lengths, their difference and the costs of the text consistent after rounding
    assert round(lam_star, 1) == round(round(l_a, 1) - round(l_b, 1), 1)
    for lam in (0.0, 4.0, 10.0):
        assert round(l_a + 2 * lam, 1) == round(round(l_a, 1) + 2 * lam, 1)
        assert round(l_b + 3 * lam, 1) == round(round(l_b, 1) + 3 * lam, 1)

    xs = [15, 345]
    for idx, name in enumerate("AB"):
        sk.panel(xs[idx], 10, 310, 380, f"({'ab'[idx]}) Cover {name}",
                 rf"$|S| = {len(WALL_COVERS[name])}$, $L = {tours[name][1]:.1f}$ m")
        draw_wall_tour(sk, np.array([xs[idx], 10.0]), name, tours[name])

    # Plot J against lambda for both covers, the lines cross at lambda star
    sk.panel(675, 10, 310, 380, r"(c) Cost $J = L + \lambda |S|$",
             rf"crossing at $\lambda^{{\star}} = L_A - L_B = {lam_star:.1f}$ m")
    px0, py0, pw, ph = 725.0, 330.0, 235.0, 230.0
    lam_max = 2.0 * lam_star
    j_max = max(l_a + 2 * lam_max, l_b + 3 * lam_max)
    j_min = 0.8 * l_b

    def to_px(lam, j):
        return np.array([px0 + lam / lam_max * pw, py0 - (j - j_min) / (j_max - j_min) * ph])

    sk.arrow([(px0, py0), (px0 + pw + 18, py0)], stroke=GREY_DARK, sw=1.5, head=10)
    sk.arrow([(px0, py0), (px0, py0 - ph - 18)], stroke=GREY_DARK, sw=1.5, head=10)
    sk.text_mid(px0 + pw + 22, py0 + 18, r"$\lambda$", size=SIZE_LABEL, color=GREY_DARK, ha="right")
    sk.text_mid(px0 - 10, py0 - ph - 14, r"$J$", size=SIZE_LABEL, color=GREY_DARK, ha="right")
    star = to_px(lam_star, l_a + 2 * lam_star)
    sk.rect(px0, py0 - ph, star[0] - px0, ph, stroke=None, fill=CYAN_LIGHT, sw=0, radius=0)
    sk.line([(star[0], py0), (star[0], star[1])], stroke=GREY, sw=1.2, dash="dotted")
    sk.text_mid(star[0], py0 + 18, r"$\lambda^{\star}$", size=SIZE_LABEL, color=GREY_DARK)
    sk.line([to_px(0, l_a), to_px(lam_max, l_a + 2 * lam_max)], stroke=BLUE_DARK, sw=2.4)
    sk.line([to_px(0, l_b), to_px(lam_max, l_b + 3 * lam_max)], stroke=BLUE, sw=2.4, dash="dashed")
    sk.circle(star[0], star[1], 4.5, stroke=INK, fill=INK, sw=1.0)
    end_a = to_px(lam_max, l_a + 2 * lam_max)
    end_b = to_px(lam_max, l_b + 3 * lam_max)
    sk.text_mid(end_a[0] - 4, end_a[1] + 18, "A", size=SIZE_LABEL, color=BLUE_DARK)
    sk.text_mid(end_b[0] - 14, end_b[1] - 4, "B", size=SIZE_LABEL, color=BLUE)
    sk.lines(px0 + 8, py0 - 52, ["B is", "cheaper"], size=SIZE_SMALL, color=CYAN_DARK)
    sk.lines(star[0] + 10, py0 - 52, ["A is", "cheaper"], size=SIZE_SMALL, color=GREY_DARK)
    sk.text(px0 + pw / 2, py0 + 46, r"two-phase picks A, the smaller $|S|$", size=SIZE_SMALL,
            color=GREY_DARK, ha="center")
    return sk


# =========================================================================
#   Chapter 2, the two reductions of the hardness proofs
# =========================================================================
def fig_reductions(preview):
    sk = Sketch(FULL_WIDTH, 380)
    sk.panel(15, 10, 480, 360, "(a) Vertex cover to set cover", r"$T_u = \{e \in E : u \in e\}$")
    pos = {"a": np.array([70.0, 215.0]), "b": np.array([150.0, 125.0]), "c": np.array([230.0, 215.0]),
           "d": np.array([150.0, 305.0])}
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("b", "d")]
    cover = {"b", "d"}
    assert all(u in cover or w in cover for u, w in edges)
    middle = np.mean(list(pos.values()), axis=0)
    for k, (u, w) in enumerate(edges):
        p, q = pos[u], pos[w]
        sk.line([p, q], stroke=CYAN_DARK, sw=3.0)
        mid = (p + q) / 2
        # Push each label away from the middle of the graph, the diagonal label goes right
        nrm = np.array([-(q - p)[1], (q - p)[0]]) / norm(q - p)
        away = mid - middle
        if norm(away) < 1e-6:
            nrm = np.array([1.0, 0.0])
        elif np.dot(nrm, away) < 0:
            nrm = -nrm
        lab = mid + nrm * 16
        sk.text_mid(lab[0], lab[1], rf"$e_{k + 1}$", size=SIZE_NOTE, color=CYAN_DARK)
    for name, p in pos.items():
        on = name in cover
        sk.circle(p[0], p[1], 15.0, stroke=BLUE_DARK, fill=BLUE_DARK if on else WHITE, sw=2.0)
        sk.text_mid(p[0], p[1], name, size=SIZE_LABEL, color=WHITE if on else BLUE_DARK)
    sk.text(150, 352, r"vertex cover $\{b, d\}$, $K = 2$", size=SIZE_NOTE, color=GREY_DARK, ha="center")
    sk.arrow([(262, 215), (300, 215)], stroke=GREY, sw=2.0)

    cell, x0, y0 = 34.0, 340.0, 120.0
    names = list(pos)
    for j, u in enumerate(names):
        on = u in cover
        sk.text_mid(x0 + (j + 0.5) * cell, y0 - 16, rf"$T_{u}$", size=SIZE_NOTE,
                    color=BLUE_DARK if on else GREY_DARK)
    for i, (u, w) in enumerate(edges):
        sk.text_mid(x0 - 12, y0 + (i + 0.5) * cell, rf"$e_{i + 1}$", size=SIZE_NOTE, color=CYAN_DARK,
                    ha="right")
        for j, v in enumerate(names):
            inside = v in (u, w)
            sk.rect(x0 + j * cell, y0 + i * cell, cell, cell, stroke=GREY_LINE,
                    fill=CYAN_SOFT if inside else WHITE, sw=1.0, radius=0)
            sk.text_mid(x0 + (j + 0.5) * cell, y0 + (i + 0.5) * cell, "1" if inside else "0",
                        size=SIZE_NOTE, color=CYAN_DARK if inside else GREY)
    for j, u in enumerate(names):
        if u in cover:
            sk.rect(x0 + j * cell, y0, cell, len(edges) * cell, stroke=BLUE_DARK, fill=None, sw=2.2,
                    radius=0)
    sk.text(x0 + 2 * cell, 352, r"$T_b, T_d$ cover $E$", size=SIZE_NOTE, color=GREY_DARK, ha="center")

    # Draw the Hamiltonian cycle reduction on a small graph
    sk.panel(505, 10, 480, 360, r"(b) Hamiltonian cycle to TSP", r"$d = 1$ on $E$, $d = 2$ otherwise")
    centre = np.array([680.0, 218.0])
    ring = {k + 1: centre + unit(90 + 72 * k) * 105 for k in range(5)}
    graph = {(1, 2), (2, 3), (3, 4), (4, 5), (1, 5), (1, 3)}
    cycle = [1, 2, 3, 4, 5]
    for u in range(1, 6):
        for w in range(u + 1, 6):
            if (u, w) not in graph:
                sk.line([ring[u], ring[w]], stroke=GREY_LINE, sw=1.4, dash="dotted")
    for u, w in sorted(graph):
        sk.line([ring[u], ring[w]], stroke=CYAN_DARK, sw=2.4)
    for k in range(5):
        u, w = cycle[k], cycle[(k + 1) % 5]
        sk.line([ring[u], ring[w]], stroke=BLUE_DARK, sw=4.0)
    for u, p in ring.items():
        sk.circle(p[0], p[1], 14.0, stroke=BLUE_DARK, fill=WHITE, sw=2.0)
        sk.text_mid(p[0], p[1], str(u), size=SIZE_LABEL, color=BLUE_DARK)
    lx = 820
    sk.line([(lx, 150), (lx + 26, 150)], stroke=CYAN_DARK, sw=2.4)
    sk.text_mid(lx + 34, 150, r"edge of $G$, $d = 1$", size=SIZE_SMALL, ha="left")
    sk.line([(lx, 180), (lx + 26, 180)], stroke=GREY_LINE, sw=1.4, dash="dotted")
    sk.text_mid(lx + 34, 180, r"not in $G$, $d = 2$", size=SIZE_SMALL, ha="left")
    sk.line([(lx, 210), (lx + 26, 210)], stroke=BLUE_DARK, sw=4.0)
    sk.text_mid(lx + 34, 210, "tour of length 5", size=SIZE_SMALL, ha="left")
    sk.lines(lx, 246, [r"$B = n = 5$: a tour of", "length 5 uses only edges",
                       r"of $G$, so it is a", "Hamiltonian cycle"], size=SIZE_SMALL, color=GREY_DARK)
    return sk


FIGURES = {
    "patches": fig_patches,
    "camera": fig_camera,
    "vis_rules": fig_vis_rules,
    "matrix": fig_matrix,
    "tradeoff": fig_tradeoff,
    "reductions": fig_reductions,
}
