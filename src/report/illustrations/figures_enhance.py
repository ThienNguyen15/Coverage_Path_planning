# =========================================================================
#   figures_enhance.py, illustrations of chapters 6 and 7 and of the theory
#   appendix, the plan that takes its photos in flight
#
#   - Steps of the joint plans between the tour and the evaluation
#   - Cost of a corner and of a slow photo, and what both do to two covers
#     of the same wall
#   - Moves of the joint search, the counters that name a redundant
#     viewpoint and the states of the exact solver
#   - Smooth trajectory through fixed viewpoints, fitted here with a small
#     minimum jerk spline and the penalties of the method
#   - Banded system of the spline, penalty and time map, and the guarantees
#     of both plans for the conclusion
#
#   Usage:
#      imported by make_illustrations.py
# =========================================================================
import math

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize

from figures_design import icon_box, input_card, step_card
from figures_model import WALL_COVERS, WALL_SCALE, WALL_START, draw_wall_tour, wall_tours
from sketch import (
    Chart, Sketch, Style, FULL_WIDTH, SIZE_LABEL, SIZE_NOTE, SIZE_SMALL,
    INK, GREY_DARK, GREY, GREY_LINE, GREY_SOFT, WHITE,
    BLUE, BLUE_DARK, BLUE_MID, BLUE_LIGHT,
    CYAN, CYAN_DARK, CYAN_STRONG, CYAN_MID, CYAN_SOFT, CYAN_LIGHT,
    norm, vec, tour_length,
)

# === Flight limits of the report in metres and seconds ===
V_MAX, A_MAX = 2.0, 1.0
STOP_TIME = V_MAX / A_MAX                       # lost by one stop on a straight line
STOP_LENGTH = V_MAX ** 2 / A_MAX                # shortest leg that reaches the top speed

# === Curves of the charts ===
MODEL_CURVE = Style(BLUE_DARK, BLUE_MID, "circle", None)
SECOND_CURVE = Style(CYAN_STRONG, CYAN_SOFT, "triangle", None)
STOP_CURVE = Style(GREY, GREY_SOFT, "square", None)


# =========================================================================
#   Flight time model of chapter 6
# =========================================================================
def turn_angle(a, b, c):
    # Return the change of the flight direction at b in radians
    u, w = vec(b) - vec(a), vec(c) - vec(b)
    cosine = float(np.dot(u, w)) / (norm(u) * norm(w))
    return math.acos(max(-1.0, min(1.0, cosine)))


def stop_share(turn, photo_speed=V_MAX):
    # Return the share of a full stop that one viewpoint costs
    return max(math.sin(turn / 2.0) ** 2, (1.0 - photo_speed / V_MAX) ** 2)


def flight_time(nodes, photo_speed=V_MAX):
    # Add the legs and the corners of a closed tour that starts at the take-off point
    count = len(nodes)
    legs = tour_length(nodes, list(range(count))) / V_MAX
    shares = [stop_share(turn_angle(nodes[i - 1], nodes[i], nodes[(i + 1) % count]), photo_speed)
              for i in range(1, count)]
    return legs + STOP_TIME * (1.0 + sum(shares)), legs, shares


def rest_time(length):
    # Return the time of a leg flown from rest to rest
    if length >= STOP_LENGTH:
        return length / V_MAX + STOP_TIME
    return 2.0 * math.sqrt(length / A_MAX)


# =========================================================================
#   Chapter 6, steps of the joint plans
# =========================================================================
def draw_step_icon(sk, x, y, kind):
    # Draw the icon of a step inside the box of icon_box
    icon_box(sk, x, y, "")
    cx, cy = x + 23, y + 23
    if kind == "fine":
        for row in range(4):
            for col in range(4):
                sk.rect(cx - 15 + col * 8, cy - 15 + row * 8, 6, 6, stroke=CYAN_DARK,
                        fill=CYAN_MID if row + col < 5 else WHITE, sw=0.9, radius=1)
    elif kind == "joint":
        sk.line([(cx - 14, cy + 9), (cx - 5, cy - 11), (cx + 13, cy + 10)], stroke=GREY, sw=1.3,
                dash="dotted")
        sk.line([(cx - 14, cy + 9), (cx, cy + 1), (cx + 13, cy + 10)], stroke=CYAN_DARK, sw=2.0)
        sk.circle(cx - 5, cy - 11, 3.4, stroke=GREY, fill=WHITE, sw=1.3)
        for p in ((cx - 14, cy + 9), (cx, cy + 1), (cx + 13, cy + 10)):
            sk.circle(*p, 3.4, stroke=CYAN_DARK, fill=CYAN_STRONG, sw=1.0)
    elif kind == "trajectory":
        pts = [(cx - 15, cy + 10), (cx - 6, cy - 9), (cx + 5, cy + 4), (cx + 15, cy - 10)]
        sk.curve(pts, stroke=CYAN_DARK, sw=2.2)
        for p in pts:
            sk.circle(*p, 3.2, stroke=CYAN_DARK, fill=CYAN_MID, sw=1.0)
    elif kind == "tour":
        pts = [(cx - 12, cy - 3), (cx - 2, cy - 12), (cx + 12, cy - 5), (cx + 8, cy + 11),
               (cx - 8, cy + 10)]
        sk.poly(pts, stroke=BLUE_DARK, fill=None, sw=1.5)
        for p in pts:
            sk.circle(*p, 2.8, stroke=BLUE_DARK, fill=BLUE_MID, sw=1.0)
    elif kind == "matrix":
        for row in range(3):
            for col in range(3):
                sk.rect(cx - 14 + col * 10, cy - 14 + row * 10, 8, 8, stroke=BLUE_DARK,
                        fill=BLUE_MID if (row * col) % 2 == 0 else WHITE, sw=0.9, radius=1)


def fig_enhance_pipeline(preview):
    sk = Sketch(FULL_WIDTH, 478)
    card_w, card_h, gap = 224, 196, 22
    x0 = (FULL_WIDTH - 4 * card_w - 3 * gap) / 2
    xs = [x0 + k * (card_w + gap) for k in range(4)]
    y_in, y1 = 12, 136

    # Draw the inputs, every arrow ends at a step that reads the input
    inputs = [("Phase 1 data", [r"$V$, $A$ and $P^{\star}$", "of the same run"], "matrix"),
              ("Basic plan", [r"cover $S$, tour $\pi$", "by greedy and LKH"], "tour"),
              ("Flight limits", [r"$v_{\max}$, $a_{\max}$, camera", "rate, photo speed"], "")]
    for k, (title, rows, icon) in enumerate(inputs):
        input_card(sk, xs[k], y_in, card_w, title, rows, "limits" if not icon else icon)
        if icon:
            draw_step_icon(sk, xs[k] + 7, y_in + 16, icon)
            sk.rect(xs[k] + 7, y_in + 16, 46, 46, stroke=BLUE, fill=None, sw=1.8)
        cx = xs[k] + card_w / 2
        sk.arrow([(cx, y_in + 80), (cx, y1 - 4)], stroke=BLUE, sw=1.5)
    sk.arrow([(xs[0] + card_w - 40, y_in + 80), (xs[1] + 40, y1 - 4)], stroke=BLUE, sw=1.5)
    sk.arrow([(xs[2] + 40, y_in + 80), (xs[1] + card_w - 40, y1 - 4)], stroke=BLUE, sw=1.5)

    # Draw the steps, they follow the tour of step 5 and hand over to step 6
    steps = [("5a", "Fine coverage", ["patches of 0.5 m, same", "visibility rule"],
              r"cells every $v_j$ sees", "fine"),
             ("5b", "Joint search", ["simulated annealing,", "viewpoints and order",
                                     "change together"], r"new $S$ and $\pi$", "joint"),
             ("5c", "Trajectory", ["minimum jerk spline", "(MINCO) through the",
                                   "viewpoints in this order"],
              r"path and speed $\mathbf{p}(t)$", "trajectory")]
    for k, (step, title, rows, out, icon) in enumerate(steps):
        step_card(sk, xs[k], y1, card_w, card_h, step, title, rows, out, "")
        draw_step_icon(sk, xs[k] + 12, y1 + 12, icon)
    step_card(sk, xs[3], y1, card_w, card_h, 6, "Evaluate", ["coverage, flight time,",
              "limits read back from", "the finished flight"], "metrics of the plan", "evaluate")
    for k in range(3):
        sk.arrow([(xs[k] + card_w + 3, y1 + 98), (xs[k + 1] - 3, y1 + 98)], stroke=GREY, sw=2.0)

    # Mark the steps of both plans, the plan without MINCO skips step 5c
    plans = [(1, 12, "Joint, without MINCO", "a stop at every viewpoint, in the cost and in flight"),
             (2, 80, "Joint, with MINCO (Enhance)",
              "photos in flight, a viewpoint costs its turn, not a stop")]
    for last, drop, name, note in plans:
        left, right, y = xs[0] + 6, xs[last] + card_w - 6, y1 + card_h + drop
        sk.line([(left, y), (left, y + 8), (right, y + 8), (right, y)], stroke=BLUE_DARK, sw=1.4)
        sk.text((left + right) / 2, y + 30, name, size=SIZE_LABEL, color=BLUE_DARK, ha="center")
        sk.text((left + right) / 2, y + 52, note, size=SIZE_NOTE, color=GREY_DARK, ha="center")
    return sk


# =========================================================================
#   Chapter 6, cost of a corner and of a slow photo
#
#   - The manoeuvre keeps the largest acceleration along the change of the
#     velocity and passes the viewpoint half way
#   - Its loss is integrated here and compared with the formula of the text
# =========================================================================
def corner_manoeuvre(turn, samples=81):
    # Fly from one leg direction into the other, positions relative to the viewpoint
    u_in, u_out = np.array([1.0, 0.0]), np.array([math.cos(turn), math.sin(turn)])
    half = V_MAX * math.sin(turn / 2.0) / A_MAX
    push = A_MAX * (u_out - u_in) / norm(u_out - u_in)
    t = np.linspace(-half, half, samples)[:, None]
    return half, V_MAX * (u_in + u_out) / 2.0 * t + push * t ** 2 / 2.0, u_in, u_out, push


def corner_loss(turn):
    # Compare the time of the manoeuvre with its way along both legs at the top speed
    half, path, u_in, u_out, _ = corner_manoeuvre(turn)
    way = float(-path[0] @ u_in + path[-1] @ u_out)
    return 2.0 * half - way / V_MAX


def fig_corner_cost(preview):
    sk = Sketch(FULL_WIDTH, 372)
    width, xs, top, height = 316.0, [15.0, 342.0, 669.0], 10, 352
    for deg in (30.0, 60.0, 90.0, 120.0, 180.0):
        s = math.sin(math.radians(deg) / 2.0)
        assert abs(corner_loss(math.radians(deg)) - STOP_TIME * s ** 3) < 1e-9
        assert s ** 3 <= stop_share(math.radians(deg)) + 1e-12 <= 1.0 + 1e-9

    # Draw a right angle turn through the viewpoint
    turn = math.radians(90.0)
    half, path, u_in, u_out, push = corner_manoeuvre(turn)
    offset = abs(float(path[-1] @ np.array([-u_out[1], u_out[0]])))
    assert abs(offset - V_MAX ** 2 / (4.0 * A_MAX) * math.sin(turn / 2.0) * math.sin(turn)) < 1e-9
    sk.panel(xs[0], top, width, height, "(a) Turn in flight", r"$\chi = 90^\circ$, constant acceleration")
    scale = 44.0
    node = np.array([xs[0] + 196.0, 262.0])
    page = lambda p: node + scale * np.array([p[0], -p[1]])
    sk.line([page(-3.9 * u_in), node], stroke=GREY_LINE, sw=6.0)
    sk.line([node, page(3.9 * u_out)], stroke=GREY_LINE, sw=6.0)
    sk.line([node, page(1.7 * u_in)], stroke=GREY, sw=1.3, dash="dashed")
    sk.angle(node, 44, 0, 90, r"$\chi_j$", color=GREY_DARK, label_r=60, size=SIZE_LABEL)
    flown = [page(path[0] - 1.75 * u_in)] + [page(p) for p in path] + [page(path[-1] + 1.35 * u_out)]
    sk.arrow(flown, stroke=BLUE_DARK, sw=3.0, head=13)
    for p in (path[0], path[-1]):
        sk.circle(*page(p), 4.5, stroke=BLUE_DARK, fill=WHITE, sw=1.8)
    tip = node + 52.0 * np.array([push[0], -push[1]]) / A_MAX
    sk.arrow([node, tip], stroke=CYAN_DARK, sw=2.0, head=10)
    sk.text_mid(tip[0] - 14, tip[1] - 10, r"$a_{\max}$", size=SIZE_LABEL, color=CYAN_DARK)
    sk.circle(*node, 6.5, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.8)
    sk.text_mid(node[0] + 16, node[1] + 16, r"$w_j$", size=SIZE_LABEL, color=BLUE_DARK)
    sk.text_mid(page((-3.0, 0))[0], node[1] - 15, "leg in", size=SIZE_SMALL, color=GREY_DARK)
    sk.text_mid(node[0] - 12, page((0, 3.5))[1], "leg out", size=SIZE_SMALL, color=GREY_DARK, ha="right")
    sk.lines(xs[0] + 28, 316, [rf"passes $w_j$ after {half:.2f} s,", f"{offset:.2f} m beside both legs"],
             size=SIZE_SMALL, color=BLUE_DARK)

    # Compare the share of the model with the share the manoeuvre loses
    sk.panel(xs[1], top, width, height, "(b) Share of one stop", "by the turn angle")
    chart = Chart(sk, (xs[1] + 52, 132, 232, 172), (0.0, 180.0), (0.0, 1.0))
    chart.grid([0, 60, 120, 180], [0, 0.25, 0.5, 0.75, 1.0],
               xlabels=[rf"${v}^\circ$" for v in (0, 60, 120, 180)])
    degs = np.linspace(0.0, 180.0, 91)
    chart.path(degs, [1.0] * degs.size, STOP_CURVE._replace(dash="dashed"))
    chart.path(degs, [corner_loss(math.radians(d)) / STOP_TIME if d > 0 else 0.0 for d in degs],
               SECOND_CURVE)
    chart.path(degs, [stop_share(math.radians(d)) for d in degs], MODEL_CURVE, sw=3.0)
    chart.axes(r"turn angle $\chi_j$")
    sk.text_mid(*(chart.px(5, 1.0) + (0, -13)), "full stop", size=SIZE_SMALL, color=GREY_DARK, ha="left")
    sk.text_mid(*chart.px(6, 0.84), r"model $\sin^2(\chi_j/2)$", size=SIZE_SMALL, color=BLUE_DARK,
                ha="left")
    sk.text_mid(*chart.px(180, 0.35), "turn of (a)", size=SIZE_SMALL, color=CYAN_DARK, ha="right")
    sk.text_mid(*chart.px(180, 0.22), r"$\sin^3(\chi_j/2)$", size=SIZE_SMALL, color=CYAN_DARK, ha="right")

    # Brake to the speed of a photo on a straight leg, the area above is the way lost
    slow = V_MAX / 2.0
    share = stop_share(0.0, slow)
    lost = (V_MAX - slow) ** 2 / A_MAX
    assert abs(lost / V_MAX - share * STOP_TIME) < 1e-12
    sk.panel(xs[2], top, width, height, "(c) Slow photo", "speed on a straight leg")
    chart = Chart(sk, (xs[2] + 46, 132, 236, 172), (0.0, 6.0), (0.0, 1.12 * V_MAX))
    chart.grid(range(0, 7, 2), [0, 1, 2])
    profile = lambda low: [(0.0, V_MAX), (3.0 - (V_MAX - low) / A_MAX, V_MAX), (3.0, low),
                           (3.0 + (V_MAX - low) / A_MAX, V_MAX), (6.0, V_MAX)]
    for low, fill, style in ((0.0, GREY_SOFT, STOP_CURVE), (slow, BLUE_MID, MODEL_CURVE)):
        pts = profile(low)
        sk.poly([chart.px(*p) for p in pts[1:4]], stroke=None, fill=fill)
        chart.path(*zip(*pts), style, sw=2.6)
    sk.circle(*chart.px(3.0, slow), 5.0, stroke=BLUE_DARK, fill=WHITE, sw=1.8)
    sk.circle(*chart.px(3.0, 0.0), 5.0, stroke=GREY_DARK, fill=WHITE, sw=1.8)
    chart.axes("time (s)", "speed (m/s)")
    for x, fill, stroke, label in ((xs[2] + 28, BLUE_MID, BLUE_DARK, f"{share:g} stop"),
                                   (xs[2] + 142, GREY_SOFT, GREY, "1 stop")):
        sk.rect(x, 82, 16, 16, stroke=stroke, fill=fill, sw=1.3, radius=3)
        sk.text_mid(x + 24, 90, label, size=SIZE_SMALL, color=GREY_DARK, ha="left")
    return sk


# =========================================================================
#   Chapter 6, the two covers of the trade-off figure under both times
# =========================================================================
def fig_flight_cost(preview):
    sk = Sketch(FULL_WIDTH, 400)
    tours = wall_tours()
    xs = [15, 345]
    times = {}
    for idx, name in enumerate("AB"):
        order, length, _ = tours[name]
        nodes = [(([WALL_START] + WALL_COVERS[name])[k]) / WALL_SCALE for k in order]
        in_flight, legs, shares = flight_time(nodes)
        stops = sum(rest_time(norm(nodes[i] - nodes[(i + 1) % len(nodes)])) for i in range(len(nodes)))
        assert abs(legs - length / V_MAX) < 1e-9
        assert abs(stops - flight_time(nodes, 0.0)[0]) < 1e-9
        times[name] = (legs, stops - legs, in_flight - legs)
        off = np.array([xs[idx], 10.0])
        sk.panel(xs[idx], 10, 310, 380, f"({'ab'[idx]}) Cover {name}",
                 rf"$|S| = {len(shares)}$, share of a stop at each")
        draw_wall_tour(sk, off, name, tours[name])
        for node, share in zip(nodes[1:], shares):
            p = node * WALL_SCALE + off
            sk.text_mid(p[0], p[1] - 22, f"{share:.2f}", size=SIZE_NOTE, color=CYAN_DARK)
    assert times["B"][0] + times["B"][2] < times["A"][0] + times["A"][2]

    # Stack legs and stops or corners of both covers
    sk.panel(675, 10, 310, 380, "(c) Flight time", "stops at the photos or not")
    base, scale, bar = 330.0, 6.6, 46.0
    sk.line([(700, base), (962, base)], stroke=GREY_DARK, sw=1.5)
    for g, name in enumerate("AB"):
        legs, stops, corners = times[name]
        for q, (extra, fill, label) in enumerate(((stops, GREY_LINE, "stops"),
                                                  (corners, CYAN_STRONG, "in flight"))):
            x = 712 + g * 130 + q * 56
            h_leg, h_extra = legs * scale, extra * scale
            sk.rect(x, base - h_leg, bar, h_leg, stroke=BLUE_DARK, fill=BLUE_MID, sw=1.2, radius=0)
            sk.rect(x, base - h_leg - h_extra, bar, h_extra, stroke=GREY_DARK if q == 0 else CYAN_DARK,
                    fill=fill, sw=1.2, radius=0)
            sk.text_mid(x + bar / 2, base - h_leg - h_extra - 12, f"{legs + extra:.1f} s",
                        size=SIZE_SMALL, color=INK)
            sk.text_mid(x + bar / 2, base + 14, label, size=SIZE_SMALL - 1, color=GREY_DARK)
        sk.text_mid(712 + g * 130 + 51, base + 36, f"cover {name}", size=SIZE_NOTE, color=BLUE_DARK)
    sk.text_mid(712 + bar / 2, base - 80, "legs", size=SIZE_SMALL, color=BLUE_DARK)
    return sk


# =========================================================================
#   Chapter 6, moves of the joint search
#
#   - Positions in metres with y pointing up, the wall lies on y = 0
#   - Every viewpoint in front of the wall sees two of its six patches
#   - Both sides of a move are priced with the flight time model
# =========================================================================
WALL_PART = 4.0
WALL_HOME = (-3.0, 1.0)
WALL_VIEWS = {1: (4.0, 9.0), 2: (8.0, 14.5), 3: (12.0, 9.0), 4: (16.0, 14.5), 5: (20.0, 9.0)}


def seen_parts(p, count=6, half=25.0):
    # List the wall patches inside the view cone of a camera that looks straight at the wall
    reach = p[1] * math.tan(math.radians(half))
    return {i for i in range(1, count + 1)
            if p[0] - reach <= (i - 1) * WALL_PART and i * WALL_PART <= p[0] + reach}


def tour_edges(order):
    return {frozenset((order[i - 1], order[i])) for i in range(len(order))}


def draw_move(sk, page, nodes, before, after):
    # Draw both tours, node 0 is the take-off point, and return the change of the flight time
    old, new = tour_edges(before), tour_edges(after)
    for edge in old - new:
        a, b = sorted(edge)
        sk.line([page(nodes[a]), page(nodes[b])], stroke=GREY, sw=1.8, dash="dashed")
    for i, a in enumerate(after):
        b = after[(i + 1) % len(after)]
        added = frozenset((a, b)) not in old
        sk.link(page(nodes[a]), page(nodes[b]), 8, 9, stroke=BLUE_DARK if added else BLUE,
                sw=3.4 if added else 1.5, head=12 if added else 9)
    around = lambda order, k: {order[order.index(k) - 1], order[(order.index(k) + 1) % len(order)]}
    for k in nodes:
        x, y = page(nodes[k])
        if k == 0:
            sk.takeoff((x, y), "", "left")
        elif k not in after:
            sk.circle(x, y, 5.5, stroke=GREY, fill=WHITE, sw=1.6)
        elif k in before + after:
            if k not in before or around(before, k) != around(after, k):
                sk.circle(x, y, 10.0, stroke=CYAN_STRONG, fill=WHITE, sw=2.4)
            sk.circle(x, y, 5.5, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.5)
    return flight_time([vec(nodes[k]) for k in after])[0] - flight_time([vec(nodes[k]) for k in before])[0]


def draw_wall_move(sk, page, before, after):
    # Draw the wall with the cones of the plan after the move, then both tours
    for k in after[1:]:
        parts = seen_parts(WALL_VIEWS[k])
        foot = [page(((min(parts) - 1) * WALL_PART, 0.0)), page((max(parts) * WALL_PART, 0.0))]
        sk.poly([page(WALL_VIEWS[k])] + foot, stroke=BLUE_MID, fill=BLUE_LIGHT, sw=1.0, alpha=0.7)
    x0, y0 = page((0.0, 0.0))
    x1 = page((6 * WALL_PART, 0.0))[0]
    sk.rect(x0, y0, x1 - x0, 24, stroke=GREY_DARK, fill=GREY_SOFT, sw=1.5, radius=0)
    for i in range(6):
        a, b = page((i * WALL_PART, 0.0)), page(((i + 1) * WALL_PART, 0.0))
        sk.line([a + (2, 0), b - (2, 0)], stroke=CYAN_DARK, sw=4.0)
        sk.text_mid((a[0] + b[0]) / 2, y0 + 13, rf"$p_{i + 1}$", size=SIZE_SMALL, color=GREY_DARK)
    nodes = {0: WALL_HOME, **{k: WALL_VIEWS[k] for k in sorted(set(before + after) - {0})}}
    change = draw_move(sk, page, nodes, before, after)
    for k in nodes:
        if k:
            x, y = page(nodes[k])
            sk.text_mid(x, y - 23, rf"$v_{k}$", size=SIZE_LABEL,
                        color=BLUE_DARK if k in after else GREY)
    return change


def fig_joint_moves(preview):
    sk = Sketch(FULL_WIDTH, 372)
    width, height, top, scale = 237.0, 318, 8, 7.4
    xs = [11.0 + k * (width + 10.0) for k in range(4)]
    every = set(range(1, 7))
    assert [seen_parts(WALL_VIEWS[k]) for k in range(1, 6)] == [{k, k + 1} for k in range(1, 6)]

    # Change the viewpoints in front of the wall, every plan stays a cover
    wall_moves = [("(a) Exchange", "$v_3$ in, $v_2$ and $v_4$ out", [0, 1, 2, 4, 5], [0, 1, 3, 5]),
                  ("(b) Drop", "$v_2$ is redundant", [0, 1, 2, 3, 5], [0, 1, 3, 5])]
    changes = []
    for x, (title, subtitle, before, after) in zip(xs, wall_moves):
        for plan in (before, after):
            assert set().union(*(seen_parts(WALL_VIEWS[k]) for k in plan[1:])) == every
        sk.panel(x, top, width, height, title, subtitle)
        page = lambda p, x=x: np.array([x + 42.0 + scale * p[0], top + 236.0 - scale * p[1]])
        changes.append(draw_wall_move(sk, page, before, after))

    # Change only the order, the viewpoints stay
    loop = {0: (0.0, 0.0), 1: (0.5, 9.0), 2: (6.5, 15.5), 3: (14.0, 16.5), 4: (21.5, 11.5), 5: (17.5, 3.0)}
    run = {0: (0.0, 0.0), 1: (0.5, 9.5), 2: (6.5, 16.0), 3: (15.0, 16.0), 4: (21.5, 10.0), 5: (19.0, 2.0),
           6: (13.0, 5.5), 7: (7.5, 3.5)}
    order_moves = [("(c) Turn around", "a part flown backwards", loop, [0, 1, 4, 3, 2, 5], [0, 1, 2, 3, 4, 5]),
                   ("(d) Shift", "a short run moves", run, [0, 1, 2, 6, 7, 3, 4, 5], [0, 1, 2, 3, 4, 5, 6, 7])]
    for x, (title, subtitle, nodes, before, after) in zip(xs[2:], order_moves):
        assert sorted(before) == sorted(after)
        sk.panel(x, top, width, height, title, subtitle)
        page = lambda p, x=x: np.array([x + 38.0 + scale * p[0], top + 246.0 - scale * p[1]])
        changes.append(draw_move(sk, page, nodes, before, after))
    for x, change in zip(xs, changes):
        assert change < 0.0
        sk.text_mid(x + width / 2, top + 292, rf"$\Delta T = {change:.2f}$ s", size=SIZE_LABEL, color=CYAN_DARK)

    # Explain the strokes
    y = 350
    sk.line([(70, y), (104, y)], stroke=GREY, sw=1.8, dash="dashed")
    sk.text_mid(114, y, "leg removed", size=SIZE_NOTE, ha="left")
    sk.arrow([(262, y), (298, y)], stroke=BLUE_DARK, sw=3.4, head=12)
    sk.text_mid(308, y, "leg added", size=SIZE_NOTE, ha="left")
    sk.arrow([(440, y), (476, y)], stroke=BLUE, sw=1.5, head=9)
    sk.text_mid(486, y, "leg kept", size=SIZE_NOTE, ha="left")
    sk.circle(618, y, 10.0, stroke=CYAN_STRONG, fill=WHITE, sw=2.4)
    sk.circle(618, y, 5.5, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.5)
    sk.text_mid(638, y, "corner priced again", size=SIZE_NOTE, ha="left")
    return sk


# =========================================================================
#   Chapter 6, counters that name a redundant viewpoint
#
#   - Same wall as the exchange move, every state is simulated
# =========================================================================
def count_state(chosen):
    # Return the views per patch, the sum of their indices and the patches only one sees
    seen = {k: seen_parts(WALL_VIEWS[k]) for k in chosen}
    views = [sum(i in seen[k] for k in chosen) for i in range(1, 7)]
    sums = [sum(k for k in chosen if i in seen[k]) for i in range(1, 7)]
    alone = {k: 0 for k in chosen}
    for count, total in zip(views, sums):
        if count == 1:
            alone[total] += 1
    assert all(alone[k] == len(seen[k] - set().union(*(seen[q] for q in chosen if q != k))) for k in chosen)
    return views, sums, alone


def fig_cover_counts(preview):
    sk = Sketch(FULL_WIDTH, 394)
    states = [("(a) Before", r"$S = \{v_1, v_2, v_4, v_5\}$", [1, 2, 4, 5], None),
              ("(b) $v_3$ added", r"$v_2$ and $v_4$ see nothing alone", [1, 2, 3, 4, 5], 3),
              ("(c) $v_2$ and $v_4$ dropped", r"$S = \{v_1, v_3, v_5\}$", [1, 3, 5], None)]
    redundant = [k for k, alone in count_state([1, 2, 3, 4, 5])[2].items() if alone == 0 and k != 3]
    assert redundant == [2, 4] and count_state([1, 3, 4, 5])[2][4] == 0
    assert all(min(count_state(chosen)[0]) >= 1 for _, _, chosen, _ in states)

    width, cell, row_h, top = 316.0, 32.0, 31.0, 10
    for x, (title, subtitle, chosen, added) in zip((15.0, 342.0, 669.0), states):
        sk.panel(x, top, width, 330, title, subtitle)
        views, sums, alone = count_state(chosen)
        gx, gy = x + 46.0, top + 104.0
        for i in range(6):
            sk.text_mid(gx + (i + 0.5) * cell, gy - 15, rf"$p_{i + 1}$", size=SIZE_NOTE, color=GREY_DARK)
        sk.text_mid(gx + 6 * cell + 36, gy - 15, r"$e_j$", size=SIZE_LABEL, color=CYAN_DARK)

        # Draw one row per viewpoint with the patches it sees
        for r, k in enumerate(range(1, 6)):
            y = gy + r * row_h
            used = k in chosen
            out = used and alone[k] == 0 and k != added
            sk.text_mid(gx - 16, y + row_h / 2, rf"$v_{k}$", size=SIZE_LABEL,
                        color=GREY_LINE if not used else (GREY_DARK if out else BLUE_DARK))
            for i in range(6):
                hit = used and i + 1 in seen_parts(WALL_VIEWS[k])
                fill = WHITE if not hit else (GREY_LINE if out else (BLUE if k == added else BLUE_MID))
                sk.rect(gx + i * cell + 2, y + 2, cell - 4, row_h - 4, stroke=GREY_SOFT if not hit else GREY_DARK,
                        fill=fill, sw=1.0, radius=5)
            if used:
                sk.badge((gx + 6 * cell + 36, y + row_h / 2), str(alone[k]), r=12,
                         stroke=GREY if alone[k] == 0 else CYAN_DARK, fill=WHITE if alone[k] == 0 else CYAN_SOFT,
                         color=GREY_DARK if alone[k] == 0 else CYAN_DARK, size=SIZE_NOTE)

        # Write both counters under the columns, a patch seen once names its viewpoint
        y = gy + 5 * row_h + 20
        sk.line([(gx - 30, y - 14), (gx + 6 * cell, y - 14)], stroke=GREY_LINE, sw=1.2)
        for label, values in ((r"$c_i$", views), (r"$z_i$", sums)):
            sk.text_mid(gx - 16, y, label, size=SIZE_LABEL, color=INK)
            for i, value in enumerate(values):
                sk.text_mid(gx + (i + 0.5) * cell, y, str(value), size=SIZE_NOTE,
                            color=CYAN_DARK if views[i] == 1 else GREY_DARK)
            y += 28

    # Explain the colours
    y = 367
    for x, fill, label in ((62, BLUE_MID, "patch in view"), (236, BLUE, "viewpoint just added"),
                           (458, GREY_LINE, "redundant viewpoint")):
        sk.rect(x, y - 10, 28, 20, stroke=GREY_DARK, fill=fill, sw=1.0, radius=5)
        sk.text_mid(x + 38, y, label, size=SIZE_NOTE, ha="left")
    sk.text_mid(690, y, r"$c_i = 1$: only $v_{z_i}$ sees $p_i$", size=SIZE_NOTE, color=CYAN_DARK, ha="left")
    return sk


# =========================================================================
#   Chapter 6, why the exact solver keeps every cover and its state
# =========================================================================
def fig_joint_state(preview):
    sk = Sketch(FULL_WIDTH, 372)
    home = np.array([-20.0, 0.0])
    points = {"a": np.array([0.0, 0.0]), "b": 0.5 * np.array([-0.5, math.sqrt(0.75)]),
              "c": 0.5 * np.array([-0.5, -math.sqrt(0.75)])}
    plans = {name: flight_time([home] + [points[k] for k in name]) for name in ("a", "ab", "ba", "bac", "bc")}
    best = min(plans, key=lambda name: plans[name][0])
    assert best == "bac" and all(plans["a"][0] < plans[k][0] for k in ("ab", "ba"))

    # Compare the turn back at one viewpoint with the loop over three
    width, top, height, scale = 308.0, 10, 350, 150.0
    for x, name, title in ((15.0, "a", "(a) One viewpoint"), (333.0, "bac", "(b) Three viewpoints")):
        time, _, shares = plans[name]
        sk.panel(x, top, width, height, title, rf"{time:.2f} s, $v_0$ is 20 m away")
        node = np.array([x + 210.0, top + 194.0])
        page = lambda p: node + scale * np.array([p[0], -p[1]])
        gap = 0.05 if name == "a" else 0.0
        first, last = points[name[0]] + (0, gap), points[name[-1]] - (0, gap)
        left = -1.18
        edge = lambda p: np.array([left, p[1] + (home - p)[1] / (home - p)[0] * (left - p[0])])
        sk.link(page(edge(first)), page(first), 0, 8, stroke=BLUE_DARK, sw=2.4)
        sk.link(page(last), page(edge(last)), 8, 0, stroke=BLUE_DARK, sw=2.4)
        sk.text_mid(x + 34, page(edge(first))[1] - 18, r"from $v_0$", size=SIZE_NOTE, color=GREY_DARK, ha="left")
        sk.text_mid(x + 34, page(edge(last))[1] + 18, r"to $v_0$", size=SIZE_NOTE, color=GREY_DARK, ha="left")
        for u, w in zip(name, name[1:]):
            sk.link(page(points[u]), page(points[w]), 9, 10, stroke=BLUE_DARK, sw=2.4, head=12)
        for k in "abc":
            used = k in name
            q = page(points[k])
            sk.circle(*q, 6.5, stroke=BLUE_DARK if used else GREY_LINE, fill=BLUE_DARK if used else WHITE, sw=1.8)
            sk.text_mid(q[0] + 22, q[1], rf"$v_{k}$", size=SIZE_LABEL, color=BLUE_DARK if used else GREY)
        for k, share in zip(name, shares):
            q = page(points[k])
            sk.text_mid(q[0] + (62 if k == "a" else 0), q[1] + {"a": 0, "b": -24, "c": 24}[k], f"{share:.2f}",
                        size=SIZE_NOTE, color=CYAN_DARK)
        sk.text_mid(x + width / 2, top + 326, "share of a stop at every photo", size=SIZE_SMALL, color=CYAN_DARK)

    # Show what a state remembers and the step to the next viewpoint
    x = 651.0
    sk.panel(x, top, 334, height, r"(c) State $D(T, u, v)$", "visited set and its last two")
    sk.ellipse(x + 124, top + 168, 104, 80, stroke=BLUE, fill=BLUE_LIGHT, sw=1.6, dash="dashed")
    sk.text_mid(x + 64, top + 128, r"$T$", size=SIZE_LABEL, color=BLUE_DARK)
    inner = [(66, 198), (88, 150), (114, 208), (132, 142)]
    u, v, w = np.array([x + 156, top + 206]), np.array([x + 192, top + 154]), np.array([x + 292, top + 172])
    chain = [np.array([x + 34, top + 262])] + [np.array([x + a, top + b]) for a, b in inner] + [u]
    for p, q in zip(chain, chain[1:]):
        sk.line([p, q], stroke=GREY, sw=1.4, dash="dotted")
    for p in chain[1:-1]:
        sk.circle(*p, 4.5, stroke=GREY, fill=WHITE, sw=1.4)
    sk.takeoff(chain[0], r"$v_0$", "right", size=SIZE_NOTE)
    sk.link(u, v, 8, 9, stroke=BLUE_DARK, sw=2.6, head=12)
    sk.link(v, w, 11, 9, stroke=CYAN_DARK, sw=2.6, head=12)
    sk.circle(*v, 11.0, stroke=CYAN_STRONG, fill=WHITE, sw=2.4)
    for p, label, dx, dy in ((u, r"$u$", 14, 14), (v, r"$v$", -8, -24), (w, r"$w$", 4, -20)):
        sk.circle(*p, 6.0, stroke=BLUE_DARK, fill=BLUE_DARK if label != r"$w$" else WHITE, sw=1.8)
        sk.text_mid(p[0] + dx, p[1] + dy, label, size=SIZE_LABEL, color=BLUE_DARK)
    sk.text_mid(x + 262, top + 190, r"$t(v, w)$", size=SIZE_NOTE, color=CYAN_DARK)
    sk.text_mid(x + 258, top + 126, r"$c(u, v, w)$", size=SIZE_NOTE, color=CYAN_DARK)
    sk.lines(x + 28, top + 286, [r"$D(T \cup \{w\}, v, w) =$",
                                 r"$\min_{u}\, D(T, u, v) + c(u, v, w) + t(v, w)$"], size=SIZE_NOTE)
    return sk


# =========================================================================
#   Chapter 6, a smooth trajectory through fixed viewpoints
#
#   - Same spline, variables, penalties and stretch as the method, in the
#     plane, the gradient comes from the transposed banded system
#   - The building is a box, its distance is exact
# =========================================================================
FLIGHT_BOX = (5.0, 15.0, 3.0, 9.0)              # x and y range of the building
FLIGHT_HOME = (0.0, 0.0)
FLIGHT_VIEWS = [(1.2, 6.0), (3.0, 11.2), (8.0, 11.0), (12.0, 13.4), (17.6, 11.0), (18.2, 5.0), (12.6, 0.2),
                (7.0, -0.6)]
CLEARANCE = 1.0
JERK_WEIGHT, SPEED_WEIGHT, ACCELERATION_WEIGHT, DISTANCE_WEIGHT = 0.01, 30.0, 60.0, 200.0
HINGE_WIDTH = 0.02


def power_row(t, order):
    # Return the derivative of the powers of t up to degree five
    row = np.zeros(6)
    for k in range(order, 6):
        row[k] = math.prod(range(k - order + 1, k + 1)) * t ** (k - order)
    return row


def spline_matrix(times):
    # Build the banded system, three start rows, six rows per inner point, three end rows
    count = len(times)
    a = np.zeros((6 * count, 6 * count))
    for order in range(3):
        a[order, :6] = power_row(0.0, order)
    for i in range(count - 1):
        here, after = slice(6 * i, 6 * i + 6), slice(6 * i + 6, 6 * i + 12)
        for row, order in ((3, 3), (4, 4), (6, 0), (7, 1), (8, 2)):
            a[6 * i + row, here] = power_row(times[i], order)
            a[6 * i + row, after] = -power_row(0.0, order)
        a[6 * i + 5, here] = power_row(times[i], 0)
    for order in range(3):
        a[6 * count - 3 + order, -6:] = power_row(times[-1], order)
    return a


def solve_band(a, b):
    # Solve a system whose entries lie within six places of the diagonal
    rows, cols = np.nonzero(np.abs(np.subtract.outer(np.arange(len(a)), np.arange(len(a)))) <= 6)
    band = np.zeros((13, len(a)))
    band[6 + rows - cols, cols] = a[rows, cols]
    return solve_banded((6, 6), band, b)


def fit_spline(points, times):
    # Solve for the pieces of least jerk through the points, at rest at both ends
    count = len(times)
    b = np.zeros((6 * count, points.shape[1]))
    b[0], b[6 * count - 3] = points[0], points[-1]
    b[5:6 * count - 6:6] = points[1:-1]
    a = spline_matrix(times)
    return a, solve_band(a, b).reshape(count, 6, -1)


def hinge(excess):
    # Return the one-sided penalty and its slope, a polynomial joins zero and a straight line
    u = np.clip(excess / HINGE_WIDTH, 0.0, 1.0)
    smooth = HINGE_WIDTH * u ** 3 * (1.0 - 0.5 * u)
    return np.where(excess >= HINGE_WIDTH, excess - 0.5 * HINGE_WIDTH, smooth), u ** 2 * (3.0 - 2.0 * u)


def positive(x):
    # Map any number to a positive one, smooth and one at zero, and return the slope too
    low = 1.0 / (1.0 - x * (1.0 - 0.5 * x))
    return (1.0 + x * (1.0 + 0.5 * x), 1.0 + x) if x > 0.0 else (low, (1.0 - x) * low ** 2)


def box_gap(p):
    # Return the distance to the building and its gradient
    x0, x1, y0, y1 = FLIGHT_BOX
    away = p - np.stack([np.clip(p[..., 0], x0, x1), np.clip(p[..., 1], y0, y1)], axis=-1)
    gap = np.linalg.norm(away, axis=-1)
    return gap, away / np.maximum(gap, 1e-9)[..., None]


def piece_states(pieces, times, shares):
    # Read position, velocity, acceleration and jerk of every piece at shares of its time
    rows = np.array([[[power_row(u * t, order) for u in shares] for t in times] for order in range(4)])
    return rows, np.einsum("dpsk,pkc->dpsc", rows, pieces)


def jerk_energy(pieces, times):
    # Integrate the squared jerk of every piece, with its slopes by the coefficients and the time
    c3, c4, c5 = pieces[:, 3], pieces[:, 4], pieces[:, 5]
    t = times[:, None]
    by_c = np.zeros_like(pieces)
    by_c[:, 3] = 72 * c3 * t + 144 * c4 * t ** 2 + 240 * c5 * t ** 3
    by_c[:, 4] = 144 * c3 * t ** 2 + 384 * c4 * t ** 3 + 720 * c5 * t ** 4
    by_c[:, 5] = 240 * c3 * t ** 3 + 720 * c4 * t ** 4 + 1440 * c5 * t ** 5
    by_t = ((6 * c3 + 24 * c4 * t + 60 * c5 * t ** 2) ** 2).sum(axis=1)
    return 0.5 * (by_c * pieces).sum(), by_c, by_t


def flight_cost_of(x, nodes, least):
    # Turn the variables into the points and the piece times of the spline
    legs = len(nodes) - 1
    mapped = np.array([positive(v) for v in x[:legs]])
    points = np.empty((2 * legs + 1, 2))
    points[::2], points[1::2] = nodes, x[legs:].reshape(legs, 2)
    times = np.repeat((least + mapped[:, 0]) / 2.0, 2)
    system, pieces = fit_spline(points, times)

    # Add the time, the jerk and the penalties on samples of every piece
    energy, by_c, by_t = jerk_energy(pieces, times)
    by_c, by_t = JERK_WEIGHT * by_c, 1.0 + JERK_WEIGHT * by_t
    value = times.sum() + JERK_WEIGHT * energy
    shares = np.linspace(0.0, 1.0, 13)
    weight = np.where((shares == 0.0) | (shares == 1.0), 0.5, 1.0) / 12.0
    rows, (pos, vel, acc, jerk) = piece_states(pieces, times, shares)
    gap, away = box_gap(pos)
    terms = [((vel ** 2).sum(-1) - V_MAX ** 2, SPEED_WEIGHT, 2.0 * vel, 1, acc),
             ((acc ** 2).sum(-1) - A_MAX ** 2, ACCELERATION_WEIGHT, 2.0 * acc, 2, jerk),
             (CLEARANCE + 0.05 - gap, DISTANCE_WEIGHT, -away, 0, vel)]
    for excess, factor, direction, order, rate in terms:
        broken, slope = hinge(excess)
        pull = factor * slope[..., None] * direction
        value += factor * float((broken @ weight) @ times)
        by_c += np.einsum("s,p,psk,psc->pkc", weight, times, rows[order], pull)
        by_t += factor * broken @ weight + ((pull * rate).sum(-1) * shares) @ weight * times

    # Carry the slopes back through the transposed system to the points and the times
    back = solve_band(system.T, by_c.reshape(-1, 2))
    for i, t in enumerate(times):
        last = i == len(times) - 1
        pairs = ((3, 0), (4, 1), (5, 2)) if last else ((3, 3), (4, 4), (5, 0), (6, 0), (7, 1), (8, 2))
        for row, order in pairs:
            by_t[i] -= back[6 * i + row] @ (power_row(t, order + 1) @ pieces[i])
    by_leg = by_t.reshape(legs, 2).mean(axis=1) * mapped[:, 1]
    by_point = back[5:6 * len(times) - 6:6][::2]
    return value, np.concatenate([by_leg, by_point.ravel()]), pieces, times, points


def fit_flight(nodes):
    # Minimise the cost from an even start, then slow the clock until every limit holds
    legs = len(nodes) - 1
    least = np.linalg.norm(np.diff(nodes, axis=0), axis=1) / V_MAX
    start = np.concatenate([np.zeros(legs), ((nodes[:-1] + nodes[1:]) / 2.0).ravel()])
    fit = minimize(lambda x: flight_cost_of(x, nodes, least)[:2], start, jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "maxfun": 4000, "ftol": 1e-10, "maxcor": 32})
    _, _, pieces, times, points = flight_cost_of(fit.x, nodes, least)
    _, (_, vel, acc, _) = piece_states(pieces, times, np.linspace(0.0, 1.0, 201))
    stretch = max(1.0, np.linalg.norm(vel, axis=-1).max() / V_MAX,
                  math.sqrt(np.linalg.norm(acc, axis=-1).max() / A_MAX))
    pieces = pieces / stretch ** np.arange(6)[None, :, None]
    return pieces, times * stretch, points, stretch


def fig_trajectory(preview):
    sk = Sketch(FULL_WIDTH, 398)
    nodes = np.array([FLIGHT_HOME] + FLIGHT_VIEWS + [FLIGHT_HOME])
    pieces, times, points, stretch = fit_flight(nodes)
    shares = np.linspace(0.0, 1.0, 61)
    _, (pos, vel, acc, _) = piece_states(pieces, times, shares)
    speed = np.linalg.norm(vel, axis=-1)
    begin = np.concatenate([[0.0], np.cumsum(times)])
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    stops = sum(rest_time(float(s)) for s in lengths)

    # Check what the figure shows, limits, viewpoints, distance and continuity at the joints
    assert speed.max() <= V_MAX + 1e-6 and np.linalg.norm(acc, axis=-1).max() <= A_MAX + 1e-3
    assert np.abs(pos[1::2, -1] - nodes[1:]).max() < 1e-6
    assert box_gap(pos)[0].min() >= CLEARANCE and 1.0 <= stretch < 1.05
    assert max(np.abs(pos[1:, 0] - pos[:-1, -1]).max(), np.abs(vel[1:, 0] - vel[:-1, -1]).max(),
               np.abs(acc[1:, 0] - acc[:-1, -1]).max()) < 1e-6
    assert begin[-1] < stops

    # Draw both flights around the building
    top, height = 10, 336
    sk.panel(12, top, 398, height, "(a) Path", "from $v_0$ around the structure and back")
    scale = 16.6
    page = lambda p: np.array([12 + 40 + scale * p[0], top + height - 38 - scale * p[1]])
    x0, x1, y0, y1 = FLIGHT_BOX
    corner_a, corner_b = page((x0, y1)), page((x1, y0))
    pad = CLEARANCE * scale
    sk.rect(corner_a[0] - pad, corner_a[1] - pad, corner_b[0] - corner_a[0] + 2 * pad,
            corner_b[1] - corner_a[1] + 2 * pad, stroke=GREY, fill=None, sw=1.2, radius=2 * pad, dash="dotted")
    sk.rect(*corner_a, corner_b[0] - corner_a[0], corner_b[1] - corner_a[1], stroke=GREY_DARK, fill=GREY_SOFT,
            sw=1.6, radius=0)
    sk.text_mid(*((corner_a + corner_b) / 2 - (0, 12)), "structure", size=SIZE_NOTE, color=GREY_DARK)
    sk.text_mid(*((corner_a + corner_b) / 2 + (0, 12)), "dotted: 1 m around it", size=SIZE_SMALL, color=GREY_DARK)
    sk.line([page(p) for p in nodes], stroke=GREY, sw=1.8, dash="dashed")
    sk.line([page(p) for p in pos.reshape(-1, 2)], stroke=BLUE_DARK, sw=3.0)
    for piece in (1, 10, 16):
        tip, way = page(pos[piece, 36]), vel[piece, 36] * (1, -1) / norm(vel[piece, 36])
        sk.arrow([tip - 26 * way, tip], stroke=BLUE_DARK, sw=2.4, head=13)
    for p in points[1::2]:
        sk.circle(*page(p), 4.2, stroke=CYAN_DARK, fill=WHITE, sw=1.8)
    for p in nodes[1:-1]:
        sk.circle(*page(p), 6.0, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.5)
    sk.takeoff(page(FLIGHT_HOME), r"$v_0$", "left")

    # Compare the speed over time, trapezoids between stops against the smooth flight
    sk.panel(420, top, 326, height, "(b) Speed", f"{stops:.1f} s with stops, {begin[-1]:.1f} s in flight")
    chart = Chart(sk, (420 + 44, top + 118, 250, 158), (0.0, math.ceil(stops)), (0.0, 1.1 * V_MAX))
    chart.grid(range(0, int(stops) + 1, 10), [0, 1, 2])
    clock, xs, ys = 0.0, [0.0], [0.0]
    for length in lengths:
        ramp = V_MAX / A_MAX
        assert length >= STOP_LENGTH
        total = rest_time(float(length))
        xs += [clock + ramp, clock + total - ramp, clock + total]
        ys += [V_MAX, V_MAX, 0.0]
        clock += total
    chart.path(xs, ys, STOP_CURVE, sw=1.8)
    chart.path((begin[:-1, None] + times[:, None] * shares).ravel(), speed.ravel(), MODEL_CURVE, sw=3.0)
    for i in range(2, len(times), 2):
        sk.circle(*chart.px(begin[i], speed[i, 0]), 4.6, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.0)
    chart.axes("time (s)", "speed (m/s)")

    # Show the camera on one leg, at rest at both photos
    sk.panel(756, top, 232, height, "(c) Camera", "turn on one leg")
    chart = Chart(sk, (756 + 48, top + 118, 146, 158), (0.0, 1.0), (0.0, 2.0))
    chart.grid([0, 0.5, 1], [0, 0.5, 1, 1.5, 2])
    u = np.linspace(0.0, 1.0, 81)
    turned, rate = u ** 3 * (10 - 15 * u + 6 * u ** 2), 30 * u ** 2 * (1 - u) ** 2
    assert abs(rate.max() - 15.0 / 8.0) < 1e-9 and abs(turned[-1] - 1.0) < 1e-12
    chart.path(u, rate, SECOND_CURVE, sw=2.4)
    chart.path(u, turned, MODEL_CURVE, sw=3.0)
    chart.axes("share of the leg time")
    sk.text_mid(*(chart.px(0.5, 1.875) + (0, -13)), "15/8", size=SIZE_SMALL, color=CYAN_DARK)
    for x, style, label in ((784, MODEL_CURVE, "turned"), (880, SECOND_CURVE, "rate")):
        sk.line([(x, top + 84), (x + 22, top + 84)], stroke=style.color, sw=2.6)
        sk.text_mid(x + 30, top + 84, label, size=SIZE_SMALL, color=GREY_DARK, ha="left")

    # Explain the strokes
    y = 374
    sk.line([(40, y), (74, y)], stroke=GREY, sw=1.8, dash="dashed")
    sk.text_mid(84, y, "stop at every viewpoint", size=SIZE_NOTE, ha="left")
    sk.line([(308, y), (342, y)], stroke=BLUE_DARK, sw=3.0)
    sk.text_mid(352, y, "smooth flight", size=SIZE_NOTE, ha="left")
    sk.circle(506, y, 6.0, stroke=BLUE_DARK, fill=BLUE_DARK, sw=1.5)
    sk.text_mid(520, y, "viewpoint, fixed", size=SIZE_NOTE, ha="left")
    sk.circle(692, y, 4.2, stroke=CYAN_DARK, fill=WHITE, sw=1.8)
    sk.text_mid(706, y, "inner point, free", size=SIZE_NOTE, ha="left")
    return sk


# =========================================================================
#   Theory appendix, the banded system, the penalty and the time map
# =========================================================================
def fig_jerk_spline(preview):
    sk = Sketch(FULL_WIDTH, 398)
    times = [1.0, 1.3, 0.8]
    matrix = spline_matrix(times)
    size = len(matrix)
    rows, cols = np.nonzero(matrix)
    assert np.abs(rows - cols).max() == 6 and abs(np.linalg.det(matrix)) > 1e-9

    # Draw the entries of the system, coloured by the condition their row states
    top, height, cell = 10, 378, 14.0
    sk.panel(12, top, 400, height, "(a) System of three pieces", "six rows per inner point")
    ox, oy = 12 + 122.0, top + 88.0
    corner = lambda i, j: (ox + j * cell, oy + i * cell)
    band = [corner(0, 0), corner(0, 7), corner(size - 7, size), corner(size, size), corner(size, size - 7),
            corner(7, 0)]
    sk.poly(band, stroke=None, fill=BLUE_LIGHT)
    sk.rect(ox, oy, size * cell, size * cell, stroke=GREY, fill=None, sw=1.2, radius=0)
    for k in range(1, 3):
        sk.line([corner(0, 6 * k), corner(size, 6 * k)], stroke=GREY_LINE, sw=1.0, dash="dashed")
        sk.line([corner(6 * k - 3, 0), corner(6 * k - 3, size)], stroke=GREY_LINE, sw=1.0, dash="dashed")
    sk.line([corner(size - 3, 0), corner(size - 3, size)], stroke=GREY_LINE, sw=1.0, dash="dashed")
    for i, j in zip(rows, cols):
        ends = i < 3 or i >= size - 3
        fill = GREY if ends else (BLUE_DARK if (i - 3) % 6 == 2 else CYAN_STRONG)
        sk.rect(ox + j * cell + 2, oy + i * cell + 2, cell - 4, cell - 4, stroke=None, fill=fill, radius=2)
    for k in range(3):
        sk.text_mid(ox + (6 * k + 3) * cell, oy - 12, f"piece {k + 1}", size=SIZE_SMALL, color=GREY_DARK)
    for lo, hi, label in ((0, 3, "at rest"), (3, 9, "point 1"), (9, 15, "point 2"), (15, 18, "at rest")):
        sk.text_mid(ox - 10, oy + (lo + hi) / 2 * cell, label, size=SIZE_SMALL, color=GREY_DARK, ha="right")
    for x, fill, label in ((66, GREY, "rest"), (138, BLUE_DARK, "position given"), (282, CYAN_STRONG, "continuity")):
        sk.rect(12 + x - 6, top + height - 26, 12, 12, stroke=None, fill=fill, radius=2)
        sk.text_mid(12 + x + 12, top + height - 20, label, size=SIZE_SMALL, color=GREY_DARK, ha="left")

    # Draw the penalty in units of the width of its smooth part
    sk.panel(422, top, 278, height, r"(b) Penalty $\xi(e)$", r"$e$ above zero breaks the limit")
    chart = Chart(sk, (422 + 46, top + 118, 198, 196), (-1.0, 3.0), (0.0, 2.6))
    chart.grid([-1, 0, 1, 2, 3], [0, 1, 2], xlabels=["", "0", r"$W$", r"$2W$", r"$3W$"], ylabels=["0", r"$W$", r"$2W$"])
    e = np.linspace(-1.0, 3.0, 161)
    value, slope = hinge(e * HINGE_WIDTH)
    assert abs(value[-1] / HINGE_WIDTH - 2.5) < 1e-9 and abs(np.diff(slope)).max() < 0.05
    x_a, x_b = chart.xpx(0.0), chart.xpx(1.0)
    sk.rect(x_a, chart.y0, x_b - x_a, chart.h, stroke=None, fill=CYAN_SOFT, radius=0, alpha=0.7)
    chart.path(e, np.maximum(e - 0.5, 0.0), STOP_CURVE._replace(dash="dashed"), sw=1.6)
    chart.path(e, value / HINGE_WIDTH, MODEL_CURVE, sw=3.0)
    chart.axes("excess $e$", r"$\xi(e)$")
    sk.text_mid(*chart.px(3.0, 1.1), "slope 1", size=SIZE_SMALL, color=BLUE_DARK, ha="right")
    sk.text_mid((x_a + x_b) / 2, chart.y0 + 16, "smooth", size=SIZE_SMALL, color=CYAN_DARK)

    # Draw the map that keeps every leg above its least time
    sk.panel(710, top, 278, height, r"(c) Leg time", r"$t_j = t_j^{\min} + \zeta(x_j)$")
    chart = Chart(sk, (710 + 42, top + 118, 204, 196), (-4.0, 2.0), (0.0, 5.0))
    chart.grid([-4, -2, 0, 2], [0, 1, 2, 3, 4, 5])
    x = np.linspace(-4.0, 2.0, 181)
    mapped = np.array([positive(v) for v in x])
    assert np.all(mapped > 0) and positive(0.0) == (1.0, 1.0) and np.abs(np.diff(mapped[:, 1])).max() < 0.05
    chart.path(x, mapped[:, 0], MODEL_CURVE, sw=3.0)
    sk.circle(*chart.px(0.0, 1.0), 5.0, stroke=BLUE_DARK, fill=WHITE, sw=1.8)
    chart.axes("$x_j$", r"$\zeta(x_j)$")
    sk.text_mid(*chart.px(-3.8, 1.55), "never zero", size=SIZE_SMALL, color=CYAN_DARK, ha="left")
    return sk


# =========================================================================
#   Chapter 7, what is proven for both plans
# =========================================================================
def guarantee_card(sk, x, y, w, h, title, rows, stroke, fill, color):
    sk.rect(x, y, w, h, stroke=stroke, fill=fill, sw=1.8, radius=14)
    sk.text(x + 14, y + 27, title, size=SIZE_LABEL, color=color)
    sk.line([(x + 14, y + 38), (x + w - 14, y + 38)], stroke=stroke, sw=1.0)
    sk.lines(x + 14, y + 46, rows, size=SIZE_SMALL, color=INK, gap=1.45)


def fig_guarantees(preview):
    sk = Sketch(FULL_WIDTH, 316)
    basic = [("Sampling", [r"a patch is missed with", r"probability $\leq (1 - \mu_i)^T$"]),
             ("Set cover", [r"greedy: $H(\Delta) \cdot \mathrm{OPT}_{\mathrm{LP}}$", "ILP: optimum if solved"]),
             ("Tour", ["double-tree: factor 2", "Held-Karp: optimum"]),
             ("Detours", ["clear of the structure", "and of the ground"]),
             ("Two phases", [r"small $\lambda$: no bound", r"large $\lambda$: falls as $1/\lambda$"])]
    joint = [("Flight time", [r"contains $L + \lambda |S|$", "NP-hard for fixed limits"]),
             ("Joint search", ["every state is a cover", "never above its start plan"]),
             ("Exact optimum", [r"$O(2^N N^3)$ time, all covers", "small instances only"]),
             ("Trajectory", ["one curve of least jerk", "motion limits always hold"])]

    # Lay both plans out in two rows, the gap of the two phases leads to the joint search
    card_h, gap = 94.0, 12.0
    rows = [(basic, 44.0, BLUE, BLUE_LIGHT, BLUE_DARK, "Basic"),
            (joint, 212.0, CYAN, CYAN_LIGHT, CYAN_DARK, "Joint, with MINCO (Enhance)")]
    for cards, y, stroke, fill, color, name in rows:
        width = (FULL_WIDTH - 24.0 - gap * (len(cards) - 1)) / len(cards)
        sk.text(14, y - 14, name, size=SIZE_LABEL, color=color)
        for k, (title, text) in enumerate(cards):
            for line in text:
                assert sk.text_width(line, SIZE_SMALL) <= width - 24, line
            guarantee_card(sk, 12 + k * (width + gap), y, width, card_h, title, text, stroke, fill, color)
    last = 12 + 4.5 * (FULL_WIDTH - 24.0 - gap * 4) / 5 + 4 * gap
    second = 12 + 1.5 * (FULL_WIDTH - 24.0 - gap * 3) / 4 + gap
    sk.arrow([(last, 141), (last, 176), (second, 176), (second, 208)], stroke=GREY, sw=1.8, head=12)
    sk.text_mid((last + second) / 2, 161, "the gap a joint search can close", size=SIZE_NOTE, color=GREY_DARK)
    return sk


FIGURES = {
    "enhance_pipeline": fig_enhance_pipeline,
    "corner_cost": fig_corner_cost,
    "flight_cost": fig_flight_cost,
    "joint_moves": fig_joint_moves,
    "cover_counts": fig_cover_counts,
    "joint_state": fig_joint_state,
    "trajectory": fig_trajectory,
    "jerk_spline": fig_jerk_spline,
    "guarantees": fig_guarantees,
}
