# =========================================================================
#   bench_stats.py, report tables and figures from the benchmark CSV files
#
#   - Reads results/<model>/<tag>_*.csv of the package, the files that
#     run_benchmarks.sh writes
#   - Writes whole tables into src/report/tables with the grid macros of the
#     report preamble, one block per model, numbers with a decimal comma and
#     thin space groups, a tall cell holds the median above the quartiles
#   - A cell whose CSV file is missing says that it waits for the benchmark,
#     a figure without its input keeps its last version
#   - Optimality gaps against the ILP optimum, the LP bound, the DFJ optimum
#     and the MST bound, turns and overlap of every plan, ablations paired by
#     seed with the main run, two-phase experiment ratios
#   - Puts the plan of greedy and LKH under the published rows of Table I of
#     FC-Planner, means over the seeds with their t intervals in a note, and
#     repeats these rows with both joint plans below them
#   - Prints the numbers of the joint plans that the report quotes in its
#     text, without the flights that break their clearance
#   - Fits every scaling slope with one intercept per model and a common
#     slope, with a t interval on the slope
#   - Draws the scaling, coverage map, two-phase and joint plan figures as PDF
#     files into src/report/figures, with the Excalidraw style kit and the
#     blue, cyan and grey palette of the illustrations
#
#   Usage:
#      python3 src/coverage_path_planning/scripts/bench_stats.py
# =========================================================================
import re
import csv
import sys
import math
import argparse
from pathlib import Path
from collections import namedtuple

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection

plt.switch_backend("Agg")

PKG_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PKG_DIR.parent

# === Drawing kit and palette of the report illustrations ===
sys.path.insert(0, str(SRC_DIR / "report" / "illustrations"))
from sketch import (  # noqa: E402
    Chart, Sketch, Style, legend_row, nice_ticks, decade_ticks, register_font,
    BLUE_8, BLUE_DARK, BLUE_LIGHT, BLUE_MID, CYAN_SOFT, CYAN_STRONG, GREY_8, GREY_9,
    GREY_DARK, GREY_LINE, GREY_SOFT, INK, SIZE_NOTE, SIZE_SMALL,
)

# === Models, methods and tags ===
MODELS = ["pipe", "christ", "mbs"]
LABEL = {"pipe": "Pipe", "christ": "Christ", "mbs": "MBS"}
SIM_MODELS = ["mesh1", "mesh2", "mesh3"]
SIM_LABEL = {"mesh1": "Building 1", "mesh2": "Building 2", "mesh3": "Building 3"}
COVER_LABEL = {"greedy": "Greedy", "ilp": "ILP"}
TOUR_LABEL = {"nn_2opt": "NN + 2-opt", "lkh": "LKH"}

# === Table I of FC-Planner, time in ms, viewpoints, path in m, flight in s, coverage in % ===
PUBLISHED = {
    "pipe": [("SIP", 235012.1, 3078, 2754.1, 3938.8, 69.2),
             ("HCPP", 16934.2, 446, 1874.3, 1670.9, 87.3),
             ("FC-Planner", 1614.8, 210, 1440.4, 1033.4, 97.5)],
    "christ": [("SIP", 62110.9, 787, 700.5, 1104.8, 85.9),
               ("HCPP", 5485.7, 228, 635.0, 642.3, 97.4),
               ("FC-Planner", 506.7, 111, 530.4, 386.9, 99.7)],
    "mbs": [("SIP", 131454.8, 1770, 1635.5, 2789.6, 68.5),
            ("HCPP", 12639.4, 369, 1698.9, 1613.9, 89.3),
            ("FC-Planner", 954.3, 185, 1396.2, 1178.5, 94.0)],
}
NEEDS_PREPROCESSING = {"SIP": True, "HCPP": True, "FC-Planner": False}
MAIN_TAG = "main"
EXACT_GAP_TAG = "exact_gap"
TWO_PHASE_TAG = "two_phase"
TOUR_SCALING_TAG = "tour_scaling"
PATCH_SCALING_TAG = "patch_scaling"
SIM_CAMERA_TAG = "sim_camera"
CALIB_ANGLES = [10, 30, 45]
RATIO_TAGS = ["ablation_candidate_ratio_0.5", "ablation_candidate_ratio_1",
              "ablation_candidate_ratio_5"]
LAMBDAS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
GREEDY_VARIANTS = ["naive", "lazy", "bucket"]
GREEDY_LABEL = {"naive": "Naive greedy", "lazy": "Lazy greedy", "bucket": "Bucket queue"}

# === Variants of the sampling strategy, ablation A1, the last field tells if patches are seeded ===
SAMPLING_VARIANTS = [
    (MAIN_TAG, "Main Configuration", True),
    ("ablation_no_seeding", "No Seeding", False),
    ("ablation_cone_angle_10", "$\\gamma = 10^\\circ$", True),
    ("ablation_cone_angle_45", "$\\gamma = 45^\\circ$", True),
    ("ablation_uniform_shell", "Uniform Shell", False),
]

# === Figure series, steps of the blue, cyan and grey families with their own marks ===
PLAN_STYLE = {
    "stop": Style(GREY_8, GREY_SOFT, "square", None),
    "joint": Style(BLUE_DARK, BLUE_MID, "circle", None),
}
MODEL_STYLE = {
    "pipe": Style(BLUE_DARK, BLUE_MID, "circle", None),
    "christ": Style(CYAN_STRONG, CYAN_SOFT, "triangle", None),
    "mbs": Style(GREY_8, GREY_SOFT, "square", None),
}
GREEDY_STYLE = {
    "naive": Style(GREY_8, GREY_SOFT, "square", None),
    "lazy": Style(BLUE_DARK, BLUE_MID, "circle", None),
    "bucket": Style(CYAN_STRONG, CYAN_SOFT, "triangle", None),
}
TOUR_SERIES = [
    ("NN", "nn_ms", Style(GREY_DARK, GREY_SOFT, "circle", None)),
    ("2-opt", "first_ms", Style(BLUE_8, BLUE_MID, "square", None)),
    ("2-opt, $K = 10$", "knn_ms", Style(BLUE_8, BLUE_LIGHT, "triangle", "dashed")),
    ("LKH", "lkh_ms", Style(CYAN_STRONG, CYAN_SOFT, "diamond", None)),
    ("DFJ", "dfj_ms", Style(GREY_9, GREY_SOFT, "down", None)),
]
DFJ_LIMIT_MS = 60000.0

# === Basic plan and joint plans, the variants of the enhance group ===
PLAN_LABEL = {
    "stop": "Basic",
    "joint_stop": "Joint, without MINCO",
    "joint": "Joint, with MINCO (Enhance)",
}
STOP_PLANS = ("stop", "joint_stop")             # plans flown with a stop at every viewpoint
ENHANCE_TAG = "enhance"
ENHANCE_GAP_TAG = "enhance_gap"
MANY_MOVES_TAG = "enhance_search_moves_8000000"
PHOTO_SPEEDS = [0.5, 1, 1.5]                    # the enhance group runs the speed of the config
SPEED_WINDOW = 60.0                             # seconds of flight in the speed figure
CI_LEVEL = 0.95
SAME_LENGTH_GAP = 1e-3                          # % gap below which two tours are the same
SAME_RATIO = 1e-9                               # distance from 1 that counts as the optimum

Fit = namedtuple("Fit", "slope lo hi r2 n intercepts")


# =========================================================================
#   CSV access, a missing value reads as NaN
# =========================================================================
def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def value(row, key):
    text = row.get(key, "")
    if text is None or text == "":
        return math.nan
    return float(text)


def column(rows, key, scale=1.0):
    return np.array([value(r, key) * scale for r in rows], dtype=float)


def col(key):
    return lambda rows: column(rows, key)


def solved(row):
    # Treat a missing flag as success, a zero flag marks a failed cover or tour
    return value(row, "cover_ok") != 0.0 and value(row, "tour_ok") != 0.0


def pick(rows, cover, tour):
    return [r for r in rows if r["cover"] == cover and r["tour"] == tour and solved(r)]


def seed_of(row):
    return int(value(row, "seed"))


def by_seed(rows):
    return {seed_of(r): r for r in rows}


def runs(results, model, tag):
    return read_csv(results / model / f"{tag}_runs.csv")


def patch_scaling_files(results, model, kind):
    # Sort the sweep files by the patch edge in metres that ends their tag
    prefix = f"{PATCH_SCALING_TAG}_"
    suffix = f"m_{kind}.csv"
    paths = results.glob(f"{model}/{prefix}*{suffix}")
    return sorted(paths, key=lambda p: float(p.name[len(prefix):-len(suffix)]))


# =========================================================================
#   Number format of the report, decimal comma and thin space groups
#
#   - An empty column has no CSV file yet, its cell waits for the benchmark
#   - A column that holds no finite value reads as a dash
# =========================================================================
PENDING = "\\tbd"                               # cell that waits for the benchmark
PENDING_TALL = "\\tbdtall"                      # the same cell in a row with quartiles
MISSING = "--"


def fmt(x, digits=1):
    if x is None or not np.isfinite(x):
        return MISSING
    x = 0.0 if round(x, digits) == 0.0 else x
    groups, _, decimals = f"{abs(x):,.{digits}f}".partition(".")
    text = groups.replace(",", "\\,") + ("{,}" + decimals if decimals else "")
    return ("$-$" if x < 0.0 else "") + text


def short(x):
    # Print a setting with the decimals it needs
    return f"{x:g}".replace(".", "{,}")


def finite(values):
    v = np.asarray(values, dtype=float)
    return v[np.isfinite(v)]


def quartiles(values):
    v = finite(values)
    return np.percentile(v, [25, 50, 75]) if v.size else None


def cell(values, digits=1):
    # Leave the layout of the median and the quartiles to the mq macro of the report
    if np.size(values) == 0:
        return PENDING_TALL
    q = quartiles(values)
    if q is None:
        return MISSING
    return f"\\mq{{{fmt(q[1], digits)}}}{{{fmt(q[0], digits)}}}{{{fmt(q[2], digits)}}}"


def number(values, digits, pick_one):
    # Reduce a column to one number
    if np.size(values) == 0:
        return PENDING
    v = finite(values)
    return fmt(pick_one(v), digits) if v.size else MISSING


def median(values, digits=1):
    return number(values, digits, np.median)


def largest(values, digits=1):
    return number(values, digits, np.max)


def share(flags):
    # Return the percentage of the rows whose flag is set
    return number(100.0 * np.asarray(flags, dtype=float), 0, np.mean)


def mean_interval(values):
    # Return the mean over the seeds and the half width of its t interval
    v = finite(values)
    if v.size < 2:
        return (float(v[0]) if v.size else math.nan), math.nan
    half = stats.t.ppf(0.5 + CI_LEVEL / 2.0, v.size - 1) * v.std(ddof=1) / math.sqrt(v.size)
    return float(v.mean()), float(half)


# =========================================================================
#   Grid tables, their macros live in the preamble of the report
#
#   - A block is the name on its band and its rows, one block per model keeps
#     the models apart, a block without a name sits under the header, a third
#     field changes the columns from that block on
#   - A row ends with the rule below it, a partial rule leaves the cells open
#     that span the next row
# =========================================================================
RULE = "\\hline"
TALL = "row=\\gridtall"


def line(*cells, rule=RULE):
    return " & ".join(cells) + f" \\\\ {rule}"


def head(*titles):
    return " & ".join(f"\\colhead{{{title}}}" for title in titles)


def spanned(text, rows=2):
    return f"\\rowspan{{{rows}}}{{{text}}}"


def merged(text, columns=2):
    return f"\\multicolumn{{{columns}}}{{c|}}{{{text}}}"


def specification(columns):
    return "|" + "|".join(columns) + "|"


def grid(columns, header, blocks, options=""):
    out = [f"\\begin{{gridtable}}[{options}]{{{specification(columns)}}}",
           f"\\gridhead{{{header}}}"]
    for band, rows, *changed in blocks:
        if changed:
            out.append(f"\\gridcolumns{{{specification(changed[0])}}}")
        out += [f"\\gridblock[{band}]{{", *rows, "}"]
    return "\n".join(out + ["\\end{gridtable}"]) + "\n"


def write_tex(out_dir, name, body, written):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.tex").write_text(
        "% Generated by bench_stats.py from the benchmark CSV files, do not edit\n" + body)
    written.append(f"{name}.tex")


def prepare_ms(results, model, tag):
    # Add the patch grouping and the path grid, built once per model before the seeds
    rows = read_csv(results / model / f"{tag}_prepare.csv")
    if not rows:
        return math.nan
    return value(rows[0], "patch_ms") + value(rows[0], "grid_ms")


def seeded_share(rows):
    return 100.0 * column(rows, "seeded_patches") / column(rows, "m")


def patches_per_view(rows):
    return column(rows, "nnz") / column(rows, "n")


# =========================================================================
#   Instance sizes, one row per size class
# =========================================================================
def table_instances(results):
    blocks = []
    for model in MODELS:
        sweep = patch_scaling_files(results, model, "runs")
        large = sweep[0].name[:-len("_runs.csv")] if sweep else PATCH_SCALING_TAG
        lines = []
        for size, tag in (("Small", EXACT_GAP_TAG), ("Medium", MAIN_TAG), ("Large", large)):
            rows = pick(runs(results, model, tag), "greedy", "nn_2opt")
            lines.append(line(size, median(column(rows, "patch_size"), 1),
                              median(column(rows, "m"), 0), median(column(rows, "n"), 0),
                              median(column(rows, "nnz"), 0), median(column(rows, "delta"), 0),
                              median(column(rows, "coverable_ratio", 100.0), 1),
                              median(seeded_share(rows), 1)))
        blocks.append((LABEL[model], lines))
    columns = ["C{1.5cm}", "Z", "Z", "C{2.1cm}", "Z", "Z", "C{1.9cm}", "Z"]
    return grid(columns, head("Size", "Patch Size (m)", "Patches $m$", "Viewpoints $N$",
                              "$\\nnz(A)$", "$\\Delta$", "Coverable Patches (\\%)",
                              "Seeded Patches (\\%)"), blocks)


# =========================================================================
#   Calibration of the cone angle, seeds outside every reported experiment
# =========================================================================
def table_calibration(results):
    blocks = []
    for model in MODELS:
        lines = []
        for angle in CALIB_ANGLES:
            rows = pick(runs(results, model, f"calib_cone_angle_{angle}"), "greedy", "nn_2opt")
            lines.append(line(f"${angle}^\\circ$",
                              median(column(rows, "coverable_ratio", 100.0), 1),
                              median(seeded_share(rows), 1),
                              median(patches_per_view(rows), 1),
                              median(column(rows, "cover_size"), 0),
                              median(column(rows, "length_safe"), 0),
                              median(column(rows, "coverage", 100.0), 2)))
        blocks.append((LABEL[model], lines))
    return grid(["C{1.2cm}"] + ["Z"] * 6,
                head("$\\gamma$", "Coverable Patches (\\%)", "Seeded Patches (\\%)",
                     "Patches Seen per Viewpoint", "$|S|$", "Path Length (m)",
                     "Coverage (\\%)"), blocks)


# =========================================================================
#   Viewpoints of the greedy against the ILP and the LP bound
#
#   - The ILP proves the optimum on the small instance, its size is then the
#     fewest viewpoints that cover the patches
#   - The ILP stops at its time limit on the medium instance, the fewest
#     viewpoints lie between the LP bound and the size that it reached
#   - The proven limit is the bound of the greedy theorem
# =========================================================================
def gap(values, reference):
    return 100.0 * (values - reference) / reference


def lp_ceiling(rows):
    return np.ceil(column(rows, "lp_bound") - 1e-6)


def paired(rows_a, rows_b, key_a, key_b):
    # Pair two row sets by seed
    a = by_seed(rows_a)
    b = by_seed(rows_b)
    seeds = sorted(set(a) & set(b))
    return (np.array([value(a[s], key_a) for s in seeds], dtype=float),
            np.array([value(b[s], key_b) for s in seeds], dtype=float))


def allowed_cover_gap(rows):
    # Evaluate the harmonic number of the largest column of every seed
    factor = [sum(1.0 / t for t in range(1, int(d) + 1)) for d in column(rows, "delta")]
    return 100.0 * (np.array(factor, dtype=float) - 1.0)


def table_gap_setcover(results):
    blocks = []
    for size, tag in (("Small Instance", EXACT_GAP_TAG), ("Medium Instance", MAIN_TAG)):
        lines, proven = [], []
        for model in MODELS:
            rows = runs(results, model, tag)
            greedy, ilp = pick(rows, "greedy", "nn_2opt"), pick(rows, "ilp", "nn_2opt")
            chosen, bound = column(greedy, "cover_size"), lp_ceiling(greedy)
            proven += list(column(ilp, "ilp_optimal") == 1.0)
            lines.append(line(
                LABEL[model], cell(chosen, 0), cell(column(ilp, "cover_size"), 0), cell(bound, 0),
                cell(gap(*paired(greedy, ilp, "cover_size", "cover_size")), 1),
                cell(gap(chosen, bound), 1), median(allowed_cover_gap(greedy), 0)))
        blocks.append((f"{size}, ILP Solved in {sum(proven)} of {len(proven)} Runs", lines))
    header = " & ".join(["", merged("\\colhead{Number of Viewpoints}", 3),
                         merged("\\colhead{Extra Viewpoints of Greedy (\\%)}", 3)])
    header += " \\\\ \\cline{2-7}\n\\headspan{\\colhead{Model}} & " + head(
        "Greedy", "ILP", "LP Bound", "Over ILP", "Over LP Bound", "Proven Limit")
    return grid(["C{1.5cm}"] + ["Z"] * 6, header, blocks, TALL)


# =========================================================================
#   Tour results, every set cover with both tours on the medium instance
#
#   - Viewpoints and coverage belong to the set cover, one cell spans its tours
#   - Gaps compare the Euclidean length the solvers minimise, the LKH tour of
#     the same seed and cover is the best known tour and the MST a lower bound
# =========================================================================
def tour_gap(rows, cover, tour):
    # Pair the tour with the LKH tour of the same seed
    a, b = paired(pick(rows, cover, tour), pick(rows, cover, "lkh"), "length", "length")
    return gap(a, b)


def table_tour_results(results):
    blocks = []
    for model in MODELS:
        rows = runs(results, model, MAIN_TAG)
        prep = prepare_ms(results, model, MAIN_TAG)
        lines = []
        for cover in COVER_LABEL:
            chosen = pick(rows, cover, "nn_2opt")
            shared = [spanned(COVER_LABEL[cover]), spanned(cell(column(chosen, "cover_size"), 0)),
                      spanned(cell(column(chosen, "coverage", 100.0), 2))]
            for tour in TOUR_LABEL:
                sel = pick(rows, cover, tour)
                lines.append(line(
                    *shared, TOUR_LABEL[tour],
                    cell((column(sel, "compute_ms") + prep) / 1000.0, 2),
                    cell(column(sel, "length_safe"), 0), cell(column(sel, "flight_time"), 0),
                    MISSING if tour == "lkh" else cell(tour_gap(rows, cover, tour), 1),
                    cell(gap(column(sel, "length"), column(sel, "mst")), 1),
                    rule="\\cline{4-9}" if tour == "nn_2opt" else RULE))
                shared = ["", "", ""]
        blocks.append((LABEL[model], lines))
    columns = ["C{1.15cm}", "C{1.1cm}", "C{1.65cm}", "C{1.8cm}"] + ["Z"] * 5
    return grid(columns, head("Set Cover", "$|S|$", "Coverage (\\%)", "Tour", "Comp. Time (s)",
                              "Path Length (m)", "Flight Time (s)", "Gap to LKH (\\%)",
                              "Gap to MST (\\%)"), blocks, TALL)


# =========================================================================
#   Tours of the small instance against the optimum DFJ or Held-Karp proves
#
#   - The double tree tour runs on the same matrix as the other tours
#   - The allowed gaps are the bounds of the theorems, for NN + 2-opt it grows
#     with the nodes of the tour, for the double tree it is a constant
# =========================================================================
DOUBLE_TREE_FACTOR = 2.0


def allowed_tour_gap(rows):
    # Take the smaller of the nearest neighbour and the 2-opt factor of every tour
    nodes = column(rows, "cover_size") + 1.0
    factor = np.minimum(0.5 * (np.ceil(np.log2(nodes)) + 1.0), np.sqrt(0.5 * nodes))
    return 100.0 * (factor - 1.0)


def spread(values, digits=0):
    # Print the range of a column, one number when all its values agree
    if np.size(values) == 0:
        return PENDING
    lowest, highest = (fmt(pick_one(finite(values)), digits) for pick_one in (np.min, np.max))
    return lowest if lowest == highest else f"{lowest}--{highest}"


def table_tour_optimum(results):
    lines = []
    for model in MODELS:
        rows = [r for r in runs(results, model, EXACT_GAP_TAG) if solved(r)]
        proven = {tour: [r for r in rows if r["tour"] == tour
                         and value(r, "exact_optimal") == 1.0] for tour in TOUR_LABEL}
        gaps = {tour: gap(column(sel, "length"), column(sel, "exact_length"))
                for tour, sel in proven.items()}
        # Read the double tree once per set cover from the rows of NN + 2-opt
        tree = gap(column(proven["nn_2opt"], "double_tree"),
                   column(proven["nn_2opt"], "exact_length"))
        tours = sum(r["tour"] == "nn_2opt" for r in rows)
        reached = int(np.sum(gaps["lkh"] < SAME_LENGTH_GAP))
        lines.append(line(LABEL[model], cell(gaps["nn_2opt"], 2), largest(gaps["nn_2opt"], 2),
                          spread(allowed_tour_gap(proven["nn_2opt"])),
                          cell(tree, 1), largest(tree, 1),
                          fmt(100.0 * (DOUBLE_TREE_FACTOR - 1.0), 0),
                          f"{reached}/{gaps['lkh'].size}" if rows else PENDING,
                          f"{gaps['nn_2opt'].size}/{tours}" if rows else PENDING))
    header = " & ".join(["", merged("\\colhead{NN + 2-opt Gap (\\%)}", 3),
                         merged("\\colhead{Double-tree Gap (\\%)}", 3),
                         head("LKH", "DFJ")]) + " \\\\ \\cline{2-9}\n"
    header += "\\headspan{\\colhead{Model}} & " + head(
        *["Median", "Max", "Proven Limit"] * 2, "Optimal", "Solved")
    columns = ["C{1.5cm}"] + ["Z"] * 6 + ["C{1.6cm}"] * 2
    return grid(columns, header, [("", lines)], TALL + ",colsep=3pt")


# =========================================================================
#   Turns of the flown path and overlap of the views
#
#   - A turn changes the direction by more than the turn angle of the config
# =========================================================================
def table_turns(results):
    blocks = []
    for model in MODELS:
        rows = runs(results, model, MAIN_TAG)
        lines = []
        for cover in COVER_LABEL:
            shared = [spanned(COVER_LABEL[cover]),
                      spanned(cell(column(pick(rows, cover, "nn_2opt"), "cover_size"), 0))]
            for tour in TOUR_LABEL:
                sel = pick(rows, cover, tour)
                lines.append(line(*shared, TOUR_LABEL[tour],
                                  cell(column(sel, "heading_turns"), 0),
                                  cell(column(sel, "yaw_turns"), 0),
                                  cell(column(sel, "yaw_total_deg"), 0),
                                  rule="\\cline{3-6}" if tour == "nn_2opt" else RULE))
                shared = ["", ""]
        blocks.append((LABEL[model], lines))
    return grid(["C{2cm}", "C{2cm}", "C{2.6cm}"] + ["Z"] * 3,
                head("Set Cover", "$|S|$", "Tour", "Heading Turns", "Yaw Turns",
                     "Total Yaw ($^\\circ$)"), blocks, TALL)


def table_overlap(results):
    blocks = []
    for model in MODELS:
        rows = runs(results, model, MAIN_TAG)
        lines = []
        for cover in COVER_LABEL:
            sel = pick(rows, cover, "nn_2opt")
            lines.append(line(COVER_LABEL[cover], cell(column(sel, "cover_size"), 0),
                              cell(column(sel, "overlap", 100.0), 1),
                              cell(column(sel, "views_per_cell"), 2)))
        blocks.append((LABEL[model], lines))
    return grid(["C{2.6cm}"] + ["Z"] * 3,
                head("Set Cover", "$|S|$", "Overlap (\\%)", "Viewpoints per Cell"), blocks, TALL)


# =========================================================================
#   Two-phase experiment, two-phase cost against the joint optimum
# =========================================================================
def table_two_phase(results):
    blocks = []
    for model in MODELS:
        data = runs(results, model, TWO_PHASE_TAG)
        ratios = [column([r for r in data if value(r, "lambda") == lam], "ratio_two_phase")
                  for lam in LAMBDAS]
        blocks.append((LABEL[model], [
            line("Median", *(median(r, 3) for r in ratios)),
            line("Max", *(largest(r, 3) for r in ratios)),
            line("Optimal (\\%)", *(share(np.abs(r - 1.0) < SAME_RATIO) for r in ratios))]))
    return grid(["C{2.4cm}"] + ["Z"] * len(LAMBDAS),
                head("$\\lambda$ (m)", *(short(lam) for lam in LAMBDAS)), blocks)


# =========================================================================
#   Posterior bound of the two-phase solution, J over lambda times the LP ceiling
# =========================================================================
def table_posterior(results):
    lambdas = [lam for lam in LAMBDAS if lam > 0.0]
    blocks = []
    for model in MODELS:
        rows = runs(results, model, MAIN_TAG)
        lines = []
        for cover in COVER_LABEL:
            sel = pick(rows, cover, "lkh")
            size, length, bound = column(sel, "cover_size"), column(sel, "length"), lp_ceiling(sel)
            lines.append(line(f"{COVER_LABEL[cover]} + LKH",
                              *(median((length + lam * size) / (lam * bound), 2)
                                for lam in lambdas)))
        blocks.append((LABEL[model], lines))
    return grid(["C{2.8cm}"] + ["Z"] * len(lambdas),
                head("$\\lambda$ (m)", *(short(lam) for lam in lambdas)), blocks)


# =========================================================================
#   Comparison with Table I of FC-Planner, greedy and LKH on the medium instance
#
#   - The two rows of one plan differ only in the coverage, the first scores it
#     the way FC-Planner does, the second with the incidence limit
#   - Means over the seeds as in the published table, the notes give the widest
#     interval as a share of its mean, the computing time on its own
# =========================================================================
# Name, CSV column, scale, digits of the mean
COMPARISON_COLUMNS = [
    ("Comp. Time", "compute_ms", 1.0, 1),
    ("Viewpoint Number", "cover_size", 1.0, 0),
    ("Path Length", "length_safe", 1.0, 1),
    ("Exec. Time", "flight_time", 1.0, 1),
    ("Coverage Rate FC-method", "fc_planner_coverage", 100.0, 1),
    ("Coverage Rate", "coverage", 100.0, 1),
]


def comparison_means(results, model):
    # Return the mean and the half width of every column, empty without the main run
    rows = pick(runs(results, model, MAIN_TAG), "greedy", "lkh")
    if not rows:
        return []
    prep = prepare_ms(results, model, MAIN_TAG)
    out = []
    for _, key, scale, _ in COMPARISON_COLUMNS:
        out.append(mean_interval(column(rows, key, scale) + (prep if key == "compute_ms" else 0.0)))
    return out


def published_rows(model, *more):
    # Print the published rows, more cells follow the coverage
    lines = []
    for name, ms, views, length, flight, cov in PUBLISHED[model]:
        mark = "$\\checkmark$" if NEEDS_PREPROCESSING[name] else "$\\times$"
        lines.append(line(name, mark, fmt(ms, 1), fmt(views, 0), fmt(length, 1),
                          fmt(flight, 1), fmt(cov, 1), *more))
    return lines


def mean_cells(means):
    return [fmt(mean, digits) for (mean, _), (_, _, _, digits) in
            zip(means, COMPARISON_COLUMNS)] or [PENDING] * len(COMPARISON_COLUMNS)


def widest_interval(plans, columns=slice(None)):
    # Give the widest half width as a share of its mean, rounded up
    if not all(plans):
        return PENDING + "%\n"
    widest = max(100.0 * half / mean for plan in plans for mean, half in plan[columns])
    return fmt(math.ceil(10.0 * widest) / 10.0, 1) + "%\n"


def table_comparison(results):
    blocks = []
    for model in MODELS:
        # Let both coverages of the plan share its other cells
        cells = mean_cells(comparison_means(results, model))
        limit = float(config_value(model, "incidence_max_deg"))
        blocks.append((LABEL[model], published_rows(model) + [
            line("Ours, FC-method", spanned("$\\checkmark$"), *(spanned(c) for c in cells[:4]),
                 cells[4], rule="\\cline{1-1}\\cline{7-7}"),
            line(f"Ours, $\\theta_{{\\max}} = {limit:g}^\\circ$", "", "", "", "", "", cells[5])]))
    return grid(["C{3cm}", "C{2.1cm}"] + ["Z"] * 5,
                head("Method", "Pre-process", "Comp. Time (ms)", "Viewpoint Number",
                     "Path Length (m)", "Exec. Time (s)", "Coverage Rate (\\%)"), blocks)


def note_comparison(results):
    # Cover every column behind the computing time
    return widest_interval([comparison_means(results, m) for m in MODELS], slice(1, None))


def note_comparison_time(results):
    return widest_interval([comparison_means(results, m) for m in MODELS], slice(0, 1))


# =========================================================================
#   Ablations, greedy with NN and 2-opt, paired by seed with the main run
# =========================================================================
def ablation_rows(results, model, tags):
    # Keep the seeds of the main run that the variants also ran
    rows = {tag: pick(runs(results, model, tag), "greedy", "nn_2opt") for tag in tags}
    seeds = {seed_of(r) for tag in tags if tag != MAIN_TAG for r in rows[tag]}
    if seeds:
        rows[MAIN_TAG] = [r for r in rows[MAIN_TAG] if seed_of(r) in seeds]
    return rows


def sampling_cells(rows, seeded=True):
    return [cell(column(rows, "coverable_ratio", 100.0), 1),
            cell(seeded_share(rows), 1) if seeded else MISSING,
            cell(column(rows, "cover_size"), 0), cell(column(rows, "length_safe"), 0),
            cell(column(rows, "coverage", 100.0), 2),
            cell(column(rows, "sample_ms") + column(rows, "visibility_ms"), 0)]


SAMPLING_HEAD = ["Coverable Patches (\\%)", "Seeded Patches (\\%)", "$|S|$", "Path Length (m)",
                 "Coverage (\\%)", "Sample + Visibility (ms)"]


def table_ablation_sampling(results):
    blocks = []
    for model in MODELS:
        rows = ablation_rows(results, model, [tag for tag, _, _ in SAMPLING_VARIANTS])
        blocks.append((LABEL[model], [line(label, *sampling_cells(rows[tag], seeded))
                                      for tag, label, seeded in SAMPLING_VARIANTS]))
    return grid(["C{3.3cm}"] + ["Z"] * 6, head("Variant", *SAMPLING_HEAD), blocks, TALL)


def table_ablation_candidate_ratio(results):
    blocks = []
    for model in MODELS:
        main = float(config_value(model, "candidate_ratio"))
        order = sorted([(main, MAIN_TAG)] + [(float(tag.rsplit("_", 1)[1]), tag)
                                             for tag in RATIO_TAGS])
        rows = ablation_rows(results, model, [tag for _, tag in order])
        blocks.append((LABEL[model], [
            line(short(ratio) + (" (main)" if tag == MAIN_TAG else ""), *sampling_cells(rows[tag]))
            for ratio, tag in order]))
    return grid(["C{1.8cm}"] + ["Z"] * 6, head("$\\eta$", *SAMPLING_HEAD), blocks, TALL)


def table_ablation_greedy(results):
    # Compare the greedy variants on the matrices of the main run
    blocks = []
    for model in MODELS:
        rows = read_csv(results / model / f"{MAIN_TAG}_greedy.csv")
        lines = []
        for variant in GREEDY_VARIANTS:
            sel = [r for r in rows if r["variant"] == variant]
            lines.append(line(GREEDY_LABEL[variant].title(), cell(column(sel, "ms"), 2),
                              cell(column(sel, "gain_evaluations"), 0),
                              cell(column(sel, "size"), 0), cell(column(sel, "size_pruned"), 0)))
        blocks.append((LABEL[model], lines))
    return grid(["C{2.6cm}"] + ["Z"] * 4,
                head("Variant", "Time (ms)", "Gain Evaluations", "$|S|$ before Pruning",
                     "$|S|$ after Pruning"), blocks, TALL)


def table_ablation_patch_size(results):
    blocks = []
    for model in MODELS:
        edge = float(config_value(model, "patch_size"))
        tags = {r: MAIN_TAG if r == edge else f"ablation_patch_size_{r:g}m"
                for r in (edge / 2.0, edge, 2.0 * edge)}
        rows = ablation_rows(results, model, list(tags.values()))
        lines = []
        for r, tag in tags.items():
            sel = rows[tag]
            lines.append(line(fmt(r, 1) + (" (main)" if tag == MAIN_TAG else ""),
                              median(column(sel, "m"), 0), cell(column(sel, "cover_size"), 0),
                              cell(column(sel, "length_safe"), 0),
                              cell(column(sel, "coverage", 100.0), 2),
                              cell(column(sel, "compute_ms") + prepare_ms(results, model, tag), 0)))
        blocks.append((LABEL[model], lines))
    return grid(["C{2.6cm}"] + ["Z"] * 5,
                head("Patch Size (m)", "Patches $m$", "$|S|$", "Path Length (m)",
                     "Coverage (\\%)", "Comp. Time (ms)"), blocks, TALL)


# =========================================================================
#   Simulation buildings, the rigid camera of the Gazebo flights
#
#   - Draw rejections as shares of the draws of each seed
#   - A cell whose normal points further down than the incidence limit plus
#     the highest ray of the rigid camera can never pass the incidence test
# =========================================================================
def downward_share(model):
    cloud = PKG_DIR / config_value(model, "cloud")
    if not cloud.exists():
        return math.nan
    _, nrm = read_cloud(cloud)
    limit = (float(config_value(model, "incidence_max_deg"))
             + float(config_value(model, "pitch_fixed_deg"))
             + 0.5 * float(config_value(model, "fov_v_deg")))
    up = np.clip(nrm[:, 2] / np.linalg.norm(nrm, axis=1), -1.0, 1.0)
    return 100.0 * np.mean(np.degrees(np.arcsin(up)) < -limit)


def rejected(kind):
    return lambda rows: 100.0 * column(rows, f"rejected_{kind}") / column(rows, "draws")


SIM_METRICS = [
    ("Patches $m$", lambda rows: column(rows, "m"), 0),
    ("Coverable Patches (\\%)", lambda rows: column(rows, "coverable_ratio", 100.0), 1),
    ("Seeded Patches (\\%)", seeded_share, 1),
    ("Draws Rejected by Clearance (\\%)", rejected("clearance"), 1),
    ("Draws Rejected by Reachability (\\%)", rejected("reach"), 1),
    ("Draws Rejected by Visibility (\\%)", rejected("visibility"), 1),
    ("$|S|$", lambda rows: column(rows, "cover_size"), 0),
    ("Path Length (m)", lambda rows: column(rows, "length_safe"), 0),
    ("Coverage (\\%)", lambda rows: column(rows, "coverage", 100.0), 2),
]


def table_sim_camera(results):
    data = {m: pick(runs(results, m, SIM_CAMERA_TAG), "greedy", "nn_2opt") for m in SIM_MODELS}
    lines = [line(label, *(median(values(data[m]), digits) for m in SIM_MODELS))
             for label, values, digits in SIM_METRICS]
    lines.insert(1, line("Cells beyond the Incidence Limit (\\%)",
                         *(fmt(downward_share(m), 1) for m in SIM_MODELS)))
    return grid(["C{6.4cm}"] + ["Z"] * len(SIM_MODELS),
                head("Metric", *(SIM_LABEL[m] for m in SIM_MODELS)), [("", lines)],
                "width=.9\\linewidth")


# =========================================================================
#   Profile of one run per stage, medians of the main run
# =========================================================================
GREEDY_2OPT = ("greedy", "nn_2opt")
GREEDY_LKH = ("greedy", "lkh")
ILP_LKH = ("ilp", "lkh")
PIPELINE_STAGES = [                             # stages that sum to the time of the plan
    ("Patches and Path Grid", None),
    ("Sampling", "sample_ms"),
    ("Visibility", "visibility_ms"),
    ("Lazy Greedy and Pruning", "cover_ms"),
    ("Distance Matrix", "matrix_ms"),
    ("LKH", "tour_ms"),
    ("Blocked Edge Repair", "safe_ms"),
]
SEPARATE_STAGES = [
    ("NN + 2-opt (ms)", GREEDY_2OPT, "tour_ms", 1),
    ("ILP (ms)", ILP_LKH, "cover_ms", 1),
    ("LP Bound (ms)", GREEDY_LKH, "lp_ms", 1),
    ("Coverage (ms)", GREEDY_LKH, "coverage_ms", 1),
    ("Coverage FC-method (ms)", GREEDY_LKH, "fc_planner_ms", 1),
    ("Overlap (ms)", GREEDY_LKH, "overlap_ms", 1),
]
COUNTERS = [
    ("DDA Steps", GREEDY_LKH, "dda_steps", 0),
    ("Gain Evaluations, Lazy Greedy", GREEDY_LKH, "gain_evaluations", 0),
    ("2-opt Passes", GREEDY_2OPT, "passes", 0),
    ("2-opt Moves", GREEDY_2OPT, "moves", 0),
]


def stage_medians(results, model, data):
    # Take the median of every stage, the stages sum to the time of the plan
    rows = pick(data[model], *GREEDY_LKH)
    out = []
    for _, key in PIPELINE_STAGES:
        if key is None:
            out.append(prepare_ms(results, model, MAIN_TAG))
        else:
            q = quartiles(column(rows, key))
            out.append(math.nan if q is None else float(q[1]))
    return np.array(out) if rows else np.array([])


def peak_memory(results):
    # Take the process peak, which never drops, so the plan alone comes from the
    # coverage_map run without the ILP and the ILP peak from every seed of the main run
    return [line(label, *(largest(column(runs(results, m, tag), "peak_rss_mb"), 0) for m in MODELS))
            for label, tag in (("Peak Memory, Plan Only (MB)", COVERAGE_MAP_TAG),
                               ("Peak Memory with ILP (MB)", MAIN_TAG))]


def worst_repairs(data):
    # Take the largest repair over every tour of the medium instance
    added = {m: gap(column(data[m], "length_safe"), column(data[m], "length")) for m in MODELS}
    return [line("Most Blocked Edges in One Tour",
                 *(largest(column(data[m], "blocked_edges"), 0) for m in MODELS)),
            line("Longest Detour of One Tour (\\%)", *(largest(added[m], 1) for m in MODELS))]


def table_profile(results):
    data = {m: runs(results, m, MAIN_TAG) for m in MODELS}
    times = {m: stage_medians(results, m, data) for m in MODELS}

    # Print the time of every stage with its share of the plan
    stages = []
    for k, (label, _) in enumerate(PIPELINE_STAGES):
        cells = []
        for m in MODELS:
            ms = times[m]
            cells += [fmt(ms[k], 1), fmt(100.0 * ms[k] / ms.sum(), 1)] if ms.size else [PENDING] * 2
        stages.append(line(label, *cells))
    totals = []
    for m in MODELS:
        totals += [fmt(times[m].sum(), 1), fmt(100.0, 0)] if times[m].size else [PENDING] * 2
    stages.append(line("\\textbf{Total}", *totals))

    # Print one number per model for the stages outside the plan and the counters
    def single(specs):
        return [line(label, *(median(column(pick(data[m], *method), key), digits)
                              for m in MODELS)) for label, method, key, digits in specs]

    names = " & ".join(merged(f"\\colhead{{{LABEL[m]}}}") for m in MODELS)
    header = f" & {names} \\\\ \\cline{{2-7}}\n\\headspan{{\\colhead{{Stage}}}} & " + head(
        *["Time (ms)", "Share (\\%)"] * len(MODELS))
    label_column = ["C{5.2cm}"]
    return grid(label_column + ["Z"] * 6, header,
                [("Greedy + LKH Plan", stages),
                 ("Measured outside the Plan", single(SEPARATE_STAGES), label_column + ["Z"] * 3),
                 ("Counters", single(COUNTERS) + worst_repairs(data) + peak_memory(results))])


# =========================================================================
#   Basic plan and joint plans, all from the same seed
#
#   - Both joint plans search viewpoints and tour together on one cost, the
#     plan without MINCO pays and flies a stop at every viewpoint, the plan
#     with MINCO pays the turn there and flies the fitted trajectory
#   - The bench also fits a trajectory to the plan without MINCO, which needs
#     none, so the time of that fit is left out
#   - A flight that breaks its clearance after the last round of the fit is
#     no plan, it counts in no table or figure and is named at the end
# =========================================================================
def too_close(row):
    # Compare a smooth flight with its clearance, a plan with stops has no distance
    return value(row, "min_distance") < value(row, "flight_clearance")


def enhance_rows(results, model, variant, tag=ENHANCE_TAG):
    # Keep the covering plans, a flown trajectory also has to pass its own checks
    rows = [r for r in runs(results, model, tag) if r["variant"] == variant
            and value(r, "cover_ok") == 1.0]
    if variant in STOP_PLANS:
        return rows
    return [r for r in rows if value(r, "flight_ok") == 1.0 and not too_close(r)]


def enhance_means(results, model, variant):
    # Return the columns of the comparison table, empty without the enhance group
    rows = enhance_rows(results, model, variant)
    if not rows:
        return []
    stops = variant in STOP_PLANS
    compute = (column(rows, "compute_ms") + column(rows, "fine_patch_ms")
               + prepare_ms(results, model, ENHANCE_TAG))
    columns = [compute - column(rows, "trajectory_ms") if stops else compute,
               column(rows, "cover_size"), column(rows, "stop_length" if stops else "length"),
               column(rows, "stop_time" if stops else "flight_time"),
               column(rows, "fc_planner_coverage", 100.0), column(rows, "coverage", 100.0)]
    return [mean_interval(values) for values in columns]


def table_enhance_comparison(results):
    # Give both coverages a column of their own, the published one has no incidence limit
    limits = {config_value(m, "incidence_max_deg") for m in MODELS}
    assert len(limits) == 1
    blocks = []
    for model in MODELS:
        plans = [("stop", comparison_means(results, model))]
        plans += [(v, enhance_means(results, model, v)) for v in ("joint_stop", "joint")]
        blocks.append((LABEL[model], published_rows(model, MISSING) + [
            line(PLAN_LABEL[v].replace(" (", "\\linebreak ("), "$\\checkmark$", *mean_cells(means))
            for v, means in plans]))
    return grid(["C{3.06cm}", "C{2.03cm}", "Z", "C{1.79cm}", "Z", "Z", "C{1.98cm}", "C{1.65cm}"],
                head("Method", "Pre-process", "Comp. Time (ms)", "Viewpoint Number",
                     "Path Length (m)", "Exec. Time (s)", "Coverage Rate, FC-method (\\%)",
                     f"Coverage Rate, $\\theta_{{\\max}} = {float(limits.pop()):g}^\\circ$ (\\%)"),
                blocks, "colsep=2.2pt")


def note_enhance_comparison(results):
    # Cover every column of both joint plans
    return widest_interval([enhance_means(results, m, v) for m in MODELS
                            for v in ("joint_stop", "joint")])


# =========================================================================
#   Numbers of the joint plans that the report quotes in its text
#
#   - One line per number, its values in the order of the models
#   - A change between two plans compares the means of the comparison table,
#     a change at another photo speed or number of moves is the median over
#     the pairs of one seed
#   - Sharp turns are medians, as in the table of the turns
# =========================================================================
def enhance_quotes(results):
    def plans(model, variant, tag=ENHANCE_TAG):
        return enhance_rows(results, model, variant, tag)

    def paired_change(rows, reference):
        return np.median(gap(*paired(rows, reference, "flight_time", "flight_time")))

    def speed(model, variant):
        rows, stops = plans(model, variant), variant in STOP_PLANS
        return np.mean(column(rows, "stop_length" if stops else "length")
                       / column(rows, "stop_time" if stops else "flight_time"))

    def modelled(rows):
        return column(rows, "model_time") / column(rows, "flight_time")

    def excess(model, key):
        pieces = runs(results, model, ENHANCE_GAP_TAG)
        return gap(column(pieces, key), column(pieces, "time_exact"))

    swept = [f"enhance_photo_speed_{v}" for v in PHOTO_SPEEDS]
    needed = [(v, ENHANCE_TAG) for v in PLAN_LABEL]
    needed += [("joint", tag) for tag in (MANY_MOVES_TAG, *swept)]
    if not all(plans(m, v, tag) and runs(results, m, ENHANCE_GAP_TAG)
               for m in MODELS for v, tag in needed):
        return []

    # Compare the rows of the comparison table with each other
    table = {(m, v): [mean for mean, _ in enhance_means(results, m, v)]
             for m in MODELS for v in PLAN_LABEL}
    compared = [(k, v, w) for v, w in (("joint_stop", "stop"), ("joint", "joint_stop"),
                                       ("joint", "stop")) for k in (1, 2, 3)]
    published = {m: PUBLISHED[m][-1] for m in MODELS}
    numbers = [
        *((f"{COMPARISON_COLUMNS[k][0]} change (%), {PLAN_LABEL[v]} against {PLAN_LABEL[w]}", 1,
           lambda m, k=k, v=v, w=w: gap(table[m, v][k], table[m, w][k])) for k, v, w in compared),
        ("Exec. Time saved (min), Joint, with MINCO (Enhance) against Basic", 1,
         lambda m: (table[m, "stop"][3] - table[m, "joint"][3]) / 60.0),
        *((f"Exec. Time change (%), {PLAN_LABEL[v]} against {PUBLISHED['pipe'][-1][0]}", 1,
           lambda m, v=v: gap(table[m, v][3], published[m][4])) for v in ("joint_stop", "joint")),
        *((f"sharp turns, {PLAN_LABEL[v]}", 0,
           lambda m, v=v: np.median(column(plans(m, v), "heading_turns"))) for v in PLAN_LABEL),
        *((f"mean speed (m/s), {PLAN_LABEL[v]}", 2, lambda m, v=v: speed(m, v))
          for v in PLAN_LABEL),
        *((f"flight time change (%), {tag}", 1,
           lambda m, tag=tag: paired_change(plans(m, "joint", tag), plans(m, "stop", tag)))
          for tag in swept),
        (f"flight time change (%), {MANY_MOVES_TAG} against the moves of the config", 1,
         lambda m: paired_change(plans(m, "joint", MANY_MOVES_TAG), plans(m, "joint"))),
        ("least distance (m)", 2, lambda m: np.min(column(plans(m, "joint"), "min_distance"))),
        ("modelled over flown time, least", 3, lambda m: np.min(modelled(plans(m, "joint")))),
        ("modelled over flown time, largest", 3, lambda m: np.max(modelled(plans(m, "joint")))),
        *((f"modelled over flown time, {tag}", 2,
           lambda m, tag=tag: np.median(modelled(plans(m, "joint", tag)))) for tag in swept),
        ("cost evaluations of the fit", 0,
         lambda m: np.median(column(plans(m, "joint"), "evaluations"))),
        ("small pieces, two phases over the optimum (%)", 1,
         lambda m: np.median(excess(m, "time_two_phase"))),
        ("small pieces, search at the optimum (%)", 0,
         lambda m: 100.0 * np.mean(np.abs(excess(m, "time_search")) < 100.0 * SAME_RATIO)),
    ]
    return [f"{name}: " + ", ".join(f"{LABEL[m]} {make(m):.{digits}f}"
                                                        for m in MODELS)
            for name, digits, make in numbers]


# =========================================================================
#   Slopes with one intercept per model and a common slope
# =========================================================================
def fit_line(x, y, groups=None):
    # Remove the mean of every group so each model keeps its own intercept
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    g = np.zeros(x.size) if groups is None else np.asarray(groups)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y, g = x[keep], y[keep], g[keep]
    labels = list(dict.fromkeys(g.tolist()))
    xc = x.copy()
    yc = y.copy()
    for lab in labels:
        sel = g == lab
        xc[sel] -= x[sel].mean()
        yc[sel] -= y[sel].mean()
    sxx = float(xc @ xc)
    dof = x.size - len(labels) - 1
    if dof < 1 or sxx <= 0.0:
        return None
    slope = float(xc @ yc) / sxx
    resid = yc - slope * xc
    rss = float(resid @ resid)
    half = stats.t.ppf(0.5 + CI_LEVEL / 2.0, dof) * math.sqrt(rss / dof / sxx)
    syy = float(yc @ yc)
    r2 = 1.0 - rss / syy if syy > 0.0 else math.nan
    icept = {lab: float(y[g == lab].mean() - slope * x[g == lab].mean()) for lab in labels}
    return Fit(slope, slope - half, slope + half, r2, int(x.size), icept)


def positive(*arrays):
    keep = np.ones(arrays[0].size, dtype=bool)
    for a in arrays:
        keep &= np.isfinite(a) & (np.nan_to_num(a) > 0.0)
    return keep


def loglog_fit(x, y, groups=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = positive(x, y)
    g = None if groups is None else np.asarray(groups)[keep]
    return fit_line(np.log10(x[keep]), np.log10(y[keep]), g)


def patch_scaling_rows(results, model):
    rows = []
    for path in patch_scaling_files(results, model, "runs"):
        rows += pick(read_csv(path), "greedy", "nn_2opt")
    return rows


def patch_scaling_greedy(results, model, variant):
    rows = []
    for path in patch_scaling_files(results, model, "greedy"):
        rows += [r for r in read_csv(path) if r["variant"] == variant]
    return rows


def ratio_rows(results, model):
    # Keep the patch size and vary the candidate ratio, the main run adds its own ratio
    rows = []
    for tag in RATIO_TAGS:
        rows += pick(runs(results, model, tag), "greedy", "nn_2opt")
    if not rows:
        return []
    seeds = {seed_of(r) for r in rows}
    main = pick(runs(results, model, MAIN_TAG), "greedy", "nn_2opt")
    return rows + [r for r in main if seed_of(r) in seeds]


def tour_rows(results, model):
    return runs(results, model, TOUR_SCALING_TAG)


def greedy_of(variant):
    return lambda results, model: patch_scaling_greedy(results, model, variant)


def per_pass(time_key, pass_key):
    return lambda rows: column(rows, time_key) / column(rows, pass_key)


def size_times_nnz(rows):
    return column(rows, "size") * column(rows, "nnz")


# === Slopes of the report, the block, the measurement, its variable and the expected slope ===
SLOPE_SPECS = [
    ("Visibility Matrix", "Visibility Time", "$N$, fixed $m$", "$\\approx 1$", ratio_rows,
     col("n"), col("visibility_ms")),
    ("Visibility Matrix", "Visibility Time", "$m$, fixed $\\eta$", "$\\approx 2$",
     patch_scaling_rows, col("m"), col("visibility_ms")),
    ("Visibility Matrix", "Visibility Time", "$\\nnz$", "$\\approx 1$", patch_scaling_rows,
     col("nnz"), col("visibility_ms")),
    ("Visibility Matrix", "Nonzeros of $A$", "$m$, fixed $\\eta$", MISSING, patch_scaling_rows,
     col("m"), col("nnz")),
    ("Visibility Matrix", "DDA Steps", "$\\nnz$", MISSING, patch_scaling_rows,
     col("nnz"), col("dda_steps")),
    ("Set Cover", "Naive Greedy", "$|S| \\cdot \\nnz$", "$\\approx 1$", greedy_of("naive"),
     size_times_nnz, col("ms")),
    ("Set Cover", "Lazy Greedy", "$\\nnz$", MISSING, greedy_of("lazy"),
     col("nnz"), col("ms")),
    ("Set Cover", "Bucket Queue", "$\\nnz$", "$\\approx 1$", greedy_of("bucket"),
     col("nnz"), col("ms")),
    ("Tour", "NN", "$k$", "$\\approx 2$", tour_rows, col("k"), col("nn_ms")),
    ("Tour", "2-opt per Pass", "$k$", "$\\approx 2$", tour_rows,
     col("k"), per_pass("first_ms", "first_passes")),
    ("Tour", "2-opt per Pass, $K = 10$", "$k$", "$\\approx 1$", tour_rows,
     col("k"), per_pass("knn_ms", "knn_passes")),
    ("Tour", "LKH", "$k$", MISSING, tour_rows, col("k"), col("lkh_ms")),
]


def gather(results, source, x_of, y_of):
    # Stack one measurement over the models, the model name as the group
    xs, ys, groups = [], [], []
    for model in MODELS:
        rows = source(results, model)
        xs.append(x_of(rows))
        ys.append(y_of(rows))
        groups += [model] * len(rows)
    return np.concatenate(xs), np.concatenate(ys), np.array(groups)


def table_slopes(results):
    blocks = {}
    for band, label, variable, expect, source, x_of, y_of in SLOPE_SPECS:
        xs, ys, groups = gather(results, source, x_of, y_of)
        fit = loglog_fit(xs, ys, groups)
        cells = [PENDING if xs.size == 0 else MISSING] * 4
        if fit is not None:
            cells = [fmt(fit.slope, 2), f"[{fmt(fit.lo, 2)}; {fmt(fit.hi, 2)}]", fmt(fit.r2, 3),
                     str(fit.n)]
        blocks.setdefault(band, []).append(line(label, variable, expect, *cells))
    return grid(["C{3.9cm}", "Z", "C{1.8cm}", "C{1.4cm}", "C{2.6cm}", "C{1.3cm}", "C{1.2cm}"],
                head("Measurement", "Variable", "Expected", "Slope", "95\\,\\% CI", "$R^2$",
                     "Runs"), list(blocks.items()))


# =========================================================================
#   Figures, Excalidraw style panels like the report illustrations
#
#   - A canvas pixel has the size of a pixel of the illustrations, so a
#     figure included at a fraction of the text width is drawn that
#     fraction wide and its lettering matches theirs
#   - Only the blue, cyan and grey families, every series has its own mark
# =========================================================================
def save(sk, out_dir, name, written):
    out_dir.mkdir(parents=True, exist_ok=True)
    sk.fig.savefig(out_dir / f"{name}.pdf", format="pdf")
    plt.close(sk.fig)
    written.append(f"{name}.pdf")


def log_limits(values, pad=0.12):
    # Pad the data range by a fraction of a decade on both sides
    lo, hi = math.log10(np.min(values)), math.log10(np.max(values))
    return 10.0 ** (lo - pad), 10.0 ** (hi + pad)


def scaling_figure(name, title, ylabel, series, out_dir, written):
    # Plot the points of every seed and the power law fitted to each series on log axes
    fitted = []
    for style, label, x, y in series:
        keep = positive(x, y)
        fit = loglog_fit(x, y)
        if fit is not None and keep.any():
            fitted.append((style, label, x[keep], y[keep], fit))
    if not fitted:
        return
    xs = np.concatenate([f[2] for f in fitted])
    ys = np.concatenate([f[3] for f in fitted])

    # Stack the legend rows under the subtitle, above the plot, so no row hides a point
    top = 92 + 22 * len(fitted) + 18
    sk = Sketch(490, top + 326)
    sk.panel(8, 8, 474, top + 310, title, "one point per seed, a line fitted to each series")
    for k, (style, label, _, _, fit) in enumerate(fitted):
        legend_row(sk, 22, 92 + 22 * k, [(style, f"{label}, slope {fit.slope:.2f}")])
    chart = Chart(sk, (72, top, 372, 246), log_limits(xs), log_limits(ys), xlog=True, ylog=True)
    chart.grid(decade_ticks(*chart.xlim), decade_ticks(*chart.ylim))
    for style, _, x, y, fit in fitted:
        chart.marks(x, y, style, r=3.6, sw=1.1)
    for style, _, x, y, fit in fitted:
        icept = next(iter(fit.intercepts.values()))
        ends = np.array([x.min(), x.max()])
        chart.path(ends, 10.0 ** (icept + fit.slope * np.log10(ends)), style, sw=2.4)
    chart.axes("nonzeros of $A$, nnz", ylabel)
    save(sk, out_dir, name, written)


def fig_vis_scaling(results, out_dir, written):
    series = []
    for model in MODELS:
        rows = patch_scaling_rows(results, model)
        series.append((MODEL_STYLE[model], LABEL[model], column(rows, "nnz"),
                       column(rows, "visibility_ms")))
    scaling_figure("fig_vis_scaling", "(a) Visibility", "visibility time (ms)", series,
                   out_dir, written)


def fig_greedy_scaling(results, out_dir, written):
    series = []
    for variant in GREEDY_VARIANTS:
        rows = []
        for model in MODELS:
            rows += patch_scaling_greedy(results, model, variant)
        series.append((GREEDY_STYLE[variant], GREEDY_LABEL[variant], column(rows, "nnz"),
                       column(rows, "ms")))
    scaling_figure("fig_greedy_scaling", "(b) Greedy", "greedy time (ms)", series,
                   out_dir, written)


def time_text(ms):
    return f"{ms / 1000.0:.2g} s" if ms >= 1000.0 else f"{ms:.2g} ms"


def fig_tour_scaling(results, out_dir, written):
    rows = []
    for model in MODELS:
        rows += tour_rows(results, model)
    if not rows:
        return
    k = column(rows, "k")
    lines = []
    for label, key, style in TOUR_SERIES:
        y = column(rows, key)
        sizes = sorted(set(k[positive(k, y)]))
        if sizes:
            lines.append((label, style, sizes,
                          [float(np.median(y[(k == s) & np.isfinite(y)])) for s in sizes]))
    if not lines:
        return
    sizes = sorted({s for _, _, xs, _ in lines for s in xs})
    values = [v for _, _, _, ys in lines for v in ys] + [DFJ_LIMIT_MS]
    seeds = len(set(column(rows, "seed")))
    sk = Sketch(620, 450)
    sk.panel(8, 8, 604, 434, "Tour solvers",
             f"median time over {seeds} seeds and the three models")
    legend_row(sk, 22, 92, [(style, label) for label, style, _, _ in lines])
    chart = Chart(sk, (80, 146, 488, 222), (sizes[0] / 1.25, sizes[-1] * 1.25),
                  log_limits(values, 0.25), xlog=True, ylog=True)
    chart.grid(sizes, decade_ticks(*chart.ylim), xlabels=[f"{s:g}" for s in sizes])
    limit = chart.ypx(DFJ_LIMIT_MS)
    sk.line([(chart.x0, limit), (chart.x0 + chart.w, limit)], stroke=GREY_LINE, sw=1.4,
            dash="dotted")
    sk.text(chart.x0 + chart.w, limit - 7, "time limit of DFJ, 60 s", size=SIZE_SMALL,
            color=GREY_DARK, ha="right")
    for label, style, xs, ys in lines:
        chart.path(xs, ys, style)
        chart.marks(xs, ys, style)

    # Write the time at the largest size beside each line, pushed apart where lines meet
    ends = sorted((chart.ypx(ys[-1]), chart.xpx(xs[-1]), ys[-1]) for _, _, xs, ys in lines)
    lowest = {}
    for y, x, ms in ends:
        lowest[x] = max(y, lowest.get(x, -math.inf) + SIZE_SMALL)
        sk.text_mid(x + 11, lowest[x], time_text(ms), size=SIZE_SMALL, color=GREY_DARK, ha="left")
    chart.axes("tour nodes $k$", "time (ms)")
    save(sk, out_dir, "fig_tour_scaling", written)


def fig_two_phase(results, out_dir, written):
    data = {m: runs(results, m, TWO_PHASE_TAG) for m in MODELS}
    if not any(data.values()):
        return
    stats_of = {}
    for model in MODELS:
        quart = [quartiles(column([r for r in data[model] if value(r, "lambda") == lam],
                                  "ratio_two_phase")) for lam in LAMBDAS]
        if all(q is not None for q in quart):
            stats_of[model] = np.array(quart)
    if not stats_of:
        return
    values = np.concatenate([q.ravel() for q in stats_of.values()] + [np.array([1.0])])
    ylim = (1.0 - 0.06 * (values.max() - 1.0), values.max() + 0.06 * (values.max() - 1.0))
    count = max(len(set(column(data[m], "seed"))) for m in stats_of)
    sk = Sketch(620, 450)
    sk.panel(8, 8, 604, 434, "Two-phase against the joint optimum",
             f"median and interquartile range over {count} sub-instances")
    legend_row(sk, 22, 92, [(MODEL_STYLE[m], LABEL[m]) for m in stats_of])
    chart = Chart(sk, (80, 146, 488, 222), (-0.5, len(LAMBDAS) - 0.5), ylim)
    ticks = nice_ticks(*ylim, count=5)
    chart.grid(range(len(LAMBDAS)), ticks, xlabels=[f"{lam:g}" for lam in LAMBDAS],
               ylabels=[f"{v:.2f}" for v in ticks], xgrid=False)
    offsets = {m: 12.0 * (k - (len(stats_of) - 1) / 2) for k, m in enumerate(stats_of)}
    for model, quart in stats_of.items():
        style, dx = MODEL_STYLE[model], offsets[model]
        mids = [chart.px(i, quart[i, 1]) + np.array([dx, 0.0]) for i in range(len(LAMBDAS))]
        sk.line(mids, stroke=style.color, sw=2.0)
        for i in range(len(LAMBDAS)):
            x = chart.xpx(i) + dx
            lo, hi = chart.ypx(quart[i, 0]), chart.ypx(quart[i, 2])
            sk.line([(x, lo), (x, hi)], stroke=style.color, sw=1.2)
            for y in (lo, hi):
                sk.line([(x - 3.5, y), (x + 3.5, y)], stroke=style.color, sw=1.2)
    for model, quart in stats_of.items():
        chart.marks(range(len(LAMBDAS)), quart[:, 1], MODEL_STYLE[model], dx=offsets[model])
    chart.axes(r"weight per viewpoint $\lambda$ (m)", r"$J_2 / J^{\star}$")
    save(sk, out_dir, "fig_two_phase", written)


# =========================================================================
#   Coverage map, the plan of the first seed drawn over the fine cells
#
#   - Reads the cloud of the model, the coverage flag of every fine cell
#     and the flown path that the coverage_map group saves
#   - Projects the cells orthographically with a depth buffer, shades the
#     covered ones in blue and the uncovered ones in dark grey
#   - Draws the flown path over the surface, faint where the surface hides
#     it, and below it every uncovered cell seen through the model
# =========================================================================
COVERAGE_MAP_TAG = "coverage_map"
COVERAGE_VIEW = {"pipe": (35.0, 25.0), "christ": (20.0, 10.0), "mbs": (300.0, 25.0)}
COVERAGE_SUPERSAMPLE = 3
COVERED_SHADES = ("#4dabf7", "#e7f5ff")
UNCOVERED_SHADES = ("#212529", "#868e96")
SILHOUETTE = "#dee2e6"
DEPTH_SLACK = 0.3


def read_cloud(path):
    # Read the positions and normals of a binary PCD file
    with open(path, "rb") as f:
        head = {}
        while True:
            key, _, rest = f.readline().decode("ascii").strip().partition(" ")
            head[key] = rest.split()
            if key == "DATA":
                break
        kind = {"F": "f", "I": "i", "U": "u"}
        dtype = np.dtype([(name, f"<{kind[t]}{size}") for name, size, t in
                          zip(head["FIELDS"], head["SIZE"], head["TYPE"])])
        data = np.fromfile(f, dtype=dtype, count=int(head["POINTS"][0]))
    pos = np.stack([data["x"], data["y"], data["z"]], 1).astype(float)
    nrm = np.stack([data["normal_x"], data["normal_y"], data["normal_z"]], 1).astype(float)
    return pos, nrm


def config_value(model, key):
    # Read one scalar of the model config, the YAML holds one key per line
    text = (PKG_DIR / "config" / f"{model}.yaml").read_text()
    found = re.search(rf"^\s*{key}:\s*(\S+)", text, re.M)
    return found.group(1) if found else None


def coverage_map(results, model):
    # Load the cells, their flags and the flown path, or None when a file is missing
    cells = results / model / f"{COVERAGE_MAP_TAG}_cells.csv"
    plan = results / model / f"{COVERAGE_MAP_TAG}_plan.csv"
    cloud = PKG_DIR / config_value(model, "cloud")
    if not (cells.exists() and plan.exists() and cloud.exists()):
        return None
    pos, nrm = read_cloud(cloud)
    covered = np.loadtxt(cells, skiprows=1).astype(bool)
    rows = read_csv(plan)
    path = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in rows])
    kinds = [r["kind"] for r in rows]
    if covered.size != len(pos):
        return None
    voxel = float(config_value(model, "voxel_size"))
    return pos, nrm, covered, path, kinds, voxel


def view_axes(azimuth, elevation):
    # Return the screen right, screen up and the direction towards the viewer
    a, e = math.radians(azimuth), math.radians(elevation)
    eye = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    right = np.array([-math.sin(a), math.cos(a), 0.0])
    return right, np.cross(eye, right), eye


def fit_view(points, axes, width, height):
    # Fit the points into the raster and return the projection to pixels and depth
    right, up, eye = axes
    sx, sy = points @ right, points @ up
    scale = min((width - 6) / np.ptp(sx), (height - 6) / np.ptp(sy))
    cx, cy = 0.5 * (sx.min() + sx.max()), 0.5 * (sy.min() + sy.max())

    def project(p):
        return ((p @ right - cx) * scale + 0.5 * width, 0.5 * height - (p @ up - cy) * scale,
                -(p @ eye))
    return project, scale


def splat(u, v, width, height, size):
    # Spread every cell over a square of pixels, return the pixel and the cell of each sample
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    pix, idx = [], []
    for du in range(size):
        for dv in range(size):
            x, y = iu + du - size // 2, iv + dv - size // 2
            ok = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            pix.append(y[ok] * width + x[ok])
            idx.append(np.nonzero(ok)[0])
    return np.concatenate(pix), np.concatenate(idx)


def shade(dark, bright, t):
    return np.array(mcolors.to_rgb(dark)) + np.outer(
        t, np.array(mcolors.to_rgb(bright)) - np.array(mcolors.to_rgb(dark)))


def render_surface(data, axes, width, height):
    # Keep the nearest cell of every pixel and shade it by the angle to a fixed light
    pos, nrm, covered, path, _, voxel = data
    project, scale = fit_view(np.vstack([pos, path]), axes, width, height)
    u, v, depth = project(pos)
    pix, idx = splat(u, v, width, height, max(1, math.ceil(1.2 * voxel * scale)))
    order = np.lexsort((depth[idx], pix))
    first = np.ones(order.size, bool)
    first[1:] = pix[order][1:] != pix[order][:-1]
    pix, idx = pix[order][first], idx[order][first]
    zbuf = np.full(width * height, np.inf)
    zbuf[pix] = depth[idx]

    right, up, eye = axes
    light = -0.35 * right + 0.55 * up + 0.75 * eye
    lit = 0.25 + 0.75 * np.abs(nrm[idx] @ (light / np.linalg.norm(light)))
    img = np.zeros((width * height, 4))
    on = covered[idx]
    img[pix[on], :3] = shade(*COVERED_SHADES, lit[on])
    img[pix[~on], :3] = shade(*UNCOVERED_SHADES, lit[~on])
    img[pix, 3] = 1.0
    return img.reshape(height, width, 4), zbuf.reshape(height, width), project


def render_xray(data, axes, width, height):
    # Draw the outline of the model flat and darken it by the uncovered cells behind each pixel
    pos, _, covered, _, _, voxel = data
    project, scale = fit_view(pos, axes, width, height)
    u, v, _ = project(pos)
    size = max(1, math.ceil(1.2 * voxel * scale))
    pix, _ = splat(u, v, width, height, size)
    hole, _ = splat(u[~covered], v[~covered], width, height, size)
    count = np.bincount(hole, minlength=width * height) / (size * size)
    img = np.zeros((width * height, 4))
    img[pix, :3] = shade(SILHOUETTE, UNCOVERED_SHADES[0], 1.0 - np.exp(-count[pix] / 1.5))
    img[pix, 3] = 1.0
    return img.reshape(height, width, 4)


def draw_flown_path(sk, data, project, zbuf, box):
    # Sample each leg at about one raster pixel and test the samples against the depth buffer
    _, _, _, path, kinds, _ = data
    x0, y0, ss = box[0], box[1], COVERAGE_SUPERSAMPLE
    height, width = zbuf.shape
    shown, hidden = [], []
    for a, b in zip(path[:-1], path[1:]):
        (au, av, ad), (bu, bv, bd) = project(a), project(b)
        t = np.linspace(0.0, 1.0, max(2, int(math.hypot(bu - au, bv - av))))
        u, v, d = au + (bu - au) * t, av + (bv - av) * t, ad + (bd - ad) * t
        iu = np.clip(u.astype(int), 0, width - 1)
        iv = np.clip(v.astype(int), 0, height - 1)
        seen = d <= zbuf[iv, iu] + DEPTH_SLACK
        pts = np.column_stack([x0 + u / ss, y0 + v / ss])
        for q in range(len(t) - 1):
            (shown if seen[q] and seen[q + 1] else hidden).append(pts[q:q + 2])
    for segments, alpha, sw in ((hidden, 0.18, 0.6), (shown, 0.85, 0.75)):
        sk.ax.add_collection(LineCollection(segments, colors=[mcolors.to_rgba(INK, alpha)],
                                            linewidths=sw, zorder=sk._z()))
    for p, kind in zip(path, kinds):
        if kind == "viewpoint":
            u, v, d = project(p)
            seen = d <= zbuf[min(max(int(v), 0), height - 1), min(max(int(u), 0), width - 1)]
            sk.circle(x0 + u / ss, y0 + v / ss, 1.6, stroke=None,
                      fill=mcolors.to_hex(mcolors.to_rgba(CYAN_STRONG, 1.0 if seen else 0.3),
                                          keep_alpha=True))


def place_image(sk, img, box):
    x0, y0, w, h = box
    sk.ax.imshow(img, extent=(x0, x0 + w, y0 + h, y0), interpolation="none", zorder=sk._z())


def fig_coverage_map(results, out_dir, written):
    maps = {model: coverage_map(results, model) for model in MODELS}
    if any(data is None for data in maps.values()):
        return
    sk = Sketch(1000, 640)
    ss = COVERAGE_SUPERSAMPLE
    for c, model in enumerate(MODELS):
        data = maps[model]
        left = 15 + 330 * c
        views = sum(k == "viewpoint" for k in data[4])
        sk.panel(left, 8, 310, 590, f"({'abc'[c]}) {LABEL[model]}",
                 f"{100 * data[2].mean():.1f} % covered, {views} viewpoints")
        axes = view_axes(*COVERAGE_VIEW[model])
        top = (left + 8, 72, 294, 270)
        img, zbuf, project = render_surface(data, axes, top[2] * ss, top[3] * ss)
        place_image(sk, img, top)
        draw_flown_path(sk, data, project, zbuf, top)
        sk.text(left + 28, 372, "uncovered cells seen through the model", size=SIZE_SMALL,
                color=GREY_DARK)
        bottom = (left + 8, 382, 294, 208)
        place_image(sk, render_xray(data, axes, bottom[2] * ss, bottom[3] * ss), bottom)

    # Centre one legend row under the panels, only the path glyph has a stroke
    items = [(Style(COVERED_SHADES[0], BLUE_MID, "square", None), "covered cell", False),
             (Style(UNCOVERED_SHADES[0], GREY_DARK, "square", None), "uncovered cell",
              False),
             (Style(INK, None, None, None), "flown path", True),
             (Style(CYAN_STRONG, CYAN_STRONG, "circle", None), "viewpoint", False)]
    x = 500 - 0.5 * (sum(56 + sk.text_width(label, SIZE_NOTE) for _, label, _ in items) - 22)
    for style, label, line in items:
        x = legend_row(sk, x, 622, [(style, label)], line=line)
    save(sk, out_dir, "fig_coverage_map", written)


# =========================================================================
#   Flights of the basic plan and of the joint plan with MINCO, the first seed
#   of the enhance group
#
#   - Projects both flown paths over the surface like the coverage map, every
#     viewpoint is marked at its exact position
#   - Plots the speed of both flights over the first minute with a mark at
#     every viewpoint
# =========================================================================
FLIGHT_MODEL = "christ"
FLIGHT_PLANS = ["stop", "joint"]


def enhance_flights(results):
    # Load both flights with the surface they fly around, or None when a file is missing
    table = read_csv(results / FLIGHT_MODEL / f"{ENHANCE_TAG}_flight.csv")
    cloud = PKG_DIR / config_value(FLIGHT_MODEL, "cloud")
    if not table or not cloud.exists():
        return None
    pos, nrm = read_cloud(cloud)
    voxel = float(config_value(FLIGHT_MODEL, "voxel_size"))
    flights = {}
    for variant in FLIGHT_PLANS:
        rows = [r for r in table if r["variant"] == variant]
        path = np.column_stack([column(rows, key) for key in "xyz"])
        kinds = ["viewpoint" if value(r, "photo") == 1.0 else "path" for r in rows]
        flights[variant] = (pos, nrm, np.ones(len(pos), dtype=bool), path, kinds, voxel, rows)
    return flights


def fig_enhance_flight(results, out_dir, written):
    flights = enhance_flights(results)
    if flights is None:
        return
    sk = Sketch(1000, 710)
    ss = COVERAGE_SUPERSAMPLE
    axes = view_axes(*COVERAGE_VIEW[FLIGHT_MODEL])
    for c, variant in enumerate(FLIGHT_PLANS):
        *data, rows = flights[variant]
        left = 8 + 497 * c
        views = sum(kind == "viewpoint" for kind in data[4])
        sk.panel(left, 8, 487, 392, f"({'ab'[c]}) {PLAN_LABEL[variant]}",
                 f"{LABEL[FLIGHT_MODEL]}, {views} viewpoints in {value(rows[-1], 't'):.0f} s")
        box = (left + 12, 72, 463, 318)
        img, zbuf, project = render_surface(data, axes, box[2] * ss, box[3] * ss)
        place_image(sk, img, box)
        draw_flown_path(sk, data, project, zbuf, box)

    # Plot the speed over the same window for both flights
    sk.panel(8, 412, 984, 290, "(c) Speed",
             f"first {SPEED_WINDOW:g} s, a mark at every viewpoint")
    legend_row(sk, 590, 446, [(PLAN_STYLE[v], PLAN_LABEL[v]) for v in FLIGHT_PLANS])
    v_max = float(config_value(FLIGHT_MODEL, "v_max"))
    chart = Chart(sk, (72, 504, 880, 138), (0.0, SPEED_WINDOW), (0.0, 1.1 * v_max))
    chart.grid(range(0, int(SPEED_WINDOW) + 1, 10), nice_ticks(0.0, v_max, count=2), xgrid=False)
    for variant in FLIGHT_PLANS:
        rows = [r for r in flights[variant][-1] if value(r, "t") <= SPEED_WINDOW]
        style = PLAN_STYLE[variant]
        chart.path(column(rows, "t"), column(rows, "speed"), style, sw=1.8)
        views = [r for r in rows if value(r, "photo") == 1.0]
        chart.marks(column(views, "t"), column(views, "speed"), style, r=3.6, sw=1.1)
    chart.axes("time (s)", "speed (m/s)")
    save(sk, out_dir, "fig_enhance_flight", written)


# =========================================================================
#   Entry point
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="Report tables and figures from the benchmarks")
    parser.add_argument("--results", type=Path, default=PKG_DIR / "results")
    parser.add_argument("--tex", type=Path, default=SRC_DIR / "report" / "tables")
    parser.add_argument("--figures", type=Path, default=SRC_DIR / "report" / "figures")
    args = parser.parse_args()

    # Write every table, a cell without its CSV file waits for the benchmark
    written = []
    waiting = []
    makers = [table_instances, table_calibration, table_gap_setcover, table_tour_results,
              table_tour_optimum, table_two_phase, table_posterior, table_turns, table_overlap,
              table_slopes, table_profile, table_ablation_sampling, table_ablation_candidate_ratio,
              table_ablation_greedy, table_ablation_patch_size, table_comparison, note_comparison,
              note_comparison_time, table_sim_camera, table_enhance_comparison,
              note_enhance_comparison]
    for make in makers:
        body = make(args.results)
        write_tex(args.tex, make.__name__, body, written)
        if PENDING in body:
            waiting.append(make.__name__)

    # Draw the figures with the lettering of the report illustrations
    register_font()
    for draw in (fig_vis_scaling, fig_greedy_scaling, fig_tour_scaling, fig_coverage_map,
                 fig_two_phase, fig_enhance_flight):
        before = len(written)
        draw(args.results, args.figures, written)
        if len(written) == before:
            waiting.append(draw.__name__)

    # Print what the text quotes and name the smooth flights that count nowhere
    for quote in enhance_quotes(args.results):
        print(f"[stats] {quote}")
    for path in sorted(args.results.glob(f"*/{ENHANCE_TAG}*_runs.csv")):
        for r in read_csv(path):
            if too_close(r):
                print(f"[stats] left out, too close to the structure: {r['model']} {r['tag']} "
                      f"{r['variant']} seed {r['seed']}, {value(r, 'min_distance'):.2f} m")

    print(f"[stats] wrote {len(written)} files: {', '.join(written)}")
    if waiting:
        print(f"[stats] waiting for the benchmark: {', '.join(waiting)}")


if __name__ == "__main__":
    main()
