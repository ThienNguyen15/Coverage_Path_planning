# =========================================================================
#   crop_rviz.py, cuts the 3D view out of the RViz screenshots
#
#   - Reads the full screenshots figures/<model>_<plan>_rate10.png and
#     writes one figures/rviz_*.jpg for every entry of VIEWS
#   - Keeps only the structure and the flight, without the RViz panels and
#     the speed display, the report states those numbers in its captions
#   - Never changes the screenshots
#
#   Usage:
#      python3 src/report/illustrations/crop_rviz.py
# =========================================================================
from pathlib import Path

from PIL import Image

FIGURE_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_WIDTH = 1500
WIDE = 1.64
TALL = 1.323

# Figure name: screenshot, centre x, centre y and width of the view, aspect ratio
VIEWS = {
    "rviz_pipe_basic": ("pipe_basic", 3221, 1593, 1938, WIDE),
    "rviz_pipe_enhance": ("pipe_enhance", 3149, 1696, 1957, WIDE),
    "rviz_christ_basic": ("christ_basic", 3240, 1696, 1667, WIDE),
    "rviz_christ_enhance": ("christ_enhance", 3260, 1690, 2132, WIDE),
    "rviz_mbs_basic": ("mbs_basic", 3337, 1603, 1938, WIDE),
    "rviz_mbs_enhance": ("mbs_enhance", 3353, 1618, 1996, WIDE),
    "rviz_building1": ("mesh1_enhance", 3275, 1568, 2868, TALL),
    "rviz_building2": ("mesh2_enhance", 2494, 1810, 2577, TALL),
    "rviz_building3": ("mesh3_enhance", 2723, 1810, 2577, TALL),
    "rviz_building1_detail": ("mesh1_enhance", 3101, 1667, 1744, WIDE),
}


def crop(name, source, cx, cy, width, ratio):
    shot = Image.open(FIGURE_DIR / f"{source}_rate10.png").convert("RGB")
    height = width / ratio
    box = [round(v) for v in (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)]
    if box[0] < 0 or box[1] < 0 or box[2] > shot.width or box[3] > shot.height:
        raise ValueError(f"{name}: the view {box} leaves the screenshot {shot.size}")
    view = shot.crop(box).resize((OUT_WIDTH, round(OUT_WIDTH / ratio)), Image.LANCZOS)
    view.save(FIGURE_DIR / f"{name}.jpg", quality=90, subsampling=0, optimize=True)
    print(f"wrote {name}.jpg, {view.width} x {view.height}")


def main():
    for name, view in VIEWS.items():
        crop(name, *view)


if __name__ == "__main__":
    main()
