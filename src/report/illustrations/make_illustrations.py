# =========================================================================
#   make_illustrations.py, Excalidraw style figures of the theory chapters
#
#   - Draws every illustration of the report as a PDF file into this
#     folder, with the clean architect strokes, rounded boxes, triangle
#     arrowheads and Excalifont lettering of an Excalidraw export
#   - Uses only the blue, cyan and grey families of the roadmap figure,
#     math labels are set in Computer Modern like the report text
#   - Computes every geometric fact a figure shows, coverage, DDA cells,
#     greedy and bucket queue states, A* paths, tours, flight times and
#     trajectories, so a figure cannot contradict the algorithm it
#     illustrates
#   - Excalifont is the SIL OFL 1.1 font of Excalidraw, its Latin, Greek
#     and mark subsets merged into fonts/Excalifont-Regular.ttf
#
#   Usage:
#      python3 src/report/illustrations/make_illustrations.py
#      python3 src/report/illustrations/make_illustrations.py --only two_phase
# =========================================================================
import argparse

import figures_intro
import figures_model
import figures_design
import figures_enhance
from sketch import register_font

FIGURES = {**figures_intro.FIGURES, **figures_model.FIGURES, **figures_design.FIGURES,
           **figures_enhance.FIGURES}


def main():
    parser = argparse.ArgumentParser(description="Draw the report illustrations")
    parser.add_argument("--only", nargs="*", default=None, help="figure names to draw")
    parser.add_argument("--preview", default=None, help="folder for PNG previews")
    args = parser.parse_args()
    register_font()
    for name in args.only or list(FIGURES):
        sketch = FIGURES[name](args.preview)
        path = sketch.save(f"fig_{name}", args.preview)
        print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
