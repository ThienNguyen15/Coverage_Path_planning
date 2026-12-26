# 3D Coverage Path Planning for UAV Inspection

Course project of CO5115 Advanced Algorithms, topic 7. The 3D model of a structure is known. The planner chooses viewpoints that see its whole outer surface (set cover) and the order in which a UAV visits them (TSP). The report compares three plans:

| Plan | How viewpoints and order are chosen | How the UAV flies |
| --- | --- | --- |
| Basic | greedy set cover first, then a tour by LKH | stops at every viewpoint |
| Joint, without MINCO | one search for both, its cost is the flight time with stops | stops at every viewpoint |
| Joint, with MINCO (Enhance) | one search for both, its cost is the flight time without stops | takes the photos in flight, on a smooth trajectory |

[Report (PDF)](src/report/CO5115_Advanced_Algorithms_CH01_Topic-7_NOOB.pdf) · [Slides (PDF)](src/Present%20Advanced%20Algorithms.pdf) · [All options, output files and experiments of the planner](src/coverage_path_planning/README.md)

## Quick start

On Ubuntu 24.04, with an internet connection:

```bash
sudo apt update && sudo apt install -y git
git clone https://github.com/ThienNguyen15/Coverage_Path_planning.git ~/Coverage_Path_Planning
cd ~/Coverage_Path_Planning && bash quick_start.sh
```

`quick_start.sh` goes from the fresh clone to the first flight:

1. It installs ROS 2 Jazzy and the C++ libraries with `apt`. Only this step uses `sudo`.
2. It fetches FC-Planner at the commit of the report, builds the solvers HiGHS and LKH, and fetches the headers of GCOPTER.
3. It creates the Python environment `~/.venvs/coverage` from `requirements.txt`.
4. It builds the planner and runs the unit tests.
5. It plans the model Christ with seed 1 and prints the result next to the numbers of the report.
6. It flies that plan in RViz. Press Ctrl+C in the terminal to stop.

The first run downloads a bit more than 1 GB and takes about 7 GB of disk space, most of both for ROS 2. On a fresh Ubuntu 24.04 with 8 cores and 8 GB of memory it took 6 minutes. The script can be started again at any time: it skips what is already there. `RVIZ=false bash quick_start.sh` stops after step 5.

Before RViz opens, the output ends like this:

```
Summary: 80 tests, 0 errors, 0 failures, 0 skipped
...
Christ, seed 1                viewpoints  path (m) flight (s) coverage (%)
Basic                                 89     441.1      396.8        97.7
  expected                            89     441.1      396.8        97.7
Joint, with MINCO (Enhance)          104     384.4      213.1        99.1
  expected                           104     384.4      213.1        99.1
```

The 80 tests are 71 test cases and the 9 programs that hold them.

## See other plans in RViz

```bash
cd ~/Coverage_Path_Planning
source install/setup.bash
ros2 launch coverage_path_planning coverage_viz.launch.py model:=christ enhance:=true rate:=5.0
```

| Argument | Values |
| --- | --- |
| `model` | `christ`, `mbs`, `pipe`, or the simulation buildings `mesh1`, `mesh2`, `mesh3` |
| `enhance` | `false` flies Basic, `true` flies Joint, with MINCO (Enhance) |
| `rate` | playback speed, 1.0 is real time |
| `seed`, `set_cover`, `tour` | the seed, `greedy` or `ilp`, `lkh` or `nn_2opt` |

The viewer computes the plan with the settings of the benchmark, so the numbers on the screen are the numbers of the same seed in the benchmark.

## Reproduce every result of the report

Three commands lead from the build to the PDF of the report:

```bash
cd ~/Coverage_Path_Planning

# 1. Run every benchmark, one at a time and with at most 8 GB of memory
systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 -p OOMPolicy=continue \
    bash src/coverage_path_planning/scripts/run_benchmarks.sh > run_benchmarks.log 2>&1

# 2. Turn the CSV files into the tables and figures of the report
~/.venvs/coverage/bin/python3 src/coverage_path_planning/scripts/bench_stats.py

# 3. Build the PDF of the report
sudo apt install -y texlive-luatex texlive-latex-extra texlive-science \
    texlive-fonts-recommended latexmk
bash src/report/compile_report_latex.sh
```

The benchmarks take about 4 hours 25 minutes on the machine of the report (Intel Core i7-14700HX). The last line of `run_benchmarks.log` counts the failures, it should read `done, 0 failed`. The CSV files are written to `src/coverage_path_planning/results/`.

`bench_stats.py` replaces the tables and figures in `src/report/`, so run it after all benchmarks are done. To try the whole chain in about 3 minutes, run two experiments on one model with two seeds and write everything to another folder. Cells of the tables that need the other experiments stay empty:

```bash
OUT="$PWD/build/short_run"
MODELS=christ ONLY="main enhance" RUNS_MAIN=2 RUNS_ENHANCE=2 OUT="$OUT" \
    bash src/coverage_path_planning/scripts/run_benchmarks.sh
~/.venvs/coverage/bin/python3 src/coverage_path_planning/scripts/bench_stats.py \
    --results "$OUT" --tex "$OUT/tables" --figures "$OUT/figures"
```

The [README of the planner](src/coverage_path_planning/README.md#every-experiment-of-the-report) lists the experiments and how to run only some of them.

## The steps of quick_start.sh by hand

Clone the repository as in the quick start, then run:

```bash
# ROS 2 Jazzy package repository, as in the ROS 2 installation guide
sudo apt update && sudo apt install -y curl git
URL=https://github.com/ros-infrastructure/ros-apt-source/releases
VERSION=$(basename "$(curl -fsSL -o /dev/null -w '%{url_effective}' $URL/latest)")
curl -fsSL -o /tmp/ros2-apt-source.deb $URL/download/$VERSION/ros2-apt-source_$VERSION.noble_all.deb
sudo dpkg -i /tmp/ros2-apt-source.deb

# ROS 2, build tools and libraries
sudo apt update && sudo apt install -y build-essential cmake python3-venv \
    python3-colcon-common-extensions libpcl-dev libeigen3-dev libyaml-cpp-dev \
    libopenmpi-dev ros-jazzy-desktop

# FC-Planner at the commit of the report: LKH and the data of the three benchmark models
cd ~/Coverage_Path_Planning
git clone https://github.com/HKUST-Aerial-Robotics/FC-Planner.git src/_fc-planner_
git -C src/_fc-planner_ checkout 880c202ab3e4d472964bdc68405c45754b7ee5be

# HiGHS, LKH and the GCOPTER headers, then the Python environment
bash src/coverage_path_planning/scripts/install_deps.sh
python3 -m venv ~/.venvs/coverage
~/.venvs/coverage/bin/pip install -r requirements.txt

# Build and unit tests
source /opt/ros/jazzy/setup.bash
colcon build --packages-select coverage_path_planning --cmake-args -Wno-dev
colcon test --packages-select coverage_path_planning
colcon test-result --test-result-base build/coverage_path_planning --verbose

# One plan of the benchmark
build/coverage_path_planning/coverage_bench --config config/christ.yaml --runs 1 \
    --tag quick_start --no-ilp --no-lp --enhance --out "$PWD/build/quick_start"
```

## Repository

| Path | Content |
| --- | --- |
| `quick_start.sh`, `requirements.txt` | setup with one command, and the Python packages with their versions |
| `src/coverage_path_planning/` | the planner: C++ library, benchmark, RViz viewer, unit tests, one config file per model, and the scripts for the experiments, tables and figures |
| `src/report/` | LaTeX source of the report with its generated tables and figures, and the PDF |
| `src/Present Advanced Algorithms.pdf` | the slides |
| `src/building1.glb` to `building3.glb` | original meshes of the three simulation buildings |
| `src/scan_voxel_model/` | a separate ROS 2 package that builds a voxel model from LiDAR scans, the planner does not need it |

## Reproducibility

- Every experiment uses fixed seeds, written in `run_benchmarks.sh`. The same seed gives the same plan in every run, with any number of threads.
- Only two things change between runs: times, and results that a solver reaches at its time limit. The CSV files mark these results.
- FC-Planner, HiGHS, GCOPTER and the Python packages are fixed to the versions of the report.

## Third-party code and data

| Component | Source | Use |
| --- | --- | --- |
| LKH | copy in [FC-Planner](https://github.com/HKUST-Aerial-Robotics/FC-Planner), commit `880c202` | tour solver, built without changes and called as a separate program |
| HiGHS 1.16.1 | [ERGO-Code/HiGHS](https://github.com/ERGO-Code/HiGHS), MIT | solver for ILP, LP and DFJ |
| GCOPTER | [ZJU-FAST-Lab/GCOPTER](https://github.com/ZJU-FAST-Lab/GCOPTER), commit `e0444f6`, MIT | four headers without changes: MINCO spline, polynomial pieces, root finder and L-BFGS |
| Eigen, PCL, yaml-cpp, GoogleTest, ROS 2 | Ubuntu and ROS 2 packages | libraries |
| Pipe, Christ, MBS | data of FC-Planner, GPL-3.0 | benchmark models, and the clouds for the coverage as FC-Planner scores it |
| Simulation buildings | Sketchfab: [Sea Keep "Lonely Watcher"](https://sketchfab.com/3d-models/sea-keep-lonely-watcher-09a15a0c14cb4accaf060a92bc70413d) by Artjoms Horosilovs, CC BY-NC-SA 4.0; [school building](https://sketchfab.com/3d-models/school-building-d34ac09a3ca544df999485c4b311abcc) by swjeta, CC BY 4.0; [PETRONAS TWIN TOWER](https://sketchfab.com/3d-models/petronas-twin-tower-97423ef101ac40d38604e94f72863d00) by Nurfaamk Cyform, CC BY 4.0 | models with a rigid camera |
| UAV body in RViz | X500 V2 CAD of Holybro, OAK-D Lite mesh of [PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models), Livox Mid-360 mesh | drawing only |
| `src/scan_voxel_model/` | based on FAST-LIO2 and ikd-Tree, GPL-2.0 | separate package |

The team wrote everything else: viewpoint sampling, visibility, the three greedy variants, pruning, nearest neighbour, 2-opt, MST, double-tree, Held-Karp, the ILP and DFJ models, the path grid with A*, the flight time models, the joint search, the exact joint solvers, the cost of the trajectory and its checks, the benchmark and the RViz viewer. Appendix C of the report gives the same list with references.

## Team

| Member | Part | Branch |
| --- | --- | --- |
| Nguyễn Quang Thiện (leader) | Joint search, smooth trajectory with MINCO, RViz viewer, build files and slides | `enhance_algo_rviz` |
| Tăng Tuấn Đạt | Six normalised models, surface model, camera, visibility and viewpoint sampling | `normalize_model` |
| Nguyễn Chánh Tín | Settings, set cover, tour, collision-free paths and the Basic planner | `basic_algo` |
| Nguyễn Khánh Nam | Benchmarks, unit tests, statistics and the LaTeX report | `benchmark_report` |

The four branches are merged into `main` with the commits of every member.
