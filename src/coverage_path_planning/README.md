# coverage_path_planning

A two-phase coverage path planner for UAV structural inspection, called pipeline G in the report. It covers the outside of a structure: no surface inside it is a target, and the UAV never flies inside.

1. Sample candidate viewpoints around a voxelised surface, and keep only those the UAV can reach from the takeoff point.
2. Build the sparse visibility matrix between candidates and surface patches.
3. Choose viewpoints by set cover, using greedy or ILP.
4. Build the Euclidean distance matrix between the chosen viewpoints.
5. Order the viewpoints with a TSP solver, NN + 2-opt or LKH, then replace every blocked tour edge with an A* path on a coarse free-space grid.
6. Evaluate the plan: coverage with an incidence limit of 60°, coverage the way FC-Planner scores it, path length, flight time, number of turns and overlap.

The extension starts from this result, called Basic in the report, and optimises the viewpoints and their order together. It is a separate option, so the plan above stays the same with or without it:

1. A joint search changes the viewpoints and their order together. Its cost is the flight time, with every change of direction and every turn of the camera inside, plus a price for surface that stays unseen. The search only visits full covers and keeps the best one.
2. MINCO fits a minimum jerk trajectory through the chosen viewpoints. The UAV takes its photos in flight and stops only at the start and at the end. The trajectory keeps the limits on speed, acceleration, camera rate and distance to the surface.

The report compares two plans of the extension with Basic:

- **Joint, without MINCO**: only step 1, with a stop at every viewpoint in the cost and in flight.
- **Joint, with MINCO (Enhance)**: both steps, with photos in flight. A viewpoint then costs its change of direction instead of a stop.

The package has three parts:

- a headless benchmark, `coverage_bench`, which produces every number in the report;
- an RViz viewer, `coverage_viz_node`, which flies one plan of the benchmark, for display only;
- scripts that run all experiments and turn the CSV files into LaTeX tables and PDF figures.

## Layout

| Path | Content |
| --- | --- |
| `config/` | One YAML file per model. `christ`, `mbs` and `pipe` are the FC-Planner scenes with a gimbal camera. `mesh1` to `mesh3` are the Gazebo buildings with a rigid camera at a fixed pitch of −15° (4-DOF viewpoints). |
| `fc_planner_models/<model>/` | Normalised mesh and clouds of the FC-Planner scenes, clouds at 0.1 m (used) and 0.2 m |
| `point_clouds_models/` | Normalisation scripts for every model, and the clouds of the simulation buildings |
| `include/`, `src/` | The planner library `coverage_core`, plus `coverage_bench`, `coverage_viz_node` and the RViz speed panel `flight_hud_display` |
| `test/` | GoogleTest unit tests |
| `scripts/` | `install_deps.sh`, `run_benchmarks.sh`, `bench_stats.py` |
| `launch/`, `rviz/`, `meshes/` | The RViz display, with the X500 V2 body of the simulation |
| `results/<model>/` | Benchmark output, created on the first run |

Relative paths in the YAML files start at this package folder. The point cloud FC-Planner scores itself on is read from `../_fc-planner_`, the FC-Planner checkout next to this package.

## Dependencies

- Ubuntu 24.04, ROS 2 Jazzy: `rclcpp`, `tf2_ros`, `std_msgs`, `sensor_msgs`, `geometry_msgs`, `visualization_msgs`, `pluginlib`, `ament_cmake_gtest`, and RViz 2 with its libraries `rviz_common`, `rviz_rendering` and `rviz_ogre_vendor`. All of them come with `ros-jazzy-desktop`.
- apt packages below. OpenMP comes with GCC.
- FC-Planner in `src/_fc-planner_`. It supplies the LKH source, the meshes of the three benchmark models, and the clouds that FC-Planner scores itself on. The results use commit `880c202` of 2026-06-16.
- HiGHS v1.16.1, for the ILP, the LP bound and DFJ, and LKH, the Helsgaun heuristic. Both are built into `third_party/` by `scripts/install_deps.sh`. LKH is built from the copy that ships with FC-Planner, so clone FC-Planner first.
- Four headers of GCOPTER (MIT licence), for the trajectory of the extension: the MINCO spline, its polynomial pieces and the L-BFGS solver. `scripts/install_deps.sh` fetches them at commit `e0444f6` of 2023-06-06 into `third_party/gcopter/`.
- Python 3 with `numpy`, `scipy`, `matplotlib` and `pillow` for `bench_stats.py`, and `open3d` for the normalisation scripts.

```bash
git clone https://github.com/ThienNguyen15/Coverage_Path_planning.git ~/Coverage_Path_Planning
cd ~/Coverage_Path_Planning                                    # workspace root
sudo apt install libpcl-dev libeigen3-dev libyaml-cpp-dev libopenmpi-dev python3-venv
git clone https://github.com/HKUST-Aerial-Robotics/FC-Planner.git src/_fc-planner_
git -C src/_fc-planner_ checkout 880c202ab3e4d472964bdc68405c45754b7ee5be
python3 -m venv --system-site-packages ~/.venvs/coverage
~/.venvs/coverage/bin/pip install numpy scipy matplotlib pillow open3d
```

## Build and test

```bash
cd ~/Coverage_Path_Planning
source /opt/ros/jazzy/setup.bash
bash src/coverage_path_planning/scripts/install_deps.sh        # once
colcon build --packages-select coverage_path_planning          # Release by default
source install/setup.bash
colcon test --packages-select coverage_path_planning
colcon test-result --verbose
```

The unit tests check the following:

- the camera model and the DDA occlusion test;
- the four visibility conditions on a wall, and the visibility matrix against single pair tests;
- the overlap counts against a brute force over every cell and viewpoint;
- the rigid camera seeding a floor;
- the free components of the path grid: the inside of a closed box is out of reach, both sampling strategies stay outside it, and every tour edge has a path;
- the flight time and the turn counts of a known tour;
- the played flight: it takes the flight time of the plan, stops at every viewpoint, and keeps the path, the speed limit and the acceleration limit;
- the camera of the viewer: it shows the whole model first, keeps the UAV in view at any playback rate, stays in front of walls and never jumps;
- the greedy bound on its tight instance, and that lazy greedy repeats naive greedy;
- the pruning step;
- Held-Karp against brute force, DFJ and LKH against Held-Karp;
- the two-phase counterexample of the report, and that minimal covers are enough for the joint optimum;
- the leg cost of the joint search: a corner costs between nothing and one stop, a tour takes the same time in both directions, and with a stop at every photo the cost is the joint objective of the report;
- the exact joint tour against brute force, and an instance where a viewpoint nobody needs saves time;
- the joint search: every plan is a cover, never costs more than the start plan, repeats with the same seed and reaches the optimum of small instances;
- the trajectory: the gradient of its cost against differences, the limits on speed, acceleration, camera rate and distance, and every viewpoint met on the way;
- the joint plan with MINCO on a closed box: a cover, faster than the plan with stops, detours around the box and close edges, and the same flight in the viewer.

## Model normalisation

The normalised clouds are already in `fc_planner_models/`, so this step is only needed to repeat the checks of the report. Scripts 1 and 4 write files again, scripts 2 and 5 print the checks. Git keeps only the 0.1 m `.pcd` clouds, the ones the planner reads. The normalised meshes, the `.ply` copies and the 0.2 m clouds come from scripts 1 and 4.

Pipe is hollow and a piece of its wall is missing in the mesh of FC-Planner, so its inside can be seen from the outside. Two settings keep it out of the task, as FC-Planner does: script 4 leaves out the cells that face the inside, and `path_clearance: 2.0` in `config/pipe.yaml` closes the hole for the UAV. The narrow gaps between two flanges stay in the target, they are open to the outside.

```bash
cd src/coverage_path_planning/point_clouds_models
PY=~/.venvs/coverage/bin/python3
$PY 1_prepare_target.py      --meshes pipe christ MBS          # visible surface, outward normals
$PY 2_verify_target.py       --meshes pipe christ MBS          # rays from random cameras
$PY 4_make_point_clouds.py   --meshes pipe christ MBS          # 0.1 m and 0.2 m cells
$PY 5_verify_point_clouds.py --meshes pipe christ MBS          # independent surface samples
cd -
```

## Display one plan in RViz

```bash
ros2 launch coverage_path_planning coverage_viz.launch.py model:=christ seed:=1 set_cover:=greedy tour:=lkh
```

The viewer flies a plan of the benchmark. It reads the same `config/<model>.yaml`, calls the same library and takes the same seed, so the number of viewpoints, the path length, the flight time and the coverage equal the row of that seed in `results/<model>/main_runs.csv`, or in `sim_camera_runs.csv` for the simulation buildings. No argument changes the parameters of the plan. Only the ILP can differ between runs, because it stops at a time limit.

The same command with `enhance:=true` shows Joint, with MINCO (Enhance), the row `joint` of that seed in `results/<model>/enhance_runs.csv` when the search starts from `greedy` and `lkh`:

```bash
ros2 launch coverage_path_planning coverage_viz.launch.py model:=christ seed:=1 set_cover:=greedy tour:=lkh enhance:=true
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `model` | `christ` | `christ`, `mbs`, `pipe`, `mesh1`, `mesh2`, `mesh3` |
| `seed` | `1` | seed of the candidate sampling |
| `set_cover` | `greedy` | `greedy` or `ilp` |
| `tour` | `lkh` | `lkh` or `nn_2opt` |
| `enhance` | `false` | `false` flies Basic, `true` flies Joint, with MINCO (Enhance), which starts from this plan |
| `rate` | `1.0` | playback rate, 1 is real time |
| `rviz` | `true` | start RViz with `rviz/coverage.rviz` |

The display runs in four steps:

1. The whole model appears. The grid lies on the ground, or below the lowest possible viewpoint when the model has no ground.
2. The planned path is drawn from its start to its end in 5 s.
3. The view moves to the UAV and follows it. The UAV flies the profile of the flight time model: at most `v_max`, with `a_max`, and at rest at every viewpoint. With `enhance:=true` it flies the MINCO trajectory instead and passes the viewpoints without a stop. A viewpoint reached colours the cells it covers first.
4. After the flight the view returns to the whole model, and the cells left uncovered turn red.

The panel in the corner shows the speed, its three components, the speed over the last 20 s, the plan and the progress. The speed is the flight speed of the UAV at any playback rate.

In real time a flight takes about 7 min on Christ, 29 min on MBS and 37 min on Pipe, and with `enhance:=true` about 4, 17 and 23 min. The joint search needs up to 20 s before the display starts. Add `rate:=5.0` to the launch command to play it five times faster. The launch command keeps its terminal until the viewer stops, so change the rate during the flight from a second terminal. A rate of 0 pauses the flight:

```bash
source /opt/ros/jazzy/setup.bash
ros2 param set /coverage_viz_node rate 10.0
```

The arrow on the left border of RViz opens the Displays and Views panels. Double-click the saved view `Free View` there to look around freely, and `Follow UAV` to return.

The node publishes the following topics:

| Topic | Type | Content |
| --- | --- | --- |
| `/coverage/model` | PointCloud2, latched | the fine cells of the model |
| `/coverage/covered` | PointCloud2, keeps all | cells each viewpoint reached covers first |
| `/coverage/uncovered` | PointCloud2, latched | cells the plan leaves uncovered, sent after the flight |
| `/coverage/tour` | MarkerArray, latched, 50 Hz | the planned path from the UAV on, and the viewpoints |
| `/coverage/frustums` | MarkerArray, keeps all | camera frustum of each viewpoint reached |
| `/coverage/uav` | MarkerArray, latched | the UAV body and its rotors |
| `/coverage/flight` | MarkerArray, 50 Hz | the flown path, the view cone and the velocity arrow |
| `/coverage/velocity` | TwistStamped, 50 Hz | velocity of the UAV |
| `/coverage/status` | String, latched | lines of the panel |

It also broadcasts the frames `uav`, `camera` and `view` at 100 Hz, and the fixed frame `ground` under the model. RViz follows `view`.

The covered display keeps a Decay Time of 360000 so the coverage builds up during the flight. The node skips the stages it does not show: the LP bound, the exact TSP, the ILP unless `set_cover:=ilp`, and LKH unless `tour:=lkh`. Timing runs never use RViz.

## Benchmark

```bash
build/coverage_path_planning/coverage_bench --config config/christ.yaml --runs 30 --tag main
build/coverage_path_planning/coverage_bench --help
```

Each flag overrides one field of the YAML config. Seeds run from `--seed0` (default 1) to `--seed0 + --runs − 1`. Output files go to `results/<model>/` and start with the tag.

| File | Written when | One row per |
| --- | --- | --- |
| `<tag>_prepare.csv` | always | invocation: model size, free path grid cells, their connected components and the cells reachable from the start, load and grid times |
| `<tag>_runs.csv` | main runs | seed, cover (`greedy`, `ilp`) and tour (`nn_2opt`, `lkh`) |
| `<tag>_runs.csv` | `--two-phase N` | seed and λ of the two-phase experiment |
| `<tag>_runs.csv` | `--tour-scaling LIST` | seed and tour size |
| `<tag>_runs.csv` | `--enhance` | seed and variant: `stop` is Basic, `smooth` is the tour of Basic flown smoothly, `joint` is Joint, with MINCO (Enhance) |
| `<tag>_runs.csv` | `--enhance-variants` | the same and four more variants: `joint_stop` is Joint, without MINCO, while `reorder`, `joint_stop_reorder` and `joint_no_coverage` leave out one part of the search |
| `<tag>_runs.csv` | `--enhance-gap N` | seed of the joint search against the exact optimum, N viewpoints |
| `<tag>_greedy.csv` | `--greedy-variants` | seed and greedy variant (`naive`, `lazy`, `bucket`) |
| the named file | `--save-plan FILE` | point of the flown path of the first seed, with the camera angles of the viewpoints |
| the named file | `--save-coverage FILE` | fine cell, 1 when the greedy cover of the first seed sees it |
| the named file | `--save-flight FILE` | instant of the first seed for `stop` and `joint`: position, speed, acceleration and camera angles every 0.2 s and at every photo |

The two-phase experiment, the tour scaling and the experiments of the joint plans replace the main runs, so their rows also go to `<tag>_runs.csv`. Main columns of `<tag>_runs.csv` for the main runs:

- instance: `m` patches, `n` candidates, `nnz` of the visibility matrix, `delta` (largest column), `coverable_ratio` (|P*|/m), `seeded_patches`;
- rejected draws: `rejected_clearance`, `rejected_reach` (no flight path from the takeoff point), `rejected_visibility`;
- set cover: `cover_size`, `lp_bound`, `ilp_optimal`, `ilp_gap`;
- tour: `length` under the Euclidean matrix of the solver, `length_euclid`, `length_safe` after the blocked edges are repaired, `mst`, `double_tree`, and `exact_length` when `--exact-tsp` is set;
- path check: `blocked_edges`, and `unresolved_edges`, which stays 0 because every viewpoint is reachable;
- flight time: `flight_time` stops at every viewpoint, with a trapezoidal speed profile on every edge, and `flight_time_lb` is the length over the top speed;
- turns: `heading_turns` along the flown path and `yaw_turns` between consecutive viewpoints, both above `evaluation.turn_angle_deg` = 60°, and `yaw_total_deg`;
- coverage: `coverage` of the fine cells with the incidence limit, and `fc_planner_coverage`, scored the way FC-Planner does on its own cloud, without an incidence limit;
- overlap, with `--overlap`: `overlap`, the share of covered cells that two viewpoints or more see, and `views_per_cell`, the mean over the covered cells;
- timing: `sample_ms`, `visibility_ms`, `cover_ms`, `matrix_ms`, `tour_ms`, `safe_ms` (blocked edge repair), and `compute_ms`, their sum. The Computation Time of the report adds `patch_ms` and `grid_ms` of `<tag>_prepare.csv`;
- memory: `peak_rss_mb`, the peak of the whole process so far. It never drops from one seed to the next, and it includes the ILP when the ILP runs. For the memory of a plan alone, read a run with `--no-lp --no-ilp`, such as the `coverage_map` group.

A cell is empty when its stage did not run.

Main columns of `<tag>_runs.csv` with `--enhance`:

- plan: `cover_size`, `coverage`, `fc_planner_coverage`, and `cover_ok`, checked again outside the search;
- time: `flight_time` of the flown trajectory, or with a stop at every viewpoint for `stop`; `stop_time`, the time of the same order with stops, which the report takes for `joint_stop` together with `stop_length`; `model_time`, the time the search counts, split into `leg_time` and `corner_time`;
- limits read back from the trajectory: `max_speed`, `max_acceleration`, `max_photo_speed`, `max_camera_rate_deg`, `viewpoint_error`, `min_distance`, `closed_samples`, and `detours` around the structure. A flight whose `min_distance` is below `enhance.flight_clearance` counts in no table, and the viewer refuses it;
- work: `moves` and `accepted` of the search, `pieces`, `evaluations`, `rounds` and `stretch` of the trajectory;
- timing: `detail_ms` (visibility of the fine patches), `search_ms`, `trajectory_ms`, and `compute_ms`, the whole plan with the base plan it starts from. The Computation Time of the report adds `patch_ms` and `grid_ms` of `<tag>_prepare.csv` and `fine_patch_ms`, and leaves `trajectory_ms` out for `joint_stop`.

## Every experiment of the report

```bash
systemd-run --user --scope --unit=coverage-bench \
    -p MemoryMax=8G -p MemorySwapMax=0 -p OOMPolicy=continue \
    bash src/coverage_path_planning/scripts/run_benchmarks.sh > run_benchmarks.log 2>&1
```

This one command runs every group below, one benchmark at a time, so timings never share cores. A failed benchmark is logged as `FAILED` and the script moves on, a CSV that cannot be written or a failed LKH call counts as a failure too, and `OOMPolicy=continue` keeps the scope alive when one benchmark runs out of memory. The full set takes about 4 hours 25 minutes on the machine of the report, 1 hour 40 minutes of them for the four `enhance` groups. The log gives the start time of every benchmark and ends with `[run] ... done, N failed`. To stop it: `systemctl --user stop coverage-bench.scope`. Environment variables select a subset:

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODELS` | `christ mbs pipe` | models of every group except `sim_camera` |
| `SIM_MODELS` | `mesh1 mesh2 mesh3` | models of the `sim_camera` group |
| `ONLY` | every group below | groups, in this order |
| `RUNS_<GROUP>` | seeds of the table below | seeds of one group, the group name in capitals, e.g. `RUNS_MAIN` or `RUNS_TWO_PHASE` |
| `OUT` | `results/` of the package | output folder, `machine.txt` included |

A group with one setting writes the tag of its own name. A group with several settings writes one tag `<group>_<setting>` per setting.

| Group | Tags | Seeds | What it tests |
| --- | --- | --- | --- |
| `calib` | `calib_cone_angle_10`, `_30`, `_45` | 1001–1003 | calibration of the sampling cone angle: coverable and seeded ratio, patches seen per viewpoint, number of viewpoints, length and coverage |
| `main` | `main` | 1–30 | the medium instance: greedy or ILP, each followed by NN + 2-opt or LKH, with turns, overlap and the time per stage, and naive greedy, lazy greedy and bucket queue on the same matrix (A3); the comparison with FC-Planner uses its greedy and LKH rows |
| `exact_gap` | `exact_gap` | 1–30 | optimality gap: greedy and the tour heuristics against the optima that the ILP, Held-Karp and DFJ prove on the small instance |
| `two_phase` | `two_phase` | 1–100 | two-phase error: the two-phase solution against the joint optimum |
| `patch_scaling` | `patch_scaling_<edge>m` | 1–3 | empirical complexity: visibility time and greedy time per patch edge |
| `tour_scaling` | `tour_scaling` | 1–5 | empirical complexity: NN, 2-opt, LKH and DFJ times per tour size |
| `ablation` | `ablation_<setting>` | 1–30 | design choices: sampling strategy (A1), sampled viewpoints per patch (A2) and patch edge (A4), paired by seed with `main` |
| `coverage_map` | `coverage_map` | 1 | flown path of the greedy cover and the coverage flag of every fine cell, for the coverage figure; it skips the LP and the ILP, so it also gives the peak memory of a plan alone |
| `sim_camera` | `sim_camera` | 1001–1003 | coverable ratio and coverage with the rigid camera of the simulation buildings |
| `enhance` | `enhance` | 1–30 | both joint plans against Basic of the same seed, and variants with one part left out; it also saves the flights of `stop` and `joint` of the first seed for the flight figure |
| `enhance_gap` | `enhance_gap` | 1–100 | the joint search and two separate phases against the exact optimum on small pieces |
| `enhance_photo_speed` | `enhance_photo_speed_<speed>` | 1–10 | top speed allowed at a photo, in metres per second, the `enhance` group runs the value of the config |
| `enhance_search_moves` | `enhance_search_moves_<moves>` | 1–5 | moves of the joint search, the `enhance` group runs the value of the config |

The groups of the joint plans alone, the results of the other groups stay as they are:

```bash
ONLY="enhance enhance_gap enhance_photo_speed enhance_search_moves" \
    systemd-run --user --scope --unit=coverage-bench \
    -p MemoryMax=8G -p MemorySwapMax=0 -p OOMPolicy=continue \
    bash src/coverage_path_planning/scripts/run_benchmarks.sh > run_enhance.log 2>&1
```

## Tables and figures of the report

```bash
~/.venvs/coverage/bin/python3 src/coverage_path_planning/scripts/bench_stats.py
bash src/report/compile_report_latex.sh   # src/report/CO5115_Advanced_Algorithms_CH01_Topic-7_NOOB.pdf
```

`bench_stats.py` reads `results/` and writes two kinds of output:

- Whole LaTeX tables into `src/report/tables/`. Cells hold the median and the interquartile range over the seeds, with the decimal comma and the thin space groups of the report.
- PDF figures into `src/report/figures/`.

It computes:

- optimality gaps against the ILP optimum, ⌈LP⌉, the DFJ optimum and the MST bound;
- turns and overlap of every plan;
- the time per stage of the main configuration, and the peak memory with and without the ILP;
- the greedy and LKH plan under the published rows of Table I of FC-Planner, as means over the seeds, with the widest 95 % t interval in a note;
- ablations paired by seed with the main run;
- two-phase ratios;
- both joint plans below the same rows of Table I, next to the plan of greedy and LKH, which the report calls Basic;
- log-log slopes that share one slope across models with a separate intercept per model, with a 95 % t interval.

The script prints the numbers of the joint plans that the report quotes in its text: turns, speeds, changes of the flight time and the gap to the exact optimum. It names every flight it leaves out because it comes too close to the structure. A table without input shows a waiting cell, a figure without input keeps its last drawing. With every result in place the script writes 27 files: 18 tables, 6 figures and three numbers for the notes under the two comparison tables. The options `--results`, `--tex` and `--figures` change the folders.

`compile_report_latex.sh` builds the PDF in a temporary folder, copies it to `src/report/`, and removes the LaTeX side files of earlier builds, so the report folder holds only the files of an Overleaf project.

## Reproducibility

- **One random stream.** Each run seeds a single `std::mt19937_64` that the sampler uses in order. The candidate set therefore depends only on the seed and the config, not on the thread count. Visibility, greedy, pruning, NN and 2-opt are deterministic given the candidates.
- **LKH.** It receives the run seed.
- **Joint plans.** The joint search draws from its own generator with the run seed and counts its work in moves, not in seconds, so one seed gives one plan. The fit of the trajectory has no random part.
- **ILP and DFJ under a time limit.** When the limit is reached, the result may vary between runs. The CSV records `ilp_optimal`, `ilp_gap` and `exact_optimal`, so every table states whether the optimum was proved.
- **Seeds.** Benchmarks and ablations use seeds 1 to 30, `two_phase` and `enhance_gap` 1 to 100. The only calibrated parameter, the cone half angle `cone_angle_deg` = 30°, was chosen on seeds 1001 to 1003, outside the benchmark seeds. The `calib` group of `run_benchmarks.sh` reruns it, and the `sim_camera` group gives the rigid camera numbers of the simulation buildings.
- **Timings.** Times depend on the machine. The report lists the machine, the compiler flags (`-O3`, Release) and the thread count (`runtime.threads` = 4).
