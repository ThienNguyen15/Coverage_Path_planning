# 3D Coverage Path Planning for UAV Inspection

Course project of Advanced Algorithms, topic 7. The 3D model of a structure is known. The planner chooses viewpoints that see its whole outer surface (set cover) and the order in which a UAV visits them (TSP). The enhanced version decides both in one search and flies a smooth trajectory.

| Branch | Content | Member |
| --- | --- | --- |
| `normalize_model` | Six normalised models, surface model, camera, visibility and viewpoint sampling | Tăng Tuấn Đạt |
| `basic_algo` | Settings, set cover, tour, collision-free paths and the Basic planner | Nguyễn Chánh Tín |
| `enhance_algo_rviz` | Joint search, smooth trajectory with MINCO, RViz viewer, build files and slides | Nguyễn Quang Thiện |
| `benchmark_report` | Benchmarks, unit tests, statistics and the LaTeX report | Nguyễn Khánh Nam |

Every branch starts from `main` and holds its own files, so the four branches merge without a conflict. The code builds when all of them are merged.

How to install, build, run and reproduce every result: [src/coverage_path_planning/README.md](src/coverage_path_planning/README.md).
