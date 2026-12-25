# scan_voxel_model — cách chạy

L1 (FAST-LIO2) + L2 (VoxelHashMap) chạy trong một process. Phát lại một bag thì được voxel model global của bag đó trong `src/scan_voxel_model/models/<bag>/`.

Kỹ thuật, thuật toán của L1 + L2 và các điểm đáng chú ý: `ARCHITECTURE.md`.

Có hai cách chạy, **không chạy cùng lúc** (chung topic):

| | Cách A — Benchmark tự động | Cách B — Chạy tay |
| --- | --- | --- |
| dùng để | đo cả 6 bag (hoặc 1 bag), ra model + report timing | xem RViz, test code trên 1 bag |
| số terminal | 1 | 2 (launch, bag play) |
| `models/` | **xóa sạch** trước khi chạy | ghi vào `models/<dataset_name>/`, không xóa gì |
| report `.md` | có | không |

---

## 0. Build (Cách B, mỗi khi sửa code C++; Cách A tự build)

```bash
cd /home/thien/Coverage_Path_Planning
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --base-paths src/scan_voxel_model --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

- `--base-paths src/scan_voxel_model`: không quét các repo catkin ROS 1 khác trong `src/`.
- Config `.yaml` / `.rviz` được đọc thẳng từ `src/scan_voxel_model/config/`, sửa xong chạy lại là có hiệu lực, không cần build.

---

## 1. Cách A — Benchmark tự động

### 1.1 Lệnh

Chỉ một file, chạy được từ bất kỳ thư mục nào (script tự build, tự source ROS, tự verify model):

```bash
python3 /home/thien/Coverage_Path_Planning/src/scan_voxel_model/benchmark/benchmark.py              # cả 6 bag, ~35 phút
python3 /home/thien/Coverage_Path_Planning/src/scan_voxel_model/benchmark/benchmark.py --only hk1   # 1 bag
python3 /home/thien/Coverage_Path_Planning/src/scan_voxel_model/benchmark/benchmark.py --rviz       # kèm RViz (timing kém sạch hơn)
python3 /home/thien/Coverage_Path_Planning/src/scan_voxel_model/benchmark/benchmark.py --list       # tên các bag
```

### 1.2 Script làm gì, theo thứ tự

1. Dừng ngay nếu còn `scan_voxel_model_node` hoặc `ros2 bag play` cũ đang chạy (xem mục 5).
2. `colcon build` lại package (đúng lệnh mục 0), nên luôn chạy code mới nhất. Code không đổi thì chỉ vài giây. Build lỗi thì dừng, không đụng `models/`.
3. Xóa sạch `src/scan_voxel_model/models/`.
4. Với từng bag:
   1. Mở launch với config đúng loại lidar (bảng mục 3), **chờ node sẵn sàng** (cả L1 và L2 đã tạo subscription) rồi mới phát bag, để không mất scan đầu.
   2. Phát bag 1x (`--clock --delay 1`, remap topic), in tiến độ mỗi 60 s.
   3. Bag hết: chờ L2 tích hợp nốt scan cuối, 10 s không có scan thì node ghi model từ hash ra file và thoát.
   4. Phân tích timing (`benchmark_analyze.py`), đếm scan bag → L1 → L2, verify model (`verify_voxel_model.py`), ghi report `<bag>.md`.
5. Ghi bảng tổng `models/benchmark_summary.md`, in verdict. Exit code 0 khi mọi bag đủ scan và model đạt mọi kiểm tra, 1 nếu có bag hỏng.

### 1.3 Console

```text
[bench] colcon build scan_voxel_model (newest code)
Starting >>> scan_voxel_model
Finished <<< scan_voxel_model [2.6s]
[bench] build OK in 3 s
[bench] cleared /home/thien/Coverage_Path_Planning/src/scan_voxel_model/models/

════════ scan_voxel_model [avia10hz]  config=avia.yaml  rviz=False  deadline=100 ms/scan ════════
[avia10hz] pipeline ready (2.1 s)
[avia10hz] playing @ 1.0x
[avia10hz] first scan in the pipeline 3 s after the player started
[avia10hz] 63 s, 604 scans integrated
[avia10hz] 123 s, 1205 scans integrated
[avia10hz] bag done, 1412 scans integrated so far, waiting for the backlog and the model export
[avia10hz] scans [PASS]: bag 1414 /livox/lidar -> L1 1411 (+1 first scan, +1 ikd-Tree seed, 1 empty skipped, 0 unexplained, ...) -> L2 1412, lost between L1 and L2: 0
[avia10hz] model [PASS]: verify_voxel_model every check passed
[avia10hz] report → .../models/avia10hz/avia10hz.md

═══════ scan_voxel_model — verdict ═══════
■ avia10hz
   - GATE-RATE L1 [PASS]: p99 27.07 ms → 37 Hz (target 10)
   - GATE-RATE L2 [PASS]: p99 35.76 ms → 28 Hz (target 10)
   - GATE-RATE L1+L2 serial [PASS]: p99 62.83 ms → 16 Hz (target 10)
   - SCANS [PASS]: bag 1414 -> L1 1411 -> L2 1412, lost between L1 and L2: 0
   - MODEL [PASS]: verify_voxel_model, every check passed
(bảng tổng, như models/benchmark_summary.md)
```

- hk1, hk2 đứng ~40 s trước scan đầu tiên (`the player has not published yet`): player đọc bag sqlite 1.2–1.5 triệu message, bình thường, đừng Ctrl+C.
- Dừng giữa chừng: **Ctrl+C một lần** rồi chờ dòng `[bench] interrupted, ...` (vài giây). Node của bag đang chạy vẫn ghi model, không còn gì chạy ngầm.
- Deadline mỗi scan = một chu kỳ lidar: 10 Hz → 100 ms, avia100hz (100 Hz) → 10 ms.
- Đọc verdict:
  - `GATE-RATE`: p99 thời gian xử lý mỗi scan so với deadline (L1, L2, và L1+L2 cộng dồn).
  - `SCANS`: mọi scan của bag đều vào model (không mất giữa bag → L1 → L2).
  - `MODEL`: file model đạt mọi kiểm tra của `verify_voxel_model.py` (mục 1.5).

### 1.4 Output

```text
src/scan_voxel_model/models/
├── benchmark_summary.md         # bảng tổng, một dòng mỗi bag
└── <bag>/
    ├── <bag>.md                 # report của bag (các phần ở dưới)
    ├── voxel_model.ply / .pcd   # model: tâm voxel x y z, màu theo Z, log_odds, hit_count
    ├── voxel_model.yaml         # resolution, grid_origin, số voxel xuất / tổng, export_min_log_odds, run time, điểm bị bỏ do pool đầy
    ├── trajectory_tum.txt       # pose LiDAR cuối mỗi scan: timestamp tx ty tz qx qy qz qw
    ├── fusion_<ts>.log          # L1 mỗi scan: số điểm, kích thước ikd-Tree, thời gian tổng / IMU / downsample / IEKF / map (ms), timestamp
    ├── voxmap_<ts>.log          # L2 mỗi scan: số điểm, số voxel, occupied, thời gian raycast / publish / tổng (ms), voxel mới / cập nhật, timestamp
    ├── sysmon.csv               # mỗi giây: CPU của process, RAM (RSS), CPU cả máy, CPU từng core
    ├── threads.csv              # CPU theo từng thread của process
    ├── launch.log, play.log     # console của node và của bag player
    └── metadata.txt             # máy (CPU, số core, RAM, kernel), git commit, thời điểm phát bag
```

`benchmark_summary.md`, mỗi bag một dòng:

| cột | ý nghĩa |
| --- | --- |
| deadline (ms) | một chu kỳ lidar của bag |
| scans bag → L1 → L2 (lost) | số scan trong bag, L1 xử lý, L2 tích hợp, số scan mất giữa L1 và L2, PASS / FAIL |
| L1 p50 / p99, L2 p50 / p99 (ms) | thời gian xử lý mỗi scan |
| voxels exported / total | voxel ghi ra file (log_odds ≥ 1.0) / voxel trong hash |
| points dropped (pool) | điểm bị bỏ vì pool đầy, phải là 0 |
| model check | kết quả `verify_voxel_model.py` |
| peak RAM (MB), run time (s) | RAM đỉnh của process, thời gian chạy của node |

`<bag>.md` gồm các phần:

1. Thông tin lượt chạy: deadline, CPU, kernel, git commit.
2. Layer 1 và Layer 2: p50 / p95 / p99 / max (ms), số scan vượt deadline, Hz tối đa (1000 / p99), tần số scan đầu vào.
3. Combined L1 + L2: p99 cộng dồn (một thread) và p99 lớn nhất của hai layer (hai thread song song).
4. System Resources: CPU process và cả máy, từng core, RAM đầu / cuối / đỉnh, tốc độ tăng RAM.
5. Threads by CPU: thread nào ăn CPU.
6. Decision Gates: `GATE-RATE` L1 / L2 / L1+L2, `GATE-MEM` (RAM nửa sau có còn tăng không).
7. Scan accounting: bag → L1 → L2, PASS / FAIL.
8. Model verification: toàn bộ output của `verify_voxel_model.py`.
9. Voxel model: nội dung `voxel_model.yaml`.

### 1.5 Các script trong `benchmark/`

| script | vai trò | output | chạy riêng |
| --- | --- | --- | --- |
| `benchmark.py` | file duy nhất cần chạy, điều phối mọi thứ ở trên | console, `models/` | lệnh mục 1.1 |
| `benchmark_analyze.py` | `benchmark.py` gọi sau mỗi bag | phần timing / CPU / RAM / gates của `<bag>.md` | `python3 benchmark_analyze.py models/<bag>` |
| `benchmark_sysmon.py` | `benchmark.py` chạy song song với node | `sysmon.csv`, `threads.csv` | không cần |
| `verify_voxel_model.py` | `benchmark.py` gọi sau mỗi bag | phần Model verification, cột model check | `python3 verify_voxel_model.py [bag ...]` |

`verify_voxel_model.py` kiểm tra cả PLY lẫn PCD:

- **Đúng tâm:** mỗi điểm trùng bit với tâm ô voxel của nó (`i * res + res / 2`).
- **Nằm trong đúng một ô:** cách mọi mặt ô đúng 0.5 voxel.
- **Một điểm mỗi ô:** số ô khác nhau = số điểm.
- **Còn lại:** PLY = PCD; màu đúng bảng màu rainbow theo Z; header; số lượng khớp yaml; log_odds / hit_count hợp lệ.

---

## 2. Cách B — Chạy tay một bag (xem RViz, test code)

Mở 2 terminal, cả hai đều:

```bash
cd /home/thien/Coverage_Path_Planning
source /opt/ros/jazzy/setup.bash && source install/setup.bash
B=/home/thien/CT-UAV_Mapping_Navigation/src/ros_bag
```

Chạy lệnh T1 trước, đợi T1 in `Intra-process zero-copy transport ACTIVE` (node sẵn sàng), rồi chạy lệnh T2 của cùng bag:

```bash
# avia10hz
ros2 launch scan_voxel_model scan_voxel_model.launch.py config_file:=avia.yaml dataset_name:=avia10hz rviz:=true     # T1
ros2 bag play $B/avia10hz --clock --delay 1                                                                          # T2

# avia100hz
ros2 launch scan_voxel_model scan_voxel_model.launch.py config_file:=avia.yaml dataset_name:=avia100hz rviz:=true    # T1
ros2 bag play $B/avia100hz --clock --delay 1                                                                         # T2

# hk1 (T2 đứng ~40 s trước khi phát)
ros2 launch scan_voxel_model scan_voxel_model.launch.py config_file:=ouster64.yaml dataset_name:=hk1 rviz:=true      # T1
ros2 bag play $B/hk1 --clock --delay 1 --remap /ouster/points:=/livox/lidar /ouster/imu:=/livox/imu                 # T2

# hk2 (T2 đứng ~40 s trước khi phát)
ros2 launch scan_voxel_model scan_voxel_model.launch.py config_file:=ouster64.yaml dataset_name:=hk2 rviz:=true      # T1
ros2 bag play $B/hk2 --clock --delay 1 --remap /ouster/points:=/livox/lidar /ouster/imu:=/livox/imu                 # T2

# urban1
ros2 launch scan_voxel_model scan_voxel_model.launch.py config_file:=mid360.yaml dataset_name:=urban1 rviz:=true     # T1
ros2 bag play $B/urban1 --clock --delay 1 --remap /velodyne_points_0:=/livox/lidar /imu/data:=/livox/imu            # T2

# urban2
ros2 launch scan_voxel_model scan_voxel_model.launch.py config_file:=mid360.yaml dataset_name:=urban2 rviz:=true     # T1
ros2 bag play $B/urban2 --clock --delay 1 --remap /rslidar_points:=/livox/lidar /imu_raw:=/livox/imu                # T2
```

- `--delay 1`: player chờ 1 s sau khi tạo publisher cho DDS nối xong với node, scan đầu không bị mất.
- Bag hết, 10 s (đồng hồ thật) không có scan thì node tự ghi model vào `models/<dataset_name>/` và thoát, launch và RViz tắt theo.
- Ctrl+C ở T1 giữa chừng cũng ghi model.
- Chạy lại cùng `dataset_name` thì file model bị ghi đè, log timing cũ (`fusion_<ts>.log`, `voxmap_<ts>.log`) vẫn còn trong thư mục.
- Bỏ `rviz:=true` nếu không cần xem: các topic debug (`/livox_processed`, `/cloud_effected`, `/livox_map`, `/path`) chỉ bật khi có RViz.

---

## 3. Các bag

Trong `/home/thien/CT-UAV_Mapping_Navigation/src/ros_bag/`, đã là bag ROS 2 (sqlite3). Config và remap theo `Note.txt` / `pi5/bags.sh`.

| bag | config | remap (bag → config) | lidar | thời lượng | ghi chú |
| --- | --- | --- | --- | --- | --- |
| avia10hz | `avia.yaml` | không | Livox Avia 10 Hz | 141 s | |
| avia100hz | `avia.yaml` | không | Livox Avia 100 Hz | 117 s | deadline 10 ms |
| hk1 | `ouster64.yaml` | `/ouster/points`, `/ouster/imu` | Ouster 10 Hz | 453 s | player chờ ~40 s; L1 trôi trên bag này |
| hk2 | `ouster64.yaml` | `/ouster/points`, `/ouster/imu` | Ouster 10 Hz | 384 s | player chờ ~40 s |
| urban1 | `mid360.yaml` | `/velodyne_points_0`, `/imu/data` | Velodyne 10 Hz | 322 s | |
| urban2 | `mid360.yaml` | `/rslidar_points`, `/imu_raw` | RoboSense 10 Hz | 249 s | lưu global vượt `max_voxels`, xem `points_dropped_pool_full`; `akfak` là cùng bản ghi |

---

## 4. Model

Cả hai cách đều ghi model vào `models/<bag>/` (Cách A thêm report và log hệ thống, mục 1.4):

| file | nội dung |
| --- | --- |
| `voxel_model.ply` | binary: `x y z` (tâm voxel, float), `red green blue` (uchar, màu theo trục Z), `log_odds` (float), `hit_count` (uint32) |
| `voxel_model.pcd` | cùng nội dung, PCL binary, màu ở field `rgb` |
| `voxel_model.yaml` | resolution, grid_origin, số voxel xuất / tổng, export_min_log_odds, run time, điểm bị bỏ do pool đầy |
| `trajectory_tum.txt` | pose LiDAR cuối mỗi scan: `timestamp tx ty tz qx qy qz qw` |
| `fusion_<ts>.log`, `voxmap_<ts>.log` | timing L1, L2 từng scan |

Model là global: mọi điểm LiDAR trả về đều thành voxel, xa bao nhiêu cũng vậy (tia đi hết chiều dài, không giới hạn tầm). Màu tô theo độ cao giống display CloudMap của RViz (AxisColor, trục Z): thấp nhất đỏ → vàng → xanh lá → xanh lơ → xanh dương → cao nhất tím.

Xem model:

```bash
cd /home/thien/Coverage_Path_Planning/src/scan_voxel_model/models
cloudcompare.CloudCompare <bag>/voxel_model.ply     # màu RGB sẵn, log_odds / hit_count là scalar field
python3 -c "import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('<bag>/voxel_model.ply')])"
```

Kiểm tra model: Cách A tự chạy sau mỗi bag (mục 1.5). Sau Cách B thì chạy tay:

```bash
python3 /home/thien/Coverage_Path_Planning/src/scan_voxel_model/benchmark/verify_voxel_model.py            # mọi bag trong models/
python3 /home/thien/Coverage_Path_Planning/src/scan_voxel_model/benchmark/verify_voxel_model.py avia10hz   # một bag
```

Mỗi mục in `[PASS]` / `[FAIL]` kèm số liệu, cuối cùng `RESULT`; exit code 0 khi mọi mục đạt.

---

## 5. Lỗi thường gặp

| hiện tượng | nguyên nhân | cách xử lý |
| --- | --- | --- |
| `can't open file '.../benchmark.py'` | gõ đường dẫn tương đối ở sai thư mục | dùng đường dẫn tuyệt đối như mục 1 |
| `[error] still running from an earlier run or another terminal` | còn node / player cũ (Cách B ở terminal khác, hoặc lần chạy trước bị kill) | chạy lệnh `kill -INT <pids>` mà nó in ra, rồi chạy lại (lệnh kiểm tra ở dưới bảng) |
| hk1 / hk2 không có dữ liệu ~40 s đầu | player đọc bag sqlite 1.2–1.5 triệu message | bình thường, chờ |
| `[error] the bag ended but no scan reached the pipeline` (A), không thấy `[VoxMap] Data received` (B) | topic bag không khớp `lid_topic` / `imu_topic` của config | so `ros2 bag info <bag>` với config, sửa `--remap` |
| TF / RViz sai thời gian | quên `--clock` khi `use_sim_time:=true` | luôn play với `--clock` |
| `Voxel pool full` trong log | bag lớn hơn `max_voxels` | số điểm bị bỏ ghi ở `points_dropped_pool_full` trong `voxel_model.yaml`; tăng `max_voxels` |
| `SCANS [FAIL]` trong verdict | scan bị mất: thiếu ở đầu (player phát trước khi node sẵn sàng) hoặc L2 tụt sau quá 250 scan | đọc phần Scan accounting trong `<bag>.md`; máy đang quá tải thì đóng app khác, bỏ `--rviz` |
| `MODEL [FAIL]` trong verdict | file model không đạt một mục kiểm tra | đọc phần Model verification trong `<bag>.md`, dòng `[FAIL]` ghi mục nào và các dòng lỗi |
| `Failed to find match for field 'ring'` (hk1, hk2) | field `ring` của Ouster trong bag là uint16, FAST-LIO khai báo uint8 | vô hại, `ring` không được dùng |
| `colcon build` lỗi package catkin | thiếu `--base-paths src/scan_voxel_model` | build đúng lệnh mục 0 |

Kiểm tra còn node / player nào đang chạy:

```bash
pgrep -af "scan_voxel_model_node|ros2 bag play"
```

---

## 6. Tham số

Launch (`scan_voxel_model.launch.py`):

| arg | mặc định | ý nghĩa |
| --- | --- | --- |
| `config_file` | `mid360.yaml` | config LiDAR trong `config/` |
| `dataset_name` | `dataset_<thời gian>` | thư mục con trong `output_dir` |
| `output_dir` | `/home/thien/Coverage_Path_Planning/src/scan_voxel_model/models` | nơi lưu model |
| `use_sim_time` | `true` | dùng `/clock` từ `bag play --clock` |
| `rviz` | `false` | mở RViz và bật các topic debug nó hiển thị |

L2 (mặc định trong `include/scan_voxel_model/common.hpp`, ghi đè được bằng cách thêm vào `ros__parameters` của file config LiDAR):

| tham số | mặc định | ý nghĩa |
| --- | --- | --- |
| `voxel_resolution` | 0.1 | cạnh voxel (m), grid origin cố định (0, 0, 0) |
| `max_voxels` | 2500000 | dung lượng pool + hash table, cấp phát lúc khởi tạo |
| `prob_hit` / `prob_miss` | 0.75 / -0.3 | log-odds cộng khi hit / miss |
| `clamp_min` / `clamp_max` | -0.9 / 1.5 | kẹp log-odds |
| `occ_thresh` | 0.5 | ≥ thì occupied, < thì free → voxel bị xóa, slot trả về pool |
| `enable_ray_clearing` | true | false = bỏ mọi cập nhật miss |
| `export_min_log_odds` | 1.0 | chỉ xuất voxel có log-odds ≥ giá trị này |
| `idle_timeout_sec` | 10.0 | giây (đồng hồ thật) không có scan thì xuất model và thoát |

L1: `model_cloud_dense` (true) — L2 nhận scan deskew đầy đủ (true) hay scan đã downsample (false).

Hằng số trong code (sửa thì phải build lại, `benchmark.py` tự build):

| hằng số | file | giá trị | ý nghĩa |
| --- | --- | --- | --- |
| `MODEL_SCAN_QUEUE_DEPTH` | `src/voxmap_node.cpp` | 250 | số scan L1 gửi sang được chờ trong lúc L2 đang raycast (250 scan = 25 s ở 10 Hz, 2.5 s ở 100 Hz); quá thì scan cũ nhất bị ghi đè, benchmark báo `SCANS [FAIL]` |
| `MAX_VOXELS` và các mặc định L2 | `include/scan_voxel_model/common.hpp` | bảng trên | mặc định của tham số L2 |

---

## Phụ lục: thêm dataset mới

Bag ROS 1 (`.bag`) phải chuyển sang ROS 2 trước:

```bash
pip install rosbags
cd /home/thien/CT-UAV_Mapping_Navigation/src/ros_bag
rosbags-convert --src <ten>.bag --dst <ten> --dst-storage sqlite3
ros2 bag info <ten>          # topic + message type
```

- Topic LiDAR/IMU khác `lid_topic` / `imu_topic` của config thì thêm `--remap` lúc play.
- Bag Livox `CustomMsg` cần `livox_ros_driver2` đã cài và source.
- Thêm một dòng vào `DATASETS` trong `benchmark/benchmark.py` (tên, thư mục bag, config, tần số lidar, remap) để benchmark chạy luôn bag đó.
