# scan_voxel_model — kiến trúc và thuật toán

Phát lại một bag LiDAR + IMU, L1 (FAST-LIO2) ước lượng pose và deskew từng scan, L2 (VoxelHashMap) raycast từng scan vào một voxel map global, hết bag thì xuất map thành voxel model (PLY / PCD / YAML + quỹ đạo TUM) làm đầu vào cho coverage path planning.

Cách chạy: xem `COMMANDS.md`.

---

## 1. Luồng dữ liệu

```text
bag ──/livox/lidar, /livox/imu──► L1 FAST-LIO2 ──/model_scan (RegisteredScan, intra-process)──► L2 VoxelHashMap ──► voxel_model.ply / .pcd / .yaml
          (remap theo bag)            IEKF + ikd-Tree        cloud deskew trong world + pose sensor       raycast DDA vào hash    trajectory_tum.txt
```

- Một process `scan_voxel_model_node` (`src/composed_pipeline.cpp`) chứa cả hai node `lio_odometry` (L1) và `voxel_model` (L2).
- `MultiThreadedExecutor` 4 thread. L1 và L2 nằm ở hai callback group `MutuallyExclusive` khác nhau, nên chạy song song như một pipeline: L2 raycast scan k trong lúc L1 xử lý scan k+1.
- Intra-process comms bật cho cả hai node: L1 publish `unique_ptr`, L2 nhận đúng vùng nhớ đó, không serialize, không copy.

---

## 2. L1 — FAST-LIO2 (lõi giữ nguyên)

### 2.1 Tiền xử lý (`src/fast_lio2/preprocess.cpp`)

- Mỗi loại lidar một handler theo `lidar_type`: 1 Livox Avia (`CustomMsg`), 2 Velodyne, 3 Ouster, 4 MID-360 thật, 5 MID-360 Gazebo.
- `point_filter_num`: giữ 1 trong N điểm (config hiện tại N = 3).
- `blind`: bỏ điểm gần hơn `blind` mét (Avia, Ouster 4.0 m, MID-360 0.5 m).
- Thời gian của từng điểm trong scan (ms, lưu ở field `curvature`) để deskew:
  - lấy từ driver khi có (Livox `offset_time`, Ouster `t`);
  - không có thì tổng hợp từ góc yaw của điểm (`lidar_type` 4, và 2 khi thiếu field thời gian).

### 2.2 IMU (`src/fast_lio2/imu_processing.hpp`)

- Khởi tạo từ `MAX_INI_COUNT` (10) mẫu IMU đầu: hướng trọng lực, bias gyro, hệ số gia tốc.
- Lan truyền thuận (forward propagation) trạng thái bằng IMU giữa hai scan.
- Lan truyền ngược (backward propagation): đưa từng điểm về hệ tọa độ tại thời điểm cuối scan (`lidar_end_time`) theo pose IMU nội suy, tức là deskew. Cả scan sau đó đặt được bằng một pose duy nhất.

### 2.3 IEKF (iterated error-state Kalman filter trên manifold, IKFoM)

- Trạng thái: `pos`, `rot` (SO3), extrinsic LiDAR–IMU `offset_R_L_I` (SO3) và `offset_T_L_I`, `vel`, bias `bg`, `ba`, trọng lực `grav` (S2): error state 23 chiều.
- Đo lường point-to-plane:
  1. Scan đã deskew được downsample voxel grid `filter_size_surf` (0.5 m).
  2. Mỗi điểm lấy 5 láng giềng gần nhất trong ikd-Tree (láng giềng thứ 5 cách ≤ √5 m).
  3. Fit mặt phẳng, chấp nhận khi mọi láng giềng cách mặt phẳng < 0.1 m.
  4. Residual = khoảng cách điểm tới mặt phẳng. Giữ điểm khi `s = 1 − 0.9·|d| / √|p| > 0.9`.
- Lặp tối đa `max_iteration` (config 3) tới khi hội tụ, nhiễu đo `LASER_POINT_COV` 0.001.

### 2.4 ikd-Tree (map cục bộ của L1)

- Incremental k-d tree, downsample `filter_size_map` (0.5 m): điểm mới chỉ được thêm khi nó đại diện cho ô 0.5 m tốt hơn điểm đang có.
- Hộp map cục bộ `cube_side_length` quanh sensor, dời khi sensor tới gần biên (`MOV_THRESHOLD` 1.5 × `det_range`), phần ra ngoài hộp bị xóa.
- Đây là map phục vụ odometry. Model global nằm ở L2.

### 2.5 Bàn giao sang L2 (`publish_registered_scan`)

- Scan đã deskew đầy đủ (`model_cloud_dense: true`; false thì dùng bản downsample 0.5 m), chuyển sang world (`camera_init`) bằng trạng thái vừa cập nhật: `p_w = R · (R_LI · p + t_LI) + t`.
- Đóng gói `x y z intensity` float32, 16 byte mỗi điểm, thay vì 48 byte của `PointXYZINormal` khi dùng `pcl::toROSMsg`.
- `RegisteredScan`: header (stamp = cuối scan), `sensor_origin` (vị trí LiDAR cuối scan, gốc của mọi tia ở L2), `sensor_orientation`, cloud.
- Scan dùng để khởi tạo ikd-Tree cũng được gửi sang, nên model không thiếu scan đầu.

### 2.6 Vòng lặp và QoS

- Wall timer 50 Hz rút hết các cặp lidar + IMU đã đồng bộ (`while (sync_packages) process_scan`). Phải là đồng hồ thật: khi bag hết, `/clock` dừng, timer theo ROS time sẽ không bao giờ chạy nốt các scan cuối.
- Callback lidar, IMU và timer chung một group `MutuallyExclusive`, vì FAST-LIO dùng state global.
- Subscription lidar / IMU: `RELIABLE`, `VOLATILE`, `KeepLast` 200 / 4000. Với `BEST_EFFORT`, chỉ cần rơi một mảnh UDP là mất trọn một cloud vài MB (đo trên urban2: mất gần nửa số scan).

---

## 3. L2 — VoxelHashMap (model global)

### 3.1 Nhận scan (`src/voxmap_node.cpp`)

- Subscription `/model_scan`, `RELIABLE`, `VOLATILE`, `KeepLast(250)` (`MODEL_SCAN_QUEUE_DEPTH`): L2 đang raycast thì scan mới chờ ở đây, tối đa 250 scan (25 s ở 10 Hz, 2.5 s ở 100 Hz). Quá 250 thì scan cũ nhất bị ghi đè; benchmark đếm scan bag → L1 → L2 để bắt việc này.
- Offset các field `x y z intensity` được đọc một lần ở scan đầu rồi dùng lại cho mọi scan sau.
- Bóc điểm bằng con trỏ thô với bước `point_step` vào buffer dùng lại (reserve 400k điểm): không cấp phát mỗi frame. Điểm NaN / Inf bị bỏ.

### 3.2 Lưu trữ (`include/scan_voxel_model/voxel_map.hpp`)

- Lưới cố định: độ phân giải 0.1 m, gốc (0, 0, 0), chỉ số voxel `floor(p / res)`.
- Hash `unordered_map<Vector3i, Voxel*>` reserve sẵn cho `max_voxels` (2.5M) với load factor 0.8: không bao giờ rehash.
- `VoxelPool`: một lần `malloc` cho `max_voxels` voxel cộng một free stack. Cấp và trả voxel O(1), không `new` / `delete` lúc chạy.
- Pool đầy: không crash, voxel mới bị từ chối, điểm đó được đếm vào `points_dropped_pool_full`, log WARN một lần, số này ghi vào `voxel_model.yaml`.
- `Voxel` (56 byte): `index`, `log_odds`, `intensity`, `is_occupied`, `hit_count`, `last_update_id`, con trỏ `prev` / `next` của DLL.

### 3.3 Log-odds

- Hit +0.75, miss −0.3, kẹp trong [−0.9, 1.5], occupied khi ≥ 0.5.
- Voxel chỉ được tạo bởi hit (0.75, occupied ngay). Miss chỉ trừ voxel đã có, không bao giờ tạo voxel.
- Tụt dưới 0.5 thì voxel bị xóa: gỡ khỏi hash và DLL, slot trả về pool. Nhờ vậy vật di động không để lại vệt.
- Ví dụ: 1 hit = 0.75; 2 hit = 1.5 (bão hòa); từ 1.5 cần 4 miss để bị xóa.

### 3.4 Mỗi voxel cập nhật tối đa một lần mỗi scan

- `last_update_id` = số thứ tự scan. Lần chạm đầu tiên trong scan (hit hoặc miss) có hiệu lực, các lần sau trong cùng scan bị bỏ qua.
- Một voxel nhiều điểm rơi vào chỉ được +0.75 một lần mỗi scan, và `Bnew` / `Bkeep` không có phần tử trùng.

### 3.5 DLL lịch sử (Bnew, Bkeep)

- Voxel mới vào đầu danh sách (`Bnew`), voxel được cập nhật bị kéo lên đầu (`Bkeep`): đầu là mới nhất, đuôi là cũ nhất.
- Dùng cho thứ tự export và cho publish tăng dần `/livox_map` (chỉ voxel thay đổi trong scan, khi bật RViz).

### 3.6 Raycast 3D DDA (Amanatides & Woo 1987)

- Mỗi điểm là một tia từ `sensor_origin` (vị trí LiDAR cuối scan) tới điểm đó.
- DDA đi từng voxel dọc tia: mỗi bước so 3 giá trị `tMax` (khoảng cách tới mặt biên kế tiếp theo từng trục), bước theo trục nhỏ nhất, cộng `tDelta`.
- Voxel trung gian nhận miss, voxel đích nhận hit.
- Tia đi hết chiều dài, không có `max_ray_length`: mọi điểm trả về đều thành voxel, model là global.

### 3.7 DDA bỏ qua block rỗng

1. **DDA vốn tốn ở đâu.** Mỗi điểm LiDAR là một tia đi từ sensor tới điểm đó. DDA đi trên tia, mỗi bước sang voxel kế tiếp mà tia đi vào, rồi gọi `touchVoxelMiss(voxel)`. Hàm này luôn bắt đầu bằng `map_table_.find(idx)`: tính hash, nhảy tới bucket, so khóa. Mỗi lần tra tốn khoảng 50–100 ns vì gần như lần nào cũng trượt cache. Một tia 50 m qua khoảng 500–850 voxel, nên tốn bấy nhiêu lần tra.

2. **Phần lớn số lần tra đó là vô ích.** Miss chỉ trừ log-odds của voxel đã có trong hash, không bao giờ tạo voxel mới. Tia đi qua khoảng không thì `find()` không thấy gì và hàm return ngay. Với tia dài, gần như toàn bộ đoạn giữa là không khí, nên hầu hết công tra hash là để nhận về kết quả "không có".

3. **Block 8×8×8.** Các voxel được gom thành khối 8×8×8 voxel, tức khối lập phương 0.8 m. Một hash nhỏ `block_count_` lưu số voxel đang có trong mỗi khối.
   - Tạo voxel mới (hit lần đầu) thì cộng 1 vào khối của nó; voxel bị xóa vì miss làm tụt dưới ngưỡng thì trừ 1.
   - Chỉ số khối lấy bằng phép dịch bit `idx >> 3` trên từng trục, đúng cả với chỉ số âm.

4. **Cách DDA dùng khối.** DDA vẫn đi từng voxel như cũ. Mỗi lần tia bước sang một khối mới, nó tra `block_count_` đúng một lần.
   - Khối có voxel: mọi voxel tia đi qua trong khối vẫn gọi `touchVoxelMiss` như trước.
   - Khối rỗng (count = 0): chắc chắn không voxel nào trong khối 0.8 m đó tồn tại, nên tia chỉ bước bằng số học (so 3 giá trị `tMax`, cộng `tDelta`) mà không tra hash, cho tới khi sang khối khác.

5. **Vì sao model ra y hệt.** Thứ tự các voxel tia đi qua không đổi. Những voxel bị bỏ qua là những voxel mà `find()` chắc chắn trả về "không có", tức `touchVoxelMiss` vốn cũng không làm gì. Hit ở đầu tia vẫn xử lý như cũ. Kết quả trên avia10hz khớp từng voxel: 553.437 xuất / 991.395 tổng, trùng với bản chưa tối ưu.

6. **Lợi.** Ví dụ một tia 50 m qua khoảng 80 khối, trong đó chỉ vài khối gần sensor và gần đầu tia có voxel. Số lần tra giảm từ khoảng 700 xuống khoảng 80 lần tra khối cộng vài chục lần tra voxel. Đo trên avia10hz, L2 p50 giảm từ 48 xuống 13 ms, p99 từ 168 xuống 36 ms.

7. **Giá phải trả.** Thêm một hash nhỏ, mỗi khối có voxel chiếm một entry. Mỗi lần tạo hoặc xóa voxel tốn thêm một phép cộng hoặc trừ 1, và mỗi khi tia sang khối mới thì tra thêm một lần.

8. **Vì sao chọn 8.**
   - Khối to hơn thì tia qua ít khối hơn, nhưng dễ "không rỗng" hơn: chỉ một voxel trong khối là cả khối phải tra từng voxel.
   - Khối nhỏ hơn thì phải tra khối nhiều hơn.
   - 8³ là kích thước leaf node chuẩn của OpenVDB.

### 3.8 Xuất model

- Khi nào:
  - 10 s đồng hồ thật không có scan mới (`idle_timeout_sec`). Phải là đồng hồ thật vì sim time đứng yên khi bag hết.
  - Hoặc khi Ctrl+C.
- Nội dung:
  1. Duyệt DLL, giữ voxel có `log_odds ≥ export_min_log_odds` (1.0, tức ít nhất 2 hit).
  2. Tâm voxel = `(i + 0.5) · res`.
  3. Màu theo trục Z bằng bảng rainbow của RViz AxisColor (thấp nhất đỏ, cao nhất tím, giới hạn = dải z của model).
- File:
  - `voxel_model.pcd` (ghi trước) và `voxel_model.ply`, cả hai binary, point type PCL riêng `x y z rgb log_odds hit_count`.
  - `voxel_model.yaml` (metadata).
  - `trajectory_tum.txt`: pose LiDAR cuối mỗi scan, dùng để lật hướng pháp tuyến về phía sensor khi tính coverage.
- Mỗi lần chạy chỉ xuất một lần (mutex + cờ), dù đường idle và đường Ctrl+C cùng gọi.

### 3.9 Ctrl+C an toàn (`src/composed_pipeline.cpp`)

- Tắt signal handler của rclcpp (`SignalHandlerOptions::None`). Handler riêng chỉ bật một cờ.
- `main` dừng executor, hủy node L2 (destructor xuất model) rồi mới `rclcpp::shutdown()`. Nhờ vậy SIGINT thứ hai mà `ros2 launch` chuyển tiếp không giết được process giữa lúc đang ghi file.
- Cuối cùng `_Exit(0)`: bỏ qua phần hủy static của ikd-Tree, nơi thread rebuild nền có race khi thoát.

### 3.10 Đã bỏ so với L2 gốc (vì model phải global)

LRU / size-cap eviction ở đuôi DLL, eviction theo tuổi frame (`MAX_FRAME_AGE`), eviction theo bán kính, deadline guard (`UPDATE_TIMEOUT_US`), giới hạn tầm tia (`max_ray_length`).

---

## 4. Real-time

- Deadline mỗi scan = một chu kỳ lidar: 10 Hz → 100 ms, 100 Hz → 10 ms.
- L1 và L2 chạy song song trên hai thread, nên mỗi tầng phải dưới deadline. Tổng L1 + L2 là độ trễ của một scan từ lúc vào tới lúc nằm trong hash.
- Scan nào L2 xử lý lâu hơn một chu kỳ thì các scan sau chờ trong hàng đợi `/model_scan` (250 scan) và được xử lý bù, không mất, miễn trung bình L2 vẫn nhanh hơn chu kỳ lidar.

Số đo trên i5-11300H (4 nhân / 8 luồng), không RViz, model global có bỏ qua block rỗng:

| bag | L1 p50 / p99 (ms) | L2 p50 / p99 (ms) | ghi chú |
| --- | --- | --- | --- |
| avia10hz | 6.0 / 27.1 | 13.2 / 35.8 | pool 2M, không mất scan, model verify đạt |
| urban2 | 31.5 / 100.6 | 30.9 / 106.4 | pool 2M đầy ở ~26% bag, cần khoảng 6M cho model global |

---

## 5. Điểm đáng chú ý

- **Zero-copy:** `unique_ptr` intra-process, gói 16 byte / điểm, offset field đọc một lần, buffer dùng lại. Đường từ L1 sang L2 gần như không tốn gì.
- **Đồng hồ thật cho timer:** L1 rút scan và L2 phát hiện hết bag đều dùng wall timer. Sim time dừng cùng bag.
- **Node phải sẵn sàng trước khi phát bag:** QoS `VOLATILE` không giữ lại message cho subscriber đến muộn. Có lần player phát trước khi node tạo xong subscription, mất 29 scan đầu (khoảng 3 s). Benchmark chờ dòng `Intra-process zero-copy transport ACTIVE` rồi mới phát, kèm `ros2 bag play --delay 1` để DDS nối xong publisher của player với subscription của node.
- **Bỏ qua block rỗng không đổi kết quả:** model khớp từng voxel với bản không tối ưu (3.7).
- **Lần chạm đầu tiên trong scan có hiệu lực (3.4):** tia đi xiên qua một voxel bề mặt trước khi điểm của chính voxel đó được xử lý sẽ ghi miss, và hit trong scan đó bị bỏ. Đây là ngữ nghĩa của L2 gốc, giữ nguyên.
- **Dung lượng model global:** số voxel tăng mạnh khi tia đi hết chiều dài. avia10hz cần khoảng 1M voxel; urban2 cần khoảng 6M, vượt `max_voxels` 2.5M nên một phần điểm bị bỏ (có đếm).
- **L1 trôi trên hai bag**, do dữ liệu và config chứ không do code:
  - hk1: 71% điểm nằm trong 4 m và bị `blind` loại. Áp suất baro cho thấy độ cao chỉ đổi ±6 m, trong khi L1 lên tới 230 m.
  - urban2: trôi trục z khoảng 46 m so với GPS. Config `mid360.yaml` (thời gian điểm tổng hợp từ yaw) đang được dùng cho lidar RoboSense.
- **Bag sqlite lớn (hk1, hk2):** player mất khoảng 40 s mới phát gói đầu, và có những lần khựng khoảng 1 s khi đọc ảnh camera từ ổ USB. Độ trễ này đo được y hệt ở đầu vào L1, nên không phải do pipeline.
- **`Failed to find match for field 'ring'`** (hk1, hk2): field `ring` của Ouster trong bag là uint16, còn FAST-LIO khai báo uint8. Vô hại, vì `ring` không được dùng.

---

## 6. Bản đồ mã nguồn

| file | vai trò |
| --- | --- |
| `src/composed_pipeline.cpp` | `main`: tạo hai node, executor 4 thread, xử lý Ctrl+C |
| `src/fast_lio2/lio_odometry_node.cpp` | L1: đồng bộ lidar + IMU, IEKF, ikd-Tree, gửi `RegisteredScan` |
| `src/fast_lio2/preprocess.cpp`, `.h` | L1: handler theo loại lidar, `blind`, `point_filter_num`, thời gian điểm |
| `src/fast_lio2/imu_processing.hpp` | L1: khởi tạo IMU, lan truyền, deskew |
| `include/scan_voxel_model/fast_lio2/` | IKFoM, ikd-Tree, SO3 / common lib |
| `src/voxmap_node.cpp` | L2: nhận scan, gọi map, timer idle, export PLY / PCD / YAML / TUM |
| `include/scan_voxel_model/voxel_map.hpp` | L2: `VoxelHashMap`, `VoxelPool`, DDA, block index, log-odds, DLL |
| `include/scan_voxel_model/common.hpp` | L2: hằng số mặc định |
| `msg/RegisteredScan.msg`, `msg/Pose6D.msg` | message L1 → L2, pose IMU |
| `launch/scan_voxel_model.launch.py` | launch, tham số, RViz, thoát theo node |
| `config/*.yaml`, `config/scan_voxel_model.rviz` | config theo loại lidar, RViz |
| `benchmark/` | `benchmark.py`, `benchmark_analyze.py`, `benchmark_sysmon.py`, `verify_voxel_model.py` |
