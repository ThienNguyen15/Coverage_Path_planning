#!/usr/bin/env python3
# =========================================================================
#   benchmark.py, ONE command: run the L1 + L2 voxel model build over every
#   dataset in DATASETS, sequentially (port of pi5/bench_px4.sh + bags.sh).
#
#   Per dataset: launch scan_voxel_model (rviz optional) -> ros2 bag play
#   --clock -> the node exports the model when the bag ends and exits ->
#   benchmark_analyze.py writes the report. Everything lands in
#   src/scan_voxel_model/models/<NAME>/:
#       voxel_model.ply / .pcd / .yaml, trajectory_tum.txt   the model
#       fusion_<ts>.log, voxmap_<ts>.log                     L1 / L2 timing
#       sysmon.csv, threads.csv, metadata.txt, launch.log    raw
#       <NAME>.md                                            report
#   plus src/scan_voxel_model/models/benchmark_summary.md, one row per dataset.
#   models/ is emptied at the start of every run, nothing old is kept.
#
#   Usage (from the workspace root, or give the absolute path, it sources ROS itself):
#     python3 src/scan_voxel_model/benchmark/benchmark.py                 # every dataset, rviz off
#     python3 src/scan_voxel_model/benchmark/benchmark.py --rviz          # watch each run in rviz
#     python3 src/scan_voxel_model/benchmark/benchmark.py --only hk1      # single dataset
#     python3 src/scan_voxel_model/benchmark/benchmark.py --list
#     python3 src/scan_voxel_model/benchmark/benchmark.py --rate 0.5 --target-hz 10
#
#   Refuses to start while a scan_voxel_model_node or ros2 bag play is still
#   running (it would share the topics). Then colcon builds the package, so
#   every run uses the newest code, a failed build stops here with models/
#   untouched. Ctrl+C once stops the player, lets the node write the model
#   of the current dataset, leaves nothing running.
#
#   Per-scan deadline = one lidar period of the dataset (10 Hz -> 100 ms,
#   100 Hz -> 10 ms), --target-hz overrides it for every dataset.
# =========================================================================

import argparse
import contextlib
import io
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parents[2]          # workspace root, HERE = <ws>/src/scan_voxel_model/benchmark
OUTPUT_DIR = HERE.parent / 'models'    # src/scan_voxel_model/models/
BAG_DIR = Path('/home/thien/CT-UAV_Mapping_Navigation/src/ros_bag')

sys.path.insert(0, str(HERE))
from benchmark_analyze import column, percentile, read_csv_skip_comments  # noqa: E402
import verify_voxel_model  # noqa: E402

# Per dataset: scan accounting and model check, for the console verdict and
# the summary table
RESULTS = {}

# NAME, bag folder in BAG_DIR, lidar config in scan_voxel_model/config,
# lidar rate in Hz (the per-scan deadline is one period of it),
# extra `ros2 bag play` args (remap the dataset topics onto the config's)
DATASETS = [
    ('avia10hz',  'avia10hz',  'avia.yaml',     10,  []),
    ('avia100hz', 'avia100hz', 'avia.yaml',     100, []),
    ('hk1',       'hk1',       'ouster64.yaml', 10,  ['--remap', '/ouster/points:=/livox/lidar', '/ouster/imu:=/livox/imu']),
    ('hk2',       'hk2',       'ouster64.yaml', 10,  ['--remap', '/ouster/points:=/livox/lidar', '/ouster/imu:=/livox/imu']),
    ('urban1',    'urban1',    'mid360.yaml',   10,  ['--remap', '/velodyne_points_0:=/livox/lidar', '/imu/data:=/livox/imu']),
    ('urban2',    'urban2',    'mid360.yaml',   10,  ['--remap', '/rslidar_points:=/livox/lidar', '/imu_raw:=/livox/imu']),
]

NODE_PATTERN = 'lib/scan_voxel_model/scan_voxel_model_node'
PLAYER_PATTERN = 'bin/ros2 bag play'
# composed_pipeline prints this once both nodes are built (subscriptions
# exist) and handed to the executor, the bag is played only after it
READY_MARK = 'Intra-process zero-copy transport ACTIVE'
ROS_SETUP = ('source /opt/ros/jazzy/setup.bash && '
             f'source {PROJECT_DIR}/install/setup.bash && ')

# Children of the dataset being run, stopped by stop_active() on Ctrl+C
ACTIVE = {}


def ros_cmd(cmd):
    """bash -c with both ROS setups sourced."""
    return ['bash', '-c', ROS_SETUP + cmd]


def node_pid(launch_pid, timeout_s):
    """PID of the scan_voxel_model_node started by THIS launch, never a
    node left over from an earlier run"""
    for _ in range(timeout_s):
        r = subprocess.run(['pgrep', '-P', str(launch_pid), '-f', NODE_PATTERN],
                           capture_output=True, text=True)
        pids = r.stdout.split()
        if pids:
            return int(pids[0])
        time.sleep(1)
    return None


def wait_for_text(path, text, timeout_s):
    end = time.time() + timeout_s
    while time.time() < end:
        if path.exists() and text in path.read_text(errors='replace'):
            return True
        time.sleep(0.2)
    return False


def stale_processes():
    """Pipeline nodes or bag players still running, they would receive or
    publish the same topics and corrupt this run"""
    r = subprocess.run(['pgrep', '-af', f'{NODE_PATTERN}|{PLAYER_PATTERN}'],
                       capture_output=True, text=True)
    return [line for line in r.stdout.splitlines() if line.strip()]


def count_rows(log_path):
    """Data rows of a fusion_*.log / voxmap_*.log (header and # lines skipped)"""
    rows = [ln for ln in log_path.read_text().splitlines() if ln.strip() and not ln.startswith('#')]
    return max(len(rows) - 1, 0)


def scan_accounting(bag_path, play_args, out):
    """Every lidar scan of the bag must reach the model: bag -> L1 -> L2.
    L1 does not log the first scan (start time) nor the scan that seeds the
    ikd-Tree, and skips scans with no point left, the last scan may lack the
    IMU after it. L2 gets every L1 frame plus the ikd-Tree seed scan."""
    lidar_topic = next((a.split(':=')[0] for a in play_args if a.endswith(':=/livox/lidar')),
                       '/livox/lidar')
    info = yaml.safe_load((bag_path / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
    bag = next(t['message_count'] for t in info['topics_with_message_count']
               if t['topic_metadata']['name'] == lidar_topic)
    l1 = count_rows(next(iter(sorted(out.glob('fusion_*.log')))))
    l2 = count_rows(next(iter(sorted(out.glob('voxmap_*.log')))))
    log = (out / 'launch.log').read_text(errors='replace')
    skipped = log.count('No point, skip this scan') + log.count('Too few points, skip this scan')
    unexplained = bag - l1 - 2 - skipped
    lost = l1 + 1 - l2
    ok = lost == 0 and 0 <= unexplained <= 2
    text = (f'bag {bag} {lidar_topic} -> L1 {l1} (+1 first scan, +1 ikd-Tree seed, {skipped} empty '
            f'skipped, {unexplained} unexplained, 0..2 = edge scans without IMU) -> L2 {l2}, '
            f'lost between L1 and L2: {lost}')
    return ok, text, (bag, l1, l2, lost)


def verify_model(out):
    """verify_voxel_model.py checks on the exported model, its output text"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            ok = verify_voxel_model.verify(out, types.SimpleNamespace(prob_hit=0.75, clamp_max=1.5,
                                                                      examples=3))
        except Exception as e:  # a broken file must show up as a failed check
            print(f'  [FAIL] verify crashed: {type(e).__name__}: {e}')
            ok = False
    return ok, buf.getvalue()


def build_package():
    """colcon build the package before running, the benchmark always runs the
    newest code. Same command as COMMANDS.md, colcon output on the console"""
    print('[bench] colcon build scan_voxel_model (newest code)', flush=True)
    start = time.time()
    try:
        r = subprocess.run(['bash', '-c', 'source /opt/ros/jazzy/setup.bash && '
                            'colcon build --symlink-install --base-paths src/scan_voxel_model '
                            '--cmake-args -DCMAKE_BUILD_TYPE=Release'], cwd=PROJECT_DIR)
    except KeyboardInterrupt:
        sys.exit('\n[bench] interrupted during the build, nothing was run')
    if r.returncode != 0:
        sys.exit(f'[error] colcon build failed (exit {r.returncode}), nothing was run, models/ untouched')
    print(f'[bench] build OK in {time.time() - start:.0f} s', flush=True)


def stop_active():
    """Ctrl+C: stop the player, let the node write the model and exit,
    stop the monitor, so nothing is left running for the next benchmark"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl+C must not orphan the launch
    player = ACTIVE.get('player')
    if player and player.poll() is None:
        player.send_signal(signal.SIGINT)
    launch = ACTIVE.get('launch')
    if launch and launch.poll() is None:
        print('\n[bench] Ctrl+C: stopping the pipeline, the node writes the model first', flush=True)
        os.killpg(launch.pid, signal.SIGINT)
        try:
            launch.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(launch.pid, signal.SIGKILL)
            launch.wait()
    sysmon = ACTIVE.get('sysmon')
    if sysmon and sysmon.poll() is None:
        sysmon.send_signal(signal.SIGINT)
        try:
            sysmon.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sysmon.kill()
    if player and player.poll() is None:
        player.kill()
    ACTIVE.clear()


def play_bag(name, bag_path, play_args, args, env, out):
    """Play the bag into the pipeline. The player output goes to play.log,
    the console shows when the first scan reaches the pipeline and the
    progress, a big sqlite bag can take ~40 s before its first message.
    Returns play start, play end, scans integrated by Layer 2"""
    play_log = open(out / 'play.log', 'w')
    # --delay: the player's publishers are new, give discovery a moment to
    # match them with the node's subscriptions before the first message
    player = subprocess.Popen(
        ros_cmd(f'exec ros2 bag play {bag_path} --clock --delay 1 --rate {args.rate} '
                + ' '.join(play_args)),
        stdout=play_log, stderr=subprocess.STDOUT, env=env)
    ACTIVE['player'] = player
    start = time.time()
    scans, first, next_note = 0, None, 15.0
    with open(out / 'launch.log', errors='replace') as log:
        while player.poll() is None:
            time.sleep(1)
            scans += len(re.findall(r'\[VoxMap\] F\d+:', log.read()))
            elapsed = time.time() - start
            if first is None and scans:
                first = elapsed
                print(f'[{name}] first scan in the pipeline {elapsed:.0f} s after the player started',
                      flush=True)
                next_note = elapsed + 60
            elif elapsed >= next_note:
                if first is None:
                    print(f'[{name}] {elapsed:.0f} s, the player has not published yet '
                          '(bags with 1M+ messages like hk1/hk2 need ~40 s to start)', flush=True)
                    next_note += 15
                else:
                    print(f'[{name}] {elapsed:.0f} s, {scans} scans integrated', flush=True)
                    next_note += 60
        scans += len(re.findall(r'\[VoxMap\] F\d+:', log.read()))
    play_log.close()
    ACTIVE.pop('player', None)
    if player.returncode != 0:
        tail = (out / 'play.log').read_text(errors='replace').strip().splitlines()[-5:]
        print(f'[{name}] [warn] ros2 bag play exited with code {player.returncode}, play.log:',
              *tail, sep='\n    ', flush=True)
    return start, time.time(), scans


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def sh(cmd):
    return subprocess.run(['bash', '-c', cmd], capture_output=True, text=True).stdout.strip()


def write_metadata(out, name, start, play_start, play_end, target_hz):
    cpu = sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //'")
    meta = {
        'duration': int(time.time() - start),
        'play_start': int(play_start),
        'play_end': int(play_end),
        'target_hz': target_hz,
        'bag': name,
        'timestamp': sh('date -Iseconds'),
        'git_rev': sh(f'cd {PROJECT_DIR} && git rev-parse --short HEAD 2>/dev/null || echo unknown'),
        'cpu': cpu,
        'ncpu': os.cpu_count(),
        'kernel': os.uname().release,
        'ram_kb': sh("awk '/MemTotal/{print $2}' /proc/meminfo"),
        'governor': sh('cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown'),
    }
    (out / 'metadata.txt').write_text(''.join(f'{k}: {v}\n' for k, v in meta.items()))


def run_one(name, bag, config, lidar_hz, play_args, args, env):
    out = OUTPUT_DIR / name
    bag_path = BAG_DIR / bag
    target_hz = args.target_hz or lidar_hz
    print(f'\n════════ scan_voxel_model [{name}]  config={config}  rviz={args.rviz}  '
          f'deadline={1000.0 / target_hz:.0f} ms/scan ════════', flush=True)
    if not bag_path.exists():
        print(f'[skip] bag not found: {bag_path}')
        return False
    out.mkdir(parents=True)

    start = time.time()
    launch_log = open(out / 'launch.log', 'w')
    launch = subprocess.Popen(
        ros_cmd(f'exec ros2 launch scan_voxel_model scan_voxel_model.launch.py '
                f'config_file:={config} dataset_name:={name} output_dir:={OUTPUT_DIR} '
                f'rviz:={"true" if args.rviz else "false"}'),
        stdout=launch_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    ACTIVE['launch'] = launch

    pid = node_pid(launch.pid, 30)
    if pid is None:
        print('[skip] pipeline did not start, see launch.log')
        os.killpg(launch.pid, signal.SIGINT)
        launch.wait()
        ACTIVE.clear()
        return False

    # The bag starts only once the node is ready: a scan published before its
    # subscriptions exist is lost for good (volatile QoS), it cost the first
    # seconds of a bag on a busy machine
    if not wait_for_text(out / 'launch.log', READY_MARK, 60):
        print(f'[{name}] [error] pipeline not ready after 60 s, see launch.log', flush=True)
        stop_active()
        signal.signal(signal.SIGINT, signal.default_int_handler)
        launch_log.close()
        return False
    print(f'[{name}] pipeline ready ({time.time() - start:.1f} s)', flush=True)

    # accurate per-second CPU (delta from /proc), per-core, per-thread
    sysmon = subprocess.Popen([sys.executable, str(HERE / 'benchmark_sysmon.py'),
                               '--pid', str(pid), '--output', str(out / 'sysmon.csv'),
                               '--threads', str(out / 'threads.csv'), '--interval', '1'])
    ACTIVE['sysmon'] = sysmon

    print(f'[{name}] playing @ {args.rate}x', flush=True)
    play_start, play_end, scans = play_bag(name, bag_path, play_args, args, env, out)

    if scans == 0:
        # The idle exit only starts after a first scan, without one the node
        # would wait forever: stop it now and say where to look
        print(f'[{name}] [error] the bag ended but no scan reached the pipeline, '
              'check the topics / --remap in play.log and launch.log', flush=True)
        stop_active()
        signal.signal(signal.SIGINT, signal.default_int_handler)
        launch_log.close()
        return False

    # Layer 2 may still integrate the backlog of scans queued while it ran
    # slower than the lidar, then idle_timeout_sec after the last one the
    # node writes the model from the hash and exits, the launch with it.
    # Ctrl+C the node only if it never does
    print(f'[{name}] bag done, {scans} scans integrated so far, waiting for the backlog and the '
          'model export', flush=True)
    deadline = time.time() + args.export_timeout
    next_note = time.time() + 30
    while pid_alive(pid) and time.time() < deadline:
        time.sleep(1)
        if time.time() >= next_note:
            log = (out / 'launch.log').read_text(errors='replace')
            l1 = re.findall(r'\[Fusion\] Frame (\d+):', log)
            print(f'[{name}] {len(re.findall(r"\[VoxMap\] F\d+:", log))} scans integrated by L2, '
                  f'L1 sent ~{int(l1[-1]) + 1 if l1 else "?"}', flush=True)
            next_note += 30
    if pid_alive(pid):
        print(f'[{name}] [warn] no idle exit after {args.export_timeout}s, sending SIGINT')
        os.kill(pid, signal.SIGINT)
        while pid_alive(pid):
            time.sleep(1)
    try:
        launch.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(launch.pid, signal.SIGINT)
        launch.wait()
    launch_log.close()
    sysmon.send_signal(signal.SIGINT)
    try:
        sysmon.wait(timeout=10)
    except subprocess.TimeoutExpired:
        sysmon.kill()
    ACTIVE.clear()

    write_metadata(out, name, start, play_start, play_end, target_hz)
    report = subprocess.run([sys.executable, str(HERE / 'benchmark_analyze.py'), str(out)],
                            capture_output=True, text=True, env=dict(env, TARGET_HZ=str(target_hz)))
    model_yaml = out / 'voxel_model.yaml'
    model = model_yaml.read_text() if model_yaml.exists() else 'no voxel_model.yaml written\n'

    scans_ok, scans_text, scans_n = scan_accounting(bag_path, play_args, out)
    model_ok, model_text = verify_model(out)
    RESULTS[name] = {'scans_ok': scans_ok, 'scans_text': scans_text, 'scans_n': scans_n,
                     'model_ok': model_ok,
                     'model_fails': [ln.strip() for ln in model_text.splitlines() if '[FAIL]' in ln]}
    (out / f'{name}.md').write_text(
        report.stdout
        + f'\n## Scan accounting: {"PASS" if scans_ok else "FAIL"}\n\n{scans_text}\n'
        + f'\n## Model verification: {"PASS" if model_ok else "FAIL"}\n\n```text\n{model_text}```\n'
        + '\n## Voxel model\n```yaml\n' + model + '```\n')
    print(f'[{name}] scans [{"PASS" if scans_ok else "FAIL"}]: {scans_text}', flush=True)
    print(f'[{name}] model [{"PASS" if model_ok else "FAIL"}]: verify_voxel_model '
          + ('every check passed' if model_ok else '; '.join(RESULTS[name]['model_fails'])), flush=True)
    print(f'[{name}] report → {out / (name + ".md")}', flush=True)
    return True


def summary_row(name):
    """dataset | deadline | scans bag -> L1 -> L2 (lost) | L1 p50/p99 | L2 p50/p99 | voxels |
    dropped | model check | peak RAM | run time"""
    out = OUTPUT_DIR / name
    meta = {}
    if (out / 'metadata.txt').exists():
        for line in (out / 'metadata.txt').read_text().splitlines():
            if ':' in line:
                k, v = line.split(':', 1)
                meta[k.strip()] = v.strip()
    hz = float(meta.get('target_hz', 0) or 0)
    deadline = f'{1000.0 / hz:.0f}' if hz > 0 else '-'
    l1 = next(iter(sorted(out.glob('fusion_*.log'))), None)
    l2 = next(iter(sorted(out.glob('voxmap_*.log'))), None)
    l1_ms = column(read_csv_skip_comments(l1), 't_total_ms') if l1 else []
    l2_ms = column(read_csv_skip_comments(l2), 'total_ms') if l2 else []
    rss = column(read_csv_skip_comments(out / 'sysmon.csv'), 'rss_mb') if (out / 'sysmon.csv').exists() else []
    model = {}
    if (out / 'voxel_model.yaml').exists():
        for line in (out / 'voxel_model.yaml').read_text().splitlines():
            if ':' in line:
                k, v = line.split(':', 1)
                model[k.strip()] = v.strip()
    fmt = lambda v: f'{v:.2f}' if v else '-'
    res = RESULTS.get(name, {})
    if 'scans_n' in res:
        bag, n1, n2, lost = res['scans_n']
        scans = f'{bag} → {n1} → {n2} ({lost}) {"PASS" if res["scans_ok"] else "FAIL"}'
    else:
        scans = f'- → - → {len(l2_ms)}'
    check = ('PASS' if res.get('model_ok') else 'FAIL') if res else '-'
    return (f'| {name} | {deadline} | {scans} | {fmt(percentile(l1_ms, 50))} / {fmt(percentile(l1_ms, 99))} '
            f'| {fmt(percentile(l2_ms, 50))} / {fmt(percentile(l2_ms, 99))} '
            f'| {model.get("voxels_exported", "-")} / {model.get("voxels_total", "-")} '
            f'| {model.get("points_dropped_pool_full", "-")} | {check} '
            f'| {f"{max(rss):.0f}" if rss else "-"} | {model.get("run_time_sec", "-")} |')


def main():
    ap = argparse.ArgumentParser(description='L1 + L2 voxel model benchmark over every dataset')
    ap.add_argument('--rviz', action='store_true', help='open rviz for each run')
    ap.add_argument('--rate', type=float, default=1.0, help='ros2 bag play rate')
    ap.add_argument('--target-hz', type=float, default=0.0,
                    help='override the report deadline rate, default = the dataset lidar rate '
                         '(10 Hz -> 100 ms/scan, 100 Hz -> 10 ms/scan)')
    ap.add_argument('--only', default='', help='run a single dataset by NAME')
    ap.add_argument('--list', action='store_true', help='list dataset names')
    ap.add_argument('--export-timeout', type=int, default=900,
                    help='seconds to wait for the idle export after the bag ends')
    args = ap.parse_args()

    if args.list:
        print('\n'.join(d[0] for d in DATASETS))
        return
    if args.only and args.only not in [d[0] for d in DATASETS]:
        sys.exit(f'[error] unknown dataset "{args.only}", one of: {", ".join(d[0] for d in DATASETS)}')

    stale = stale_processes()
    if stale:
        pids = ' '.join(line.split()[0] for line in stale)
        sys.exit('[error] still running from an earlier run or another terminal, it would share the '
                 'topics with this run:\n    ' + '\n    '.join(s[:150] for s in stale) +
                 f'\n  stop it first:  kill -INT {pids}')

    build_package()

    # Every run starts from an empty models/ folder, models and logs of an
    # earlier run never mix with this one
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    OUTPUT_DIR.mkdir(parents=True)
    print(f'[bench] cleared {OUTPUT_DIR}/')

    env = os.environ.copy()
    # tcmalloc removes the multi-second malloc stalls on PCL/Eigen/ikd-Tree
    tcmalloc = sh("ldconfig -p 2>/dev/null | awk '/libtcmalloc_minimal\\.so/{print $NF; exit}'")
    if tcmalloc:
        env['LD_PRELOAD'] = tcmalloc
        print(f'[bench] tcmalloc: {tcmalloc}')
    else:
        print('[bench] tcmalloc NOT found → run: sudo apt install -y google-perftools (prevents stalls)')
    thp = sh('cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null')
    if thp and '[never]' not in thp:
        print('[warn] THP enabled — may cause stalls. Disable: '
              'echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled')
    if args.rviz:
        print('[warn] rviz runs next to the pipeline + bag on one machine and steals CPU, '
              'timing is cleaner without it')

    ran = []
    try:
        for name, bag, config, lidar_hz, play_args in DATASETS:
            if args.only and name != args.only:
                continue
            if run_one(name, bag, config, lidar_hz, play_args, args, env):
                ran.append(name)
    except KeyboardInterrupt:
        # The launch runs in its own session (so its node can export on
        # SIGINT without the terminal killing rviz first), Ctrl+C does not
        # reach it: stop it here or it keeps running after this script
        stop_active()
        sys.exit('[bench] interrupted, the pipeline is stopped, nothing left running')

    rows = [summary_row(n) for n in ran]
    table = ('# L1 + L2 voxel model benchmark\n\n'
             f'- rate {args.rate}x, rviz {"on" if args.rviz else "off"}, '
             f'{sh("date -Iseconds")}, git {sh(f"cd {PROJECT_DIR} && git rev-parse --short HEAD")}\n\n'
             '| dataset | deadline (ms) | scans bag → L1 → L2 (lost) | L1 p50 / p99 (ms) '
             '| L2 p50 / p99 (ms) | voxels exported / total | points dropped (pool) | model check '
             '| peak RAM (MB) | run time (s) |\n'
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n' + '\n'.join(rows) + '\n')
    (OUTPUT_DIR / 'benchmark_summary.md').write_text(table)

    print('\n═══════ scan_voxel_model — verdict ═══════')
    for name in ran:
        md = OUTPUT_DIR / name / f'{name}.md'
        if md.exists():
            print(f'■ {name}')
            for line in md.read_text().splitlines():
                if 'GATE-RATE' in line:
                    print('   ' + line)
            res = RESULTS.get(name, {})
            if res:
                print(f'   - SCANS [{"PASS" if res["scans_ok"] else "FAIL"}]: {res["scans_text"]}')
                print(f'   - MODEL [{"PASS" if res["model_ok"] else "FAIL"}]: '
                      + ('verify_voxel_model, every check passed' if res['model_ok']
                         else '; '.join(res['model_fails'])))
    print(f'\n{table}')
    print(f'Models + reports in: {OUTPUT_DIR}/')
    if not all(r['scans_ok'] and r['model_ok'] for r in RESULTS.values()) or len(RESULTS) < len(ran):
        sys.exit(1)


if __name__ == '__main__':
    main()
