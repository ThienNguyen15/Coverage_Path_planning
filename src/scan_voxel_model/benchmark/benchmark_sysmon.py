#!/usr/bin/env python3
# =========================================================================
#   benchmark_sysmon.py — accurate 1 Hz system monitor for the mapping
#   pipeline on Raspberry Pi 5 (and any Linux).
#
#   WHY THIS EXISTS:
#     The old sampler used `ps -o %cpu`, which reports a LIFETIME average
#     ((utime+stime)/elapsed since start), NOT the per-second load. Sampling
#     it every second therefore yields a slowly-converging running average,
#     not real CPU usage. This monitor computes the TRUE per-interval CPU
#     from /proc DELTAS instead, plus the per-core / per-thread / thermal
#     detail needed to answer "how many cores does the pipeline use on Pi5".
#
#   Per interval it records:
#     - proc_cpu_pct : process CPU over the interval (sum of all threads;
#                      can exceed 100% on multi-core; /100 = cores used)
#     - rss_mb       : resident memory
#     - sys_cpu_pct  : whole-system busy (all cores), from /proc/stat
#     - cpuN         : per-core %busy for every core (0..nproc-1)
#     - temp_c       : max thermal zone (Pi5: /sys/class/thermal)
#     - freq_mhz_min/max : per-core scaling_cur_freq spread (governor effect)
#     - throttled    : vcgencmd get_throttled bitmask (n/a if /dev/vcio blocked)
#   At exit it also writes a per-thread breakdown (threads.csv): which named
#   threads (ROS 2 executor, DDS, ...) consumed the cores.
#
#   Usage:
#     benchmark_sysmon.py --pid PID --output sysmon.csv --threads threads.csv
#                         [--interval 1.0]
# =========================================================================

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

CLK_TCK = os.sysconf('SC_CLK_TCK') or 100


def list_cpus():
    cpus = []
    try:
        with open('/proc/stat') as f:
            for ln in f:
                if re.match(r'cpu\d+ ', ln):
                    cpus.append(int(ln.split()[0][3:]))
    except OSError:
        pass
    return sorted(cpus)


def read_cpu_jiffies():
    """{cpu_index_or_'all': (busy_jiffies, total_jiffies)} from /proc/stat."""
    out = {}
    try:
        with open('/proc/stat') as f:
            for ln in f:
                if not ln.startswith('cpu'):
                    continue
                parts = ln.split()
                tag = parts[0]
                vals = [int(x) for x in parts[1:]]
                if len(vals) < 5:
                    continue
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle+iowait
                total = sum(vals)
                key = 'all' if tag == 'cpu' else int(tag[3:])
                out[key] = (total - idle, total)
    except OSError:
        pass
    return out


def read_proc_ticks(pid):
    """(utime+stime) jiffies for the whole process (all threads aggregated)."""
    try:
        with open(f'/proc/{pid}/stat') as f:
            data = f.read()
        rest = data[data.rfind(')') + 2:].split()
        return int(rest[11]) + int(rest[12])          # utime + stime
    except (OSError, IndexError, ValueError):
        return None


def read_rss_kb(pid):
    try:
        with open(f'/proc/{pid}/status') as f:
            for ln in f:
                if ln.startswith('VmRSS:'):
                    return int(ln.split()[1])
    except OSError:
        pass
    return 0


def read_thread_ticks(pid):
    """{tid: (comm, utime+stime)} for every thread of the process."""
    out = {}
    taskdir = f'/proc/{pid}/task'
    try:
        tids = os.listdir(taskdir)
    except OSError:
        return out
    for tid in tids:
        try:
            with open(f'{taskdir}/{tid}/stat') as f:
                data = f.read()
            rest = data[data.rfind(')') + 2:].split()
            ticks = int(rest[11]) + int(rest[12])
            try:
                with open(f'{taskdir}/{tid}/comm') as cf:
                    comm = cf.read().strip()
            except OSError:
                comm = '?'
            out[tid] = (comm, ticks)
        except (OSError, IndexError, ValueError):
            continue
    return out


def read_temp_c():
    hi = None
    base = Path('/sys/class/thermal')
    if not base.is_dir():
        return None
    for zone in base.glob('thermal_zone*/temp'):
        try:
            v = int(zone.read_text().strip()) / 1000.0
            hi = v if hi is None else max(hi, v)
        except (OSError, ValueError):
            continue
    return hi


def read_freq_mhz():
    lo = hi = None
    for f in Path('/sys/devices/system/cpu').glob('cpu*/cpufreq/scaling_cur_freq'):
        try:
            v = int(f.read_text().strip()) / 1000.0
            lo = v if lo is None else min(lo, v)
            hi = v if hi is None else max(hi, v)
        except (OSError, ValueError):
            continue
    return lo, hi


def throttle_probe():
    """Return a reader() for vcgencmd throttle bitmask, or None if unavailable
    (e.g. user not in 'video' group → /dev/vcio blocked on Pi)."""
    def reader():
        try:
            r = subprocess.run(['vcgencmd', 'get_throttled'],
                               capture_output=True, text=True, timeout=1)
            m = re.search(r'throttled=(0x[0-9a-fA-F]+)', r.stdout)
            return m.group(1) if m else ''
        except Exception:
            return ''
    return reader() != '' and reader or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pid', type=int, required=True)
    ap.add_argument('--output', required=True, help='time-series CSV')
    ap.add_argument('--threads', default='', help='per-thread totals CSV (on exit)')
    ap.add_argument('--interval', type=float, default=1.0)
    args = ap.parse_args()

    pid = args.pid
    cpus = list_cpus()
    thr_reader = throttle_probe()

    stop = {'now': False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__('now', True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__('now', True))

    # per-thread accumulators: tid -> [comm, total_busy_ticks, peak_pct, samples]
    thr_acc = {}
    prev_thr = read_thread_ticks(pid)
    prev_proc = read_proc_ticks(pid)
    prev_cpu = read_cpu_jiffies()
    t_prev = time.monotonic()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    f = open(args.output, 'w', buffering=1)
    cols = (['epoch', 'proc_cpu_pct', 'rss_mb', 'sys_cpu_pct']
            + [f'cpu{c}' for c in cpus]
            + ['temp_c', 'freq_mhz_min', 'freq_mhz_max', 'throttled'])
    f.write(','.join(cols) + '\n')

    while not stop['now']:
        time.sleep(args.interval)
        if not Path(f'/proc/{pid}').exists():
            break

        now = time.monotonic()
        dt = max(now - t_prev, 1e-6)
        t_prev = now

        # --- process CPU (delta) ---
        cur_proc = read_proc_ticks(pid)
        if cur_proc is None:
            break
        proc_pct = 100.0 * (cur_proc - prev_proc) / (CLK_TCK * dt)
        prev_proc = cur_proc

        # --- per-core + system busy (delta) ---
        cur_cpu = read_cpu_jiffies()
        sys_pct = 0.0
        core_pct = []
        a = cur_cpu.get('all'); b = prev_cpu.get('all')
        if a and b and (a[1] - b[1]) > 0:
            sys_pct = 100.0 * (a[0] - b[0]) / (a[1] - b[1])
        for c in cpus:
            x = cur_cpu.get(c); y = prev_cpu.get(c)
            if x and y and (x[1] - y[1]) > 0:
                core_pct.append(100.0 * (x[0] - y[0]) / (x[1] - y[1]))
            else:
                core_pct.append(0.0)
        prev_cpu = cur_cpu

        # --- per-thread (delta + accumulate) ---
        cur_thr = read_thread_ticks(pid)
        for tid, (comm, ticks) in cur_thr.items():
            if tid in prev_thr:
                d = ticks - prev_thr[tid][1]
                pct = 100.0 * d / (CLK_TCK * dt)
                acc = thr_acc.setdefault(tid, [comm, 0.0, 0.0, 0])
                acc[0] = comm
                acc[1] += d
                acc[2] = max(acc[2], pct)
                acc[3] += 1
        prev_thr = cur_thr

        rss_mb = read_rss_kb(pid) / 1024.0
        temp = read_temp_c()
        fmin, fmax = read_freq_mhz()
        thr = thr_reader() if thr_reader else ''

        row = ([str(int(time.time())), f'{proc_pct:.1f}', f'{rss_mb:.1f}',
                f'{sys_pct:.1f}']
               + [f'{p:.1f}' for p in core_pct]
               + [f'{temp:.1f}' if temp is not None else '',
                  f'{fmin:.0f}' if fmin is not None else '',
                  f'{fmax:.0f}' if fmax is not None else '',
                  thr])
        f.write(','.join(row) + '\n')

    f.close()

    # --- per-thread totals on exit ---
    if args.threads and thr_acc:
        rows = []
        for tid, (comm, ticks, peak, n) in thr_acc.items():
            secs = n * args.interval
            avg = 100.0 * ticks / (CLK_TCK * secs) if secs > 0 else 0.0
            rows.append((avg, tid, comm, peak, n))
        rows.sort(reverse=True)
        with open(args.threads, 'w') as tf:
            tf.write('tid,comm,cpu_pct_avg,cpu_pct_peak,samples\n')
            for avg, tid, comm, peak, n in rows:
                tf.write(f'{tid},{comm},{avg:.1f},{peak:.1f},{n}\n')


if __name__ == '__main__':
    main()
