#!/usr/bin/env python3
# =========================================================================
#   benchmark_analyze.py, per-cycle processing-time report for the 2-layer
#   mapping pipeline (Layer 1 FAST-LIO2 + Layer 2 VoxelHashMap).
#
#   Primary question: can each layer process a cycle fast enough to sustain
#   TARGET_HZ (default 100 Hz = 10 ms budget)?  The headline metric is
#       max sustainable Hz = 1000 / p99(processing_ms)
#
#   Inputs (raw dir, e.g. results/BENCHMARK_.../raw):
#      fusion_*.log   L1 per-frame timing (col 'total_ms')
#      voxmap_*.log   L2 per-frame timing (cols 'update_ms', 'total_ms', 'timestamp')
#      rss.csv        1 Hz RSS samples (secondary)
#      malloc.txt     bpftrace / ltrace counts (secondary)
#      metadata.txt   run info
#
#   Env overrides:
#      TARGET_HZ=100              target rate (deadline = 1000/TARGET_HZ ms)
#      BENCH_ALLOC_PASS / _FAIL   allocations/sec gate
#      BENCH_RSS_FAIL_MB_PER_MIN  memory-growth gate
#
#   Usage:  python3 benchmark_analyze.py <raw_dir>
# =========================================================================

import csv
import json
import os
import re
import sys
from io import StringIO
from pathlib import Path


def percentile(values, pct):
    if not values:
        return 0.0
    s = sorted(values)
    k = int(len(s) * pct / 100)
    return s[min(k, len(s) - 1)]


def read_csv_skip_comments(path, comment_prefix='#'):
    """Read a pipeline log. The C++ loggers write the column names as a
    '# Columns: a, b, c' comment (not a real CSV header), so pull the field
    names from there when present; otherwise the first non-comment line is
    the header (e.g. rss.csv)."""
    fieldnames = None
    data_lines = []
    with open(path) as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            if s.startswith(comment_prefix):
                m = re.match(r'#\s*Columns:\s*(.+)', s)
                if m:
                    fieldnames = [c.strip() for c in m.group(1).split(',')]
                continue
            data_lines.append(ln)
    if not data_lines:
        return []
    if fieldnames is None:
        reader = csv.DictReader(StringIO(''.join(data_lines)))
        reader.fieldnames = [n.strip() for n in reader.fieldnames or []]
        return list(reader)
    return list(csv.DictReader(StringIO(''.join(data_lines)),
                               fieldnames=fieldnames))


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def column(rows, name):
    out = []
    for row in rows:
        v = row.get(name)
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            pass
    return out


def parse_malloc(path):
    counts = {}
    if not Path(path).exists():
        return counts
    text = Path(path).read_text()
    for m in re.finditer(r'@(malloc|calloc|realloc|free):\s*(\d+)', text):
        counts[m.group(1)] = int(m.group(2))
    if counts:
        return counts
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[-1] in ('malloc', 'calloc', 'realloc', 'free'):
            try:
                counts[parts[-1]] = int(parts[-2])
            except ValueError:
                pass
    return counts


def parse_metadata(path):
    meta = {}
    if not Path(path).exists():
        return meta
    for line in Path(path).read_text().splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            meta[k.strip()] = v.strip()
    return meta


def achieved_hz(rows):
    """Median frame interval from the 'timestamp' column -> input rate.
    The L1 fusion log names it 'lidar_timestamp'."""
    ts = sorted(column(rows, 'timestamp') or column(rows, 'lidar_timestamp'))
    if len(ts) < 2:
        return 0.0
    dts = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    if not dts:
        return 0.0
    dts.sort()
    med = dts[len(dts) // 2]
    return 1.0 / med if med > 1e-9 else 0.0


class Analyzer:
    DEFAULTS = {'alloc_pass': 10, 'alloc_fail': 100, 'rss_fail_mb_per_min': 10}

    def __init__(self, raw_dir):
        self.raw = Path(raw_dir)
        self.meta = parse_metadata(self.raw / 'metadata.txt')
        self.duration = int(self.meta.get('duration',
                                          os.environ.get('DURATION', '300')))
        self.target_hz = float(os.environ.get('TARGET_HZ', '100'))
        self.deadline_ms = 1000.0 / self.target_hz if self.target_hz > 0 else 10.0
        self.thr = {k: float(os.environ.get(f'BENCH_{k.upper()}', v))
                    for k, v in self.DEFAULTS.items()}
        self.ncpu = int(float(self.meta.get('ncpu', 0) or 0))
        self.play_start = float(self.meta.get('play_start', 0) or 0)
        self.play_end = float(self.meta.get('play_end', 0) or 0)
        self.out = []
        self._l1_p99 = None
        self._l2_p99 = None
        self._alloc_rate = 0.0
        self._rss_delta_mb = 0.0
        self._leak_mb_min = 0.0

    # --- rate helpers -------------------------------------------------------

    def _rate_table(self, name, values):
        """Emit a p50/p95/p99/max + max-Hz + overrun row for one stage."""
        if not values:
            self.out.append(f"\n## {name} — no samples\n")
            return None
        p99 = percentile(values, 99)
        max_hz = 1000.0 / p99 if p99 > 1e-9 else float('inf')
        over = sum(1 for v in values if v > self.deadline_ms)
        over_pct = 100.0 * over / len(values)
        verdict = "PASS" if p99 <= self.deadline_ms else "FAIL"
        self.out.append(
            f"\n## {name} (ms/cycle)\n"
            "| p50 | p95 | p99 | max | count | max Hz (1000/p99) | "
            f">{self.deadline_ms:.0f}ms |\n"
            "|--|--|--|--|--|--|--|\n"
            f"| {percentile(values,50):.2f} | {percentile(values,95):.2f} "
            f"| {p99:.2f} | {max(values):.2f} | {len(values)} "
            f"| {max_hz:.0f} | {over}/{len(values)} ({over_pct:.2f}%) |\n"
            f"\n→ sustains **{max_hz:.0f} Hz** "
            f"(target {self.target_hz:.0f} Hz / {self.deadline_ms:.1f} ms): "
            f"**{verdict}**\n")
        return p99

    # --- sections -----------------------------------------------------------

    def analyze(self):
        self._header()
        self._analyze_l1()
        self._analyze_l2()
        self._analyze_combined()
        self._analyze_bandwidth()
        self._analyze_resources()
        self._analyze_threads()
        self._analyze_malloc()
        self._gates()
        return ''.join(self.out)

    def _header(self):
        self.out.append("# 2-Layer Mapping — Per-Cycle Benchmark\n\n")
        self.out.append(f"- Target: {self.target_hz:.0f} Hz "
                        f"(deadline {self.deadline_ms:.1f} ms/cycle)\n")
        if self.meta:
            hw = self.meta.get('cpu', 'unknown') or 'unknown'
            ncpu = f" ({self.ncpu} cores)" if self.ncpu else ""
            gov = self.meta.get('governor', '')
            self.out.append(f"- Hardware: {hw}{ncpu}\n")
            self.out.append(f"- Kernel: {self.meta.get('kernel', 'unknown')}"
                            f"{f' | governor: {gov}' if gov else ''}\n")
            self.out.append(f"- Git: {self.meta.get('git_rev', 'unknown')}\n")
            self.out.append(f"- Duration: {self.duration}s | "
                            f"malloc={self.meta.get('malloc_method', '?')}\n")

    def _analyze_l1(self):
        for path in sorted(self.raw.glob('fusion_*.log')) + \
                sorted(self.raw.glob('fusion_*.csv')):
            rows = read_csv_skip_comments(path)
            # the L1 fusion log names the per-frame total 't_total_ms'
            total = column(rows, 'total_ms') or column(rows, 't_total_ms')
            if not total:
                continue
            hz = achieved_hz(rows)
            self._l1_p99 = self._rate_table(f"Layer 1 (FAST-LIO2) — {path.name}", total)
            if hz:
                self.out.append(f"- input frame rate ≈ {hz:.1f} Hz\n")
            return

    def _analyze_l2(self):
        for path in sorted(self.raw.glob('voxmap_*.log')) + \
                sorted(self.raw.glob('voxmap_*.csv')):
            rows = read_csv_skip_comments(path)
            total = column(rows, 'total_ms')
            update = column(rows, 'update_ms')
            if not total:
                continue
            hz = achieved_hz(rows)
            self._l2_p99 = self._rate_table(
                f"Layer 2 (VoxelHashMap) — {path.name}", total)
            if update:
                self.out.append(
                    f"- raycast-only (update_ms) p99 = "
                    f"{percentile(update,99):.2f} ms\n")
            if hz:
                self.out.append(f"- input frame rate ≈ {hz:.1f} Hz\n")
            return

    def _analyze_combined(self):
        if self._l1_p99 is None or self._l2_p99 is None:
            return
        serial = self._l1_p99 + self._l2_p99            # single-thread worst case
        pipe = max(self._l1_p99, self._l2_p99)          # full-pipeline lower bound
        hz_serial = 1000.0 / serial if serial > 1e-9 else float('inf')
        hz_pipe = 1000.0 / pipe if pipe > 1e-9 else float('inf')
        v_serial = "PASS" if serial <= self.deadline_ms else "FAIL"
        self.out.append(
            "\n## Combined L1 + L2 per cycle\n"
            "| model | p99 (ms) | max Hz | vs target |\n|--|--|--|--|\n"
            f"| serial (L1+L2) | {serial:.2f} | {hz_serial:.0f} | {v_serial} |\n"
            f"| pipelined (max) | {pipe:.2f} | {hz_pipe:.0f} | "
            f"{'PASS' if pipe <= self.deadline_ms else 'FAIL'} |\n"
            "\n*serial = both layers on one thread (worst case); pipelined = "
            "L1/L2 on separate executor threads (best case). Reality is "
            "between, depending on core count.*\n")

    def _analyze_bandwidth(self):
        # written by benchmark_bandwidth.py (subscribes /livox_processed + /livox_map)
        path = self.raw / 'bandwidth.json'
        if not path.exists():
            return
        try:
            bw = json.loads(path.read_text())
        except (OSError, ValueError):
            return
        rows = []
        for topic in ('/livox_processed', '/livox_map'):
            s = bw.get(topic)
            if not s or not s.get('total_msgs'):
                continue
            rows.append(f"| {topic} | {s['avg_hz']:.1f} | "
                        f"{s['avg_msg_size_bytes']/1024:.1f} | "
                        f"{s['bandwidth_mbps']:.2f} | {s['total_size_mb']:.1f} |")
        if rows:
            self.out.append(
                "\n## Throughput / bandwidth (secondary)\n"
                "| topic | avg Hz | avg msg (KB) | Mbps | total (MB) |\n"
                "|--|--|--|--|--|\n" + "\n".join(rows) + "\n")

    def _window(self, rows):
        """Keep only rows whose 'epoch' is inside the bag-play window, so
        startup/drain idle does not deflate the CPU/RAM averages. Falls back
        to all rows when no window (old runs) or no epoch column."""
        if self.play_start <= 0 or self.play_end <= self.play_start:
            return rows
        kept = [r for r in rows
                if (lambda e: e is not None and self.play_start <= e <= self.play_end)
                (_to_float(r.get('epoch')))]
        return kept if len(kept) >= 2 else rows

    def _analyze_resources(self):
        # Prefer the new accurate sampler; fall back to the old rss.csv layout.
        sysmon = self.raw / 'sysmon.csv'
        legacy = self.raw / 'rss.csv'
        if sysmon.exists():
            self._resources_sysmon(read_csv_skip_comments(sysmon))
        elif legacy.exists():
            self._resources_legacy(read_csv_skip_comments(legacy))

    def _resources_sysmon(self, rows):
        rows = self._window(rows)
        cpu = column(rows, 'proc_cpu_pct')
        rss = column(rows, 'rss_mb')
        if not cpu and not rss:
            return
        self.out.append("\n## System Resources — CPU / cores / RAM\n")

        if cpu:
            ncpu = self.ncpu or 0
            avg, p95, mx = (sum(cpu) / len(cpu), percentile(cpu, 95), max(cpu))
            cores_avg = avg / 100.0
            cores_pk = mx / 100.0
            of = f" of {ncpu}" if ncpu else ""
            self.out.append(
                "\n### Process CPU (true per-second, delta from /proc)\n"
                "| avg | p95 | max | cores avg | cores peak |\n|--|--|--|--|--|\n"
                f"| {avg:.0f}% | {p95:.0f}% | {mx:.0f}% "
                f"| {cores_avg:.2f}{of} | {cores_pk:.2f}{of} |\n"
                "\n*100% = one full core; the pipeline is multi-threaded so this "
                "can exceed 100%.*\n")

        # whole-machine total: your task + OS + net + DDS (100% = ALL cores)
        sysv = column(rows, 'sys_cpu_pct')
        if sysv:
            ncpu = self.ncpu or 0
            savg, smax = sum(sysv) / len(sysv), max(sysv)
            cores = f" (≈{smax * ncpu / 100:.2f} of {ncpu} cores)" if ncpu else ""
            self.out.append(
                "\n### Whole-Pi CPU — your task **+ OS / net / DDS** "
                "(100% = all cores)\n"
                f"- system busy: **{savg:.0f}% avg | {smax:.0f}% max**{cores}\n"
                "\n*The single 'total CPU of the Pi while my task runs' figure — "
                "includes OS, WiFi, DDS, your SSH. The Process-CPU block above is "
                "your pipeline ALONE (100% = 1 core).*\n")

        # per-core busy (system-wide) — shows whether load is on 1 core or spread
        core_cols = sorted(
            (c for c in (rows[0].keys() if rows else [])
             if re.fullmatch(r'cpu\d+', c)),
            key=lambda c: int(c[3:]))
        if core_cols:
            self.out.append("\n### Per-core utilisation (system-wide)\n"
                            "| core | avg %busy | max %busy |\n|--|--|--|\n")
            busiest = (0.0, '')
            for c in core_cols:
                v = column(rows, c)
                if v:
                    self.out.append(
                        f"| {c} | {sum(v)/len(v):.0f} | {max(v):.0f} |\n")
                    if max(v) > busiest[0]:
                        busiest = (max(v), c)
            if busiest[1]:
                self.out.append(
                    f"\n→ **busiest single core: {busiest[0]:.0f}%** ({busiest[1]}) "
                    "in one 1s sample. One physical core caps at 100%; the OS "
                    "migrates threads so it isn't always the same core.\n")

        # thermal / frequency / throttle (Pi5)
        temp = column(rows, 'temp_c')
        fmin = column(rows, 'freq_mhz_min')
        fmax = column(rows, 'freq_mhz_max')
        thr = [str(r.get('throttled', '')).strip() for r in rows
               if str(r.get('throttled', '')).strip()]
        bits = [t for t in thr if t not in ('', '0x0')]
        if temp or fmax:
            self.out.append("\n### Thermal / frequency (Pi5)\n")
            if temp:
                self.out.append(
                    f"- CPU temp: {sum(temp)/len(temp):.1f}°C (avg) | "
                    f"{max(temp):.1f}°C (max)\n")
            if fmax:
                lo = min(fmin) if fmin else min(fmax)
                self.out.append(
                    f"- CPU freq: {lo:.0f}–{max(fmax):.0f} MHz observed "
                    f"(governor: {self.meta.get('governor', '?')})\n")
            if thr:
                self.out.append(
                    f"- Throttle: {'⚠ THROTTLED ('+bits[-1]+')' if bits else 'none (0x0)'}\n")
            elif not bits:
                self.out.append(
                    "- Throttle: n/a (vcgencmd blocked — add user to 'video' group)\n")

        self._emit_ram(rows, 'rss_mb', scale=1.0)

    def _resources_legacy(self, rows):
        rows = self._window(rows)
        self.out.append("\n## System Resources (CPU & RAM)\n")
        cpu = column(rows, 'cpu_percent')
        if cpu:
            self.out.append(
                f"- CPU Usage: {sum(cpu)/len(cpu):.1f}% (avg) | {max(cpu):.1f}% (max) "
                "*(legacy `ps %cpu` = lifetime average, not real per-second)*\n")
        self._emit_ram(rows, 'rss_kb', scale=1 / 1024.0)

    def _emit_ram(self, rows, col, scale):
        rss = [v * scale for v in column(rows, col)]
        if len(rss) < 2:
            return
        self._rss_delta_mb = rss[-1] - rss[0]
        epochs = column(rows, 'epoch')
        span_s = (epochs[-1] - epochs[0]) if len(epochs) >= 2 else len(rss)
        span_s = span_s if span_s > 0 else len(rss)
        # leak vs map-growth: a mapping pipeline grows RSS by design (the map);
        # a real leak keeps growing in the SECOND half too.
        half = len(rss) // 2
        if half >= 1 and len(epochs) >= 2:
            t2 = (epochs[-1] - epochs[half]) or 1
            self._leak_mb_min = (rss[-1] - rss[half]) * 60.0 / t2
        self.out.append("\n### Memory (RSS)\n")
        self.out.append(
            f"- RAM: {rss[0]:.1f} MB (start) → {rss[-1]:.1f} MB (end) "
            f"| {max(rss):.1f} MB (peak)\n"
            f"- RAM growth: {self._rss_delta_mb:+.1f} MB over {span_s:.0f}s "
            f"(2nd-half rate {self._leak_mb_min:+.1f} MB/min)\n")

    # Substring → human role. Fast-DDS/CycloneDDS DO name their threads
    # (recvUC/recvMC/dq./ev…); rclcpp does NOT name executor workers, so those
    # inherit the (15-char-truncated) binary name and are the "app pool".
    THREAD_ROLES = (
        (('recv', 'send', 'dq.', 'dq ', 'evuc', 'evmc', 'event', 'ddsi',
          'discovery', 'lease', 'gc.', 'shm', 'dchange'), 'DDS transport (network)'),
        (('rmw', 'rcl', 'rosout'), 'ROS middleware'),
        (('tf', 'timer'), 'ROS timers/tf'),
    )

    def _thread_role(self, comm, is_app_pool):
        c = comm.lower()
        for keys, role in self.THREAD_ROLES:
            if any(k in c for k in keys):
                return role
        return 'app + ROS2 executor workers' if is_app_pool else ''

    def _analyze_threads(self):
        path = self.raw / 'threads.csv'
        if not path.exists():
            return
        rows = read_csv_skip_comments(path)
        # group by comm: [count, sum_avg, busiest_peak]
        groups = {}
        for r in rows:
            avg = _to_float(r.get('cpu_pct_avg'))
            if avg is None:
                continue
            peak = _to_float(r.get('cpu_pct_peak')) or 0.0
            g = groups.setdefault(r.get('comm', '?'), [0, 0.0, 0.0])
            g[0] += 1
            g[1] += avg
            g[2] = max(g[2], peak)
        if not groups:
            return
        ordered = sorted(groups.items(), key=lambda kv: kv[1][1], reverse=True)
        # the heaviest non-DDS group = the app + executor worker pool
        app_pool = next((c for c, _ in ordered
                         if 'DDS' not in self._thread_role(c, False)
                         and self._thread_role(c, False) == ''), None)
        self.out.append(
            "\n## Threads by CPU — grouped (who uses the cores)\n"
            "| thread name | #thr | total avg % | ≈cores | avg/thr % | "
            "peak 1 thr % | role |\n|--|--|--|--|--|--|--|\n")
        # hide near-idle DDS/gc threads (round to 0%) — they're just noise
        shown = [g for g in ordered if g[1][1] >= 1.0] or ordered[:3]
        for comm, (n, tot, pk) in shown[:10]:
            role = self._thread_role(comm, comm == app_pool)
            per = tot / n if n else 0.0
            self.out.append(
                f"| {comm} | {n} | {tot:.0f}% | {tot/100:.2f} | {per:.0f}% "
                f"| {pk:.0f}% | {role} |\n")
        hidden = len(ordered) - len(shown[:10])
        hid = (f" {hidden} idle thread(s) <1% hidden." if hidden > 0 else "")
        self.out.append(
            "\n*This table is **your pipeline only** (not the whole Pi — that's the "
            "Per-core table). **total avg %** = all threads' averages added = "
            "**≈cores** of ONE core used (77% ⇒ 0.77 core); **avg/thr %** = per-thread "
            "share; **peak 1 thr %** = the busiest single thread's momentary spike "
            "(not comparable to the sum). Threads share one name because Linux "
            "truncates to 15 chars and rclcpp doesn't label executor workers — for "
            "per-stage cost (FAST-LIO vs VoxelHashMap) read the Layer 1 / Layer 2 "
            f"timing tables, NOT thread names.{hid}*\n")

    def _analyze_malloc(self):
        counts = parse_malloc(self.raw / 'malloc.txt')
        if not counts:
            return
        total = (counts.get('malloc', 0) + counts.get('calloc', 0)
                 + counts.get('realloc', 0))
        self._alloc_rate = total / self.duration if self.duration else 0
        self.out.append(
            "\n## Allocation rate (secondary)\n"
            "| malloc | calloc | realloc | free | allocs/sec |\n|--|--|--|--|--|\n"
            f"| {counts.get('malloc',0)} | {counts.get('calloc',0)} "
            f"| {counts.get('realloc',0)} | {counts.get('free',0)} "
            f"| {self._alloc_rate:.1f} |\n")

    def _gates(self):
        t = self.thr
        self.out.append("\n## Decision Gates\n\n")

        # GATE-RATE per layer + combined
        def rate_gate(label, p99):
            if p99 is None:
                return
            hz = 1000.0 / p99 if p99 > 1e-9 else float('inf')
            tag = "PASS" if p99 <= self.deadline_ms else "FAIL"
            self.out.append(f"- GATE-RATE {label} [{tag}]: p99 {p99:.2f} ms "
                            f"→ {hz:.0f} Hz (target {self.target_hz:.0f})\n")
        rate_gate("L1", self._l1_p99)
        rate_gate("L2", self._l2_p99)
        if self._l1_p99 is not None and self._l2_p99 is not None:
            rate_gate("L1+L2 serial", self._l1_p99 + self._l2_p99)

        if self._alloc_rate:
            r = self._alloc_rate
            tag = ("FAIL" if r > t['alloc_fail'] else
                   "PASS" if r < t['alloc_pass'] else "WARN")
            self.out.append(f"- GATE-ALLOC [{tag}]: {r:.0f} allocs/sec\n")

        # Leak gate uses the 2nd-half growth rate: a mapping pipeline grows RSS
        # by design (the accumulating map), so total growth is NOT a leak signal.
        # A genuine leak keeps climbing after the map has mostly filled.
        if self._rss_delta_mb > 0:
            mb_min = self._leak_mb_min
            tag = "FAIL" if mb_min > t['rss_fail_mb_per_min'] else "PASS"
            self.out.append(
                f"- GATE-MEM [{tag}]: {mb_min:.2f} MB/min (2nd-half; "
                f"total +{self._rss_delta_mb:.0f} MB is mostly map growth)\n")


def main():
    if len(sys.argv) != 2:
        print("usage: benchmark_analyze.py <raw_dir>", file=sys.stderr)
        sys.exit(2)
    print(Analyzer(sys.argv[1]).analyze(), end='')


if __name__ == '__main__':
    main()
