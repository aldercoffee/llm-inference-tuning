#!/usr/bin/env python3
"""Record the machine while you measure, and sum a stretch of time up (standard library only).

  log      every --interval seconds: each NVIDIA GPU via one long-running `nvidia-smi dmon` (power W, temperatures,
           SM %, memory-bus %, clocks, VRAM MB, PCIe rx/tx MB/s) plus throttle reasons and PCIe link every 5 s,
           and the computer's CPU % and RAM in use. Long-format CSV: epoch_time,source,metric,value. Ctrl+C stops.
  summary  mean / max per metric between two times, and energy (J) from power for each GPU.

  python hw_log.py log --out run.csv
  python hw_log.py summary run.csv --from 1765300000 --to 1765300060
  python hw_log.py summary run.csv --windows aba.json      # the windows aba_bench.py --json wrote

Without nvidia-smi only the CPU and RAM are logged. CPU/RAM readings work on Windows and Linux.
"""
import argparse
import csv
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time

DMON = {"pwr": "power_w", "gtemp": "temp_c", "mtemp": "mem_temp_c", "sm": "sm_pct", "mem": "mem_bw_pct",
        "mclk": "mem_clock_mhz", "pclk": "sm_clock_mhz", "fb": "vram_mb", "rxpci": "pcie_rx_mbs", "txpci": "pcie_tx_mbs"}
REASONS = {0x4: "power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "power_brake"}


class Host:
    """CPU % since the last call, and RAM in use (MB)."""

    def __init__(self):
        self.last = self._cpu_times()

    @staticmethod
    def _cpu_times():
        if os.name == "nt":
            i, k, u = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(i), ctypes.byref(k), ctypes.byref(u)):
                return i.value, k.value + u.value
            return None
        try:
            v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
            return v[3] + (v[4] if len(v) > 4 else 0), sum(v)
        except OSError:
            return None

    def cpu(self):
        now, prev = self._cpu_times(), self.last
        self.last = now
        if not now or not prev or now[1] <= prev[1]:
            return None
        return round(100 * (1 - (now[0] - prev[0]) / (now[1] - prev[1])), 1)

    @staticmethod
    def ram_used_mb():
        if os.name == "nt":
            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("pt", ctypes.c_ulonglong), ("pa", ctypes.c_ulonglong),
                            ("vt", ctypes.c_ulonglong), ("va", ctypes.c_ulonglong), ("ve", ctypes.c_ulonglong)]
            m = MS()
            m.l = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return round((m.total - m.avail) / 2 ** 20)
            return None
        try:
            info = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
            return round((info["MemTotal"] - info["MemAvailable"]) / 1024)
        except (OSError, KeyError):
            return None


def log(a):
    f = open(a.out, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    lock = threading.Lock()
    stop = threading.Event()

    def put(src, metric, value):
        if value is None:
            return
        with lock:
            w.writerow([f"{time.time():.2f}", src, metric, value])

    exe = shutil.which("nvidia-smi")
    procs = []
    if exe:
        def dmon():
            p = subprocess.Popen([exe, "dmon", "-s", "pucmt", "-d", str(max(1, round(a.interval)))],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            procs.append(p)
            names = None
            for line in p.stdout:
                s = line.strip()
                if s.startswith("#"):
                    words = s.lstrip("#").split()
                    if words and words[0].lower() == "gpu":
                        names = [x.lower() for x in words]
                    continue
                v = s.split()
                if not names or len(v) != len(names):
                    continue
                for n, x in zip(names[1:], v[1:]):
                    if n in DMON and x != "-":
                        put(f"gpu{v[0]}", DMON[n], x)

        def extra():
            field = "clocks_event_reasons.active"
            while not stop.wait(5):
                q = [exe, "--query-gpu=index,pcie.link.gen.current,pcie.link.width.current," + field, "--format=csv,noheader,nounits"]
                r = subprocess.run(q, capture_output=True, text=True)
                if r.returncode and field != "clocks_throttle_reasons.active":
                    field = "clocks_throttle_reasons.active"
                    continue
                for line in r.stdout.strip().splitlines():
                    idx, gen, width, mask = [x.strip() for x in line.split(",")]
                    put(f"gpu{idx}", "pcie_link", f"Gen{gen}x{width}")
                    try:
                        m = int(mask, 16)
                        put(f"gpu{idx}", "throttle", "+".join(n for b, n in REASONS.items() if m & b) or "none")
                    except ValueError:
                        pass
        threading.Thread(target=dmon, daemon=True).start()
        threading.Thread(target=extra, daemon=True).start()
    else:
        print("nvidia-smi not found: logging CPU and RAM only", file=sys.stderr)
    host = Host()
    print(f"logging to {a.out} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(a.interval)
            put("host", "cpu_pct", host.cpu())
            put("host", "ram_used_mb", host.ram_used_mb())
            with lock:
                f.flush()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for p in procs:
            p.terminate()
        f.close()


def summary(a):
    rows = []
    for r in csv.reader(open(a.csv, encoding="utf-8")):
        if len(r) == 4:
            rows.append((float(r[0]), r[1], r[2], r[3]))
    windows = []
    if a.windows:
        for wdw in json.load(open(a.windows)).get("windows", []):
            windows.append((f"round {wdw['round']} {wdw['variant']}", wdw["t0"], wdw["t1"]))
    else:
        t0 = a.from_ if a.from_ is not None else min(r[0] for r in rows)
        t1 = a.to if a.to is not None else max(r[0] for r in rows)
        windows.append(("window", t0, t1))
    for label, t0, t1 in windows:
        print(f"\n== {label}: {t1 - t0:.1f} s")
        series = {}
        texts = {}
        for t, src, m, v in rows:
            if t0 <= t <= t1:
                try:
                    x = float(v)
                except ValueError:
                    texts.setdefault((src, m), set()).add(v)
                    continue
                series.setdefault((src, m), []).append((t, x))
        for (src, m), pts in sorted(series.items()):
            vals = [v for _, v in pts]
            line = f"{src:<6}{m:<16} mean {sum(vals) / len(vals):10.1f}   max {max(vals):10.1f}"
            if m == "power_w" and len(pts) > 1:
                e = sum((pts[i + 1][0] - pts[i][0]) * (pts[i][1] + pts[i + 1][1]) / 2 for i in range(len(pts) - 1))
                line += f"   energy {e:,.0f} J"
            print(line)
        for (src, m), vs in sorted(texts.items()):
            print(f"{src:<6}{m:<16} {', '.join(sorted(vs))}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    l = s.add_parser("log")
    l.add_argument("--out", required=True)
    l.add_argument("--interval", type=float, default=1.0)
    l.set_defaults(fn=log)
    m = s.add_parser("summary")
    m.add_argument("csv")
    m.add_argument("--from", dest="from_", type=float)
    m.add_argument("--to", type=float)
    m.add_argument("--windows", help="JSON from aba_bench.py --json: one summary per round and variant")
    m.set_defaults(fn=summary)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
