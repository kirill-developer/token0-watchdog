#!/usr/bin/env python3
"""Apple Silicon power wrapper: run a command under `powermetrics` -> Watts & Joules.

Usage:
    sudo python3 bench_power.py --out results/power_a.json -- \
        python3 -m nonattention.vision.run_vision_loop --frames-dir data/frames --gate off \
        --output results/run_a_baseline.json

    # No sudo, no powermetrics: only time the command (for testing).
    python3 bench_power.py --no-power --out results/power_dry.json -- sleep 1

When run via sudo, the wrapped command is executed as the invoking user
(SUDO_USER) so the user's Python env / Ollama / file ownership keep working.
Only `powermetrics` itself runs as root.
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Pure parsing / math (unit-tested with canned text, no sudo needed)
# --------------------------------------------------------------------------- #

_SAMPLE_HDR_RE = re.compile(r"\*\*\*\s*Sampled system activity.*?\(([\d.]+)\s*ms elapsed\)")
_COMBINED_RE = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")
_CPU_RE = re.compile(r"^\s*CPU Power:\s*([\d.]+)\s*mW", re.MULTILINE)
_GPU_RE = re.compile(r"^\s*GPU Power:\s*([\d.]+)\s*mW", re.MULTILINE)
_ANE_RE = re.compile(r"^\s*ANE Power:\s*([\d.]+)\s*mW", re.MULTILINE)


def parse_powermetrics(text: str) -> List[Dict[str, float]]:
    """Parse powermetrics text output into a list of samples.

    Each sample: {"power_mw": float, "interval_ms": float | None}.
    Uses `Combined Power (CPU + GPU + ANE)` when present, otherwise falls back
    to CPU + GPU + ANE Power lines within that sample block. A trailing,
    truncated sample (no power line yet, e.g. killed mid-write) is dropped.
    """
    # Split into per-sample blocks on the "*** Sampled system activity" header.
    headers = list(_SAMPLE_HDR_RE.finditer(text))
    blocks = []  # (interval_ms or None, block_text)
    if headers:
        for i, m in enumerate(headers):
            end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
            blocks.append((float(m.group(1)), text[m.end():end]))
    else:
        # No headers (unusual format): treat each Combined line as a sample.
        return [{"power_mw": float(v), "interval_ms": None} for v in _COMBINED_RE.findall(text)]

    samples: List[Dict[str, float]] = []
    for interval_ms, block in blocks:
        m = _COMBINED_RE.search(block)
        if m:
            power = float(m.group(1))
        else:
            parts = [r.search(block) for r in (_CPU_RE, _GPU_RE, _ANE_RE)]
            if not any(parts):
                continue  # truncated / empty block
            power = sum(float(p.group(1)) for p in parts if p)
        samples.append({"power_mw": power, "interval_ms": interval_ms})
    return samples


def trapezoid_energy_j(powers_w: Sequence[float], intervals_s: Sequence[float]) -> float:
    """Trapezoid-integrate power over time. intervals_s[i] is the duration of sample i;
    samples are placed at the cumulative end time of each interval (t0 = 0, P(0)=P[0])."""
    if not powers_w:
        return 0.0
    energy = 0.0
    prev_p = powers_w[0]
    for p, dt in zip(powers_w, intervals_s):
        energy += 0.5 * (prev_p + p) * dt
        prev_p = p
    return energy


def summarize(samples: List[Dict[str, float]], elapsed_sec: float,
              default_interval_ms: float = 1000.0) -> Dict[str, object]:
    """Compute summary power/energy stats from parsed samples."""
    powers_w = [s["power_mw"] / 1000.0 for s in samples]
    intervals_s = [((s.get("interval_ms") or default_interval_ms) / 1000.0) for s in samples]
    n = len(powers_w)
    avg_w = (sum(powers_w) / n) if n else 0.0
    peak_w = max(powers_w) if n else 0.0
    return {
        "elapsed_sec": round(elapsed_sec, 3),
        "sample_count": n,
        "avg_power_watts": round(avg_w, 4),
        "peak_power_watts": round(peak_w, 4),
        "min_power_watts": round(min(powers_w), 4) if n else 0.0,
        # Plan definition: avg W * wall-clock elapsed seconds.
        "total_energy_joules": round(avg_w * elapsed_sec, 3),
        # Sum of per-sample energy (each sample = average power over its interval).
        "sampled_energy_joules": round(sum(p * dt for p, dt in zip(powers_w, intervals_s)), 3),
        "trapezoid_energy_joules": round(trapezoid_energy_j(powers_w, intervals_s), 3),
        "sampled_duration_sec": round(sum(intervals_s), 3),
    }


# --------------------------------------------------------------------------- #
# Process orchestration
# --------------------------------------------------------------------------- #

def _sudo_user_ids() -> Optional[tuple]:
    """Return (uid, gid, user, home) of SUDO_USER if we are root via sudo."""
    if os.geteuid() != 0:
        return None
    uid, gid, user = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID"), os.environ.get("SUDO_USER")
    if not (uid and gid and user) or user == "root":
        return None
    try:
        import pwd
        home = pwd.getpwnam(user).pw_dir
    except Exception:
        home = os.path.expanduser("~" + user)
    return int(uid), int(gid), user, home


def _capped_extra_groups(user: str, gid: int) -> List[int]:
    """Return deduplicated supplementary groups capped to SC_NGROUPS_MAX (16 on macOS)."""
    raw = os.getgrouplist(user, gid)
    try:
        ngroups_max = os.sysconf("SC_NGROUPS_MAX")
    except (AttributeError, OSError, ValueError):
        ngroups_max = 16
    if not isinstance(ngroups_max, int) or ngroups_max <= 0:
        ngroups_max = 16
    deduped: List[int] = [gid]
    seen = {gid}
    for g in raw:
        if g not in seen:
            seen.add(g)
            deduped.append(g)
    return deduped[:ngroups_max]


def run_child(cmd: List[str]) -> int:
    """Run cmd, dropping privileges to SUDO_USER when possible. Returns exit code."""
    ids = _sudo_user_ids()
    kwargs: Dict[str, object] = {}
    if ids:
        uid, gid, user, home = ids
        env = dict(os.environ)
        env.update({"HOME": home, "USER": user, "LOGNAME": user})
        kwargs.update(user=uid, group=gid, env=env)
        try:
            kwargs["extra_groups"] = _capped_extra_groups(user, gid)
        except Exception:
            pass
        print(f"[bench_power] running child as {user} (uid={uid})", file=sys.stderr)
    try:
        return subprocess.call(cmd, **kwargs)
    except (OSError, ValueError) as exc:
        # CPython's _posixsubprocess.fork_exec raises ValueError("too many groups")
        # before setgroups(2) if len(extra_groups) > NGROUPS_MAX, and setgroups(2)
        # itself can raise OSError(EINVAL/EPERM/EACCES).
        if "extra_groups" in kwargs and (
            isinstance(exc, (PermissionError, ValueError))
            or exc.errno in (errno.EINVAL, errno.EPERM, errno.EACCES, None)
        ):
            kwargs.pop("extra_groups", None)
            return subprocess.call(cmd, **kwargs)
        raise


DEFAULT_SAMPLERS = "cpu_power,gpu_power,ane_power"
FALLBACK_SAMPLERS = "cpu_power,gpu_power"


def start_powermetrics(
    interval_ms: int, out_fh, samplers: str = DEFAULT_SAMPLERS
) -> subprocess.Popen:
    exe = shutil.which("powermetrics") or "/usr/bin/powermetrics"
    return subprocess.Popen(
        [exe, "--samplers", samplers, "-i", str(interval_ms)],
        stdout=out_fh, stderr=subprocess.STDOUT,
    )


def launch_powermetrics(
    interval_ms: int, raw_path: str, startup_wait: float = 0.2
) -> Tuple[subprocess.Popen, object, str]:
    """Start powermetrics, falling back to cpu_power,gpu_power if ane_power fails."""
    last_err = ""
    for idx, samplers in enumerate((DEFAULT_SAMPLERS, FALLBACK_SAMPLERS)):
        raw_fh = open(raw_path, "w")
        proc = start_powermetrics(interval_ms, raw_fh, samplers=samplers)
        time.sleep(startup_wait)
        rc = proc.poll()
        if rc is None:
            return proc, raw_fh, samplers
        raw_fh.close()
        try:
            with open(raw_path, "r", errors="replace") as fh:
                last_err = fh.read().strip()
        except OSError:
            last_err = ""
        if idx == 0:
            print(
                f"[bench_power] powermetrics exited ({rc}) with samplers={samplers}; "
                f"retrying with {FALLBACK_SAMPLERS}",
                file=sys.stderr,
            )
    raise RuntimeError(
        f"powermetrics failed to start (last output: {last_err or 'empty'})"
    )


def stop_powermetrics(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)  # lets powermetrics flush its last sample
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _chown_to_sudo_user(path: str) -> None:
    ids = _sudo_user_ids()
    if ids:
        try:
            os.chown(path, ids[0], ids[1])
        except OSError:
            pass


def _makedirs_for_user(dir_path: str) -> None:
    """Create dir_path and chown any newly created directories to SUDO_USER."""
    dir_path = os.path.abspath(dir_path)
    missing: List[str] = []
    cur = dir_path
    while cur and not os.path.exists(cur):
        missing.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    os.makedirs(dir_path, exist_ok=True)
    for d in reversed(missing):
        _chown_to_sudo_user(d)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        own, cmd = argv[:i], argv[i + 1:]
    else:
        own, cmd = argv, []

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output JSON path (e.g. results/power_a.json)")
    ap.add_argument("--interval-ms", type=int, default=1000, help="powermetrics sample interval")
    ap.add_argument("--no-power", "--dry", dest="no_power", action="store_true",
                    help="Do not run powermetrics; only time the command (no sudo needed)")
    ap.add_argument("--raw-log", default=None,
                    help="Where to keep raw powermetrics text (default: <out>.powermetrics.txt)")
    ap.add_argument("--label", default=None, help="Optional label stored in the JSON")
    args = ap.parse_args(own)
    if not cmd:
        ap.error("missing command after `--`")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    _makedirs_for_user(out_dir)

    pm_proc = None
    raw_path = None
    raw_fh = None
    active_samplers = None
    if not args.no_power:
        if os.geteuid() != 0:
            print("[bench_power] powermetrics requires root: run with sudo, or pass --no-power", file=sys.stderr)
            return 2
        raw_path = args.raw_log or (os.path.splitext(args.out)[0] + ".powermetrics.txt")
        _makedirs_for_user(os.path.dirname(os.path.abspath(raw_path)))
        try:
            pm_proc, raw_fh, active_samplers = launch_powermetrics(args.interval_ms, raw_path)
        except RuntimeError as exc:
            _chown_to_sudo_user(raw_path)
            print(f"[bench_power] ERROR: {exc}", file=sys.stderr)
            return 2

    print(f"[bench_power] running: {' '.join(cmd)}", file=sys.stderr)
    t0 = time.monotonic()
    rc = 1
    try:
        rc = run_child(cmd)
    except KeyboardInterrupt:
        rc = 130
    finally:
        elapsed = time.monotonic() - t0
        if pm_proc is not None:
            stop_powermetrics(pm_proc)
            raw_fh.close()

    samples: List[Dict[str, float]] = []
    if raw_path:
        with open(raw_path, "r", errors="replace") as fh:
            samples = parse_powermetrics(fh.read())
        _chown_to_sudo_user(raw_path)

    result: Dict[str, object] = {
        "label": args.label,
        "command": cmd,
        "exit_code": rc,
        "power_measured": not args.no_power,
        "samplers": active_samplers,
        "interval_ms": args.interval_ms,
        "raw_log": raw_path,
    }
    result.update(summarize(samples, elapsed, args.interval_ms))
    if not args.no_power and not samples:
        print("[bench_power] WARNING: no power samples parsed from powermetrics output", file=sys.stderr)

    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    _chown_to_sudo_user(args.out)

    print(f"[bench_power] elapsed={result['elapsed_sec']}s samples={result['sample_count']} "
          f"avg={result['avg_power_watts']}W peak={result['peak_power_watts']}W "
          f"energy={result['total_energy_joules']}J -> {args.out}", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
