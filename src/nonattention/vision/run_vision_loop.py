"""1-FPS replay runner (plan section 4D).

Usage:
    python3 -m nonattention.vision.run_vision_loop --frames-dir data/frames --gate on --output results/run_b.json
    python3 src/run_vision_loop.py --gate off ...   (also works as a plain script)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python3 src/run_vision_loop.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nonattention.vision.pixel_gate import PixelDiffGate  # noqa: E402
from nonattention.vision.vision_client import (  # noqa: E402
    MockVisionClient,
    ModelNotFoundError,
    VisionClient,
)

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def list_frames(frames_dir: str | os.PathLike) -> list[Path]:
    d = Path(frames_dir)
    if not d.is_dir():
        raise SystemExit(f"frames dir not found: {d}")
    frames = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not frames:
        raise SystemExit(f"no frames in {d}")
    return frames


def load_ground_truth(path: str | os.PathLike | None) -> dict | None:
    if not path or not Path(path).is_file():
        return None
    with open(path) as f:
        return json.load(f)


def compute_recall(alert_frames: list[int], gt: dict | None, n_frames: int) -> dict | None:
    if not gt:
        return None
    alerts = set(alert_frames)
    events = [e for e in gt.get("events", []) if e["start"] < n_frames]
    per_event = []
    for e in events:
        hits = sorted(i for i in alerts if e["start"] <= i <= e["end"])
        per_event.append(
            {
                "name": e.get("name"),
                "start": e["start"],
                "end": e["end"],
                "caught": bool(hits),
                "first_alert_frame": hits[0] if hits else None,
            }
        )
    event_frames = {i for i in gt.get("event_frames", []) if i < n_frames}
    caught = sum(1 for e in per_event if e["caught"])
    tp = len(event_frames & alerts)
    fp = sorted(alerts - event_frames)
    return {
        "events_total": len(per_event),
        "events_caught": caught,
        "event_recall": (caught / len(per_event)) if per_event else None,
        "event_frames_total": len(event_frames),
        "event_frames_alerted": tp,
        "frame_recall": (tp / len(event_frames)) if event_frames else None,
        "precision": (tp / len(alerts)) if alerts else None,
        "false_alert_frames": fp,
        "per_event": per_event,
    }


def run(
    frames_dir,
    gate_mode: str = "off",
    fps: float = 1.0,
    diff_threshold: float = 0.02,
    heartbeat_sec: float = 60.0,
    limit: int | None = None,
    ground_truth=None,
    client=None,
    verbose: bool = True,
    warmup: bool = False,
    vision_mode: str = "binary",
    log_odds_threshold: float = -2.5,
) -> dict:
    frames = list_frames(frames_dir)
    if limit is not None and limit > 0:
        frames = frames[:limit]
    gt = load_ground_truth(ground_truth)
    if client is None:
        client = VisionClient()
    gate = (
        PixelDiffGate(diff_threshold=diff_threshold, heartbeat_sec=heartbeat_sec)
        if gate_mode == "on"
        else None
    )
    tick = (1.0 / fps) if (fps and fps > 0) else 0.0

    warmup_ms: float | None = None
    warmup_error: str | None = None
    if warmup and frames:
        if isinstance(client, MockVisionClient):
            client.current_idx = None
        try:
            if vision_mode == "gut-logodds":
                _, w_lat, _ = client.classify_gut_logodds(
                    frames[0].read_bytes(), threshold=log_odds_threshold
                )
            else:
                _, w_lat = client.classify(frames[0].read_bytes())
            warmup_ms = round(w_lat, 2)
            if verbose:
                print(f"warmup complete in {warmup_ms:.1f} ms", file=sys.stderr, flush=True)
        except ModelNotFoundError:
            raise
        except Exception as exc:
            warmup_error = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"warmup failed: {warmup_error}", file=sys.stderr, flush=True)

    log, gate_ms, vision_ms, alert_frames, tick_lateness_ms = [], [], [], [], []
    vision_calls = skipped = errors = tick_overruns = 0
    t_start = time.perf_counter()

    for idx, path in enumerate(frames):
        tick_start = time.perf_counter()
        frame_time = (idx / fps) if (fps and fps > 0) else float(idx)
        entry: dict = {"frame": idx, "file": path.name, "frame_time_sec": round(frame_time, 4)}
        wake, reason = True, "gate_off"

        if gate is not None:
            g0 = time.perf_counter()
            wake, reason = gate.check(str(path), now=frame_time)
            dt = (time.perf_counter() - g0) * 1000.0
            gate_ms.append(dt)
            entry["gate_ms"] = round(dt, 4)
        entry["woke"], entry["reason"] = bool(wake), reason

        if wake:
            if isinstance(client, MockVisionClient):
                client.current_idx = idx
            t_call = time.perf_counter()
            gut_meta = None
            try:
                if vision_mode == "gut-logodds":
                    label, lat, gut_meta = client.classify_gut_logodds(
                        path.read_bytes(), threshold=log_odds_threshold
                    )
                else:
                    label, lat = client.classify(path.read_bytes())
            except ModelNotFoundError:
                raise
            except Exception as exc:
                label, lat = "UNKNOWN", (time.perf_counter() - t_call) * 1000.0
                entry["error"] = f"{type(exc).__name__}: {exc}"
                errors += 1
            vision_calls += 1
            vision_ms.append(lat)
            entry["label"], entry["vision_ms"] = label, round(lat, 2)
            if gut_meta is not None:
                entry["p_alert"] = (
                    round(gut_meta["p_alert"], 6) if gut_meta.get("p_alert") is not None else None
                )
                entry["p_pass"] = (
                    round(gut_meta["p_pass"], 6) if gut_meta.get("p_pass") is not None else None
                )
                entry["log_odds"] = (
                    round(gut_meta["log_odds"], 4) if gut_meta.get("log_odds") is not None else None
                )
            if label == "ALERT":
                alert_frames.append(idx)
                print(f"[ACTION] Event detected on frame {idx}", flush=True)
        else:
            skipped += 1
            entry["label"] = None

        tick_elapsed = time.perf_counter() - tick_start
        if tick > 0:
            remaining = tick - tick_elapsed
            if remaining > 0:
                lateness = 0.0
                time.sleep(remaining)
            else:
                lateness = (-remaining) * 1000.0
                tick_overruns += 1
        else:
            lateness = 0.0
        tick_lateness_ms.append(lateness)
        entry["tick_lateness_ms"] = round(lateness, 2)

        if verbose:
            print(
                f"frame {idx:03d} wake={entry['woke']!s:5} reason={reason} "
                f"label={entry['label']} vision_ms={entry.get('vision_ms', '-')}",
                file=sys.stderr,
                flush=True,
            )
        log.append(entry)

    elapsed = time.perf_counter() - t_start
    recall = compute_recall(alert_frames, gt, len(frames))
    result: dict = {
        "config": {
            "frames_dir": str(frames_dir),
            "gate": gate_mode,
            "fps": fps,
            "diff_threshold": diff_threshold,
            "heartbeat_sec": heartbeat_sec,
            "limit": limit,
            "model": getattr(client, "model", "mock"),
            "mock_vision": isinstance(client, MockVisionClient),
            "warmup": warmup,
            "vision_mode": vision_mode,
            "log_odds_threshold": log_odds_threshold,
        },
        "total_frames": len(frames),
        "vision_calls": vision_calls,
        "frames_skipped": skipped,
        "events_detected": len(alert_frames),
        "alert_frames": alert_frames,
        "vision_errors": errors,
        "avg_gate_ms": round(sum(gate_ms) / len(gate_ms), 4) if gate_ms else 0.0,
        "avg_vision_ms": round(sum(vision_ms) / len(vision_ms), 2) if vision_ms else 0.0,
        "elapsed_sec": round(elapsed, 3),
        "tick_overruns": tick_overruns,
        "avg_tick_lateness_ms": round(sum(tick_lateness_ms) / len(tick_lateness_ms), 2)
        if tick_lateness_ms
        else 0.0,
        "max_tick_lateness_ms": round(max(tick_lateness_ms), 2) if tick_lateness_ms else 0.0,
        "warmup_ms": warmup_ms,
        "event_recall": recall["event_recall"] if recall else None,
        "frame_recall": recall["frame_recall"] if recall else None,
        "precision": recall["precision"] if recall else None,
        "events_caught": recall["events_caught"] if recall else None,
        "events_total": recall["events_total"] if recall else None,
        "recall": recall,
        "frames": log,
    }
    if warmup_error is not None:
        result["warmup_error"] = warmup_error
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="1-fps vision replay loop (gate off|on)")
    p.add_argument("--frames-dir", default="data/frames")
    p.add_argument("--gate", choices=["off", "on"], default="off")
    p.add_argument("--fps", type=float, default=1.0, help="0 disables real-time pacing")
    p.add_argument("--diff-threshold", type=float, default=0.02)
    p.add_argument("--heartbeat-sec", type=float, default=60.0)
    p.add_argument("--output", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--ground-truth", default="data/ground_truth.json")
    p.add_argument("--model", default="gemma4:e2b")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--keep-alive", default="10m")
    p.add_argument(
        "--vision-mode",
        choices=["binary", "gut-logodds"],
        default="binary",
        help="binary (default) or gut-logodds (Token-0 log-odds threshold)",
    )
    p.add_argument(
        "--log-odds-threshold",
        type=float,
        default=-2.5,
        help="ALERT threshold for --vision-mode gut-logodds (default: -2.5)",
    )
    p.add_argument(
        "--no-warmup",
        action="store_true",
        help="skip the untimed pre-loop model warmup classify call",
    )
    p.add_argument(
        "--warmup-only",
        action="store_true",
        help="verify Ollama/model, run 1 untimed classify on frame 0 to load the model, and exit",
    )
    p.add_argument(
        "--mock-vision",
        action="store_true",
        help="deterministic fake client (ALERT iff frame is a ground-truth event frame)",
    )
    p.add_argument("--mock-latency-ms", type=float, default=0.0)
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)

    if a.mock_vision:
        if a.warmup_only:
            return 0
        gt = load_ground_truth(a.ground_truth) or {}
        client = MockVisionClient(gt.get("event_frames", []), latency_ms=a.mock_latency_ms)
        do_warmup = False
    else:
        client = VisionClient(
            model=a.model, host=a.host, timeout=a.timeout, keep_alive=a.keep_alive
        )
        if not client.ping():
            print(
                f"ERROR: Ollama not reachable at {a.host} (run `ollama serve` and "
                f"`ollama pull {a.model}`)",
                file=sys.stderr,
            )
            client.close()
            return 2
        if not client.has_model():
            print(
                f"ERROR: Model '{a.model}' is not pulled in Ollama at {a.host}. "
                f"Run: ollama pull {a.model}",
                file=sys.stderr,
            )
            client.close()
            return 3
        if a.warmup_only:
            try:
                frames = list_frames(a.frames_dir)
                if a.vision_mode == "gut-logodds":
                    _, w_lat, _ = client.classify_gut_logodds(
                        frames[0].read_bytes(), threshold=a.log_odds_threshold
                    )
                else:
                    _, w_lat = client.classify(frames[0].read_bytes())
                if not a.quiet:
                    print(f"warmup complete in {w_lat:.1f} ms", file=sys.stderr, flush=True)
                return 0
            except ModelNotFoundError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 3
            except Exception as exc:
                print(f"ERROR: warmup classify failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return 1
            finally:
                client.close()
        do_warmup = not a.no_warmup

    try:
        result = run(
            a.frames_dir,
            gate_mode=a.gate,
            fps=a.fps,
            diff_threshold=a.diff_threshold,
            heartbeat_sec=a.heartbeat_sec,
            limit=a.limit,
            ground_truth=a.ground_truth,
            client=client,
            verbose=not a.quiet,
            warmup=do_warmup,
            vision_mode=a.vision_mode,
            log_odds_threshold=a.log_odds_threshold,
        )
    except ModelNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    finally:
        client.close()

    summary = {
        k: result[k]
        for k in (
            "total_frames",
            "vision_calls",
            "frames_skipped",
            "events_detected",
            "avg_gate_ms",
            "avg_vision_ms",
            "elapsed_sec",
            "tick_overruns",
        )
    }
    if result["recall"]:
        summary["event_recall"] = result["event_recall"]
        summary["frame_recall"] = result["frame_recall"]
        summary["precision"] = result["precision"]
    print(json.dumps(summary, indent=2))

    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        with open(a.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {a.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
