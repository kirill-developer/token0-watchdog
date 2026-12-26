"""Unit tests for PixelDiffGate and generated benchmark frames."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nonattention.vision.pixel_gate import PixelDiffGate


def _gray_image(value: int, size: tuple[int, int] = (640, 480)) -> Image.Image:
    return Image.new("RGB", size, (value, value, value))


def test_first_frame_is_init() -> None:
    gate = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    wake, reason = gate.check(_gray_image(128), now=0.0)
    assert wake is True
    assert reason == "init"


def test_static_frames_pass() -> None:
    gate = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    img = _gray_image(128)
    assert gate.check(img, now=0.0) == (True, "init")

    # Identical frame -> pass(0.0000)
    wake, reason = gate.check(img, now=1.0)
    assert wake is False
    assert reason == "pass(0.0000)"

    # Tiny noise (< 0.02) -> still False
    rng = np.random.default_rng(0)
    base = np.full((64, 64), 0.5, dtype=np.float32)
    noisy = np.clip(base + rng.uniform(-0.005, 0.005, size=(64, 64)).astype(np.float32), 0.0, 1.0)
    gate2 = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    assert gate2.check(base, now=0.0) == (True, "init")
    wake2, reason2 = gate2.check(noisy, now=1.0)
    assert wake2 is False
    assert reason2.startswith("pass(")


def test_motion_triggers_wake() -> None:
    gate = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    a = np.full((64, 64), 0.2, dtype=np.float32)
    b = np.full((64, 64), 0.2, dtype=np.float32)
    # 25% of pixels shifted by +0.4 -> mean abs delta = 0.10
    b[:32, :32] = 0.6

    assert gate.check(a, now=0.0) == (True, "init")
    wake, reason = gate.check(b, now=1.0)
    assert wake is True
    assert reason == "motion(0.1000)"

    # Previous frame updates every call, so holding the new scene is static again.
    wake_next, reason_next = gate.check(b, now=2.0)
    assert wake_next is False
    assert reason_next == "pass(0.0000)"


def test_heartbeat_triggers_after_interval_from_last_wake() -> None:
    gate = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    static = np.full((64, 64), 0.5, dtype=np.float32)
    moved = np.full((64, 64), 0.8, dtype=np.float32)

    assert gate.check(static, now=0.0) == (True, "init")
    wake, reason = gate.check(static, now=59.9)
    assert wake is False
    assert reason.startswith("pass(")

    # Exactly at 60s -> heartbeat
    assert gate.check(static, now=60.0) == (True, "heartbeat")
    # Immediately after heartbeat, timer resets
    assert gate.check(static, now=119.0)[0] is False
    assert gate.check(static, now=120.0) == (True, "heartbeat")

    # A motion wake at t=130 resets the heartbeat deadline to t=190
    wake_m, reason_m = gate.check(moved, now=130.0)
    assert wake_m is True and reason_m.startswith("motion(")
    assert gate.check(moved, now=180.0)[0] is False
    assert gate.check(moved, now=189.9)[0] is False
    assert gate.check(moved, now=190.0) == (True, "heartbeat")


def test_injected_clock_used_when_now_is_none() -> None:
    t = [100.0]
    gate = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=10.0, clock=lambda: t[0])
    frame = np.zeros((64, 64), dtype=np.float32)
    assert gate.check(frame) == (True, "init")
    t[0] = 109.0
    assert gate.check(frame)[0] is False
    t[0] = 110.0
    assert gate.check(frame) == (True, "heartbeat")


def test_accepts_pil_path_and_numpy_inputs(tmp_path: Path) -> None:
    img_a = _gray_image(60)
    img_b = _gray_image(180)
    p_a = tmp_path / "a.jpg"
    p_b = tmp_path / "b.jpg"
    img_a.save(p_a)
    img_b.save(p_b)

    gate = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    assert gate.check(p_a, now=0.0) == (True, "init")
    wake, reason = gate.check(str(p_b), now=1.0)
    assert wake is True and reason.startswith("motion(")

    # RGB uint8 numpy array identical to img_b -> static pass
    arr_b = np.full((480, 640, 3), 180, dtype=np.uint8)
    wake2, reason2 = gate.check(arr_b, now=2.0)
    assert wake2 is False and reason2.startswith("pass(")

    # PIL image identical to img_b -> static pass
    wake3, reason3 = gate.check(img_b, now=3.0)
    assert wake3 is False and reason3.startswith("pass(")

    # Mutating caller's 64x64 float32 buffer does not corrupt internal prev
    buf = np.zeros((64, 64), dtype=np.float32)
    g2 = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    g2.check(buf, now=0.0)
    buf[:] = 1.0
    wake4, reason4 = g2.check(buf, now=1.0)
    assert wake4 is True and reason4 == "motion(1.0000)"


def test_gate_runtime_under_1ms_on_64x64_path() -> None:
    gate = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    f0 = np.full((64, 64), 0.3, dtype=np.float32)
    f1 = np.full((64, 64), 0.305, dtype=np.float32)
    gate.check(f0, now=0.0)

    n = 1000
    t0 = time.perf_counter()
    for i in range(1, n + 1):
        gate.check(f1 if i % 2 else f0, now=float(i) * 0.01)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n
    assert avg_ms < 1.0, f"Expected <1ms avg on 64x64 path, got {avg_ms:.4f}ms"


def test_generated_frames_and_ground_truth_trigger_events(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    gt_path = tmp_path / "ground_truth.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "vision" / "data" / "generate_frames.py"),
            "--out",
            str(frames_dir),
            "--ground-truth",
            str(gt_path),
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    gt = json.loads(gt_path.read_text())
    assert gt["fps"] == 1.0
    assert gt["total_frames"] == 120
    assert gt["events"] == [
        {"name": "person", "start": 50, "end": 64},
        {"name": "package", "start": 105, "end": 114},
    ]

    gate = PixelDiffGate(diff_threshold=0.02, heartbeat_sec=60.0)
    results = []
    for i in range(gt["total_frames"]):
        p = frames_dir / f"frame_{i:03d}.jpg"
        assert p.exists(), f"Missing {p}"
        wake, reason = gate.check(p, now=float(i))
        results.append((i, wake, reason, gate.last_delta))

    # Frame 0 is init; static frames 1..49 stay below threshold and do not wake.
    assert results[0][1] is True and results[0][2] == "init"
    for i in range(1, 50):
        assert results[i][1] is False, f"Static frame {i} unexpectedly woke: {results[i]}"
        assert results[i][3] < 0.02

    # Static spans 66..104 and 116..119 stay below motion threshold.
    for i in list(range(66, 105)) + list(range(116, 120)):
        assert results[i][3] < 0.02, f"Static frame {i} exceeded motion threshold: {results[i]}"

    # Event frames (person 50..64, package 105..114) all trigger motion.
    for ev in gt["events"]:
        for i in range(ev["start"], ev["end"] + 1):
            assert results[i][1] is True and results[i][2].startswith("motion("), (
                f"Event {ev['name']} frame {i} did not trigger motion: {results[i]}"
            )
