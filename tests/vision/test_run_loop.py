"""Unit and integration tests for VisionClient and run_vision_loop (mocked vision)."""
from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from nonattention.vision.run_vision_loop import compute_recall, main, run  # noqa: E402
from nonattention.vision.vision_client import (  # noqa: E402
    PROMPT,
    MockVisionClient,
    ModelNotFoundError,
    VisionClient,
    parse_label,
)

DATA_FRAMES = REPO_ROOT / "data" / "frames"
GROUND_TRUTH = REPO_ROOT / "data" / "ground_truth.json"


# --- parse_label ---

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("PASS", "PASS"),
        ("ALERT", "ALERT"),
        ("  `pass`.\n", "PASS"),
        ("`ALERT`!", "ALERT"),
        ("The scene looks normal: PASS.", "PASS"),
        ("Not PASS, actually ALERT because a person entered.", "ALERT"),
        ("ALERT (not PASS)", "ALERT"),
        ("I cannot tell", "UNKNOWN"),
        ("", "UNKNOWN"),
        ("PASSING BY", "UNKNOWN"),
    ],
)
def test_parse_label(raw, expected):
    assert parse_label(raw) == expected


# --- VisionClient HTTP contract (MockTransport, no network) ---

def test_vision_client_classify_payload_and_ping():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"response": "ALERT"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    client = VisionClient(model="gemma4:e2b", host="http://localhost:11434", timeout=30)
    client._client = httpx.Client(transport=transport)

    try:
        assert client.ping() is True
        sample_jpeg = b"\xff\xd8\xff\xe0fake-jpeg-bytes\xff\xd9"
        label, latency_ms = client.classify(sample_jpeg)
        assert label == "ALERT"
        assert latency_ms >= 0.0

        body = captured["body"]
        assert body["model"] == "gemma4:e2b"
        assert body["prompt"] == PROMPT
        assert body["stream"] is False
        assert body["options"] == {"temperature": 0.0}
        assert body["keep_alive"] == "10m"
        assert body["images"] == [base64.b64encode(sample_jpeg).decode("ascii")]
    finally:
        client.close()


def test_vision_client_ping_handles_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    client = VisionClient(host="http://localhost:11434")
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        assert client.ping() is False
        assert client.has_model() is False
    finally:
        client.close()


def test_vision_client_has_model_and_404_fail_fast():
    def make_client(model: str, tags_models: list[dict], gen_status: int = 200) -> VisionClient:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": tags_models})
            if request.url.path == "/api/generate":
                return httpx.Response(gen_status, json={"error": "model not found"})
            return httpx.Response(404)

        c = VisionClient(model=model, host="http://localhost:11434")
        c._client = httpx.Client(transport=httpx.MockTransport(handler))
        return c

    # Exact tag match
    c1 = make_client("gemma4:e2b", [{"name": "gemma4:e2b"}])
    try:
        assert c1.has_model() is True
    finally:
        c1.close()

    # Implicit :latest match when caller omits tag
    c2 = make_client("gemma4", [{"name": "gemma4:latest"}])
    try:
        assert c2.has_model() is True
    finally:
        c2.close()

    # Missing model -> has_model() is False and HTTP 404 raises ModelNotFoundError
    c3 = make_client("gemma4:e2b", [{"name": "llama3:latest"}], gen_status=404)
    try:
        assert c3.has_model() is False
        with pytest.raises(ModelNotFoundError, match="ollama pull gemma4:e2b"):
            c3.classify(b"\xff\xd8\xff\xd9")
    finally:
        c3.close()


# --- compute_recall ---

def test_compute_recall_and_precision():
    gt = {
        "events": [
            {"name": "e1", "start": 5, "end": 8},
            {"name": "e2", "start": 15, "end": 18},
        ],
        "event_frames": [5, 6, 7, 8, 15, 16, 17, 18],
    }
    # Hit e1 on frame 5, miss e2, plus one false alert on frame 2.
    rec = compute_recall([2, 5, 6], gt, n_frames=20)
    assert rec["events_total"] == 2
    assert rec["events_caught"] == 1
    assert rec["event_recall"] == pytest.approx(0.5)
    assert rec["event_frames_alerted"] == 2
    assert rec["frame_recall"] == pytest.approx(2 / 8)
    assert rec["precision"] == pytest.approx(2 / 3)
    assert rec["false_alert_frames"] == [2]


# --- Replay runner tests ---

def _make_static_frames(tmp_path: Path, count: int) -> Path:
    d = tmp_path / "frames"
    d.mkdir()
    img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    for i in range(count):
        img.save(d / f"frame_{i:03d}.jpg", quality=90)
    return d


def test_heartbeat_uses_frame_time_and_skips_static(tmp_path):
    frames_dir = _make_static_frames(tmp_path, 65)
    client = MockVisionClient(event_frames=[], latency_ms=0.0)
    res = run(
        frames_dir,
        gate_mode="on",
        fps=0,  # virtual 1 fps clock (no real-time sleep)
        diff_threshold=0.02,
        heartbeat_sec=60.0,
        client=client,
        verbose=False,
    )
    assert res["total_frames"] == 65
    # Frame 0 = init, frame 60 = heartbeat -> exactly 2 calls.
    assert res["vision_calls"] == 2
    assert res["frames_skipped"] == 63
    woke_frames = [f["frame"] for f in res["frames"] if f["woke"]]
    assert woke_frames == [0, 60]
    assert res["frames"][0]["reason"] == "init"
    assert res["frames"][60]["reason"] == "heartbeat"


def test_warmup_and_tick_overrun(tmp_path):
    frames_dir = _make_static_frames(tmp_path, 3)

    class CountingSlowClient:
        model = "fake-slow"

        def __init__(self):
            self.calls = 0

        def classify(self, jpeg_bytes: bytes) -> tuple[str, float]:
            import time

            self.calls += 1
            time.sleep(0.06)  # 60ms > 20ms tick at 50 fps
            return "PASS", 60.0

        def close(self):
            pass

    client = CountingSlowClient()
    res = run(
        frames_dir,
        gate_mode="off",
        fps=50.0,  # 20ms tick
        client=client,
        verbose=False,
        warmup=True,
    )
    # 1 warmup call + 3 loop calls = 4 total classify calls, only 3 counted in vision_calls
    assert client.calls == 4
    assert res["vision_calls"] == 3
    assert res["total_frames"] == 3
    assert res["warmup_ms"] is not None
    assert res["tick_overruns"] == 3
    assert res["max_tick_lateness_ms"] > 0.0


@pytest.fixture(scope="module")
def generated_frames(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("vision_frames")
    frames_dir = base / "frames"
    gt_path = base / "ground_truth.json"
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
    return frames_dir, gt_path


def test_full_dataset_gate_on_vs_off_mock(capsys, generated_frames):
    data_frames, ground_truth = generated_frames
    gt = json.loads(ground_truth.read_text())

    res_off = run(
        data_frames,
        gate_mode="off",
        fps=0,
        ground_truth=ground_truth,
        client=MockVisionClient(gt["event_frames"]),
        verbose=False,
    )
    assert res_off["total_frames"] == 120
    assert res_off["vision_calls"] == 120
    assert res_off["frames_skipped"] == 0
    assert res_off["event_recall"] == 1.0
    assert res_off["frame_recall"] == 1.0
    assert res_off["precision"] == 1.0

    capsys.readouterr()  # clear
    res_on = run(
        data_frames,
        gate_mode="on",
        fps=0,
        diff_threshold=0.02,
        heartbeat_sec=60.0,
        ground_truth=ground_truth,
        client=MockVisionClient(gt["event_frames"]),
        verbose=False,
    )
    out = capsys.readouterr().out
    assert "[ACTION] Event detected on frame 50" in out
    assert "[ACTION] Event detected on frame 105" in out
    assert res_on["total_frames"] == 120
    assert res_on["vision_calls"] < 30
    assert res_on["frames_skipped"] > 90
    assert res_on["event_recall"] == 1.0
    assert res_on["precision"] == 1.0
    assert res_on["avg_gate_ms"] < 5.0


def test_cli_module_and_script_entrypoints(tmp_path, generated_frames):
    import os

    data_frames, _ = generated_frames
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    out1 = tmp_path / "m.json"
    r1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "nonattention.vision.run_vision_loop",
            "--frames-dir",
            str(data_frames),
            "--gate",
            "on",
            "--fps",
            "0",
            "--limit",
            "10",
            "--mock-vision",
            "--output",
            str(out1),
            "--quiet",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    d1 = json.loads(out1.read_text())
    assert d1["total_frames"] == 10
    assert d1["vision_calls"] == 1  # frame 0 init only
    assert d1["frames_skipped"] == 9
    assert json.loads(r1.stdout)["total_frames"] == 10

    out2 = tmp_path / "s.json"
    subprocess.run(
        [
            sys.executable,
            "src/nonattention/vision/run_vision_loop.py",
            "--frames-dir",
            str(data_frames),
            "--gate",
            "off",
            "--fps",
            "0",
            "--limit",
            "10",
            "--mock-vision",
            "--output",
            str(out2),
            "--quiet",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    d2 = json.loads(out2.read_text())
    assert d2["total_frames"] == 10
    assert d2["vision_calls"] == 10


def test_run_fails_fast_on_missing_model_and_error_latency_excludes_gate(tmp_path, monkeypatch):
    frames_dir = _make_static_frames(tmp_path, 5)

    # 1) ModelNotFoundError stops immediately on frame 0 instead of looping all 5 frames.
    class MissingModelClient:
        model = "gemma4:e2b"
        calls = 0

        def classify(self, jpeg_bytes: bytes):
            self.calls += 1
            raise ModelNotFoundError("Model 'gemma4:e2b' not found. Run: ollama pull gemma4:e2b")

        def close(self):
            pass

    missing = MissingModelClient()
    with pytest.raises(ModelNotFoundError):
        run(frames_dir, gate_mode="off", fps=0, client=missing, verbose=False)
    assert missing.calls == 1

    # 2) Transient classify error latency should exclude slow gate_ms.
    import time as _time

    import nonattention.vision.run_vision_loop as loop_mod

    orig_check = loop_mod.PixelDiffGate.check

    def slow_check(self, frame, now=None):
        _time.sleep(0.05)  # 50 ms spent in gate
        return orig_check(self, frame, now=now)

    monkeypatch.setattr(loop_mod.PixelDiffGate, "check", slow_check)

    class FailingClient:
        model = "fake"

        def classify(self, jpeg_bytes: bytes):
            raise RuntimeError("boom")

        def close(self):
            pass

    res = run(frames_dir, gate_mode="on", fps=0, limit=1, client=FailingClient(), verbose=False)
    assert res["vision_errors"] == 1
    assert res["frames"][0]["gate_ms"] >= 45.0
    # Error latency measured from right before classify(), so well under gate_ms.
    assert res["frames"][0]["vision_ms"] < 25.0


def test_cli_warmup_only_and_missing_model_fail_fast(tmp_path, monkeypatch, capsys):
    frames_dir = _make_static_frames(tmp_path, 4)
    import nonattention.vision.run_vision_loop as loop_mod

    def patch_client(tags_models, ping_ok=True, gen_calls=None):
        def handler(request: httpx.Request) -> httpx.Response:
            if not ping_ok:
                raise httpx.ConnectError("refused")
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": tags_models})
            if request.url.path == "/api/generate":
                if gen_calls is not None:
                    gen_calls.append(request)
                return httpx.Response(200, json={"response": "PASS"})
            return httpx.Response(404)

        class PatchedVisionClient(VisionClient):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._client.close()
                self._client = httpx.Client(transport=httpx.MockTransport(handler))

        monkeypatch.setattr(loop_mod, "VisionClient", PatchedVisionClient)

    # 1) --warmup-only succeeds: runs exactly 1 classify call on frame 0 and exits 0.
    calls = []
    patch_client([{"name": "gemma4:e2b"}], ping_ok=True, gen_calls=calls)
    rc = main(["--frames-dir", str(frames_dir), "--model", "gemma4:e2b", "--warmup-only"])
    assert rc == 0
    assert len(calls) == 1
    assert "warmup complete" in capsys.readouterr().err

    # 2) --warmup-only fails fast (non-zero + ollama pull hint) when model is missing.
    calls = []
    patch_client([{"name": "other:latest"}], ping_ok=True, gen_calls=calls)
    rc = main(["--frames-dir", str(frames_dir), "--model", "gemma4:e2b", "--warmup-only"])
    assert rc != 0
    assert len(calls) == 0
    assert "ollama pull gemma4:e2b" in capsys.readouterr().err

    # 3) Normal run also fails fast when model is missing.
    rc = main(["--frames-dir", str(frames_dir), "--model", "gemma4:e2b", "--fps", "0"])
    assert rc != 0
    assert "ollama pull gemma4:e2b" in capsys.readouterr().err

    # 4) --warmup-only fails fast when Ollama is unreachable.
    patch_client([], ping_ok=False)
    rc = main(["--frames-dir", str(frames_dir), "--model", "gemma4:e2b", "--warmup-only"])
    assert rc != 0
    assert "not reachable" in capsys.readouterr().err

    # 5) --warmup-only with --mock-vision exits 0 cleanly.
    rc = main(["--frames-dir", str(frames_dir), "--mock-vision", "--warmup-only"])
    assert rc == 0


def test_vision_client_classify_gut_logodds_payload_and_threshold():
    import math

    captured = {}

    def make_client(p_alert: float, status: int = 200) -> VisionClient:
        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            if status != 200:
                return httpx.Response(status, json={"error": "model not found"})
            p_pass = 1.0 - p_alert
            return httpx.Response(
                200,
                json={
                    "response": "PASS",
                    "logprobs": [
                        {
                            "token": "PASS",
                            "logprob": math.log(p_pass),
                            "top_logprobs": [
                                {"token": " PASS", "logprob": math.log(p_pass)},
                                {"token": "ALERT", "logprob": math.log(p_alert * 0.7)},
                                {"token": " alert", "logprob": math.log(p_alert * 0.3)},
                            ],
                        }
                    ],
                },
            )

        c = VisionClient(model="gemma4:e2b", host="http://localhost:11434")
        c._client = httpx.Client(transport=httpx.MockTransport(handler))
        return c

    # p_alert=0.10 -> log_odds ≈ -2.197 >= -2.5 -> ALERT even though raw token was PASS
    c1 = make_client(0.10)
    try:
        label, lat, meta = c1.classify_gut_logodds(b"\xff\xd8\xff\xd9", threshold=-2.5)
        assert label == "ALERT"
        assert lat >= 0.0
        assert meta["p_alert"] == pytest.approx(0.10, rel=1e-5)
        assert meta["p_pass"] == pytest.approx(0.90, rel=1e-5)
        assert meta["log_odds"] == pytest.approx(math.log(0.10 / 0.90), rel=1e-4)
        assert captured["body"]["logprobs"] is True
        assert captured["body"]["top_logprobs"] == 10
        assert captured["body"]["options"] == {"temperature": 0.0, "num_predict": 1}
    finally:
        c1.close()

    # p_alert=0.005 -> log_odds ≈ -5.29 < -2.5 -> PASS
    c2 = make_client(0.005)
    try:
        label, _, meta = c2.classify_gut_logodds(b"\xff\xd8\xff\xd9", threshold=-2.5)
        assert label == "PASS"
        assert meta["log_odds"] < -2.5
    finally:
        c2.close()

    # HTTP 404 raises ModelNotFoundError
    c3 = make_client(0.10, status=404)
    try:
        with pytest.raises(ModelNotFoundError, match="ollama pull gemma4:e2b"):
            c3.classify_gut_logodds(b"\xff\xd8\xff\xd9")
    finally:
        c3.close()


def test_run_vision_loop_gut_logodds_records_metrics(tmp_path):
    frames_dir = _make_static_frames(tmp_path, 3)
    client = MockVisionClient(event_frames=[1])
    res = run(
        frames_dir,
        gate_mode="off",
        fps=0,
        client=client,
        verbose=False,
        vision_mode="gut-logodds",
        log_odds_threshold=-2.5,
    )
    assert res["config"]["vision_mode"] == "gut-logodds"
    assert res["config"]["log_odds_threshold"] == -2.5
    assert res["alert_frames"] == [1]
    assert res["frames"][0]["label"] == "PASS"
    assert res["frames"][0]["log_odds"] < -2.5
    assert res["frames"][1]["label"] == "ALERT"
    assert res["frames"][1]["p_alert"] == pytest.approx(0.20)
    assert res["frames"][1]["p_pass"] == pytest.approx(0.80)
    assert res["frames"][1]["log_odds"] > -2.5


def test_cli_gut_logodds_mock(tmp_path, generated_frames):
    import os

    data_frames, _ = generated_frames
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    out_file = tmp_path / "gut.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nonattention.vision.run_vision_loop",
            "--frames-dir",
            str(data_frames),
            "--gate",
            "on",
            "--vision-mode",
            "gut-logodds",
            "--log-odds-threshold",
            "-2.5",
            "--fps",
            "0",
            "--limit",
            "10",
            "--mock-vision",
            "--output",
            str(out_file),
            "--quiet",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(out_file.read_text())
    assert data["config"]["vision_mode"] == "gut-logodds"
    assert data["config"]["log_odds_threshold"] == -2.5
    assert data["vision_calls"] == 1
    assert "log_odds" in data["frames"][0]
    assert "p_alert" in data["frames"][0]
    assert "log_odds" not in data["frames"][1]  # skipped frame
