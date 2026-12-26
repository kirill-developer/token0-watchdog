"""Unit and integration tests for Experiment 02 (scripts/probe_gut_feeling.py)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import benchmarks.vision.probe_gut_feeling as probe  # noqa: E402
import httpx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from benchmarks.vision.probe_gut_feeling import (  # noqa: E402
    GutProbeClient,
    analyze_results,
    compute_separability,
    main,
    parse_decision_logprobs,
    parse_frame_indices,
    parse_score,
    run_probe,
)
from PIL import Image  # noqa: E402

DATA_FRAMES = REPO_ROOT / "data" / "frames"
GROUND_TRUTH = REPO_ROOT / "data" / "ground_truth.json"


def _make_frames(tmp_path: Path, count: int = 6) -> tuple[Path, Path]:
    d = tmp_path / "frames"
    d.mkdir()
    img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8))
    for i in range(count):
        img.save(d / f"frame_{i:03d}.jpg", quality=90)
    gt = {
        "fps": 1.0,
        "total_frames": count,
        "events": [
            {"name": "person", "start": 2, "end": 3},
            {"name": "package", "start": 4, "end": 5},
        ],
        "event_frames": [2, 3, 4, 5],
    }
    gt_path = tmp_path / "ground_truth.json"
    gt_path.write_text(json.dumps(gt))
    return d, gt_path


def _attach_transport(client: GutProbeClient, handler) -> None:
    client._client.close()
    new_client = httpx.Client(transport=httpx.MockTransport(handler))
    client._vision._client = new_client
    client._client = new_client


# --- Parsing & Math ---

def test_parse_frame_indices():
    assert parse_frame_indices("0, 5, 10-12") == [0, 5, 10, 11, 12]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("0", 0),
        ("42", 42),
        ("100", 100),
        ("Score: 73/100", 73),
        ("`15`.", 15),
        ("250", None),
        ("no number", None),
    ],
)
def test_parse_score(raw, expected):
    assert parse_score(raw) == expected


def test_parse_decision_logprobs_skips_whitespace_and_sums_variants():
    # Token 0 is pure formatting ("`"), token 1 is decision token with 50/50 split across variants
    p_a1, p_a2 = 0.30, 0.20  # ALERT variants sum to 0.50
    p_p1, p_p2 = 0.40, 0.10  # PASS variants sum to 0.50
    lp_list = [
        {"token": "`", "logprob": -0.01, "top_logprobs": [{"token": "`", "logprob": -0.01}]},
        {
            "token": " PASS",
            "logprob": math.log(p_p1),
            "top_logprobs": [
                {"token": " PASS", "logprob": math.log(p_p1)},
                {"token": "ALERT", "logprob": math.log(p_a1)},
                {"token": " AL", "logprob": math.log(p_a2)},
                {"token": "pass", "logprob": math.log(p_p2)},
            ],
        },
    ]
    parsed = parse_decision_logprobs(lp_list)
    assert parsed is not None
    assert parsed["decision_token"] == " PASS"
    assert parsed["p_alert"] == pytest.approx(0.50, rel=1e-6)
    assert parsed["p_pass"] == pytest.approx(0.50, rel=1e-6)
    assert parsed["log_odds"] == pytest.approx(0.0, abs=1e-6)
    # Entropy of [0.4, 0.3, 0.2, 0.1]
    expected_h = -sum(p * math.log2(p) for p in (0.4, 0.3, 0.2, 0.1))
    assert parsed["h_bits"] == pytest.approx(expected_h, rel=1e-6)
    assert len(parsed["top_tokens"]) == 4
    assert parsed["top_tokens"][0]["token"] == " PASS"


def test_separability_and_analyze_results():
    sep_clean = compute_separability([0.10, 0.15, 0.20], [0.001, 0.002, 0.003])
    assert sep_clean["strictly_separable"] is True
    assert sep_clean["recall_at_zero_fp"] == pytest.approx(1.0)
    assert sep_clean["recommended_threshold"] == pytest.approx((0.003 + 0.10) / 2.0)

    sep_overlap = compute_separability([0.001, 0.05, 0.10], [0.002, 0.004])
    assert sep_overlap["strictly_separable"] is False
    assert sep_overlap["pos_caught_at_zero_fp"] == 2
    assert sep_overlap["recall_at_zero_fp"] == pytest.approx(2 / 3)

    rows = [
        {"frame": 0, "category": "static", "label": "PASS", "p_alert": 0.001, "log_odds": -6.9, "h_bits": 0.01, "anomaly_score": 5},
        {"frame": 1, "category": "static", "label": "PASS", "p_alert": 0.003, "log_odds": -5.8, "h_bits": 0.03, "anomaly_score": 10},
        {"frame": 4, "category": "package", "label": "PASS", "p_alert": 0.10, "log_odds": -2.2, "h_bits": 0.47, "anomaly_score": 45},
    ]
    cat_stats, sep = analyze_results(rows)
    # static mean p_alert = 0.002 -> package gut_ratio = 0.10 / 0.002 = 50.0
    assert rows[2]["gut_ratio"] == pytest.approx(50.0, rel=1e-5)
    assert cat_stats["package"]["p_alert"]["mean"] == pytest.approx(0.10)
    assert sep["package_vs_static"]["p_alert"]["strictly_separable"] is True
    assert sep["package_vs_static"]["anomaly_score"]["strictly_separable"] is True


# --- Endpoint Fallback & Caching ---

def _sample_lp_entry(p_alert: float = 0.12) -> list[dict]:
    return [
        {
            "token": "PASS",
            "logprob": math.log(1.0 - p_alert),
            "top_logprobs": [
                {"token": "PASS", "logprob": math.log(1.0 - p_alert)},
                {"token": "ALERT", "logprob": math.log(p_alert)},
            ],
        }
    ]


def test_native_generate_logprobs_and_caching():
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/api/generate":
            body = json.loads(request.content)
            assert body["logprobs"] is True
            assert body["top_logprobs"] == 10
            assert body["options"]["temperature"] == 0.0
            assert body["options"]["num_predict"] == 4
            return httpx.Response(200, json={"response": "PASS", "logprobs": _sample_lp_entry(0.12)})
        return httpx.Response(404)

    c = GutProbeClient(model="gemma4:e2b")
    _attach_transport(c, handler)
    try:
        r1 = c.probe_decision(b"\xff\xd8\xff\xd9")
        r2 = c.probe_decision(b"\xff\xd8\xff\xd9")
        assert c.active_endpoint == "/api/generate"
        assert r1["logprobs"]["p_alert"] == pytest.approx(0.12, rel=1e-5)
        assert r2["logprobs"]["p_alert"] == pytest.approx(0.12, rel=1e-5)
        assert seen_paths == ["/api/generate", "/api/generate"]
    finally:
        c.close()


def test_fallback_to_api_chat_and_caching():
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/api/generate":
            # No logprobs field returned
            return httpx.Response(200, json={"response": "PASS"})
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "PASS"}, "logprobs": _sample_lp_entry(0.25)},
            )
        return httpx.Response(404)

    c = GutProbeClient(model="gemma4:e2b")
    _attach_transport(c, handler)
    try:
        r1 = c.probe_decision(b"\xff\xd8\xff\xd9")
        r2 = c.probe_decision(b"\xff\xd8\xff\xd9")
        assert c.active_endpoint == "/api/chat"
        assert r1["logprobs"]["p_alert"] == pytest.approx(0.25, rel=1e-5)
        assert r2["logprobs"]["p_alert"] == pytest.approx(0.25, rel=1e-5)
        # First probe tries /api/generate then /api/chat; second goes straight to /api/chat
        assert seen_paths == ["/api/generate", "/api/chat", "/api/chat"]
    finally:
        c.close()


def test_fallback_to_v1_chat_completions_and_caching():
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"response": "PASS"})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "PASS"}})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            assert body["max_tokens"] == 4
            assert body["logprobs"] is True
            assert body["top_logprobs"] == 10
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "PASS"},
                            "logprobs": {"content": _sample_lp_entry(0.18)},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    c = GutProbeClient(model="gemma4:e2b")
    _attach_transport(c, handler)
    try:
        r1 = c.probe_decision(b"\xff\xd8\xff\xd9")
        r2 = c.probe_decision(b"\xff\xd8\xff\xd9")
        assert c.active_endpoint == "/v1/chat/completions"
        assert r1["logprobs"]["p_alert"] == pytest.approx(0.18, rel=1e-5)
        assert r2["logprobs"]["p_alert"] == pytest.approx(0.18, rel=1e-5)
        assert seen_paths == [
            "/api/generate",
            "/api/chat",
            "/v1/chat/completions",
            "/v1/chat/completions",
        ]
    finally:
        c.close()


def test_score_fallback_when_all_logprobs_absent(tmp_path):
    frames_dir, gt_path = _make_frames(tmp_path, count=6)
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/api/generate":
            body = json.loads(request.content)
            if "0 to 100" in body["prompt"]:
                return httpx.Response(200, json={"response": "42"})
            return httpx.Response(200, json={"response": "PASS"})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "PASS"}})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(200, json={"choices": [{"message": {"content": "PASS"}}]})
        return httpx.Response(404)

    c = GutProbeClient(model="gemma4:e2b")
    _attach_transport(c, handler)
    try:
        report = run_probe(
            frames_dir=frames_dir,
            frame_indices=[0, 4],
            ground_truth=gt_path,
            client=c,
            with_score=False,  # should auto-enable score because logprobs unavailable
            verbose=False,
        )
        assert report["logprobs_endpoint"] == "none"
        assert [r["anomaly_score"] for r in report["frames"]] == [42, 42]
        assert all(r["p_alert"] is None for r in report["frames"])
        # Frame 0 tries 3 endpoints + 1 score call; Frame 4 goes straight to /api/generate + score
        assert seen_paths == [
            "/api/generate",
            "/api/chat",
            "/v1/chat/completions",
            "/api/generate",
            "/api/generate",
            "/api/generate",
        ]
    finally:
        c.close()


def test_cli_fail_fast_missing_model_and_unreachable(tmp_path, monkeypatch, capsys):
    frames_dir, gt_path = _make_frames(tmp_path, count=4)

    def patch_client(tags_models, ping_ok=True):
        def handler(request: httpx.Request) -> httpx.Response:
            if not ping_ok:
                raise httpx.ConnectError("refused")
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": tags_models})
            return httpx.Response(404)

        class PatchedProbeClient(GutProbeClient):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                _attach_transport(self, handler)

        monkeypatch.setattr(probe, "GutProbeClient", PatchedProbeClient)

    patch_client([], ping_ok=False)
    rc = main(["--frames-dir", str(frames_dir), "--ground-truth", str(gt_path), "--frames", "0,1"])
    assert rc == 2
    assert "not reachable" in capsys.readouterr().err

    patch_client([{"name": "other:latest"}], ping_ok=True)
    rc = main(["--frames-dir", str(frames_dir), "--ground-truth", str(gt_path), "--frames", "0,1"])
    assert rc == 3
    assert "ollama pull gemma4:e2b" in capsys.readouterr().err


def test_cli_mock_end_to_end_both_entrypoints(tmp_path):
    import os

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
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    out_json = tmp_path / "exp02.json"
    out_md = tmp_path / "exp02.md"

    # Script invocation with default 16 frames + --with-score
    r1 = subprocess.run(
        [
            sys.executable,
            "benchmarks/vision/probe_gut_feeling.py",
            "--frames-dir",
            str(frames_dir),
            "--ground-truth",
            str(gt_path),
            "--mock",
            "--with-score",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--quiet",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "## Per-Category Summary" in r1.stdout
    data = json.loads(out_json.read_text())
    assert len(data["frames"]) == 16
    assert data["logprobs_endpoint"] == "mock"
    assert data["category_stats"]["package"]["binary_alerts"] == 0
    assert data["separability"]["package_vs_static"]["p_alert"]["strictly_separable"] is True
    assert data["separability"]["package_vs_static"]["anomaly_score"]["strictly_separable"] is True
    assert out_md.read_text().startswith("# Experiment 02:")

    # Module invocation
    out_json2 = tmp_path / "exp02_mod.json"
    out_md2 = tmp_path / "exp02_mod.md"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.vision.probe_gut_feeling",
            "--frames-dir",
            str(frames_dir),
            "--ground-truth",
            str(gt_path),
            "--mock",
            "--frames",
            "0,50,105",
            "--out-json",
            str(out_json2),
            "--out-md",
            str(out_md2),
            "--quiet",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data2 = json.loads(out_json2.read_text())
    assert [f["frame"] for f in data2["frames"]] == [0, 50, 105]
    assert [f["category"] for f in data2["frames"]] == ["static", "person", "package"]
    assert all(f["anomaly_score"] is None for f in data2["frames"])
