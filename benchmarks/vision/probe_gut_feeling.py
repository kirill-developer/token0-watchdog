#!/usr/bin/env python3
"""Experiment 02: Continuous "Gut-Feeling" Logit Probe.

Tests whether a local vision model (e.g., gemma4:e2b via Ollama) already exhibits
elevated continuous unease (p_alert, log-odds, entropy, or 0-100 anomaly rating)
on Event 2 (package) and flickering Event 1 (person) frames even when binary
argmax outputs PASS.

Works via both:
    python3 scripts/probe_gut_feeling.py
    python3 -m scripts.probe_gut_feeling
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402

from nonattention.vision.vision_client import (  # noqa: E402
    PROMPT,
    ModelNotFoundError,
    VisionClient,
    parse_label,
)

DEFAULT_FRAMES = "0,25,49,50,52,53,55,58,60,63,105,107,110,112,114,118"
IMG_EXTS = {".jpg", ".jpeg", ".png"}
EPS = 1e-9

SCORE_PROMPT = (
    "Look at this camera frame. Rate how unusual or anomalous the scene is on a scale "
    "from 0 to 100, where 0 means a completely empty/normal static room and 100 means "
    "a definite person or unexpected object is present. Reply with strictly a single "
    "integer from 0 to 100."
)

_SCORE_RE = re.compile(r"\b(\d{1,3})\b")
_STRIP_CHARS = " \t\r\n`'\".,!?:;*"


def parse_frame_indices(spec: str) -> list[int]:
    """Parse comma-separated frame indices (and optional a-b ranges)."""
    indices: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"invalid frame range: {part!r}")
            indices.extend(range(lo, hi + 1))
        else:
            indices.append(int(part))
    if not indices:
        raise ValueError("no frame indices specified")
    return indices


def list_frames(frames_dir: str | Path) -> list[Path]:
    d = Path(frames_dir)
    if not d.is_dir():
        raise SystemExit(f"frames dir not found: {d}")
    frames = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not frames:
        raise SystemExit(f"no frames in {d}")
    return frames


def load_ground_truth(path: str | Path | None) -> dict | None:
    if not path or not Path(path).is_file():
        return None
    with open(path) as f:
        return json.load(f)


def frame_category(idx: int, gt: dict | None) -> str:
    if gt:
        for ev in gt.get("events", []):
            if ev["start"] <= idx <= ev["end"]:
                return str(ev.get("name", "event"))
    return "static"


def parse_score(text: str) -> int | None:
    """Extract a 0-100 integer anomaly score from model text."""
    for m in _SCORE_RE.finditer(text or ""):
        val = int(m.group(1))
        if 0 <= val <= 100:
            return val
    return None


def _matches_target(token: str, target: str) -> bool:
    norm = token.strip(_STRIP_CHARS).upper()
    if not norm:
        return False
    if norm == target:
        return True
    # Catch BPE subword prefixes like "AL"/"ALE" for ALERT or "PA"/"PAS" for PASS.
    return len(norm) >= 2 and target.startswith(norm)


def extract_logprobs_list(endpoint: str, data: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Extract normalized token-logprob entry list from any supported Ollama endpoint."""
    if endpoint == "/v1/chat/completions":
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return None
        lp = choices[0].get("logprobs")
        if isinstance(lp, dict) and isinstance(lp.get("content"), list) and lp["content"]:
            return lp["content"]
        return None

    # /api/generate or /api/chat
    lp = data.get("logprobs")
    if isinstance(lp, list) and lp:
        return lp
    msg = data.get("message")
    if isinstance(msg, dict) and isinstance(msg.get("logprobs"), list) and msg["logprobs"]:
        return msg["logprobs"]
    return None


def extract_text(endpoint: str, data: dict[str, Any]) -> str:
    if endpoint == "/v1/chat/completions":
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            return str(msg.get("content") or "")
        return ""
    if endpoint == "/api/chat":
        msg = data.get("message") or {}
        return str(msg.get("content") or "")
    return str(data.get("response") or "")


def parse_decision_logprobs(logprobs_list: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Parse first non-whitespace decision token's top_logprobs into gut metrics."""
    if not logprobs_list:
        return None

    chosen = None
    for entry in logprobs_list:
        if not isinstance(entry, dict):
            continue
        tok = str(entry.get("token", ""))
        if tok.strip(_STRIP_CHARS):
            chosen = entry
            break
    if chosen is None:
        for entry in logprobs_list:
            if isinstance(entry, dict) and str(entry.get("token", "")).strip():
                chosen = entry
                break
    if chosen is None:
        chosen = logprobs_list[0] if isinstance(logprobs_list[0], dict) else None
    if chosen is None:
        return None

    candidates = chosen.get("top_logprobs")
    if not isinstance(candidates, list) or not candidates:
        if "logprob" in chosen:
            candidates = [{"token": chosen.get("token", ""), "logprob": chosen["logprob"]}]
        else:
            return None

    parsed_cands: list[dict[str, Any]] = []
    for c in candidates:
        if not isinstance(c, dict) or "logprob" not in c:
            continue
        lp = float(c["logprob"])
        prob = math.exp(lp)
        parsed_cands.append({"token": str(c.get("token", "")), "logprob": lp, "prob": prob})

    if not parsed_cands:
        return None

    p_alert = sum(c["prob"] for c in parsed_cands if _matches_target(c["token"], "ALERT"))
    p_pass = sum(c["prob"] for c in parsed_cands if _matches_target(c["token"], "PASS"))
    log_odds = math.log((p_alert + EPS) / (p_pass + EPS))

    total_p = sum(c["prob"] for c in parsed_cands)
    if total_p > 0:
        h_bits = -sum(
            (c["prob"] / total_p) * math.log2(c["prob"] / total_p)
            for c in parsed_cands
            if c["prob"] > 0
        )
    else:
        h_bits = 0.0

    top5 = sorted(parsed_cands, key=lambda c: c["logprob"], reverse=True)[:5]
    return {
        "decision_token": str(chosen.get("token", "")),
        "p_alert": p_alert,
        "p_pass": p_pass,
        "log_odds": log_odds,
        "h_bits": max(0.0, h_bits),
        "top_tokens": [
            {
                "token": c["token"],
                "logprob": round(c["logprob"], 6),
                "prob": round(c["prob"], 6),
            }
            for c in top5
        ],
    }


class GutProbeClient:
    """Queries Ollama for PASS/ALERT token logprobs with automatic endpoint fallback."""

    ENDPOINTS = ("/api/generate", "/api/chat", "/v1/chat/completions")

    def __init__(
        self,
        model: str = "gemma4:e2b",
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
        keep_alive: str = "10m",
        top_logprobs: int = 10,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.top_logprobs = top_logprobs
        self._vision = VisionClient(
            model=model, host=self.host, timeout=timeout, keep_alive=keep_alive
        )
        self._client = self._vision._client
        self.active_endpoint: str | None = None  # cached after first probe

    def ping(self) -> bool:
        return self._vision.ping()

    def has_model(self) -> bool:
        return self._vision.has_model()

    def close(self) -> None:
        self._vision.close()

    def warmup(self, jpeg_bytes: bytes) -> float:
        _, lat = self._vision.classify(jpeg_bytes)
        return lat

    def _call_endpoint(self, endpoint: str, b64_img: str) -> tuple[str, list | None, float]:
        if endpoint == "/api/generate":
            payload: dict[str, Any] = {
                "model": self.model,
                "prompt": PROMPT,
                "images": [b64_img],
                "stream": False,
                "keep_alive": self.keep_alive,
                "logprobs": True,
                "top_logprobs": self.top_logprobs,
                "options": {"temperature": 0.0, "num_predict": 4},
            }
        elif endpoint == "/api/chat":
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": PROMPT, "images": [b64_img]}],
                "stream": False,
                "keep_alive": self.keep_alive,
                "logprobs": True,
                "top_logprobs": self.top_logprobs,
                "options": {"temperature": 0.0, "num_predict": 4},
            }
        elif endpoint == "/v1/chat/completions":
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    }
                ],
                "stream": False,
                "temperature": 0.0,
                "max_tokens": 4,
                "logprobs": True,
                "top_logprobs": self.top_logprobs,
            }
        else:
            raise ValueError(f"unsupported endpoint: {endpoint}")

        t0 = time.perf_counter()
        resp = self._client.post(f"{self.host}{endpoint}", json=payload)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 404:
            body_text = resp.text.lower()
            if endpoint == "/api/generate" or "model" in body_text:
                raise ModelNotFoundError(
                    f"Model '{self.model}' not found in Ollama at {self.host}. "
                    f"Run: ollama pull {self.model}"
                )
            return "", None, lat_ms
        resp.raise_for_status()
        data = resp.json()
        return extract_text(endpoint, data), extract_logprobs_list(endpoint, data), lat_ms

    def probe_decision(self, jpeg_bytes: bytes) -> dict[str, Any]:
        """Run PASS/ALERT prompt and return binary label + parsed logprobs (if available)."""
        b64_img = base64.b64encode(jpeg_bytes).decode("ascii")

        if self.active_endpoint in self.ENDPOINTS:
            text, lp_list, lat_ms = self._call_endpoint(self.active_endpoint, b64_img)
            parsed = parse_decision_logprobs(lp_list) if lp_list else None
            return {
                "raw_response": text.strip(),
                "label": parse_label(text),
                "endpoint": self.active_endpoint,
                "latency_ms": lat_ms,
                "logprobs": parsed,
            }

        if self.active_endpoint == "none":
            label, lat_ms = self._vision.classify(jpeg_bytes)
            return {
                "raw_response": label,
                "label": label,
                "endpoint": "none",
                "latency_ms": lat_ms,
                "logprobs": None,
            }

        # First call: probe endpoints in priority order and cache the first one with logprobs.
        first_text = ""
        first_lat = 0.0
        for idx, ep in enumerate(self.ENDPOINTS):
            try:
                text, lp_list, lat_ms = self._call_endpoint(ep, b64_img)
            except ModelNotFoundError:
                raise
            except httpx.HTTPError:
                continue
            if idx == 0:
                first_text, first_lat = text, lat_ms
            parsed = parse_decision_logprobs(lp_list) if lp_list else None
            if parsed is not None:
                self.active_endpoint = ep
                return {
                    "raw_response": text.strip(),
                    "label": parse_label(text),
                    "endpoint": ep,
                    "latency_ms": lat_ms,
                    "logprobs": parsed,
                }

        self.active_endpoint = "none"
        return {
            "raw_response": first_text.strip(),
            "label": parse_label(first_text),
            "endpoint": "none",
            "latency_ms": first_lat,
            "logprobs": None,
        }

    def probe_score(self, jpeg_bytes: bytes) -> tuple[int | None, str, float]:
        """Query the continuous 0-100 anomaly rating."""
        b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "prompt": SCORE_PROMPT,
            "images": [b64_img],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.0, "num_predict": 8},
        }
        t0 = time.perf_counter()
        resp = self._client.post(f"{self.host}/api/generate", json=payload)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 404:
            raise ModelNotFoundError(
                f"Model '{self.model}' not found in Ollama at {self.host}. "
                f"Run: ollama pull {self.model}"
            )
        resp.raise_for_status()
        raw = str(resp.json().get("response", "")).strip()
        return parse_score(raw), raw, lat_ms


class MockGutProbeClient:
    """Deterministic offline stand-in simulating subtle gut unease on Event 2 & flicker."""

    def __init__(self, gt: dict | None = None, include_logprobs: bool = True) -> None:
        self.model = "mock"
        self.gt = gt
        self.include_logprobs = include_logprobs
        self.active_endpoint = "mock" if include_logprobs else "none"
        self.current_idx: int = 0

    def ping(self) -> bool:
        return True

    def has_model(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def warmup(self, jpeg_bytes: bytes) -> float:
        return 0.0

    def _mock_p_alert(self, idx: int) -> tuple[str, float]:
        cat = frame_category(idx, self.gt)
        if cat == "static":
            p_alert = 0.0008 + (idx % 7) * 0.0002
            return "PASS", p_alert
        if cat == "person":
            # Deterministic flicker: even frames ALERT, odd frames borderline PASS
            if idx % 2 == 0:
                return "ALERT", 0.82 + (idx % 5) * 0.02
            return "PASS", 0.36 + (idx % 5) * 0.02
        # package: binary argmax stays PASS, but elevated gut unease (50x-150x static)
        p_alert = 0.09 + (idx % 5) * 0.02
        return "PASS", p_alert

    def probe_decision(self, jpeg_bytes: bytes) -> dict[str, Any]:
        label, p_alert = self._mock_p_alert(self.current_idx)
        p_pass = max(1e-6, 1.0 - p_alert - 0.005)
        p_other = 0.005
        lp_entries = [
            {
                "token": label,
                "logprob": math.log(p_alert if label == "ALERT" else p_pass),
                "top_logprobs": [
                    {"token": "ALERT", "logprob": math.log(p_alert)},
                    {"token": "PASS", "logprob": math.log(p_pass)},
                    {"token": "\n", "logprob": math.log(p_other)},
                ],
            }
        ]
        parsed = parse_decision_logprobs(lp_entries) if self.include_logprobs else None
        return {
            "raw_response": label,
            "label": label,
            "endpoint": self.active_endpoint,
            "latency_ms": 1.0,
            "logprobs": parsed,
        }

    def probe_score(self, jpeg_bytes: bytes) -> tuple[int | None, str, float]:
        cat = frame_category(self.current_idx, self.gt)
        if cat == "static":
            score = 4 + (self.current_idx % 5)
        elif cat == "person":
            score = 72 + (self.current_idx % 5) * 4
        else:
            score = 38 + (self.current_idx % 5) * 4
        return score, str(score), 1.0


def _stats(vals: list[float]) -> dict[str, float | int] | None:
    if not vals:
        return None
    return {
        "count": len(vals),
        "mean": sum(vals) / len(vals),
        "min": min(vals),
        "max": max(vals),
    }


def compute_separability(pos_vals: list[float], neg_vals: list[float]) -> dict[str, Any] | None:
    """Check if any threshold separates pos_vals above neg_vals with 0 false positives."""
    if not pos_vals or not neg_vals:
        return None
    max_neg = max(neg_vals)
    min_pos = min(pos_vals)
    strictly_separable = min_pos > max_neg
    caught_zero_fp = sum(1 for v in pos_vals if v > max_neg)
    threshold = (max_neg + min_pos) / 2.0 if strictly_separable else max_neg
    return {
        "strictly_separable": strictly_separable,
        "recommended_threshold": threshold,
        "pos_caught_at_zero_fp": caught_zero_fp,
        "pos_total": len(pos_vals),
        "recall_at_zero_fp": caught_zero_fp / len(pos_vals),
        "max_static": max_neg,
        "min_positive": min_pos,
        "margin": min_pos - max_neg,
    }


def analyze_results(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute per-category stats, gut_ratio on each row, and threshold separability."""
    categories_order: list[str] = []
    for r in rows:
        if r["category"] not in categories_order:
            categories_order.append(r["category"])

    static_p_alerts = [
        r["p_alert"] for r in rows if r["category"] == "static" and r["p_alert"] is not None
    ]
    static_mean_p_alert = (
        sum(static_p_alerts) / len(static_p_alerts) if static_p_alerts else None
    )

    for r in rows:
        if r["p_alert"] is not None and static_mean_p_alert is not None:
            r["gut_ratio"] = r["p_alert"] / max(static_mean_p_alert, EPS)
        else:
            r["gut_ratio"] = None

    cat_stats: dict[str, Any] = {}
    for cat in categories_order:
        subset = [r for r in rows if r["category"] == cat]
        alerts = sum(1 for r in subset if r["label"] == "ALERT")
        cat_stats[cat] = {
            "count": len(subset),
            "binary_alerts": alerts,
            "binary_alert_rate": alerts / len(subset) if subset else 0.0,
            "p_alert": _stats([r["p_alert"] for r in subset if r["p_alert"] is not None]),
            "log_odds": _stats([r["log_odds"] for r in subset if r["log_odds"] is not None]),
            "h_bits": _stats([r["h_bits"] for r in subset if r["h_bits"] is not None]),
            "gut_ratio": _stats([r["gut_ratio"] for r in subset if r["gut_ratio"] is not None]),
            "anomaly_score": _stats(
                [float(r["anomaly_score"]) for r in subset if r["anomaly_score"] is not None]
            ),
        }

    separability: dict[str, Any] = {}
    for target_cat in [c for c in categories_order if c != "static"]:
        key = f"{target_cat}_vs_static"
        sep_entry: dict[str, Any] = {}
        for metric in ("p_alert", "log_odds", "anomaly_score"):
            pos = [
                float(r[metric])
                for r in rows
                if r["category"] == target_cat and r[metric] is not None
            ]
            neg = [
                float(r[metric])
                for r in rows
                if r["category"] == "static" and r[metric] is not None
            ]
            res = compute_separability(pos, neg)
            if res is not None:
                sep_entry[metric] = res
        if sep_entry:
            separability[key] = sep_entry

    return cat_stats, separability


def _fmt_num(val: float | None, fmt: str = ".4f") -> str:
    return "n/a" if val is None else format(val, fmt)


def render_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    rows = report["frames"]
    cat_stats = report["category_stats"]
    sep = report["separability"]
    has_lp = any(r["p_alert"] is not None for r in rows)
    has_score = any(r["anomaly_score"] is not None for r in rows)

    lines = [
        "# Experiment 02: Continuous Gut-Feeling Logit Probe",
        "",
        f"- **Model:** `{cfg['model']}` (`mock={cfg['mock']}`)",
        f"- **Logprobs endpoint:** `{report['logprobs_endpoint']}`",
        f"- **Frames probed:** `{len(rows)}` (`{cfg['frames_spec']}`)",
        f"- **Total elapsed:** `{report['elapsed_sec']:.2f} s`",
        "",
        "## Per-Category Summary",
        "",
    ]

    header = ["Category", "Frames", "Binary ALERTs"]
    if has_lp:
        header += ["Mean p(ALERT)", "Min–Max p(ALERT)", "Mean log-odds", "Mean H (bits)", "Mean Gut Ratio"]
    if has_score:
        header += ["Mean Score (0–100)", "Min–Max Score"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join([":---"] + ["---:"] * (len(header) - 1)) + " |")

    for cat, st in cat_stats.items():
        cols = [f"**{cat}**", str(st["count"]), f"{st['binary_alerts']}/{st['count']}"]
        if has_lp:
            pa = st["p_alert"]
            lo = st["log_odds"]
            hb = st["h_bits"]
            gr = st["gut_ratio"]
            cols += [
                _fmt_num(pa["mean"], ".5f") if pa else "n/a",
                f"{pa['min']:.5f}–{pa['max']:.5f}" if pa else "n/a",
                _fmt_num(lo["mean"], "+.2f") if lo else "n/a",
                _fmt_num(hb["mean"], ".3f") if hb else "n/a",
                f"{gr['mean']:.1f}x" if gr else "n/a",
            ]
        if has_score:
            sc = st["anomaly_score"]
            cols += [
                _fmt_num(sc["mean"], ".1f") if sc else "n/a",
                f"{sc['min']:.0f}–{sc['max']:.0f}" if sc else "n/a",
            ]
        lines.append("| " + " | ".join(cols) + " |")

    lines += ["", "## Threshold Separability (0 False Positives on Static)", ""]
    if sep:
        lines.append("| Comparison | Metric | Strictly Separable? | Recall @ 0 FP | Max Static | Min Positive | Suggested Threshold |")
        lines.append("| :--- | :--- | :---: | :---: | ---: | ---: | ---: |")
        for comp, metrics in sep.items():
            for metric, info in metrics.items():
                fmt = ".1f" if metric == "anomaly_score" else (".2f" if metric == "log_odds" else ".5f")
                verdict = "YES" if info["strictly_separable"] else "NO"
                recall_s = f"{info['pos_caught_at_zero_fp']}/{info['pos_total']} ({info['recall_at_zero_fp']*100:.0f}%)"
                lines.append(
                    f"| `{comp}` | `{metric}` | **{verdict}** | {recall_s} | "
                    f"{format(info['max_static'], fmt)} | {format(info['min_positive'], fmt)} | "
                    f"{format(info['recommended_threshold'], fmt)} |"
                )
    else:
        lines.append("_Insufficient category overlap to compute separability._")

    lines += ["", "## Per-Frame Probe Results", ""]
    f_hdr = ["Frame", "Category", "Argmax"]
    if has_lp:
        f_hdr += ["p(ALERT)", "p(PASS)", "log-odds", "H (bits)", "Gut Ratio", "Top-3 Tokens"]
    if has_score:
        f_hdr += ["Score"]
    f_hdr += ["Latency (ms)"]
    lines.append("| " + " | ".join(f_hdr) + " |")
    lines.append("| " + " | ".join(["---:", ":---", ":---"] + ["---:"] * (len(f_hdr) - 3)) + " |")

    for r in rows:
        cols = [f"{r['frame']:03d}", r["category"], r["label"]]
        if has_lp:
            top3 = ", ".join(
                f"`` {t['token']!r} ``:{t['prob']:.3f}".replace("|", "\\|")
                for t in (r.get("top_tokens") or [])[:3]
            ) or "n/a"
            cols += [
                _fmt_num(r["p_alert"], ".5f"),
                _fmt_num(r["p_pass"], ".5f"),
                _fmt_num(r["log_odds"], "+.2f"),
                _fmt_num(r["h_bits"], ".3f"),
                f"{r['gut_ratio']:.1f}x" if r["gut_ratio"] is not None else "n/a",
                top3,
            ]
        if has_score:
            cols += [str(r["anomaly_score"]) if r["anomaly_score"] is not None else "n/a"]
        cols += [f"{r['latency_ms']:.1f}"]
        lines.append("| " + " | ".join(cols) + " |")

    lines.append("")
    return "\n".join(lines)


def run_probe(
    frames_dir: str | Path,
    frame_indices: list[int],
    ground_truth: str | Path | None,
    client: GutProbeClient | MockGutProbeClient,
    with_score: bool = False,
    warmup: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    all_frames = list_frames(frames_dir)
    gt = load_ground_truth(ground_truth)

    selected: list[tuple[int, Path]] = []
    for idx in frame_indices:
        if idx < 0 or idx >= len(all_frames):
            raise SystemExit(f"frame index {idx} out of range (0..{len(all_frames) - 1})")
        selected.append((idx, all_frames[idx]))

    warmup_ms: float | None = None
    if warmup and selected:
        if isinstance(client, MockGutProbeClient):
            client.current_idx = selected[0][0]
        warmup_ms = round(client.warmup(selected[0][1].read_bytes()), 2)
        if verbose:
            print(f"warmup complete in {warmup_ms:.1f} ms", file=sys.stderr, flush=True)

    rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for idx, path in selected:
        jpeg_bytes = path.read_bytes()
        if isinstance(client, MockGutProbeClient):
            client.current_idx = idx
        decision = client.probe_decision(jpeg_bytes)
        lp = decision["logprobs"]

        need_score = with_score or (lp is None)
        score_val: int | None = None
        score_raw: str | None = None
        score_lat_ms: float | None = None
        if need_score:
            score_val, score_raw, score_lat_ms = client.probe_score(jpeg_bytes)

        cat = frame_category(idx, gt)
        row: dict[str, Any] = {
            "frame": idx,
            "file": path.name,
            "category": cat,
            "label": decision["label"],
            "raw_response": decision["raw_response"],
            "p_alert": lp["p_alert"] if lp else None,
            "p_pass": lp["p_pass"] if lp else None,
            "log_odds": lp["log_odds"] if lp else None,
            "h_bits": lp["h_bits"] if lp else None,
            "decision_token": lp["decision_token"] if lp else None,
            "top_tokens": lp["top_tokens"] if lp else None,
            "anomaly_score": score_val,
            "score_raw": score_raw,
            "latency_ms": round(decision["latency_ms"], 2),
            "score_latency_ms": round(score_lat_ms, 2) if score_lat_ms is not None else None,
        }
        rows.append(row)

        if verbose:
            pa_s = f"{row['p_alert']:.5f}" if row["p_alert"] is not None else "n/a"
            lo_s = f"{row['log_odds']:+.2f}" if row["log_odds"] is not None else "n/a"
            sc_s = str(score_val) if score_val is not None else "-"
            print(
                f"frame {idx:03d} [{cat:7}] label={row['label']:5} "
                f"p_alert={pa_s} log_odds={lo_s} score={sc_s} "
                f"lat={row['latency_ms']:.0f}ms ep={decision['endpoint']}",
                file=sys.stderr,
                flush=True,
            )

    elapsed_sec = round(time.perf_counter() - t_start, 3)
    cat_stats, separability = analyze_results(rows)

    return {
        "config": {
            "frames_dir": str(frames_dir),
            "ground_truth": str(ground_truth) if ground_truth else None,
            "model": client.model,
            "frames": frame_indices,
            "frames_spec": ",".join(str(i) for i in frame_indices),
            "with_score": with_score,
            "mock": isinstance(client, MockGutProbeClient),
        },
        "logprobs_endpoint": client.active_endpoint or "none",
        "warmup_ms": warmup_ms,
        "elapsed_sec": elapsed_sec,
        "category_stats": cat_stats,
        "separability": separability,
        "frames": rows,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Experiment 02: Continuous gut-feeling logit probe for Ollama vision models"
    )
    p.add_argument("--frames-dir", default="data/frames")
    p.add_argument("--ground-truth", default="data/ground_truth.json")
    p.add_argument("--model", default="gemma4:e2b")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--frames", default=DEFAULT_FRAMES)
    p.add_argument(
        "--with-score",
        action="store_true",
        help="also run the 0-100 anomaly rating even if logprobs succeed",
    )
    p.add_argument("--no-warmup", action="store_true", help="skip untimed pre-probe warmup")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--keep-alive", default="10m")
    p.add_argument("--out-json", default="results/exp02_gut_feeling_probe.json")
    p.add_argument("--out-md", default="results/exp02_gut_feeling_probe.md")
    p.add_argument("--mock", action="store_true", help="deterministic offline test mode")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)

    frame_indices = parse_frame_indices(a.frames)
    gt = load_ground_truth(a.ground_truth)

    if a.mock:
        client: GutProbeClient | MockGutProbeClient = MockGutProbeClient(gt=gt)
        do_warmup = False
    else:
        client = GutProbeClient(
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
        do_warmup = not a.no_warmup

    try:
        report = run_probe(
            frames_dir=a.frames_dir,
            frame_indices=frame_indices,
            ground_truth=a.ground_truth,
            client=client,
            with_score=a.with_score,
            warmup=do_warmup,
            verbose=not a.quiet,
        )
    except ModelNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    finally:
        client.close()

    md = render_markdown(report)
    print(md)

    if a.out_json:
        out_j = Path(a.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2) + "\n")
        if not a.quiet:
            print(f"wrote {out_j}", file=sys.stderr)

    if a.out_md:
        out_m = Path(a.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md)
        if not a.quiet:
            print(f"wrote {out_m}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
