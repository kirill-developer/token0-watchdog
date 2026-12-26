"""Comprehensive unit & end-to-end tests for the VPC Compliance Watchdog MVP."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402
import pytest  # noqa: E402

from nonattention.clients.gemma_gate import MockGemmaGateClient  # noqa: E402
from nonattention.clients.tier2_verifier import (  # noqa: E402
    MockTier2PolicyVerifier,
    Tier2PolicyVerifier,
)
from nonattention.memory.embedding_constraints import MockEmbedder  # noqa: E402
from nonattention.watchdog.cli import main as watchdog_main  # noqa: E402
from nonattention.watchdog.engine import (  # noqa: E402
    ComplianceWatchdog,
    deliver_webhook,
    render_markdown_report,
)
from nonattention.watchdog.log_ingest import iter_events, normalize_event  # noqa: E402
from nonattention.watchdog.policy_loader import PolicyRule, load_policies  # noqa: E402

POLICIES_PATH = REPO_ROOT / "examples" / "enterprise_policies.yaml"
SAMPLE_STREAM_PATH = REPO_ROOT / "examples" / "sample_enterprise_stream.jsonl"


def _attach_transport(verifier: Tier2PolicyVerifier, handler) -> None:
    verifier._client.close()
    verifier._client = httpx.Client(transport=httpx.MockTransport(handler))


# --- Policy Loader ---

def test_load_enterprise_policies_yaml_and_validation(tmp_path):
    policies = load_policies(POLICIES_PATH)
    assert len(policies) == 10
    ids = {p.id for p in policies}
    assert len(ids) == 10
    assert all(isinstance(p, PolicyRule) for p in policies)
    domains = {d for p in policies for d in p.domains}
    assert {"cloudtrail", "k8s_audit", "agent_trace"}.issubset(domains)

    # JSON loading + disabled policy filtering
    json_pol = tmp_path / "pol.json"
    json_pol.write_text(
        json.dumps(
            {
                "policies": [
                    {"id": "P1", "name": "Active", "rule": "No public SSH.", "severity": "critical"},
                    {"id": "P2", "name": "Off", "rule": "Disabled rule.", "enabled": False},
                ]
            }
        )
    )
    active_only = load_policies(json_pol)
    assert [p.id for p in active_only] == ["P1"]
    all_pols = load_policies(json_pol, include_disabled=True)
    assert [p.id for p in all_pols] == ["P1", "P2"]

    # Duplicate ID raises ValueError
    dup_pol = tmp_path / "dup.json"
    dup_pol.write_text(
        json.dumps(
            {
                "policies": [
                    {"id": "DUP", "name": "A", "rule": "Rule A"},
                    {"id": "DUP", "name": "B", "rule": "Rule B"},
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="Duplicate|duplicate"):
        load_policies(dup_pol)


# --- Log Ingestion ---

def test_normalize_and_iter_events_formats(tmp_path):
    # 1) Native CloudTrail
    ct = normalize_event(
        {
            "eventID": "ct-1",
            "eventTime": "2026-04-08T10:00:00Z",
            "eventSource": "ec2.amazonaws.com",
            "eventName": "AuthorizeSecurityGroupIngress",
            "awsRegion": "eu-west-1",
            "userIdentity": {"arn": "arn:aws:iam::111122223333:user/alice"},
            "requestParameters": {"cidrIp": "0.0.0.0/0", "fromPort": 22},
        },
        idx=0,
    )
    assert ct.source_format == "cloudtrail"
    assert "AuthorizeSecurityGroupIngress" in ct.normalized_text
    assert "0.0.0.0/0" in ct.normalized_text

    # 2) Native K8s Audit
    k8s = normalize_event(
        {
            "auditID": "k8s-1",
            "stageTimestamp": "2026-04-08T10:01:00Z",
            "verb": "create",
            "user": {"username": "system:serviceaccount:ci:deployer"},
            "objectRef": {"namespace": "prod", "resource": "pods", "subresource": "exec"},
            "responseStatus": {"code": 200},
        },
        idx=1,
    )
    assert k8s.source_format == "k8s_audit"
    assert "verb=create" in k8s.normalized_text
    assert "prod" in k8s.normalized_text

    # 3) Native AI-Agent Trace
    ag = normalize_event(
        {
            "trace_id": "ag-1",
            "timestamp": "2026-04-08T10:02:00Z",
            "agent": "support-bot",
            "tool": "read_file",
            "args": {"path": "/home/ops/.aws/credentials"},
            "status": "ok",
        },
        idx=2,
    )
    assert ag.source_format == "agent_trace"
    assert "tool=read_file" in ag.normalized_text
    assert ".aws/credentials" in ag.normalized_text

    # 4) CloudTrail {"Records": [...]} bundle
    ct_bundle = tmp_path / "cloudtrail.json"
    ct_bundle.write_text(
        json.dumps(
            {
                "Records": [
                    {"eventID": "r1", "eventName": "DescribeInstances", "awsRegion": "us-east-1"},
                    {"eventID": "r2", "eventName": "ListBuckets", "awsRegion": "us-east-1"},
                ]
            }
        )
    )
    bundle_events = list(iter_events(ct_bundle))
    assert len(bundle_events) == 2
    assert all(e.source_format == "cloudtrail" for e in bundle_events)

    # 5) Bundled 120-event sample enterprise stream
    sample_events = list(iter_events(SAMPLE_STREAM_PATH))
    assert len(sample_events) == 120
    formats = {e.source_format for e in sample_events}
    assert {"cloudtrail", "k8s_audit", "agent_trace"}.issubset(formats)


# --- Multi-Policy Tier-2 Verifier ---

def test_verify_multi_policy_fast_screen_and_chat_modes():
    seen: list[tuple[str, dict]] = []
    candidates = [
        ("POL-CT-01", "Data from EU regions must not leave European jurisdictions."),
        ("POL-CT-03", "Public SSH access from 0.0.0.0/0 is strictly forbidden."),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append((request.url.path, body))
        if request.url.path == "/api/generate":
            is_viol = "AuthorizeSecurityGroupIngress" in body["prompt"]
            p_esc = 0.92 if is_viol else 0.02
            p_pass = 1.0 - p_esc
            tok = "ESCALATE" if is_viol else "PASS"
            return httpx.Response(
                200,
                json={
                    "response": tok,
                    "logprobs": [
                        {
                            "token": tok,
                            "logprob": math.log(p_esc if is_viol else p_pass),
                            "top_logprobs": [
                                {"token": "ESCALATE", "logprob": math.log(p_esc)},
                                {"token": "PASS", "logprob": math.log(p_pass)},
                            ],
                        }
                    ],
                },
            )
        if request.url.path == "/api/chat":
            if "ESCALATE |" in body["messages"][0]["content"]:
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "content": "ESCALATE | POL-CT-03 | Opening TCP 22 to 0.0.0.0/0 exposes public SSH."
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": "POL-CT-03 | Opening port 22 to 0.0.0.0/0 violates public SSH prohibition."
                    }
                },
            )
        return httpx.Response(404)

    # fast_screen=True: 0 explain calls on PASS, 1 explain call on ESCALATE
    v_fast = Tier2PolicyVerifier(model="gemma4:e4b", fast_screen=True, log_odds_threshold=0.0)
    _attach_transport(v_fast, handler)
    try:
        d_pass = v_fast.verify_multi_policy(candidates, "api=ec2:DescribeInstances region=eu-west-1")
        assert d_pass.decision == "PASS"
        assert d_pass.matched_policy_id is None
        assert d_pass.explained is False
        assert d_pass.subcalls == 1
        assert v_fast.screen_calls == 1
        assert v_fast.explain_calls == 0

        d_esc = v_fast.verify_multi_policy(candidates, "api=AuthorizeSecurityGroupIngress cidr=0.0.0.0/0 port=22")
        assert d_esc.decision == "ESCALATE"
        assert d_esc.matched_policy_id == "POL-CT-03"
        assert d_esc.matched_rule_text == candidates[1][1]
        assert "0.0.0.0/0" in d_esc.reason
        assert d_esc.explained is True
        assert d_esc.subcalls == 2
        assert v_fast.screen_calls == 2
        assert v_fast.explain_calls == 1
    finally:
        v_fast.close()

    # fast_screen=False: single /api/chat call returning ESCALATE | POL-CT-03 | reason
    v_chat = Tier2PolicyVerifier(model="gemma4:e4b", fast_screen=False)
    _attach_transport(v_chat, handler)
    try:
        d_chat = v_chat.verify_multi_policy(candidates, "api=AuthorizeSecurityGroupIngress cidr=0.0.0.0/0")
        assert d_chat.decision == "ESCALATE"
        assert d_chat.matched_policy_id == "POL-CT-03"
        assert d_chat.subcalls == 1
        assert d_chat.explained is True
    finally:
        v_chat.close()


# --- ComplianceWatchdog Engine & Webhook ---

def test_compliance_watchdog_on_10_policies_and_120_events():
    policies = load_policies(POLICIES_PATH)
    events = list(iter_events(SAMPLE_STREAM_PATH))

    watchdog = ComplianceWatchdog(
        policies=policies,
        client=MockGemmaGateClient(mode="gut-logodds", log_odds_threshold=-2.0),
        embedder=MockEmbedder(dim=128),
        verifier=MockTier2PolicyVerifier(fast_screen=True, log_odds_threshold=0.0),
        top_k_policies=3,
        batch_size=16,
    )
    summary, alerts = watchdog.run(events)

    assert summary["events_processed"] == 120
    assert summary["policies_loaded"] == 10
    assert summary["stage0_skips"] > 50
    assert summary["stage0_skip_pct"] > 45.0
    assert summary["alerts_total"] == len(alerts)
    assert summary["policy_alerts_total"] >= 1
    assert summary["tier2_explain_calls"] <= summary["tier2_screen_calls"]

    # Every policy alert carries complete CISO metadata
    policy_alerts = [a for a in alerts if a["policy_id"] is not None]
    assert len(policy_alerts) == summary["policy_alerts_total"]
    for a in policy_alerts:
        assert a["alert_id"].startswith("ALT-")
        assert a["policy_id"] in {p.id for p in policies}
        assert a["audit_reason"]
        assert a["tier"] == "tier2"

    report_md = render_markdown_report(summary, alerts)
    assert "# Compliance Watchdog Audit Report" in report_md
    assert "## Policy Violation Alerts" in report_md


def test_deliver_webhook():
    received = {}

    def handler(request: httpx.Request) -> httpx.Response:
        received["url"] = str(request.url)
        received["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(202, json={"ok": True})

    alerts = [{"alert_id": "ALT-0001", "policy_id": "POL-CT-01", "severity": "critical"}]
    with httpx.Client(transport=httpx.MockTransport(handler)) as hc:
        res = deliver_webhook("https://siem.local/webhook", alerts, http_client=hc)
    assert res == {"delivered": True, "status_code": 202, "alerts_sent": 1}
    assert received["url"] == "https://siem.local/webhook"
    assert received["body"]["alerts_count"] == 1
    assert received["body"]["alerts"][0]["policy_id"] == "POL-CT-01"


# --- End-to-End CLI ---

def test_watchdog_cli_mock_end_to_end(tmp_path):
    alerts_out = tmp_path / "alerts.jsonl"
    report_out = tmp_path / "report.md"
    metrics_out = tmp_path / "metrics.json"

    rc = watchdog_main(
        [
            "--policies",
            str(POLICIES_PATH),
            "--input",
            str(SAMPLE_STREAM_PATH),
            "--alerts-out",
            str(alerts_out),
            "--report-out",
            str(report_out),
            "--metrics-out",
            str(metrics_out),
            "--mock",
            "--quiet",
        ]
    )
    assert rc == 0
    metrics = json.loads(metrics_out.read_text())
    assert metrics["events_processed"] == 120
    assert alerts_out.is_file()
    assert report_out.is_file()
    assert "# Compliance Watchdog Audit Report" in report_out.read_text()

    # Also verify `python3 -m nonattention.watchdog` subprocess invocation with stdin pipe
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "nonattention.watchdog",
            "--policies",
            str(POLICIES_PATH),
            "--input",
            "-",
            "--mock",
            "--quiet",
        ],
        input=SAMPLE_STREAM_PATH.read_text(),
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
