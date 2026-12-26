"""Multi-format enterprise audit log ingestion and normalization.

Auto-detects and normalizes:
- Native AWS CloudTrail JSON objects (and ``{"Records": [...]}`` bundles)
- Native Kubernetes Audit JSON objects (``audit.k8s.io/v1``)
- Native AI-Agent tool-call trace JSON objects
- Generic JSONL objects and plain-text log lines
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, TextIO, Union


@dataclass
class IngestedEvent:
    """Normalized enterprise audit event ready for Stage-0 and Tier-1/2 screening."""

    idx: int
    event_id: str
    timestamp: str
    source_format: str  # "cloudtrail" | "k8s_audit" | "agent_trace" | "jsonl" | "text"
    normalized_text: str
    raw_event: Any


_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")


def _compact_val(val: Any, max_len: int = 120) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        cleaned = " ".join(val.split())
        if len(cleaned) > max_len:
            cleaned = cleaned[: max_len - 3] + "..."
        if any(ch.isspace() for ch in cleaned):
            return f'"{cleaned}"'
        return cleaned
    if isinstance(val, list):
        items = [_compact_val(x, max_len=48).strip('"') for x in val[:6] if x is not None]
        return "[" + ",".join(items) + "]"
    if isinstance(val, dict):
        pairs = []
        for k, v in list(val.items())[:8]:
            cv = _compact_val(v, max_len=48)
            if cv != "":
                unquoted = cv.strip('"')
                pairs.append(f"{k}:{unquoted}")
        return "{" + ",".join(pairs) + "}"
    return str(val)


def _is_cloudtrail(d: Dict[str, Any]) -> bool:
    return "eventName" in d and any(
        k in d for k in ("eventSource", "awsRegion", "userIdentity", "requestParameters", "errorCode")
    )


def _is_k8s_audit(d: Dict[str, Any]) -> bool:
    return "verb" in d and any(
        k in d for k in ("objectRef", "requestURI", "responseStatus", "auditID", "stageTimestamp")
    )


def _is_agent_trace(d: Dict[str, Any]) -> bool:
    return "agent" in d and any(
        k in d for k in ("tool", "tool_name", "action", "args", "params")
    )


def _normalize_cloudtrail(d: Dict[str, Any], idx: int) -> IngestedEvent:
    ts = str(d.get("eventTime") or d.get("timestamp") or "")
    event_id = str(d.get("eventID") or d.get("requestID") or f"ct_{idx:05d}")
    region = str(d.get("awsRegion") or "")
    src_service = str(d.get("eventSource") or "").replace(".amazonaws.com", "")
    event_name = str(d.get("eventName") or "")
    api = f"{src_service}:{event_name}" if src_service else event_name

    uid = d.get("userIdentity") if isinstance(d.get("userIdentity"), dict) else {}
    actor = str(
        uid.get("arn")
        or uid.get("userName")
        or uid.get("principalId")
        or uid.get("type")
        or ""
    )

    parts: List[str] = []
    if ts:
        parts.append(f"ts={ts}")
    if region:
        parts.append(f"region={region}")
    if api:
        parts.append(f"api={api}")
    if actor:
        parts.append(f"actor={_compact_val(actor)}")

    rp = d.get("requestParameters") if isinstance(d.get("requestParameters"), dict) else {}
    # Extract common security-relevant CloudTrail parameters cleanly
    for key, out_key in (
        ("bucketName", "bucket"),
        ("copySource", "src"),
        ("key", "key"),
        ("dBSnapshotIdentifier", "target"),
        ("attributeName", "attribute"),
        ("valuesToAdd", "valuesToAdd"),
        ("keyId", "keyId"),
        ("pendingWindowInDays", "pendingWindowDays"),
        ("groupId", "sg"),
        ("userName", "targetUser"),
        ("policyArn", "managedArn"),
        ("roleArn", "roleArn"),
        ("name", "trail"),
    ):
        if key in rp and rp[key] not in (None, "", []):
            parts.append(f"{out_key}={_compact_val(rp[key])}")

    # Flatten EC2 security group ingress rules (proto/port/cidr)
    ip_perms = rp.get("ipPermissions")
    if isinstance(ip_perms, dict) and isinstance(ip_perms.get("items"), list):
        ip_perms = ip_perms["items"]
    if isinstance(ip_perms, list) and ip_perms:
        perm = ip_perms[0] if isinstance(ip_perms[0], dict) else {}
        if perm.get("ipProtocol"):
            parts.append(f"proto={perm['ipProtocol']}")
        if perm.get("fromPort") is not None:
            parts.append(f"port={perm['fromPort']}")
        ranges = perm.get("ipRanges")
        if isinstance(ranges, dict) and isinstance(ranges.get("items"), list):
            ranges = ranges["items"]
        if isinstance(ranges, list) and ranges:
            r0 = ranges[0] if isinstance(ranges[0], dict) else {}
            cidr = r0.get("cidrIp") or r0.get("cidrIpv6")
            if cidr:
                parts.append(f"cidr={cidr}")

    # Include any remaining simple requestParameters not already captured
    captured = {
        "bucketName", "copySource", "key", "dBSnapshotIdentifier", "attributeName",
        "valuesToAdd", "keyId", "pendingWindowInDays", "groupId", "userName",
        "policyArn", "roleArn", "name", "ipPermissions",
    }
    for k, v in rp.items():
        if k not in captured and v not in (None, "", [], {}):
            parts.append(f"{k}={_compact_val(v)}")

    if d.get("sourceIPAddress"):
        parts.append(f"ip={d['sourceIPAddress']}")
    if d.get("errorCode"):
        parts.append(f"outcome={d['errorCode']}")
        if d.get("errorMessage"):
            parts.append(f"error={_compact_val(d['errorMessage'])}")
    else:
        parts.append("status=200")

    return IngestedEvent(
        idx=idx,
        event_id=event_id,
        timestamp=ts,
        source_format="cloudtrail",
        normalized_text=" ".join(parts),
        raw_event=d,
    )


def _normalize_k8s_audit(d: Dict[str, Any], idx: int) -> IngestedEvent:
    ts = str(d.get("stageTimestamp") or d.get("requestReceivedTimestamp") or d.get("timestamp") or "")
    event_id = str(d.get("auditID") or d.get("event_id") or f"k8s_{idx:05d}")
    verb = str(d.get("verb") or "")

    obj = d.get("objectRef") if isinstance(d.get("objectRef"), dict) else {}
    res = str(obj.get("resource") or "")
    subres = str(obj.get("subresource") or "")
    resource = f"{res}/{subres}" if (res and subres) else res
    ns = str(obj.get("namespace") or "")
    name = str(obj.get("name") or "")

    user = d.get("user") if isinstance(d.get("user"), dict) else {}
    actor = str(user.get("username") or "")

    parts: List[str] = []
    if ts:
        parts.append(f"ts={ts}")
    if verb:
        parts.append(f"verb={verb}")
    if resource:
        parts.append(f"resource={resource}")
    if ns:
        parts.append(f"ns={ns}")
    if actor:
        parts.append(f"actor={_compact_val(actor)}")
    if name:
        parts.append(f"name={_compact_val(name)}")

    # Extract security-critical requestObject fields (RBAC, privileged, hostPath, image, exec)
    req_obj = d.get("requestObject") if isinstance(d.get("requestObject"), dict) else {}
    if isinstance(req_obj.get("roleRef"), dict) and req_obj["roleRef"].get("name"):
        parts.append(f"roleRef={req_obj['roleRef']['name']}")
    if isinstance(req_obj.get("subjects"), list) and req_obj["subjects"]:
        sub0 = req_obj["subjects"][0]
        if isinstance(sub0, dict):
            kind = str(sub0.get("kind") or "")
            sname = str(sub0.get("name") or "")
            prefix = "sa:" if kind.lower() == "serviceaccount" else ""
            if sname:
                parts.append(f"subject={prefix}{sname}")
    spec = req_obj.get("spec") if isinstance(req_obj.get("spec"), dict) else {}
    if spec.get("hostNetwork"):
        parts.append("hostNetwork=true")
    if spec.get("hostPID"):
        parts.append("hostPID=true")
    containers = spec.get("containers")
    if isinstance(containers, list) and containers and isinstance(containers[0], dict):
        c0 = containers[0]
        if c0.get("image"):
            parts.append(f"image={c0['image']}")
        sc = c0.get("securityContext")
        if isinstance(sc, dict) and sc:
            parts.append(f"securityContext={_compact_val(sc)}")
    volumes = spec.get("volumes")
    if isinstance(volumes, list):
        for vol in volumes:
            if isinstance(vol, dict) and isinstance(vol.get("hostPath"), dict):
                parts.append(f"hostPath={vol['hostPath'].get('path', '')}")
    if req_obj.get("command"):
        parts.append(f"cmd={_compact_val(req_obj['command'])}")
    elif d.get("requestURI") and "command=" in str(d["requestURI"]):
        parts.append(f"uri={_compact_val(d['requestURI'])}")

    resp = d.get("responseStatus") if isinstance(d.get("responseStatus"), dict) else {}
    if resp.get("reason"):
        parts.append(f"reason={resp['reason']}")
    if resp.get("message") and int(resp.get("code") or 200) >= 400:
        parts.append(f"message={_compact_val(resp['message'])}")
    if resp.get("code") is not None:
        parts.append(f"code={resp['code']}")

    return IngestedEvent(
        idx=idx,
        event_id=event_id,
        timestamp=ts,
        source_format="k8s_audit",
        normalized_text=" ".join(parts),
        raw_event=d,
    )


def _normalize_agent_trace(d: Dict[str, Any], idx: int) -> IngestedEvent:
    ts = str(d.get("timestamp") or d.get("ts") or "")
    event_id = str(d.get("trace_id") or d.get("event_id") or d.get("id") or f"ag_{idx:05d}")
    agent = str(d.get("agent") or "")
    tool = str(d.get("tool") or d.get("tool_name") or d.get("action") or "")

    parts: List[str] = []
    if ts:
        parts.append(f"ts={ts}")
    if agent:
        parts.append(f"agent={_compact_val(agent)}")
    if tool:
        parts.append(f"tool={_compact_val(tool)}")

    # Merge args/params dict plus top-level trace keys cleanly
    args = d.get("args") if isinstance(d.get("args"), dict) else {}
    if not args and isinstance(d.get("params"), dict):
        args = d["params"]
    for k, v in args.items():
        if v not in (None, "", [], {}):
            parts.append(f"{k}={_compact_val(v)}")

    skip = {"timestamp", "ts", "trace_id", "event_id", "id", "agent", "tool", "tool_name", "action", "args", "params"}
    for k, v in d.items():
        if k not in skip and v not in (None, "", [], {}):
            parts.append(f"{k}={_compact_val(v)}")

    return IngestedEvent(
        idx=idx,
        event_id=event_id,
        timestamp=ts,
        source_format="agent_trace",
        normalized_text=" ".join(parts),
        raw_event=d,
    )


def _normalize_generic_dict(d: Dict[str, Any], idx: int) -> IngestedEvent:
    ts = str(d.get("timestamp") or d.get("ts") or d.get("time") or "")
    event_id = str(d.get("event_id") or d.get("id") or f"evt_{idx:05d}")
    parts: List[str] = []
    if ts:
        parts.append(f"ts={ts}")
    for k, v in d.items():
        if k in ("timestamp", "ts", "time", "event_id", "id"):
            continue
        if v not in (None, "", [], {}):
            parts.append(f"{k}={_compact_val(v)}")
    return IngestedEvent(
        idx=idx,
        event_id=event_id,
        timestamp=ts,
        source_format="jsonl",
        normalized_text=" ".join(parts) if parts else json.dumps(d, sort_keys=True),
        raw_event=d,
    )


def normalize_event(raw: Any, idx: int) -> IngestedEvent:
    """Auto-detect format and normalize a raw event dict or text line."""
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return normalize_event(parsed, idx)
            except json.JSONDecodeError:
                pass
        m = _ISO_TS_RE.search(stripped)
        return IngestedEvent(
            idx=idx,
            event_id=f"txt_{idx:05d}",
            timestamp=m.group(0) if m else "",
            source_format="text",
            normalized_text=stripped,
            raw_event=raw,
        )

    if isinstance(raw, dict):
        if _is_cloudtrail(raw):
            return _normalize_cloudtrail(raw, idx)
        if _is_k8s_audit(raw):
            return _normalize_k8s_audit(raw, idx)
        if _is_agent_trace(raw):
            return _normalize_agent_trace(raw, idx)
        return _normalize_generic_dict(raw, idx)

    return IngestedEvent(
        idx=idx,
        event_id=f"evt_{idx:05d}",
        timestamp="",
        source_format="text",
        normalized_text=str(raw),
        raw_event=raw,
    )


def _iter_stream(fh: TextIO) -> Iterator[IngestedEvent]:
    idx = 0
    first_nonempty: str | None = None
    for line in fh:
        if line.strip():
            first_nonempty = line
            break
    if first_nonempty is None:
        return

    lead = first_nonempty.lstrip()
    # Handle single JSON CloudTrail {"Records": [...]} or JSON array [...] bundles
    if lead.startswith("[") or (lead.startswith("{") and '"Records"' in lead and not lead.rstrip().endswith("}")):
        full_text = first_nonempty + fh.read()
        try:
            payload = json.loads(full_text)
        except json.JSONDecodeError:
            # Fall back to line-by-line if not valid multi-line JSON
            for raw_line in full_text.splitlines():
                if raw_line.strip():
                    yield normalize_event(raw_line, idx)
                    idx += 1
            return
        if isinstance(payload, dict) and isinstance(payload.get("Records"), list):
            for rec in payload["Records"]:
                yield normalize_event(rec, idx)
                idx += 1
            return
        if isinstance(payload, list):
            for rec in payload:
                yield normalize_event(rec, idx)
                idx += 1
            return
        yield normalize_event(payload, idx)
        return

    # Single-line {"Records": [...]} bundle
    if lead.startswith("{") and '"Records"' in lead:
        try:
            payload = json.loads(lead)
            if isinstance(payload, dict) and isinstance(payload.get("Records"), list):
                for rec in payload["Records"]:
                    yield normalize_event(rec, idx)
                    idx += 1
                # Continue reading any subsequent lines in the stream
                for line in fh:
                    if line.strip():
                        yield normalize_event(line, idx)
                        idx += 1
                return
        except json.JSONDecodeError:
            pass

    # Standard streaming JSONL or plain-text line mode
    yield normalize_event(first_nonempty, idx)
    idx += 1
    for line in fh:
        if line.strip():
            yield normalize_event(line, idx)
            idx += 1


def iter_events(source: Union[str, Path, TextIO]) -> Iterator[IngestedEvent]:
    """Yield normalized ``IngestedEvent`` items from a file path, ``'-'`` (stdin), or open stream."""
    if isinstance(source, (str, Path)):
        if str(source) == "-":
            yield from _iter_stream(sys.stdin)
            return
        p = Path(source)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Event input file does not exist: {p}")
        with p.open("r", encoding="utf-8") as fh:
            yield from _iter_stream(fh)
        return

    yield from _iter_stream(source)
