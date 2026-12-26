"""YAML and JSON enterprise compliance policy loader (zero extra dependencies).

Supports standard YAML policy files via PyYAML when available and falls back
cleanly to a built-in stdlib YAML parser covering ``policies:`` lists of
mapping items, quoted/unquoted scalars, inline ``[a, b]`` lists, block lists,
booleans, and ``#`` comments.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

import pydantic as _pydantic
from pydantic import BaseModel, Field, ValidationError

try:  # Optional extra; built-in stdlib parser is always available
    import yaml as _pyyaml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _pyyaml = None

_PYDANTIC_V2 = int(_pydantic.__version__.split(".")[0]) >= 2
_ALLOWED_SEVERITIES = ("critical", "high", "medium", "low")

if _PYDANTIC_V2:

    class PolicyRule(BaseModel):
        """Single enterprise security or compliance policy rule."""

        id: str
        name: str
        rule: str
        severity: Literal["critical", "high", "medium", "low"] = "high"
        owner: str = "security@local"
        domains: List[str] = Field(default_factory=list)
        enabled: bool = True

else:

    class PolicyRule(BaseModel):  # type: ignore[no-redef]
        """Single enterprise security or compliance policy rule (Pydantic v1 compat)."""

        id: str
        name: str
        rule: str
        severity: str = "high"
        owner: str = "security@local"
        domains: List[str] = Field(default_factory=list)
        enabled: bool = True

        @_pydantic.validator("severity")
        def _check_severity(cls, value: str) -> str:
            if value not in _ALLOWED_SEVERITIES:
                raise ValueError(
                    f"severity must be one of {_ALLOWED_SEVERITIES}, got {value!r}"
                )
            return value


def _strip_yaml_comment(line: str) -> str:
    """Remove trailing ``# ...`` comments outside single or double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val == "":
        return ""
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        if len(val) >= 2:
            inner = val[1:-1]
            if val[0] == '"':
                return inner.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
            return inner.replace("''", "'")
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        parts: List[str] = []
        buf: List[str] = []
        in_s = False
        in_d = False
        for ch in inner:
            if ch == "'" and not in_d:
                in_s = not in_s
                buf.append(ch)
            elif ch == '"' and not in_s:
                in_d = not in_d
                buf.append(ch)
            elif ch == "," and not in_s and not in_d:
                parts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        if buf:
            parts.append("".join(buf))
        return [_parse_yaml_scalar(p) for p in parts if p.strip()]

    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    return val


def _split_key_value(segment: str) -> Tuple[str, str]:
    in_single = False
    in_double = False
    for idx, ch in enumerate(segment):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(segment) or segment[idx + 1].isspace():
                key = segment[:idx].strip().strip("\"'")
                val = segment[idx + 1 :].strip()
                if not key:
                    raise ValueError(f"Empty YAML key in line: {segment!r}")
                return key, val
    raise ValueError(f"Expected 'key: value' mapping entry, got: {segment!r}")


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Stdlib-only YAML parser for Watchdog policy files."""
    root: Dict[str, Any] = {}
    current_list_key: Optional[str] = None
    current_item: Optional[Dict[str, Any]] = None
    current_sublist_key: Optional[str] = None
    current_sublist_indent: int = -1

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue

        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.lstrip(" ")

        # Nested block list inside a policy item (e.g. domains:\n  - cloudtrail)
        if (
            current_item is not None
            and current_sublist_key is not None
            and stripped.startswith("- ")
            and indent >= current_sublist_indent
        ):
            current_item[current_sublist_key].append(_parse_yaml_scalar(stripped[2:]))
            continue

        # Top-level key
        if indent == 0 and not stripped.startswith("- "):
            current_item = None
            current_sublist_key = None
            current_sublist_indent = -1
            try:
                key, val = _split_key_value(stripped)
            except ValueError as exc:
                raise ValueError(f"YAML syntax error on line {lineno}: {exc}") from exc
            if val == "":
                root[key] = []
                current_list_key = key
            else:
                root[key] = _parse_yaml_scalar(val)
                current_list_key = None
            continue

        # New list item under a top-level list key (e.g. "- id: POL-01")
        if stripped.startswith("- "):
            if current_list_key is None or not isinstance(root.get(current_list_key), list):
                raise ValueError(f"YAML list item on line {lineno} has no parent list key")
            rest = stripped[2:].strip()
            current_sublist_key = None
            current_sublist_indent = -1
            if ":" in rest:
                try:
                    k, v = _split_key_value(rest)
                except ValueError as exc:
                    raise ValueError(f"YAML syntax error on line {lineno}: {exc}") from exc
                item: Dict[str, Any] = {}
                if v == "":
                    item[k] = []
                    current_sublist_key = k
                    current_sublist_indent = indent + 2
                else:
                    item[k] = _parse_yaml_scalar(v)
                root[current_list_key].append(item)
                current_item = item
            else:
                root[current_list_key].append(_parse_yaml_scalar(rest))
                current_item = None
            continue

        # Key/value continuation inside the current list mapping item
        if current_item is not None:
            current_sublist_key = None
            current_sublist_indent = -1
            try:
                k, v = _split_key_value(stripped)
            except ValueError as exc:
                raise ValueError(f"YAML syntax error on line {lineno}: {exc}") from exc
            if v == "":
                current_item[k] = []
                current_sublist_key = k
                current_sublist_indent = indent
            else:
                current_item[k] = _parse_yaml_scalar(v)
            continue

        raise ValueError(f"Unexpected YAML indentation on line {lineno}: {raw_line!r}")

    return root


def load_policies(
    path: Union[str, Path],
    include_disabled: bool = False,
) -> List[PolicyRule]:
    """Load and validate compliance policies from a ``.yaml``/``.yml`` or ``.json`` file."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise ValueError(f"Policy file does not exist: {p}")

    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in policy file {p}: {exc}") from exc
    elif suffix in (".yaml", ".yml"):
        if _pyyaml is not None:
            try:
                data = _pyyaml.safe_load(text)
            except Exception as exc:
                raise ValueError(f"Invalid YAML in policy file {p}: {exc}") from exc
        else:
            data = _parse_simple_yaml(text)
    else:
        raise ValueError(f"Unsupported policy file extension '{suffix}' (expected .yaml, .yml, or .json)")

    if not isinstance(data, dict) or "policies" not in data:
        raise ValueError(f"Policy file {p} must contain a top-level 'policies' list")

    raw_policies = data["policies"]
    if not isinstance(raw_policies, list):
        raise ValueError(f"'policies' in {p} must be a list, got {type(raw_policies).__name__}")

    seen_ids: Set[str] = set()
    rules: List[PolicyRule] = []
    for i, entry in enumerate(raw_policies):
        if not isinstance(entry, dict):
            raise ValueError(f"Policy entry #{i} in {p} must be a mapping/dict")
        try:
            rule = PolicyRule(**entry)
        except (ValidationError, TypeError) as exc:
            raise ValueError(f"Invalid policy schema at index {i} in {p}: {exc}") from exc

        rule_id = rule.id.strip()
        if not rule_id:
            raise ValueError(f"Policy at index {i} in {p} has an empty 'id'")
        if not rule.name.strip():
            raise ValueError(f"Policy '{rule_id}' in {p} has an empty 'name'")
        if not rule.rule.strip():
            raise ValueError(f"Policy '{rule_id}' in {p} has an empty 'rule'")
        if rule_id in seen_ids:
            raise ValueError(f"Duplicate policy id '{rule_id}' in {p}")
        seen_ids.add(rule_id)

        cleaned = PolicyRule(
            id=rule_id,
            name=rule.name.strip(),
            rule=rule.rule.strip(),
            severity=rule.severity,
            owner=rule.owner.strip() or "security@local",
            domains=[str(d).strip().lower() for d in rule.domains if str(d).strip()],
            enabled=rule.enabled,
        )
        if include_disabled or cleaned.enabled:
            rules.append(cleaned)

    return rules
