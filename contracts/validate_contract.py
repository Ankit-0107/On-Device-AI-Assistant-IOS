"""Validate Week-1 frozen tool JSON schemas, GBNF parity, and golden fixtures."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "tool_schemas.json"
GBNF_PATH = ROOT / "tool_call.gbnf"
EXAMPLES_PATH = ROOT / "examples.jsonl"
INVALID_PATH = ROOT / "invalid_examples.jsonl"

RULE_DEF_RE = re.compile(r"^([a-z][a-z0-9-]*)\s*::=", re.MULTILINE)
IDENT_RE = re.compile(r"\b([a-z][a-z0-9-]*)\b")
GBNF_TOOL_RE = re.compile(r'call-[a-z0-9-]+\s*::=[\s\S]*?\\"name\\"[\s\S]*?\\"([a-z_]+)\\"')


def strip_gbnf_comments_and_strings(text: str) -> str:
    out_lines: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"#.*$", "", line)
        # Remove double-quoted literals and bracketed char classes
        line = re.sub(r'"(?:\\.|[^"\\])*"', " ", line)
        line = re.sub(r"\[(?:\\.|[^\]\\])*\]", " ", line)
        out_lines.append(line)
    return "\n".join(out_lines)


def check_canonical_order(obj: dict, label: str, errors: list[str]) -> None:
    t = obj.get("type")
    if t == "tool_calls":
        if list(obj.keys()) != ["type", "calls"]:
            errors.append(f"{label}: tool_calls key order must be ['type', 'calls'], got {list(obj.keys())}")
        for idx, call in enumerate(obj.get("calls", [])):
            if list(call.keys()) != ["name", "args"]:
                errors.append(f"{label}.calls[{idx}]: key order must be ['name', 'args'], got {list(call.keys())}")
            expected_arg_order = {
                "set_alarm": ["hour", "minute", "label"],
                "set_timer": ["seconds", "label"],
                "create_reminder": ["text", "due_iso"],
                "send_message": ["phone_number", "message"],
                "search_documents": ["query", "top_k"],
                "search_notes": ["query", "top_k"],
            }.get(call.get("name"))
            if expected_arg_order:
                actual = list(call["args"].keys())
                filtered = [k for k in expected_arg_order if k in actual]
                if actual != filtered:
                    errors.append(f"{label}.calls[{idx}].args: expected order {filtered}, got {actual}")
    elif t == "final_answer":
        if list(obj.keys()) != ["type", "answer", "citations"]:
            errors.append(f"{label}: final_answer key order must be ['type', 'answer', 'citations']")
        for idx, cit in enumerate(obj.get("citations", [])):
            if list(cit.keys()) != ["doc", "page", "chunk_id"]:
                errors.append(f"{label}.citations[{idx}]: key order must be ['doc', 'page', 'chunk_id']")
    elif t == "refusal":
        if list(obj.keys()) != ["type", "reason", "message"]:
            errors.append(f"{label}: refusal key order must be ['type', 'reason', 'message']")


def main() -> int:
    errors: list[str] = []

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    defs = schema["$defs"]
    schema_tools = {
        defs[ref["$ref"].split("/")[-1]]["properties"]["name"]["const"]
        for ref in defs["tool_call"]["oneOf"]
    }
    schema_reasons = set(defs["refusal_envelope"]["properties"]["reason"]["enum"])
    schema_sections = set(defs["settings_section"]["enum"])

    # 1. Validate golden examples + canonical key order + coverage
    seen_tools: set[str] = set()
    seen_envelopes: set[str] = set()
    seen_reasons: set[str] = set()
    valid_count = 0

    for lineno, line in enumerate(EXAMPLES_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        payload = row["output"]
        label = f"examples.jsonl:{lineno} ({row['id']})"
        errs = list(validator.iter_errors(payload))
        if errs:
            errors.append(f"{label} failed schema: {errs[0].message}")
        check_canonical_order(payload, label, errors)
        seen_envelopes.add(payload.get("type", ""))
        if payload.get("type") == "tool_calls":
            for call in payload["calls"]:
                seen_tools.add(call["name"])
        elif payload.get("type") == "refusal":
            seen_reasons.add(payload["reason"])
        valid_count += 1

    # 2. Validate negative examples MUST fail
    invalid_count = 0
    for lineno, line in enumerate(INVALID_PATH.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        label = f"invalid_examples.jsonl:{lineno} ({row['id']})"
        if validator.is_valid(row["output"]):
            errors.append(f"{label} unexpectedly PASSED schema validation")
        invalid_count += 1

    # 3. Validate coverage
    if seen_tools != schema_tools:
        errors.append(f"Examples missing tools: {sorted(schema_tools - seen_tools)}")
    if seen_envelopes != {"tool_calls", "final_answer", "refusal"}:
        errors.append(f"Examples missing envelopes: {sorted({'tool_calls', 'final_answer', 'refusal'} - seen_envelopes)}")
    if seen_reasons != schema_reasons:
        errors.append(f"Examples missing refusal reasons: {sorted(schema_reasons - seen_reasons)}")

    # 4. Validate GBNF rule closure & enum/tool parity
    gbnf_text = GBNF_PATH.read_text(encoding="utf-8")
    if r"\-" in gbnf_text:
        errors.append("GBNF contains unsupported '\\-' escape; place literal '-' first or last in [...]")
    for lineno, line in enumerate(gbnf_text.splitlines(), start=1):
        if re.match(r"^[a-z][a-z0-9-]*\s*::=\s*$", line):
            errors.append(f"GBNF line {lineno}: rule RHS must start on same line as '::=' for llama.cpp")
    defined_rules = set(RULE_DEF_RE.findall(gbnf_text))
    if "root" not in defined_rules:
        errors.append("GBNF missing 'root' rule")

    # Ensure every non-terminal referenced on RHS is defined
    stripped = strip_gbnf_comments_and_strings(gbnf_text)
    for m in re.finditer(r"^[a-z][a-z0-9-]*\s*::=([\s\S]*?)(?=^[a-z][a-z0-9-]*\s*::=|\Z)", stripped, re.MULTILINE):
        rhs = m.group(1)
        for ident in IDENT_RE.findall(rhs):
            if ident not in defined_rules:
                errors.append(f"GBNF references undefined rule '{ident}'")

    gbnf_tools = set(GBNF_TOOL_RE.findall(gbnf_text))
    if gbnf_tools != schema_tools:
        errors.append(
            f"Tool parity mismatch between schema and GBNF: "
            f"only_in_schema={sorted(schema_tools - gbnf_tools)}, "
            f"only_in_gbnf={sorted(gbnf_tools - schema_tools)}"
        )

    reason_block = re.search(r"refusal-reason\s*::=([\s\S]*?)(?=\n\n|\Z)", gbnf_text)
    gbnf_reasons = set(re.findall(r'\\"([a-z_]+)\\"', reason_block.group(1))) if reason_block else set()
    if gbnf_reasons != schema_reasons:
        errors.append(f"Refusal reason mismatch: schema={sorted(schema_reasons)} vs gbnf={sorted(gbnf_reasons)}")

    section_block = re.search(r"settings-section\s*::=([\s\S]*?)(?=\n\n|\Z)", gbnf_text)
    gbnf_sections = set(re.findall(r'\\"([a-z_]+)\\"', section_block.group(1))) if section_block else set()
    if gbnf_sections != schema_sections:
        errors.append(f"Settings section mismatch: schema={sorted(schema_sections)} vs gbnf={sorted(gbnf_sections)}")

    if errors:
        print("CONTRACT VALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(
        f"CONTRACT VALIDATION PASSED: {len(schema_tools)} tools, "
        f"{valid_count} valid examples (full coverage), "
        f"{invalid_count} invalid examples rejected, "
        f"{len(defined_rules)} GBNF rules closed and in 1:1 parity."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
