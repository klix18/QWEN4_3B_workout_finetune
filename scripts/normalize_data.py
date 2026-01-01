#!/usr/bin/env python3
"""
add_system_prompt.py

Reads ChatML-style JSONL from:
  /Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/formatted/formatted.jsonl

Ensures EVERY kept record:
- is valid ChatML: {"messages":[{"role":...,"content":...}, ...]}
- starts with a single consistent system prompt for a professional workout coach
- keeps remaining user/assistant messages in order
- filters obvious truncated assistant outputs (enabled)

Writes processed data to:
  /Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/processed/processed.jsonl

Also writes a skip log with line numbers + reasons to:
  /Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/processed/skipped.jsonl

Run:
  python3 add_system_prompt.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


IN_PATH = Path("/Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/formatted/formatted.jsonl")
OUT_PATH = Path("/Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/processed/processed.jsonl")
SKIP_PATH = Path("/Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/processed/skipped.jsonl")

DEFAULT_SYSTEM_PROMPT = (
    "You are a professional, evidence-based workout coach. "
    "You design safe, effective training plans and give clear exercise technique cues. "
    "You personalize recommendations based on goals, experience level, available equipment, time constraints, "
    "and injuries or limitations. "
    "You encourage progressive overload, appropriate recovery, and good form. "
    "If medical issues or pain are mentioned, you advise consulting a qualified healthcare professional "
    "and avoid diagnosing conditions. "
    "When details are missing, ask concise clarifying questions before prescribing a full program."
)

# -------------------------
# Optional truncation filter
# -------------------------

TRUNC_ENDINGS = (
    " and", " or", " but", " because", " so", " to", " of", " in", " on", " with", " for",
)
TRUNC_PUNCT_RE = re.compile(r"(,|:|-)\s*$")
NUMBERED_LIST_INCOMPLETE_RE = re.compile(r"\n\s*\d+\.\s*$")  # ends with "9." etc.


def looks_truncated(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if NUMBERED_LIST_INCOMPLETE_RE.search(t):
        return True
    if TRUNC_PUNCT_RE.search(t):
        return True
    lower = t.lower()
    for end in TRUNC_ENDINGS:
        if lower.endswith(end):
            return True
    return False


# -------------------------
# ChatML normalization
# -------------------------

def ensure_messages(obj: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    """
    Validate and normalize obj["messages"] into a list of {"role": str, "content": str}.
    Returns None if invalid.
    """
    msgs = obj.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return None

    norm: List[Dict[str, str]] = []
    for m in msgs:
        if not isinstance(m, dict):
            return None
        role = m.get("role")
        content = m.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            return None
        role = role.strip().lower()
        content = content.strip()
        if role not in ("system", "user", "assistant"):
            return None
        if not content:
            return None
        norm.append({"role": role, "content": content})
    return norm


def has_user_and_assistant(msgs: List[Dict[str, str]]) -> bool:
    roles = [m["role"] for m in msgs]
    return ("user" in roles) and ("assistant" in roles)


def strip_leading_systems(msgs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    i = 0
    while i < len(msgs) and msgs[i]["role"] == "system":
        i += 1
    return msgs[i:]


def apply_system_prompt(msgs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Enforce consistency: replace any existing leading system message(s)
    with DEFAULT_SYSTEM_PROMPT.
    """
    remainder = strip_leading_systems(msgs)
    return [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}] + remainder


def write_skip(line_no: int, reason: str, raw_line: str, obj: Optional[Dict[str, Any]] = None) -> None:
    """
    Append a skip record to SKIP_PATH with line number + reason.
    Includes a truncated raw line for debugging.
    """
    rec: Dict[str, Any] = {
        "line": line_no,
        "reason": reason,
        "raw": raw_line[:2000],  # keep logs readable
    }
    if obj is not None:
        # include minimal context only (avoid huge logs)
        if isinstance(obj.get("messages"), list):
            rec["roles"] = [m.get("role") for m in obj["messages"] if isinstance(m, dict)]
    with SKIP_PATH.open("a", encoding="utf-8") as s:
        s.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    if not IN_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {IN_PATH}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # reset skip log each run
    SKIP_PATH.write_text("", encoding="utf-8")

    total_in = 0
    total_out = 0
    skipped = 0

    with IN_PATH.open("r", encoding="utf-8") as r, OUT_PATH.open("w", encoding="utf-8") as w:
        for line_no, raw in enumerate(r, start=1):
            line = raw.strip()
            if not line:
                continue
            total_in += 1

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                write_skip(line_no, "json_decode_error", raw_line=line)
                continue

            msgs = ensure_messages(obj)
            if msgs is None:
                skipped += 1
                write_skip(line_no, "invalid_messages_schema", raw_line=line, obj=obj)
                continue

            if not has_user_and_assistant(msgs):
                skipped += 1
                write_skip(line_no, "missing_user_or_assistant", raw_line=line, obj=obj)
                continue

            # Find last assistant
            last_asst = None
            for m in reversed(msgs):
                if m["role"] == "assistant":
                    last_asst = m["content"]
                    break

            if last_asst is None:
                skipped += 1
                write_skip(line_no, "no_assistant_message", raw_line=line, obj=obj)
                continue

            if looks_truncated(last_asst):
                skipped += 1
                write_skip(line_no, "assistant_looks_truncated", raw_line=line, obj=obj)
                continue

            out_msgs = apply_system_prompt(msgs)
            w.write(json.dumps({"messages": out_msgs}, ensure_ascii=False) + "\n")
            total_out += 1

    print("Done.")
    print(f"Read:    {total_in}")
    print(f"Wrote:   {total_out}")
    print(f"Skipped: {skipped}")
    print(f"Output:  {OUT_PATH}")
    print(f"Skip log:{SKIP_PATH}")


if __name__ == "__main__":
    main()
