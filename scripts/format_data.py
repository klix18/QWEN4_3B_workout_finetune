#!/usr/bin/env python3
"""
format_data.py

Normalize mixed fitness/workout JSONL formats into a single ChatML-style JSONL:

Output line format:
{"messages":[
  {"role":"system","content":"..."} (optional),
  {"role":"user","content":"..."},
  {"role":"assistant","content":"..."}
]}

Input raw folder:
  /Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/raw

Output file:
  /Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/formatted/formatted.jsonl

Handles these input variants:
1) {"instruction": "...", "output": "..."}
2) {"instruction": "...", "output": "...", "text": "<s>[INST] ... [/INST] ... </s>"}  (we prefer instruction/output)
3) {"text": "<s>[INST] ... [/INST] ... </s>"} possibly with "<<SYS>>...<</SYS>>" inside the [INST] block
Skips obvious header rows like {"instruction":"instruction","output":"output",...}
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List


RAW_DIR = Path("/Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/raw")
OUT_PATH = Path("/Users/kevinli_home/Desktop/WorkoutGuy/Part_01_FineTuning_enhanced/data/formatted/formatted.jsonl")


# -------------------------
# Text cleaning / parsing
# -------------------------

SYS_RE = re.compile(r"<<SYS>>(.*?)<</SYS>>", re.DOTALL)
INST_RE = re.compile(r"\[INST\](.*?)\[/INST\](.*)", re.DOTALL)

def _normalize_special_tokens(s: str) -> str:
    """Remove common chat template wrapper tokens."""
    if not s:
        return s
    s = s.replace("<\\/s>", "</s>").replace("<\\s>", "<s>")
    s = s.replace("<\/s>", "</s>").replace("<s>", "").replace("</s>", "")
    # common leading/trailing whitespace
    return s.strip()

def _collapse_whitespace(s: str) -> str:
    # keep internal newlines, just trim end spaces on each line
    lines = [ln.rstrip() for ln in s.splitlines()]
    return "\n".join(lines).strip()

def parse_inst_text(text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Parse a single string that looks like:
      <s>[INST] ... [/INST] ... </s>

    Returns: (system, user, assistant)
    """
    if not text:
        return None, None, None

    t = _normalize_special_tokens(text)

    m = INST_RE.search(t)
    if not m:
        return None, None, None

    inst_block = m.group(1).strip()
    assistant = m.group(2).strip()

    # Extract optional system block
    sys_m = SYS_RE.search(inst_block)
    system = None
    if sys_m:
        system = sys_m.group(1).strip()
        inst_block = SYS_RE.sub("", inst_block).strip()

    user = inst_block
    user = _collapse_whitespace(user)
    assistant = _collapse_whitespace(assistant)
    if system is not None:
        system = _collapse_whitespace(system)

    if not user or not assistant:
        return None, None, None

    return system, user, assistant

def record_to_chatml(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Convert a raw record into {"messages":[...]} or return None if invalid.
    """
    # Prefer explicit instruction/output if present
    instr = rec.get("instruction")
    out = rec.get("output")

    # Skip common header row / junk
    if isinstance(instr, str) and isinstance(out, str):
        if instr.strip().lower() == "instruction" and out.strip().lower() == "output":
            return None

    if isinstance(instr, str) and isinstance(out, str) and instr.strip() and out.strip():
        user = _collapse_whitespace(instr)
        assistant = _collapse_whitespace(out)
        if not user or not assistant:
            return None
        return {"messages": [{"role": "user", "content": user},
                             {"role": "assistant", "content": assistant}]}

    # Otherwise try parsing "text"
    text = rec.get("text")
    if isinstance(text, str) and text.strip():
        system, user, assistant = parse_inst_text(text)
        if not user or not assistant:
            return None
        msgs: List[Dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": assistant})
        return {"messages": msgs}

    return None


# -------------------------
# Main
# -------------------------

def main() -> None:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"RAW_DIR not found: {RAW_DIR}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    in_files = sorted([p for p in RAW_DIR.glob("*.jsonl") if p.is_file()])
    if not in_files:
        raise FileNotFoundError(f"No .jsonl files found in: {RAW_DIR}")

    total_in = 0
    total_out = 0
    total_skipped = 0

    with OUT_PATH.open("w", encoding="utf-8") as w:
        for fp in in_files:
            with fp.open("r", encoding="utf-8") as r:
                for line_no, line in enumerate(r, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    total_in += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        total_skipped += 1
                        continue

                    chatml = record_to_chatml(rec)
                    if chatml is None:
                        total_skipped += 1
                        continue

                    w.write(json.dumps(chatml, ensure_ascii=False) + "\n")
                    total_out += 1

    print("Done.")
    print(f"Input files: {len(in_files)}")
    print(f"Total lines read: {total_in}")
    print(f"Total lines written: {total_out}")
    print(f"Total skipped: {total_skipped}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
