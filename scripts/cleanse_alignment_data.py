#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Clean alignment_data.json for DPO / SFT.

Fixes:
- Removes prompt echo (system/user/assistant)
- Removes <think>, </think>, <tool_call>, </tool_call>, tool artifacts (balanced or unbalanced)
- Keeps only the final assistant answer text
- Preserves messages structure + meta
- Atomic write + backup

Input:
  /home/jovyan/work/Part_01_FineTuning_enhanced/data/processed/alignment_data.json

Output (in-place):
  same path, cleaned
  backup saved as *.bak (only created once)
"""

import json
import os
import re
import shutil
from typing import List, Dict, Any

PATH = "/home/jovyan/work/Part_01_FineTuning_enhanced/data/processed/alignment_data.json"


# ---------------------------- cleaning logic ----------------------------

# Balanced blocks first
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
TOOL_BLOCK_RE  = re.compile(r"<tool_call>.*?</tool_call>", re.S | re.I)

# Stray/unbalanced tags
THINK_TAG_RE   = re.compile(r"</?think>", re.I)
TOOL_TAG_RE    = re.compile(r"</?tool_call>|</?tool>", re.I)

# Prompt-echo pattern: "system ... user ... assistant ..."
ROLE_ECHO_RE = re.compile(
    r"(system\s+.*?)(user\s+.*?)(assistant\s+)",
    re.S | re.I
)

# Sometimes the model prints role headers on separate lines repeatedly
LEADING_ROLE_LINES_RE = re.compile(
    r"^\s*(system|user|assistant)\s*\n+",
    re.I
)

# Remove any repeated empty tool-call placeholders
EMPTY_TOOLCALL_RE = re.compile(r"<tool_call>\s*</tool_call>", re.S | re.I)


def clean_text(text: str) -> str:
    if not text:
        return ""

    # Normalize newlines a bit
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 1) Remove empty tool calls
    text = EMPTY_TOOLCALL_RE.sub("", text)

    # 2) Remove balanced blocks
    text = THINK_BLOCK_RE.sub("", text)
    text = TOOL_BLOCK_RE.sub("", text)

    # 3) Remove stray tags (unbalanced)
    text = THINK_TAG_RE.sub("", text)
    text = TOOL_TAG_RE.sub("", text)

    # 4) Remove echoed "system ... user ... assistant ..."
    m = ROLE_ECHO_RE.search(text)
    if m:
        text = text[m.end():]

    # 5) Strip any lingering leading role lines
    # (do a few passes in case it repeats)
    for _ in range(5):
        new = LEADING_ROLE_LINES_RE.sub("", text)
        if new == text:
            break
        text = new

    # 6) Final trim + collapse excessive blank lines
    text = text.strip()
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text


# ---------------------------- main cleanup ----------------------------

def main():
    if not os.path.exists(PATH):
        raise FileNotFoundError(PATH)

    # Backup first (safety) — only once
    backup_path = PATH + ".bak"
    if not os.path.exists(backup_path):
        shutil.copy2(PATH, backup_path)
        print(f"[backup] saved to {backup_path}")
    else:
        print(f"[backup] already exists: {backup_path}")

    with open(PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise TypeError("Expected top-level JSON array (list).")

    cleaned = 0
    skipped = 0
    emptied = 0

    for idx, item in enumerate(data):
        msgs = item.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3:
            skipped += 1
            continue

        # Find the last assistant message (robust)
        assistant_idx = None
        for j in range(len(msgs) - 1, -1, -1):
            if isinstance(msgs[j], dict) and msgs[j].get("role") == "assistant":
                assistant_idx = j
                break

        if assistant_idx is None:
            skipped += 1
            continue

        original = msgs[assistant_idx].get("content", "")
        cleaned_text = clean_text(original)

        if cleaned_text != original:
            cleaned += 1

        if cleaned_text == "":
            emptied += 1

        msgs[assistant_idx]["content"] = cleaned_text

    # Atomic write
    tmp = PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, PATH)

    print("Done.")
    print(f"Cleaned items: {cleaned}")
    print(f"Skipped items: {skipped}")
    print(f"Emptied assistant content: {emptied}")
    print(f"Path: {PATH}")


if __name__ == "__main__":
    main()
