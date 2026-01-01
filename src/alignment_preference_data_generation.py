#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Alignment data generator for workout coach DPO:
1) Use 100 hardcoded workout questions
2) Load base model ONCE using Unsloth (4-bit)
3) Apply your LoRA adapter once (PEFT)
4) For each question: generate 2 answers under 2 different system prompts
5) Use GPT-5.2 evaluator to pick better answer
6) Save BOTH chosen + rejected answers per question for DPO
7) Stream to alignment_data.json every 10 items (JSON array checkpoint)

Output schema per item:
{
  "prompt": "<chat prompt string (system+user)>",
  "chosen": "<preferred assistant answer>",
  "rejected": "<non-preferred assistant answer>",
  "meta": {...}
}

Requires:
  pip install -U unsloth peft openai python-dotenv
Env:
  OPENAI_API_KEY in .env
"""

import os
import json
import random
import re
import shutil
from typing import List, Dict, Any
from dotenv import load_dotenv

load_dotenv()

# ---------------------------- Config ----------------------------

BASE_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_DIR = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_v1/full"
OUT_PATH = "/home/jovyan/work/Part_01_FineTuning_enhanced/data/processed/alignment_data.json"

N_QUESTIONS = 100
FLUSH_EVERY = 10

GEN_MAX_NEW_TOKENS = 320
GEN_TEMPERATURE = 0.4
GEN_TOP_P = 0.9

EVAL_MODEL = "gpt-5.2"

SYSTEM_PROMPT_A = (
    "You are a professional, evidence-based workout coach. "
    "Be structured and practical. Use bullet points and clear progressions. "
    "Prioritize safety and correct technique. Avoid medical diagnosis; if pain persists advise seeing a clinician."
)

SYSTEM_PROMPT_B = (
    "You are a tough-love strength coach who is still evidence-based. "
    "Be concise, direct, and action-oriented. Emphasize progressive overload, effort, and consistency. "
    "Still include safety cues and substitutions when needed. Avoid medical diagnosis."
)

# ---------------------------- OpenAI (Evaluator) ----------------------------

def require_openai_key() -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Missing OPENAI_API_KEY in .env or environment.")
    return key

def openai_client():
    from openai import OpenAI
    return OpenAI(api_key=require_openai_key())

def gpt52_evaluate_pair(
    client,
    question: str,
    sys_a: str,
    ans_a: str,
    sys_b: str,
    ans_b: str,
) -> Dict[str, Any]:
    """
    Ask GPT-5.2 to choose the better answer. Returns strict JSON.
    """
    eval_instructions = """
You are judging two answers to the same workout coaching question.
Pick the better answer based on:
- Safety (avoid harmful advice, includes sensible cautions)
- Correctness (exercise science, technique, programming logic)
- Usefulness (actionable steps, specificity)
- Structure/clarity

Return STRICT JSON with:
{
  "winner": "A" or "B",
  "reason": "short reason (1-3 sentences)",
  "scores": {
    "A": {"safety":0-5,"correctness":0-5,"usefulness":0-5,"clarity":0-5},
    "B": {"safety":0-5,"correctness":0-5,"usefulness":0-5,"clarity":0-5}
  }
}
No extra keys.
"""
    content = f"""Question:
{question}

Answer A (system={sys_a}):
{ans_a}

Answer B (system={sys_b}):
{ans_b}
"""
    resp = client.responses.create(
        model=EVAL_MODEL,
        input=[
            {"role": "system", "content": eval_instructions.strip()},
            {"role": "user", "content": content},
        ],
        text={"format": {"type": "json_object"}},
    )
    return json.loads(resp.output_text)

# ---------------------------- Hardcoded questions ----------------------------

QUESTIONS = [
    # Beginner-friendly / general
    "Design a 30-minute full-body dumbbell workout for a beginner. Include warm-up, main sets, and cooldown.",
    "I can only train 2 days per week. What’s the simplest plan to build strength without overthinking it?",



    # Fat loss / conditioning
    "I want to lose fat but hate running. Give me a low-impact conditioning plan I can do 3x/week.",
    "Design a 25-minute workout that burns calories without jumping (apartment-friendly).",



    # Hypertrophy / bodybuilding style
    "Give me a 3-day hypertrophy plan that prioritizes chest and back with limited time (45 min/session).",
    "Explain ideal sets/reps/rest for hypertrophy, and how close to failure I should train.",


    # Strength / powerlifting-ish
    "Give me a 3-day strength plan built around squat, bench, and deadlift (beginner-intermediate).",
    "Explain RPE like I’m 5, and how to use it to choose working weights.",



    # Mobility / flexibility / movement quality
    "My ankles are stiff and my squat depth is limited—what should I do daily for 10 minutes?",
    "Create a mobility routine for desk posture (hips + thoracic spine) I can do at home.",



    # Pain/discomfort substitutions (non-medical)
    "Overhead pressing gives me front shoulder discomfort. What substitutions and cues should I use?",
    "My knees feel achy during squats. What technique tweaks and alternative exercises should I try first?",



    # Equipment constraints / home gym
    "I only have adjustable dumbbells and a bench. Create a 4-day program (45 min/session).",
    "I only have resistance bands. Give me a full-body plan that progresses week to week.",



    # Specific technique coaching
    "Give me step-by-step cues to improve squat depth without losing bracing.",
    "How should I brace for a deadlift? Give cues and a simple drill.",



    # Programming / progression
    "Give me a 4-week progressive overload plan for pull-ups if I can do only 2 strict reps.",
    "What’s the simplest way to progress weights every week without stalling?",


    # Tone/style variety (funny, skeptical, anxious, direct)
    "Convince me lifting is worth it in 60 seconds. I’m skeptical and hate gym culture.",
    "I’m anxious about being judged at the gym. Give me a simple plan and confidence tips (no fluff).",


]
assert len(QUESTIONS) == 20

# ---------------------------- Cleaning (optional but recommended) ----------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_TOOL_TAG_RE = re.compile(r"</?tool_call>|</?tool>", re.I)
# Strips "system\n...\nuser\n...\nassistant\n" prompt-echo if present
_ROLE_ECHO_RE = re.compile(r"^\s*system\s+.*?\s+user\s+.*?\s+assistant\s+", re.S | re.I)

def clean_model_output(text: str) -> str:
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    text = _TOOL_TAG_RE.sub("", text)
    text = _ROLE_ECHO_RE.sub("", text)
    # remove leftover tool_call blobs sometimes emitted
    text = text.replace("<tool_call>", "").replace("</tool_call>", "")
    return text.strip()

# ---------------------------- Local model (Unsloth + LoRA) ----------------------------

def load_unsloth_with_adapter(base_model_name: str, adapter_dir: str):
    from unsloth import FastLanguageModel
    from peft import PeftModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    model = FastLanguageModel.for_inference(model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer

def build_chat_prompt(tokenizer, system_prompt: str, question: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"SYSTEM: {system_prompt}\nUSER: {question}\nASSISTANT:"

def generate_answer(model, tokenizer, system_prompt: str, question: str) -> str:
    import torch

    prompt = build_chat_prompt(tokenizer, system_prompt, question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=GEN_MAX_NEW_TOKENS,
            do_sample=(GEN_TEMPERATURE > 0),
            temperature=GEN_TEMPERATURE,
            top_p=GEN_TOP_P,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    decoded = tokenizer.decode(out[0], skip_special_tokens=True)

    # Best-effort extraction of the completion
    if prompt in decoded:
        decoded = decoded.split(prompt, 1)[-1]
    elif "ASSISTANT:" in decoded:
        decoded = decoded.split("ASSISTANT:")[-1]

    return clean_model_output(decoded)

# ---------------------------- Output streaming (JSON array) ----------------------------

def load_existing_array(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []

def atomic_write_json_array(path: str, items: List[Dict[str, Any]]):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def backup_once(path: str):
    if os.path.exists(path):
        bak = path + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(path, bak)
            print(f"[backup] saved to {bak}")

# ---------------------------- Main ----------------------------

def main():
    random.seed(42)

    # OpenAI client for evaluator
    client = openai_client()

    print("[1/4] Using hardcoded question bank...")
    questions = QUESTIONS
    print(f"  got {len(questions)} questions")

    print("[2/4] Loading base once (Unsloth 4-bit) + applying adapter...")
    model, tokenizer = load_unsloth_with_adapter(BASE_MODEL_NAME, ADAPTER_DIR)
    print("  loaded model+tokenizer")

    backup_once(OUT_PATH)

    existing = load_existing_array(OUT_PATH)
    done = len(existing)
    if done > 0:
        print(f"[resume] Found {done} existing items in {OUT_PATH}. Will continue.")
    else:
        print(f"[output] Writing to {OUT_PATH}")

    results = existing[:]
    buffer_new = 0

    print("[3/4] Generating A/B answers + evaluating with GPT-5.2 (saving chosen+rejected)...")

    for i, q in enumerate(questions):
        if i < done:
            continue

        # Generate two different answers from the same adapter model
        ans_a = generate_answer(model, tokenizer, SYSTEM_PROMPT_A, q)
        ans_b = generate_answer(model, tokenizer, SYSTEM_PROMPT_B, q)

        # If either is empty, still save but evaluator likely picks the non-empty one
        judge = gpt52_evaluate_pair(client, q, "SYSTEM_PROMPT_A", ans_a, "SYSTEM_PROMPT_B", ans_b)
        winner = (judge.get("winner") or "").strip()

        if winner not in ("A", "B"):
            # Safe fallback: choose longer non-empty answer
            winner = "A" if len(ans_a) >= len(ans_b) else "B"

        chosen_sys = SYSTEM_PROMPT_A if winner == "A" else SYSTEM_PROMPT_B
        rejected_sys = SYSTEM_PROMPT_B if winner == "A" else SYSTEM_PROMPT_A

        chosen_ans = ans_a if winner == "A" else ans_b
        rejected_ans = ans_b if winner == "A" else ans_a

        # DPO "prompt" is typically the *input* (system+user). Chosen/rejected are completions.
        prompt_text = build_chat_prompt(tokenizer, chosen_sys, q)
        # NOTE: We intentionally use chosen_sys inside prompt_text so each item is self-contained.

        item = {
            "prompt": prompt_text,
            "chosen": chosen_ans,
            "rejected": rejected_ans,
            "meta": {
                "question_index": i,
                "winner": winner,
                "judge": judge,
                "base_model": BASE_MODEL_NAME,
                "adapter_dir": ADAPTER_DIR,
                "system_prompts": {
                    "A": SYSTEM_PROMPT_A,
                    "B": SYSTEM_PROMPT_B,
                    "chosen": chosen_sys,
                    "rejected": rejected_sys,
                },
                "gen": {
                    "max_new_tokens": GEN_MAX_NEW_TOKENS,
                    "temperature": GEN_TEMPERATURE,
                    "top_p": GEN_TOP_P,
                },
            },
        }

        results.append(item)
        buffer_new += 1

        print(f"[{len(results)}/{done+N_QUESTIONS}] Q{i}: winner={winner}  (chosen_len={len(chosen_ans)}, rej_len={len(rejected_ans)})")

        if buffer_new >= FLUSH_EVERY:
            print(f"[4/4] Flushing {buffer_new} items to {OUT_PATH} ...")
            atomic_write_json_array(OUT_PATH, results)
            buffer_new = 0

    if buffer_new > 0:
        print(f"[final flush] Writing last {buffer_new} items to {OUT_PATH}")
        atomic_write_json_array(OUT_PATH, results)

    print(f"Done. Total saved items: {len(results)}")
    print(f"Output: {OUT_PATH}")

if __name__ == "__main__":
    main()
