#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
elo_base_sft_main_second-50qs.py

Elo tournament for workout-domain prompts across 4 models:
  - base:      Qwen/Qwen3-4B-Instruct-2507
  - dpo_main:  LoRA adapter at /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_main
  - sft_v1:    LoRA adapter at /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_v1/full
  - dpo_second:LoRA adapter at /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_second

Key features:
  ✅ Loads BASE model once, loads adapters into a single PeftModel, switches adapters via set_adapter().
  ✅ Generates responses for 50 workout prompts.
  ✅ Streams generation results to JSONL as they are produced (so you won't lose an overnight run).
  ✅ Runs AI-judge pairwise comparisons (GPT-5.2 from .env OPENAI_API_KEY) and updates Elo per prompt per pair.
  ✅ Streams judge decisions to JSONL as they are produced.
  ✅ Writes final full JSON summary to:
     /home/jovyan/work/Part_01_FineTuning_enhanced/evals/elo_base_sft_main_second.json

Important:
  - This script is compatible with older OpenAI SDKs that don't support `response_format`.
    It falls back to prompting for JSON and parsing it.

Usage:
  python elo_base_sft_main_second-50qs.py \
    --max_new_tokens 768 --temperature 0.3 --top_p 0.9 --k 24 --draw_margin 0.0

Resume:
  - If generation JSONL exists, it will skip already-generated (model, prompt_index).
  - If judge JSONL exists, it will skip already-judged (pair, prompt_index).
"""

import os
import re
import json
import math
import time
import argparse
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple, Optional, Set

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# OpenAI judge (from .env)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


# -----------------------------
# Config
# -----------------------------

BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

ADAPTERS = {
    "dpo_main":   "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_main",
    "sft_v1":     "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_v1/full",
    "dpo_second": "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_second",
}

OUT_DIR = "/home/jovyan/work/Part_01_FineTuning_enhanced/evals"
OUT_JSON_DEFAULT = os.path.join(OUT_DIR, "elo_base_sft_main_second.json")

# Streaming logs (JSONL)
GEN_JSONL_DEFAULT   = os.path.join(OUT_DIR, "elo_base_sft_main_second.generations.jsonl")
JUDGE_JSONL_DEFAULT = os.path.join(OUT_DIR, "elo_base_sft_main_second.judgments.jsonl")

SYSTEM_INSTRUCTION = (
    "You are a professional, evidence-based workout coach. "
    "Design safe, effective training plans with clear structure, sets/reps, rest, and technique cues. "
    "Personalize to constraints mentioned. Avoid medical diagnosis; if pain is mentioned, advise consulting a professional. "
    "Avoid excessive fluff; be actionable."
)

# 50 workout-domain prompts
WORKOUT_EVAL_QUESTIONS_50 = [
    "Design a 45-minute full-body dumbbell workout for a beginner to lose fat. Include warm-up, main work, rest times, and cool-down. Minimal jumping.",
    "I have knee pain with deep squats. Create a lower-body strength session that avoids aggravation. Include substitutions and form cues.",
    "Create a 4-week progressive overload plan (3 days/week) for upper-body strength using adjustable dumbbells and a pull-up bar.",
    "I’m postpartum and cleared for exercise. Make a safe 30-minute session focusing on core, glutes, posture, and gradual return. Include breathing cues.",
    "Explain how to choose starting weights and progress weekly for hypertrophy. Give an example using dumbbell rows.",
    "Write a 45-minute push day emphasizing shoulder health. Include warm-up activation and safer alternatives if overhead pressing hurts.",
    "I only have 20 minutes. Create a time-efficient workout for back strength and posture with dumbbells. Include sets/reps and tempo.",
    "Give a program to improve deadlift technique using only dumbbells. Include cues, common mistakes, and accessory work.",
    "Create a low-impact conditioning session (no running/jumping) that’s still challenging. Provide intervals, RPE, and progressions.",
    "I’m intermediate and want more pull-ups. Provide a 2x/week plan with progression, accessories, and a deload week.",
    "What are the key technique cues for a Romanian deadlift, and how can I self-check form safely?",
    "Make a 4-day weekly plan balancing strength and mobility for someone who sits at a desk all day. Include mobility drills and rationale.",
    "Design a beginner-friendly glute-focused session with dumbbells that avoids lower-back irritation. Include cues to feel glutes working.",
    "I get wrist pain in push-ups. Suggest regressions and alternatives to train pressing without wrist extension pain.",
    "Create a 6-week plan to improve squat strength when I only have dumbbells. Include progression and accessory work.",
    "Give me a warm-up routine (8 minutes) for upper-body lifting that improves shoulder mobility and scapular control.",
    "Make a pull day workout (45 minutes) that targets lats and mid-back. Include exercise order, sets/reps, and rest.",
    "How should a beginner structure rest days and recovery if training 3 days/week for strength?",
    "I have tight hips and anterior pelvic tilt. Suggest a strength + mobility session to improve posture and hip function.",
    "Design a “minimal equipment” hotel workout using only bodyweight and a resistance band, 30 minutes, full-body.",
    "Explain RPE and RIR simply, and show how to use them to pick weights for 3 sets of 8–12 reps.",
    "I stall on dumbbell bench press. Give 3 programming changes and 3 technique cues to break the plateau.",
    "Create a safe core routine (10 minutes) that prioritizes anti-extension/anti-rotation and avoids aggressive spinal flexion.",
    "I have mild shoulder impingement symptoms. Give a pressing-friendly plan for 4 weeks and movements to avoid or modify.",
    "Build a 30-minute leg session that emphasizes hamstrings and glutes with dumbbells, including tempo suggestions.",
    "How do I balance cardio with strength training if my goal is fat loss but I don’t want to lose muscle?",
    "Write a 3-day/week full-body program for a novice with adjustable dumbbells. Include progression rules and deload guidance.",
    "Create a plan to improve running endurance while also lifting 2–3 days/week. Include weekly schedule and recovery tips.",
    "Give a “back-friendly” hinge progression for someone who feels their lower back during RDLs.",
    "How do I properly brace my core for heavy lifts? Provide cues and a simple drill to practice.",
    "Design a mobility routine (12 minutes) for ankles, hips, and thoracic spine to improve squat depth.",
    "I only have 2 days/week to train. Create an efficient strength plan covering all major movement patterns.",
    "What’s a good approach to increasing training volume over 8 weeks without overuse injuries?",
    "Give a hypertrophy-focused upper/lower split (4 days/week) using dumbbells and a pull-up bar. Include sets per muscle group.",
    "I’m a beginner and get DOMS badly. Adjust my plan so I can recover while still progressing.",
    "Create a shoulder + upper-back “posture” session for someone who rounds shoulders. Include cues for scapular positioning.",
    "Write a kettlebell-free conditioning circuit using dumbbells that’s low impact (no jumping). 25 minutes.",
    "How do I decide between adding weight vs adding reps vs adding sets for progressive overload?",
    "Create a beginner plan to learn push-ups: 4-week progression from incline to floor with weekly targets.",
    "I have limited ankle mobility and heel lift in squats. Provide fixes and squat variations that work around it.",
    "Design a program to increase vertical jump while maintaining strength. Include plyometrics that are joint-friendly.",
    "Give a 5-minute “prehab” routine for knees to do before leg workouts (glute med, quads, hamstrings).",
    "I want bigger arms with minimal equipment. Provide a 3-day/week plan with biceps/triceps volume targets and progression.",
    "Explain how to set up a deload week and when I should take one. Provide two deload templates.",
    "Create a strength session for older adults (60+) focusing on balance, joint safety, and functional strength. 40 minutes.",
    "I have elbow pain from curls. Suggest alternatives, grip changes, and programming tweaks to keep training arms safely.",
    "Make a beginner-friendly Olympic-lift alternative session (power development) using dumbbells (e.g., DB cleans/snatches) with safety cues.",
    "Design a 45-minute core + conditioning session suitable for someone with low-back sensitivity (no high-impact).",
    "Create a simple nutrition + training guideline for recomposition (lose fat, gain muscle) for a novice lifter: key principles only.",
]


# -----------------------------
# Utilities
# -----------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def set_seed(seed: int) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def jsonl_append(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def jsonl_load_keys(path: str, key_fn) -> Set[str]:
    keys: Set[str] = set()
    if not os.path.exists(path):
        return keys
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                k = key_fn(obj)
                if k:
                    keys.add(k)
            except Exception:
                continue
    return keys

def format_chat(tokenizer, user_prompt: str) -> str:
    """Prefer tokenizer chat template if present; otherwise fall back."""
    try:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            messages = [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": user_prompt},
            ]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        pass
    return f"{SYSTEM_INSTRUCTION}\n\nUser: {user_prompt}\nAssistant:"

@torch.no_grad()
def generate_one(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Tuple[str, bool, int]:
    """
    Returns: (response_text, truncated, generated_tokens)
    """
    text = format_chat(tokenizer, prompt)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=False)
    input_len = int(inputs["input_ids"].shape[1])
    inputs = {k: v.to(device) for k, v in inputs.items()}

    do_sample = temperature > 0.0

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=max(temperature, 1e-6),
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True,
        output_scores=False,
    )

    seq = out.sequences[0]
    gen_len = int(seq.shape[0]) - input_len

    # Truncation heuristic: if we hit max_new_tokens and didn't end with EOS
    ended_with_eos = (int(seq[-1].item()) == int(tokenizer.eos_token_id)) if tokenizer.eos_token_id is not None else False
    truncated = (gen_len >= max_new_tokens) and (not ended_with_eos)

    decoded = tokenizer.decode(seq, skip_special_tokens=True)
    if "Assistant:" in decoded:
        decoded = decoded.split("Assistant:", 1)[-1].strip()
    return decoded.strip(), truncated, gen_len


# -----------------------------
# Elo
# -----------------------------

def elo_expected(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))

def elo_update(r_a: float, r_b: float, s_a: float, k: float) -> Tuple[float, float]:
    e_a = elo_expected(r_a, r_b)
    e_b = 1.0 - e_a
    r_a2 = r_a + k * (s_a - e_a)
    r_b2 = r_b + k * ((1.0 - s_a) - e_b)
    return r_a2, r_b2


# -----------------------------
# Model loading and adapter switching
# -----------------------------

@dataclass
class ModelBundle:
    base_model: Any
    peft_model: Any
    tokenizer: Any
    device: str

def load_base_and_adapters(
    base_model_id: str,
    adapters: Dict[str, str],
    device: str,
    use_bf16_if_available: bool = True,
) -> ModelBundle:
    print(f"[load] device={device}")
    print(f"[load] base={base_model_id}")

    torch_dtype = torch.float16
    if use_bf16_if_available and device == "cuda" and torch.cuda.is_bf16_supported():
        torch_dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map=None,
        trust_remote_code=True,
    ).to(device)
    base_model.eval()

    adapter_items = list(adapters.items())
    if not adapter_items:
        raise ValueError("No adapters provided")

    first_name, first_path = adapter_items[0]
    print(f"[peft] attaching first adapter: {first_name} -> {first_path}")
    peft_model = PeftModel.from_pretrained(
        base_model,
        first_path,
        is_trainable=False,
    )
    peft_model.eval()

    for name, path in adapter_items[1:]:
        print(f"[peft] loading adapter: {name} -> {path}")
        peft_model.load_adapter(path, adapter_name=name, is_trainable=False)

    # Ensure first adapter has a known name as well
    try:
        peft_model.set_adapter(first_name)
    except Exception:
        pass

    return ModelBundle(base_model=base_model, peft_model=peft_model, tokenizer=tokenizer, device=device)

def set_active_model(bundle: ModelBundle, model_key: str) -> Any:
    if model_key == "base":
        # Prefer disabling adapter (keeps one model instance)
        try:
            bundle.peft_model.disable_adapter()
            return bundle.peft_model
        except Exception:
            return bundle.base_model
    else:
        try:
            bundle.peft_model.set_adapter(model_key)
        except Exception:
            # If adapter names didn't stick, still return peft model (likely first adapter)
            pass
        return bundle.peft_model


# -----------------------------
# OpenAI Judge
# -----------------------------

JUDGE_SYSTEM = (
    "You are a strict evaluator for workout coaching answers. "
    "Compare two candidate answers to the same workout prompt. "
    "Pick the better one based on: safety, correctness, clarity, structure (sets/reps/rest), "
    "progression appropriateness, and respecting constraints (time/equipment/injury). "
    "Do NOT reward verbosity. Penalize unsafe advice or ignoring constraints."
)

def extract_json_object(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("No JSON object found in judge output.")
    return json.loads(m.group(0))

def judge_pair_openai(
    client,
    model: str,
    prompt: str,
    answer_a: str,
    answer_b: str,
    reasoning_effort: str = "low",
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    """
    Returns dict:
      {
        "winner": "A"|"B"|"draw",
        "score_a": float (0..10),
        "score_b": float (0..10),
        "reason": str
      }
    Works with older OpenAI SDKs by NOT requiring response_format.
    """
    user = (
        "PROMPT:\n"
        f"{prompt}\n\n"
        "ANSWER A:\n"
        f"{answer_a}\n\n"
        "ANSWER B:\n"
        f"{answer_b}\n\n"
        "Return ONLY valid JSON with keys: winner, score_a, score_b, reason.\n"
        "winner must be one of: A, B, draw.\n"
        "score_a and score_b must be numbers 0-10.\n"
    )

    # Try Responses API first (newer SDKs). If unsupported kwargs, fallback.
    # We intentionally do NOT pass response_format to avoid your exact crash.
    try:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ],
            # Best-effort knobs. If unsupported, will be ignored or raise.
            reasoning={"effort": reasoning_effort},
            timeout=timeout_sec,
        )
        text = getattr(resp, "output_text", None)
        if text is None:
            # Some SDKs expose output[0].content[0].text
            try:
                text = resp.output[0].content[0].text
            except Exception:
                text = str(resp)
        out = extract_json_object(text)
        return out
    except TypeError:
        # Older SDK: no `reasoning` / no `timeout` etc.
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ],
        )
        text = getattr(resp, "output_text", None)
        if text is None:
            try:
                text = resp.output[0].content[0].text
            except Exception:
                text = str(resp)
        out = extract_json_object(text)
        return out
    except Exception:
        # Final fallback: try Chat Completions if available in that SDK.
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": user},
                ],
                temperature=0.0,
            )
            text = resp.choices[0].message.content
            out = extract_json_object(text)
            return out
        except Exception as e:
            return {
                "winner": "draw",
                "score_a": 5.0,
                "score_b": 5.0,
                "reason": f"Judge failed; defaulting to draw. Error: {repr(e)}",
            }


# -----------------------------
# Generation (stream to JSONL)
# -----------------------------

def generate_all_responses_streaming(
    bundle: ModelBundle,
    prompts: List[str],
    model_keys: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    gen_jsonl_path: str,
) -> Tuple[Dict[str, List[str]], Dict[str, List[bool]], Dict[str, List[float]]]:
    """
    Generates (or resumes) responses and streams each (model,prompt) to JSONL.
    Returns:
      all_results[model_key][prompt_idx] -> str
      all_trunc[model_key][prompt_idx] -> bool
      all_time[model_key][prompt_idx] -> seconds
    """
    # Resume keys: "model|prompt_index"
    done = jsonl_load_keys(gen_jsonl_path, lambda o: f"{o.get('model')}|{o.get('prompt_index')}" if "model" in o and "prompt_index" in o else None)

    # Initialize arrays with placeholders
    all_results: Dict[str, List[str]] = {mk: ["" for _ in prompts] for mk in model_keys}
    all_trunc:   Dict[str, List[bool]] = {mk: [False for _ in prompts] for mk in model_keys}
    all_time:    Dict[str, List[float]] = {mk: [0.0 for _ in prompts] for mk in model_keys}

    # If file exists, load prior results into memory so we can proceed to judging without re-gen
    if os.path.exists(gen_jsonl_path):
        with open(gen_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                    mk = o["model"]
                    pi = int(o["prompt_index"])
                    if mk in all_results and 0 <= pi < len(prompts):
                        all_results[mk][pi] = o.get("response", "")
                        all_trunc[mk][pi] = bool(o.get("truncated", False))
                        all_time[mk][pi] = float(o.get("time_sec", 0.0))
                except Exception:
                    continue

    print("\n[gen] generating responses for all models...")
    for pi, p in enumerate(prompts):
        print(f"\n[gen] prompt {pi+1}/{len(prompts)}")
        for mk in model_keys:
            key = f"{mk}|{pi}"
            if key in done and all_results[mk][pi]:
                # Already have it
                print(f"  - {mk:10s} (skip) truncated={str(all_trunc[mk][pi]):5s} time={all_time[mk][pi]:6.1f}s")
                continue

            model = set_active_model(bundle, mk)
            t0 = time.time()
            try:
                resp, trunc, gen_tokens = generate_one(
                    model=model,
                    tokenizer=bundle.tokenizer,
                    prompt=p,
                    device=bundle.device,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
                err = None
            except Exception as e:
                resp, trunc, gen_tokens = f"ERROR: {repr(e)}", False, 0
                err = repr(e)

            dt = time.time() - t0
            all_results[mk][pi] = resp
            all_trunc[mk][pi] = trunc
            all_time[mk][pi] = dt

            # STREAM to JSONL immediately
            jsonl_append(gen_jsonl_path, {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model": mk,
                "prompt_index": pi,
                "prompt": p,
                "response": resp,
                "truncated": trunc,
                "generated_tokens": gen_tokens,
                "time_sec": dt,
                "error": err,
            })

            # Print a short preview so you can sanity-check (without flooding logs)
            preview = resp[:180].replace("\n", " ")
            print(f"  - {mk:10s} time={dt:6.1f}s  truncated={str(trunc):5s}  preview={preview}...")

    return all_results, all_trunc, all_time


# -----------------------------
# AI Judge Elo (stream to JSONL)
# -----------------------------

def run_ai_judge_elo_streaming(
    client,
    judge_model: str,
    prompts: List[str],
    all_results: Dict[str, List[str]],
    model_keys: List[str],
    k: float,
    draw_margin: float,
    judge_jsonl_path: str,
    reasoning_effort: str,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """
    Streams each judged matchup result to JSONL and supports resume.
    done_key = "pair|prompt_index" where pair is "a_vs_b" with a<b lexicographically.
    """
    def pair_id(a: str, b: str) -> str:
        return f"{a}__vs__{b}" if a < b else f"{b}__vs__{a}"

    done = jsonl_load_keys(
        judge_jsonl_path,
        lambda o: f"{o.get('pair')}|{o.get('prompt_index')}" if "pair" in o and "prompt_index" in o else None
    )

    # If judging file exists, we can reconstruct ratings by replaying updates (deterministic)
    ratings = {mk: 1000.0 for mk in model_keys}
    match_log: List[Dict[str, Any]] = []

    # Replay prior judgments to restore ratings
    if os.path.exists(judge_jsonl_path):
        with open(judge_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                    a = o["model_a"]; b = o["model_b"]
                    s_a = float(o["result_a"])
                    ra0 = float(o["rating_a_before"]); rb0 = float(o["rating_b_before"])
                    ra1 = float(o["rating_a_after"]);  rb1 = float(o["rating_b_after"])
                    # Trust stored values; just set current
                    ratings[a], ratings[b] = ra1, rb1
                    match_log.append(o)
                except Exception:
                    continue

    print("\n[judge+elo] running per-prompt pairwise AI-judge Elo...")

    for i in range(len(model_keys)):
        for j in range(i + 1, len(model_keys)):
            a = model_keys[i]
            b = model_keys[j]
            print(f"\n[pair] {a} vs {b}")

            pid = pair_id(a, b)
            for pi, prompt in enumerate(prompts):
                dk = f"{pid}|{pi}"
                if dk in done:
                    continue

                ans_a = all_results[a][pi]
                ans_b = all_results[b][pi]

                # If generation failed, avoid spending judge calls
                if ans_a.startswith("ERROR:") and ans_b.startswith("ERROR:"):
                    winner = "draw"
                    score_a = score_b = 5.0
                    reason = "Both generations errored."
                else:
                    judge = judge_pair_openai(
                        client=client,
                        model=judge_model,
                        prompt=prompt,
                        answer_a=ans_a,
                        answer_b=ans_b,
                        reasoning_effort=reasoning_effort,
                    )
                    winner = str(judge.get("winner", "draw")).strip()
                    score_a = float(judge.get("score_a", 5.0))
                    score_b = float(judge.get("score_b", 5.0))
                    reason = str(judge.get("reason", ""))

                # Convert judge scores to Elo outcome
                diff = score_a - score_b
                if abs(diff) <= draw_margin or winner.lower() == "draw":
                    s_a = 0.5
                    win_label = "draw"
                elif winner.upper() == "A":
                    s_a = 1.0
                    win_label = a
                elif winner.upper() == "B":
                    s_a = 0.0
                    win_label = b
                else:
                    # fallback using numeric diff
                    if diff > 0:
                        s_a = 1.0; win_label = a
                    elif diff < 0:
                        s_a = 0.0; win_label = b
                    else:
                        s_a = 0.5; win_label = "draw"

                ra0, rb0 = ratings[a], ratings[b]
                ra1, rb1 = elo_update(ra0, rb0, s_a, k)
                ratings[a], ratings[b] = ra1, rb1

                record = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "pair": pid,
                    "prompt_index": pi,
                    "prompt": prompt,
                    "model_a": a,
                    "model_b": b,
                    "winner": win_label,
                    "judge_winner_raw": winner,
                    "score_a": score_a,
                    "score_b": score_b,
                    "result_a": s_a,  # 1/0.5/0
                    "reason": reason[:2000],  # cap to keep jsonl manageable
                    "rating_a_before": ra0,
                    "rating_b_before": rb0,
                    "rating_a_after": ra1,
                    "rating_b_after": rb1,
                }

                match_log.append(record)

                # STREAM judge result to JSONL immediately
                jsonl_append(judge_jsonl_path, record)

                # Lightweight progress print
                if (pi + 1) % 5 == 0 or pi == 0:
                    print(f"  - judged prompt {pi+1}/{len(prompts)} winner={win_label}  scores=({score_a:.1f},{score_b:.1f})  EloNow=({a}:{ra1:.1f},{b}:{rb1:.1f})")

    return ratings, match_log


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", type=str, default=OUT_JSON_DEFAULT)
    parser.add_argument("--gen_jsonl", type=str, default=GEN_JSONL_DEFAULT)
    parser.add_argument("--judge_jsonl", type=str, default=JUDGE_JSONL_DEFAULT)

    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_p", type=float, default=0.9)

    parser.add_argument("--k", type=float, default=24.0)
    parser.add_argument("--draw_margin", type=float, default=0.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_prompts", type=int, default=0, help="0 = all 50")
    parser.add_argument("--judge_model", type=str, default="gpt-5.2", help="AI judge model name")
    parser.add_argument("--reasoning_effort", type=str, default="low", choices=["low", "medium", "high"])
    args = parser.parse_args()

    ensure_dir(os.path.dirname(args.out_json))
    set_seed(args.seed)

    # Print adapters resolved
    print("[adapters] resolved:")
    for k, v in ADAPTERS.items():
        print(f"  - {k:10s} -> {v}")

    device = detect_device()

    # Load base once + attach adapters
    bundle = load_base_and_adapters(BASE_MODEL_ID, ADAPTERS, device=device)

    model_keys = ["base"] + list(ADAPTERS.keys())

    prompts = WORKOUT_EVAL_QUESTIONS_50
    if args.limit_prompts and args.limit_prompts > 0:
        prompts = prompts[: args.limit_prompts]

    # 1) Generation (streaming JSONL)
    all_results, all_trunc, all_time = generate_all_responses_streaming(
        bundle=bundle,
        prompts=prompts,
        model_keys=model_keys,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        gen_jsonl_path=args.gen_jsonl,
    )

    # 2) AI Judge Elo (streaming JSONL)
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or OpenAI is None:
        raise RuntimeError("OPENAI_API_KEY not set or OpenAI SDK not installed. Install `openai` and set .env OPENAI_API_KEY.")

    client = OpenAI(api_key=api_key)

    final_ratings, match_log = run_ai_judge_elo_streaming(
        client=client,
        judge_model=args.judge_model,
        prompts=prompts,
        all_results=all_results,
        model_keys=model_keys,
        k=args.k,
        draw_margin=args.draw_margin,
        judge_jsonl_path=args.judge_jsonl,
        reasoning_effort=args.reasoning_effort,
    )

    # Summaries
    final_rank = sorted(final_ratings.items(), key=lambda x: x[1], reverse=True)

    # Quick stats
    trunc_rate = {
        mk: float(sum(1 for t in all_trunc[mk] if t)) / float(len(prompts))
        for mk in model_keys
    }
    avg_time = {
        mk: float(sum(all_time[mk]) / max(1, len(prompts)))
        for mk in model_keys
    }

    payload = {
        "meta": {
            "base_model": BASE_MODEL_ID,
            "adapters": ADAPTERS,
            "device": device,
            "seed": args.seed,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "judge_model": args.judge_model,
            "reasoning_effort": args.reasoning_effort,
            "generation": {
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
            },
            "elo": {
                "k": args.k,
                "draw_margin": args.draw_margin,
                "initial_rating": 1000.0,
            },
            "artifacts": {
                "gen_jsonl": args.gen_jsonl,
                "judge_jsonl": args.judge_jsonl,
                "out_json": args.out_json,
            }
        },
        "prompts": prompts,
        "models": model_keys,
        "responses": all_results,           # full text
        "truncated": all_trunc,             # per prompt
        "timing_sec": all_time,             # per prompt
        "stats": {
            "trunc_rate": trunc_rate,
            "avg_time_sec": avg_time,
            "num_prompts": len(prompts),
            "num_models": len(model_keys),
            "num_judgments": len(match_log),
        },
        "elo": {
            "final": final_ratings,
            "final_rank": final_rank,
            "match_log": match_log,  # can be large; you also have judge_jsonl
        }
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # Print final rankings
    print("\n🏆 FINAL ELO RANKINGS")
    print("=" * 60)
    for rank, (mk, r) in enumerate(final_rank, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "🔸"
        print(f"{medal} {rank:>2}. {mk:10s}  Elo={r:8.1f}  trunc_rate={trunc_rate[mk]*100:5.1f}%  avg_time={avg_time[mk]:6.1f}s")
    print("=" * 60)
    print(f"✅ Saved final JSON: {args.out_json}")
    print(f"✅ Streamed generations JSONL: {args.gen_jsonl}")
    print(f"✅ Streamed judge JSONL: {args.judge_jsonl}")


if __name__ == "__main__":
    main()
