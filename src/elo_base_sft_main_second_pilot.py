#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
elo_base_sft_main_second.py

Runs an Elo tournament (workout-domain prompts) across 4 models:
1) Base: Qwen/Qwen3-4B-Instruct-2507
2) LoRA adapter: /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_main
3) LoRA adapter: /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_v1 (sft)
4) LoRA adapter: /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_second

Key design:
- Loads the BASE model once.
- Uses PEFT adapter switching (loads all adapters into one PeftModel and toggles set_adapter()).
- Generates responses for a set of workout prompts.
- Scores each response with a workout-focused heuristic quality function.
- Runs Elo updates PER-PROMPT for every pairwise matchup (supports draws).
- Saves JSON results to:
  /home/jovyan/work/Part_01_FineTuning_enhanced/evals/elo_base_sft_main_second.json

Usage:
  python elo_base_sft_main_second.py

Optional:
  python elo_base_sft_main_second.py --max_new_tokens 256 --temperature 0.4 --k 24
"""

import os
import re
import json
import math
import time
import argparse
from dataclasses import dataclass
from typing import Dict, List, Any, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# PEFT
from peft import PeftModel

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
OUT_PATH_DEFAULT = os.path.join(OUT_DIR, "elo_base_sft_main_second.json")


# Workout-domain prompts (edit freely)
WORKOUT_PROMPTS = [
    "Design a 45-minute full-body dumbbell workout for a beginner to lose fat. Include warm-up, main lifts, rest times, and cool-down. Minimal jumping.",
    "I have knee pain with deep squats. Give me a lower-body workout that builds strength without aggravating knees. Include substitutions and form cues.",
    "Create a 4-week progressive overload plan (3 days/week) for building upper-body strength with adjustable dumbbells and a pull-up bar.",
    "I’m postpartum and cleared for exercise. Make a safe 30-minute session focusing on core, glutes, posture, and gradual return. Include breathing cues.",
    "Explain how to choose weights and progress week to week for hypertrophy. Give a simple rule and a worked example for dumbbell rows.",
    "Write a push day workout (45 minutes) emphasizing shoulder health. Include warm-up activation and avoid movements likely to irritate impingement.",
    "I only have 20 minutes. Create a time-efficient workout for back strength and posture with dumbbells. Include set/reps and tempo.",
    "Give a program for improving deadlift technique with limited equipment (dumbbells). Include cues, common mistakes, and accessory work.",
    "Create a conditioning session that is low-impact (no running/jumping) but still challenging. Provide intervals, RPE, and progression options.",
    "I’m intermediate and want to increase pull-ups. Provide a 2x/week plan with accessory work and progression, plus how to deload.",
    "What are the key technique cues for a Romanian deadlift and how do I know if I’m doing it right? Include safety notes.",
    "Make a weekly plan (4 days) balancing strength + mobility for someone sitting at a desk all day. Include mobility drills and why.",
]

SYSTEM_INSTRUCTION = (
    "You are a professional, evidence-based workout coach. "
    "Design safe, effective training plans with clear structure, sets/reps, rest, and technique cues. "
    "Personalize to constraints mentioned. Avoid medical diagnosis; if pain is mentioned, advise consulting a professional. "
    "Avoid excessive fluff; be actionable."
)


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

def format_chat(tokenizer, user_prompt: str) -> str:
    """
    Prefer tokenizer chat template if present; otherwise fall back to a simple instruction format.
    """
    try:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            messages = [
                {"role": "system", "content": SYSTEM_INSTRUCTION},
                {"role": "user", "content": user_prompt},
            ]
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        pass

    # Fallback (still works)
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
) -> str:
    text = format_chat(tokenizer, prompt)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # deterministic if temperature=0; otherwise sample
    do_sample = temperature > 0.0

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=max(temperature, 1e-6),
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)

    # Best-effort: return only assistant part in fallback format
    if "Assistant:" in decoded:
        decoded = decoded.split("Assistant:", 1)[-1].strip()
    return decoded.strip()


# -----------------------------
# Workout-focused heuristic scoring (0..10)
# -----------------------------

def workout_quality_score(text: str) -> float:
    """
    Heuristic that correlates reasonably with "good workout coach answer".
    Returns 0..10.
    """
    t = text.strip()
    if not t:
        return 0.0

    low = t.lower()
    score = 0.0

    # 1) Structure (lists, steps, sections)
    if any(tok in low for tok in ["warm-up", "warm up", "cool-down", "cool down", "main", "sets", "reps", "rest"]):
        score += 2.0
    if re.search(r"\b(week|day)\s*\d+\b", low) or "progress" in low or "overload" in low:
        score += 1.0
    if re.search(r"(\d+\s*(x|×)\s*\d+)|(\d+\s*sets?)|(\d+\s*reps?)", low):
        score += 2.0
    if re.search(r"\b(rpe|rir)\b", low) or "tempo" in low:
        score += 0.8

    # 2) Safety / pain handling
    if any(tok in low for tok in ["pain", "discomfort", "stop if", "consult", "physio", "doctor", "professional"]):
        score += 1.2
    if any(tok in low for tok in ["form", "technique", "cue", "cues", "brace", "neutral spine"]):
        score += 1.0

    # 3) Specificity (named exercises, substitutions)
    # crude: count exercise-y words
    exercise_hits = sum(1 for w in ["squat", "hinge", "deadlift", "row", "press", "lunge", "plank", "rdl", "pull-up", "pulldown", "hip"] if w in low)
    score += min(1.5, exercise_hits * 0.25)

    if any(tok in low for tok in ["substitute", "swap", "alternative", "regression", "progression"]):
        score += 0.8

    # 4) Avoid junk
    if any(tok in low for tok in ["i am an ai", "as an ai", "i can't", "cannot provide"]):
        score -= 1.5

    # 5) Length sanity: too short or too long penalized
    wc = len(t.split())
    if wc < 60:
        score -= (60 - wc) / 60 * 2.0  # up to -2
    elif wc > 450:
        score -= min(1.5, (wc - 450) / 300 * 1.5)

    # clamp
    score = max(0.0, min(10.0, score))
    return float(score)


# -----------------------------
# Elo
# -----------------------------

def elo_expected(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))

def elo_update(r_a: float, r_b: float, s_a: float, k: float) -> Tuple[float, float]:
    """
    s_a: 1.0 win, 0.5 draw, 0.0 loss
    """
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
    peft_model: Any  # PeftModel with adapters loaded
    tokenizer: Any
    device: str

def load_base_and_adapters(
    base_model_id: str,
    adapters: Dict[str, str],
    device: str,
    use_bf16_if_available: bool = True,
) -> ModelBundle:
    """
    Loads base model ONCE, then attaches PEFT adapters into one PeftModel.
    """
    print(f"[load] device={device}")
    print(f"[load] base={base_model_id}")

    # dtype
    torch_dtype = torch.float16
    if use_bf16_if_available and device == "cuda" and torch.cuda.is_bf16_supported():
        torch_dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load base once
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map=None,           # keep explicit .to(device)
        trust_remote_code=True,
    ).to(device)
    base_model.eval()

    # Attach first adapter to create a PeftModel, then load others into it.
    adapter_items = list(adapters.items())
    if not adapter_items:
        raise ValueError("No adapters provided")

    first_name, first_path = adapter_items[0]
    print(f"[peft] attaching first adapter: {first_name} -> {first_path}")
    peft_model = PeftModel.from_pretrained(
        base_model,
        first_path,
        adapter_name=first_name if "adapter_name" in PeftModel.from_pretrained.__code__.co_varnames else None,
        is_trainable=False,
    )
    peft_model.eval()

    # If adapter_name kw not supported, PeftModel will use default name; we’ll normalize by adding explicit names if possible.
    # Load remaining adapters
    for name, path in adapter_items[1:]:
        print(f"[peft] loading adapter: {name} -> {path}")
        try:
            peft_model.load_adapter(path, adapter_name=name, is_trainable=False)
        except TypeError:
            # older PEFT signature
            peft_model.load_adapter(path, adapter_name=name)

    return ModelBundle(base_model=base_model, peft_model=peft_model, tokenizer=tokenizer, device=device)


def set_active_model(bundle: ModelBundle, model_key: str) -> Any:
    """
    model_key: "base" or adapter name in ADAPTERS dict
    """
    if model_key == "base":
        # disable adapters if possible
        m = bundle.peft_model
        try:
            m.disable_adapter()
        except Exception:
            # fallback: set_adapter to something invalid -> not safe; so keep base_model as fallback
            return bundle.base_model
        return m
    else:
        m = bundle.peft_model
        try:
            m.set_adapter(model_key)
        except Exception:
            # fallback: if adapter naming didn’t stick (older PEFT), try default adapter
            # still return peft model; worst case it's first adapter
            pass
        return m


# -----------------------------
# Tournament
# -----------------------------

def run_elo_battles(
    bundle: ModelBundle,
    prompts: List[str],
    model_keys: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    k: float,
    draw_margin: float,
) -> Dict[str, Any]:
    """
    - Generates responses for all models on all prompts
    - Scores them
    - Runs Elo per prompt per pair
    """
    device = bundle.device
    tokenizer = bundle.tokenizer

    # Generate responses
    print("\n[gen] generating responses...")
    all_results: Dict[str, List[str]] = {mk: [] for mk in model_keys}
    all_scores: Dict[str, List[float]] = {mk: [] for mk in model_keys}

    for pi, p in enumerate(prompts):
        print(f"\n[gen] prompt {pi+1}/{len(prompts)}")
        for mk in model_keys:
            model = set_active_model(bundle, mk)
            t0 = time.time()
            try:
                resp = generate_one(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=p,
                    device=device,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            except Exception as e:
                resp = f"ERROR: {repr(e)}"
            dt = time.time() - t0
            sc = workout_quality_score(resp)
            all_results[mk].append(resp)
            all_scores[mk].append(sc)
            print(f"  - {mk:10s} score={sc:4.1f} time={dt:5.1f}s")

    # Elo
    ratings = {mk: 1000.0 for mk in model_keys}
    match_log: List[Dict[str, Any]] = []

    print("\n[elo] running per-prompt pairwise Elo...")
    for i in range(len(model_keys)):
        for j in range(i + 1, len(model_keys)):
            a = model_keys[i]
            b = model_keys[j]
            for q_idx in range(len(prompts)):
                sa = all_scores[a][q_idx]
                sb = all_scores[b][q_idx]

                diff = sa - sb
                if abs(diff) <= draw_margin:
                    s_a = 0.5
                    winner = "draw"
                elif diff > 0:
                    s_a = 1.0
                    winner = a
                else:
                    s_a = 0.0
                    winner = b

                ra0, rb0 = ratings[a], ratings[b]
                ra1, rb1 = elo_update(ra0, rb0, s_a, k)

                ratings[a], ratings[b] = ra1, rb1

                match_log.append({
                    "prompt_index": q_idx,
                    "model_a": a,
                    "model_b": b,
                    "score_a": sa,
                    "score_b": sb,
                    "result_a": s_a,          # 1/0.5/0
                    "winner": winner,
                    "rating_a_before": ra0,
                    "rating_b_before": rb0,
                    "rating_a_after": ra1,
                    "rating_b_after": rb1,
                })

    # Summaries
    avg_quality = {mk: float(sum(all_scores[mk]) / max(1, len(all_scores[mk]))) for mk in model_keys}
    final_rank = sorted(ratings.items(), key=lambda x: x[1], reverse=True)

    return {
        "prompts": prompts,
        "model_keys": model_keys,
        "generation": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        },
        "scoring": {
            "method": "workout_heuristic_v1",
            "draw_margin": draw_margin,
        },
        "elo": {
            "k": k,
            "initial": {mk: 1000.0 for mk in model_keys},
            "final": ratings,
            "final_rank": final_rank,
            "match_log": match_log,
        },
        "quality": {
            "avg_quality": avg_quality,
            "per_prompt_scores": all_scores,
        },
        "responses": all_results,
    }


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_path", type=str, default=OUT_PATH_DEFAULT)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--k", type=float, default=24.0)
    parser.add_argument("--draw_margin", type=float, default=0.25, help="If |score_a-score_b| <= margin => draw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_prompts", type=int, default=0, help="0 = use all prompts")
    args = parser.parse_args()

    ensure_dir(os.path.dirname(args.out_path))
    set_seed(args.seed)

    device = detect_device()

    # Load base once + attach adapters
    bundle = load_base_and_adapters(BASE_MODEL_ID, ADAPTERS, device=device)

    # Models in tournament
    model_keys = ["base"] + list(ADAPTERS.keys())

    prompts = WORKOUT_PROMPTS
    if args.limit_prompts and args.limit_prompts > 0:
        prompts = prompts[: args.limit_prompts]

    results = run_elo_battles(
        bundle=bundle,
        prompts=prompts,
        model_keys=model_keys,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        k=args.k,
        draw_margin=args.draw_margin,
    )

    payload = {
        "meta": {
            "base_model": BASE_MODEL_ID,
            "adapters": ADAPTERS,
            "device": device,
            "seed": args.seed,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "results": results,
    }

    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # Print final rankings
    print("\n🏆 FINAL ELO RANKINGS")
    print("=" * 60)
    for rank, (mk, r) in enumerate(results["elo"]["final_rank"], 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "🔸"
        print(f"{medal} {rank:>2}. {mk:10s}  Elo={r:8.1f}  AvgQ={results['quality']['avg_quality'][mk]:.2f}")
    print("=" * 60)
    print(f"✅ Saved: {args.out_path}")

if __name__ == "__main__":
    main()
