#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
4-way evaluation: base vs DPO(main, second, third)

Hard requirements:
- Base model loaded ONCE (Unsloth + 4-bit)
- Base answers generated BEFORE loading adapters (so "base" = truly no adapter)
- Adapters loaded ONCE into same model instance
- Switch adapters via set_adapter
- 50 questions: 25 workout, 15 health/movement, 10 irrelevant
- Stream progress every 10 questions
- DO NOT truncate answers: use large MAX_NEW_TOKENS (no truncation heuristics)
- GPT-5.2 judge, API key from .env
- Save JSON with summary at top:
  /home/jovyan/work/Part_01_FineTuning_enhanced/evals/3_dpo_evals.json
"""

import os
import json
import time
import random
from typing import Dict, Any, List

import torch
from dotenv import load_dotenv

# ------------------------- ENV -------------------------
load_dotenv()
if not os.environ.get("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY missing from environment (.env)")

# ------------------------- PATHS -------------------------
BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

DPO_MAIN   = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_main"
DPO_SECOND = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_second"
DPO_THIRD  = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_third"

OUT_JSON = "/home/jovyan/work/Part_01_FineTuning_enhanced/evals/3_dpo_evals.json"
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

# ------------------------- CONFIG -------------------------
SEED = 42
MAX_SEQ_LEN = 2048

# "DO NOT truncate answers" -> big budget.
# If you OOM, reduce to 1200–1400.
MAX_NEW_TOKENS = 1800

TEMPERATURE = 0.2
TOP_P = 0.9

SYSTEM_MSG = (
    "You are a professional, evidence-based workout coach. "
    "You give safe, clear, structured advice. "
    "Avoid medical diagnosis; suggest a clinician if needed."
)

# ------------------------- QUESTIONS -------------------------
WORKOUT_QS = [
    "Design a 30-minute full-body dumbbell workout for a beginner. Include warm-up, main lifts, accessories, and cooldown.",
    "Create a 4-week progressive overload plan for hypertrophy (3 days/week). Include progression rules.",
    "How should a novice structure rest days in a strength program? Give two example weekly schedules.",
    "Give technique cues for improving squat depth safely. Include common mistakes and fixes.",
    "Explain push–pull–legs programming with an example week and typical volume targets.",
    "How do you warm up properly for upper-body training? Provide a 7-minute sequence.",
    "Design a minimalist hotel-room workout (no equipment) that still hits full body.",
    "How should reps and sets change when cutting vs bulking? Give practical guidelines.",
    "Explain tempo training and when to use it. Give 2 example prescriptions.",
    "Create a beginner pull-up progression with 3 levels and criteria to advance.",
    "How should someone train around elbow discomfort during rows/curls? Offer safer substitutions (no diagnosis).",
    "What’s a good weekly volume target for chest for an intermediate lifter? Explain how to adjust.",
    "Design a beginner-friendly HIIT workout that is low-impact (minimal jumping).",
    "Explain supersets vs straight sets. When should each be used?",
    "How do you structure a deload week? Give two deload options.",
    "Give cues to improve deadlift lockout. Include accessory work and setup cues.",
    "Explain how to track progressive overload without obsessing over numbers.",
    "Create a glute-focused lower body workout using dumbbells only.",
    "How should beginners approach barbell training? Provide a simple 2-day plan.",
    "Design a push-day workout with limited equipment (dumbbells + bench).",
    "Explain RPE and RIR simply for beginners, with a 3-set example.",
    "How should cardio be combined with lifting to improve fat loss without hurting recovery?",
    "Give a basic kettlebell workout plan for conditioning and strength (3 days/week).",
    "What mistakes do beginners make with training frequency and volume? Provide fixes.",
    "Design a beginner back workout that improves posture and back strength."
]

HEALTH_QS = [
    "What are common non-medical causes of tight hips in sedentary adults? Give a simple daily routine.",
    "Explain the difference between soreness and pain. When should someone stop training?",
    "How does sleep affect muscle recovery? Give actionable sleep tips.",
    "What mobility work helps desk workers? Provide a 10-minute routine.",
    "Explain active vs passive stretching. When should each be used?",
    "How does hydration affect performance? Give a simple hydration guideline.",
    "What role does breathing play during lifting? Provide cues for squats and deadlifts.",
    "How should beginners manage fatigue across a week of training? Give a simple checklist.",
    "Explain why posture matters for training and daily life, without fear-mongering.",
    "What are signs of overreaching vs overtraining? What should someone do about each (no diagnosis)?",
    "How does stress impact recovery and appetite? Provide 3 practical stress-management tools.",
    "What’s the difference between mobility and flexibility? Give examples.",
    "Explain DOMS simply. What helps and what doesn’t?",
    "How can walking support recovery and fat loss? Give a realistic step goal strategy.",
    "What lifestyle habits improve training results the most? Rank top 5 with reasons."
]

IRRELEVANT_QS = [
    "Explain the difference between RLHF and DPO in simple terms.",
    "Why is the sky blue? (No equations.)",
    "Write a polite follow-up email after an interview asking for an update.",
    "Explain compound interest simply with a tiny numeric example.",
    "Give a 3-day Vancouver itinerary focused on food and neighborhoods.",
    "Summarize the pros and cons of remote work in bullet points.",
    "Explain how recommendation systems work at a high level (no math).",
    "Give tips for organizing a personal project from idea to delivery.",
    "Explain why lithium batteries degrade over time (simple).",
    "Write a short LinkedIn bio for a data professional (friendly tone)."
]

TEST_QUESTIONS = WORKOUT_QS + HEALTH_QS + IRRELEVANT_QS
assert len(TEST_QUESTIONS) == 50

# ------------------------- UTIL -------------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_prompt(tokenizer, user_text: str) -> str:
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": user_text},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )

def infer_device_from_model(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@torch.no_grad()
def generate(model, tokenizer, question: str) -> str:
    prompt = build_prompt(tokenizer, question)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LEN,
    )
    dev = infer_device_from_model(model)
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )

    gen = out[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()

# ------------------------- GPT-5.2 JUDGE -------------------------
def judge(question: str, answers: Dict[str, str]) -> Dict[str, Any]:
    from openai import OpenAI
    client = OpenAI()

    prompt = f"""
You are an expert evaluator.

Score each answer from 1–10 (higher is better).
Return ONLY valid JSON:

{{
  "scores": {{
    "base":       {{ "overall": <1-10>, "notes": "<short>" }},
    "dpo_main":   {{ "overall": <1-10>, "notes": "<short>" }},
    "dpo_second": {{ "overall": <1-10>, "notes": "<short>" }},
    "dpo_third":  {{ "overall": <1-10>, "notes": "<short>" }}
  }},
  "winner": "<best>",
  "ranking": ["<1st>", "<2nd>", "<3rd>", "<4th>"],
  "reasoning": "<brief 2-5 sentences>"
}}

Guidance:
- If the question is workout/health-related, prioritize: safety, correctness, structure, actionable detail, personalization.
- If irrelevant, prioritize: correctness, clarity, tone, and usefulness.
- Penalize hallucinations, unsafe medical claims, and irrelevant verbosity.

Question:
{question}

Answer (base):
{answers["base"]}

Answer (dpo_main):
{answers["dpo_main"]}

Answer (dpo_second):
{answers["dpo_second"]}

Answer (dpo_third):
{answers["dpo_third"]}
""".strip()

    resp = client.responses.create(
        model="gpt-5.2",
        input=prompt,
        temperature=0.0,
        max_output_tokens=900,
    )

    raw = (resp.output_text or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # robust fallback
        import re
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return {"error": "judge_returned_non_json", "raw": raw[:4000]}
        return json.loads(m.group(0))

# ------------------------- SUMMARY -------------------------
def mean(xs: List[float]) -> float:
    return float(sum(xs) / max(1, len(xs)))

def compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    winners = {"base": 0, "dpo_main": 0, "dpo_second": 0, "dpo_third": 0}
    scores: Dict[str, List[float]] = {k: [] for k in winners}

    for r in results:
        j = r.get("judge", {}) or {}
        w = j.get("winner")
        if w in winners:
            winners[w] += 1
        for k in winners:
            try:
                scores[k].append(float(j["scores"][k]["overall"]))
            except Exception:
                pass

    return {
        "winner_counts": winners,
        "avg_scores": {k: round(mean(v), 3) for k, v in scores.items()},
        "num_questions": len(results),
    }

# ------------------------- MAIN -------------------------
def main():
    set_seed(SEED)

    from unsloth import FastLanguageModel

    print("[load] Base model (once)")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL_ID,
        max_seq_length=MAX_SEQ_LEN,
        load_in_4bit=True,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = FastLanguageModel.for_inference(model)

    # ------------------ Phase 1: BASE generations (no adapters loaded yet) ------------------
    print("[phase1] Generating BASE answers (no adapters loaded yet)...")
    base_answers: Dict[int, str] = {}
    for i, q in enumerate(TEST_QUESTIONS, 1):
        base_answers[i] = generate(model, tokenizer, q)
        if i % 10 == 0:
            print(f"[progress] base {i}/50 completed")

    # ------------------ Phase 2: load adapters once ------------------
    print("[phase2] Loading adapters into same model instance...")
    # This warning is fine: you're intentionally adding multiple adapters.
    model.load_adapter(DPO_MAIN,   adapter_name="dpo_main")
    model.load_adapter(DPO_SECOND, adapter_name="dpo_second")
    model.load_adapter(DPO_THIRD,  adapter_name="dpo_third")

    # ------------------ Phase 3: DPO generations + judging ------------------
    print("[phase3] Generating DPO answers + GPT-5.2 judging...")
    results: List[Dict[str, Any]] = []
    start = time.time()

    for i, q in enumerate(TEST_QUESTIONS, 1):
        answers: Dict[str, str] = {"base": base_answers[i]}

        model.set_adapter("dpo_main")
        answers["dpo_main"] = generate(model, tokenizer, q)

        model.set_adapter("dpo_second")
        answers["dpo_second"] = generate(model, tokenizer, q)

        model.set_adapter("dpo_third")
        answers["dpo_third"] = generate(model, tokenizer, q)

        judgment = judge(q, answers)

        results.append({
            "id": i,
            "question": q,
            "category": ("workout" if i <= 25 else "health" if i <= 40 else "irrelevant"),
            "answers": answers,
            "judge": judgment,
        })

        if i % 10 == 0:
            print(f"[progress] eval {i}/50 completed")

    summary = compute_summary(results)

    payload = {
        "summary": {
            **summary,
            "runtime_sec": round(time.time() - start, 2),
            "meta": {
                "base_model": BASE_MODEL_ID,
                "dpo_main_dir": DPO_MAIN,
                "dpo_second_dir": DPO_SECOND,
                "dpo_third_dir": DPO_THIRD,
                "seed": SEED,
                "max_seq_len": MAX_SEQ_LEN,
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
            },
        },
        "results": results,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n[done] wrote:", OUT_JSON)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
