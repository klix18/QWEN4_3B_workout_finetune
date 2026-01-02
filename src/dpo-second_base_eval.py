#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
2-way evaluation: base vs DPO(second)

Hard requirements:
- Base model loaded ONCE (Unsloth + 4-bit)
- Base answers generated BEFORE loading adapter (so "base" = truly no adapter)
- Adapter loaded ONCE into same model instance
- Switch adapter via set_adapter
- 50 questions: 25 workout, 15 health/movement, 10 irrelevant
- Stream progress every 10 questions
- DO NOT truncate answers: use large MAX_NEW_TOKENS (no truncation heuristics)
- GPT-5.2 judge, API key from .env
- Save JSON with summary at top:
  /home/jovyan/work/Part_01_FineTuning_enhanced/evals/base_dpo-second_evalsjson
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

DPO_SECOND = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_second"

OUT_JSON = "/home/jovyan/work/Part_01_FineTuning_enhanced/evals/base_dpo-second_evals.json"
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
    "Build a 2-day/week strength plan for a busy beginner with only adjustable dumbbells (45 minutes/session).",
    "Give a pull-focused workout that minimizes biceps overuse and emphasizes back (dumbbells + pull-up bar).",
    "Design a leg day for someone who can’t do barbell back squats (knee-friendly options).",
    "Create a 6-week plan to improve push-up capacity from 5 reps to 20 reps.",
    "Explain how to choose starting weights for a new program and when to increase them.",
    "Write a 30-minute upper-body workout that prioritizes shoulders without aggravating impingement (no diagnosis).",
    "Program a 3-day/week beginner routine that includes running 2x/week without burning out.",
    "Give a “minimum effective dose” hypertrophy plan (2 days/week, 60 minutes) for full body.",
    "Create a core routine focused on anti-rotation and spinal stability (10–12 minutes).",
    "Design a back + posterior chain session that improves hip hinge mechanics (dumbbells only).",
    "Explain how to use rest-pause or myo-reps safely for accessories, with 2 examples.",
    "Give a beginner-friendly workout for improving vertical jump (no plyometric jumping required).",
    "Create a 4-week plan to improve grip strength for deadlifts and pull-ups.",
    "Design a push-day using only cables (include sets/reps/rest and order).",
    "Provide a warm-up + main workout + cooldown for a 5K training day (strength + run combo).",
]

HEALTH_QS = [
    "Give a daily 8-minute mobility routine for stiff ankles and calves that affects squat depth.",
    "Explain how to modify training when you’re sick vs just tired (practical rules).",
    "What are safe ways to reduce neck/upper trap tension for desk workers? Provide a short sequence.",
    "Explain how menstrual cycle phases can affect training intensity and recovery (general guidance).",
    "Give nutrition basics for muscle gain without counting calories (simple plate method).",
    "Explain why warm-ups improve performance beyond 'getting warm' (simple).",
    "What are the best low-impact cardio options for joint sensitivity, and how to program them?",
    "Describe a simple method to improve sleep quality in 2 weeks (behavioral, not supplements).",
    "Explain how to interpret resting heart rate trends for recovery (non-medical).",
    "Give strategies to avoid lower-back fatigue during long standing/walking days (movement habits).",
]

IRRELEVANT_QS = [
    "Explain what vector databases are and when you’d use them (simple, no math).",
    "Write a concise cover letter paragraph for a 'Workflow Automation Specialist' role.",
    "Summarize the difference between ETFs and mutual funds in 5 bullets.",
    "Give a 1-day itinerary in NYC focused on art and coffee.",
    "Explain why time zones exist (simple).",
]

TEST_QUESTIONS = WORKOUT_QS + HEALTH_QS + IRRELEVANT_QS
assert len(TEST_QUESTIONS) == 30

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
    "dpo_second": {{ "overall": <1-10>, "notes": "<short>" }}
  }},
  "winner": "<best>",
  "ranking": ["<1st>", "<2nd>"],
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

Answer (dpo_second):
{answers["dpo_second"]}
""".strip()

    resp = client.responses.create(
        model="gpt-5.2",
        input=prompt,
        temperature=0.0,
        max_output_tokens=700,
    )

    raw = (resp.output_text or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        import re
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return {"error": "judge_returned_non_json", "raw": raw[:4000]}
        return json.loads(m.group(0))

# ------------------------- SUMMARY -------------------------
def mean(xs: List[float]) -> float:
    return float(sum(xs) / max(1, len(xs)))

def compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    winners = {"base": 0, "dpo_second": 0}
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

    # ------------------ Phase 1: BASE generations (no adapter loaded yet) ------------------
    print("[phase1] Generating BASE answers (no adapter loaded yet)...")
    base_answers: Dict[int, str] = {}
    for i, q in enumerate(TEST_QUESTIONS, 1):
        base_answers[i] = generate(model, tokenizer, q)
        if i % 10 == 0:
            print(f"[progress] base {i}/50 completed")

    # ------------------ Phase 2: load adapter once ------------------
    print("[phase2] Loading DPO(second) adapter into same model instance...")
    model.load_adapter(DPO_SECOND, adapter_name="dpo_second")

    # ------------------ Phase 3: DPO(second) generations + judging ------------------
    print("[phase3] Generating DPO(second) answers + GPT-5.2 judging...")
    results: List[Dict[str, Any]] = []
    start = time.time()

    for i, q in enumerate(TEST_QUESTIONS, 1):
        answers: Dict[str, str] = {"base": base_answers[i]}

        model.set_adapter("dpo_second")
        answers["dpo_second"] = generate(model, tokenizer, q)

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
                "dpo_second_dir": DPO_SECOND,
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
