#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare chat responses from 3 variants using ONE base model load (Unsloth) + 2 LoRA adapters:

1) base (no adapter)  -> generated BEFORE loading adapters
2) DPO adapter        -> /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_main
3) SFT adapter        -> /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_v1/full

Runs 10 questions (mix workout + non-workout), generates 1 response per variant,
then asks GPT-5.2 to score them.

Output JSON:
  /home/jovyan/work/Part_01_FineTuning_enhanced/evals/base_dpo-main_sft_eval.json

Hard requirements handled:
- Base model loaded ONCE (Unsloth + 4-bit)
- No model.to() calls (bnb restriction)
- No disable_adapter(s) required
- No get_base_model required
- Adapters loaded into same model instance via load_adapter
- Adapter switching via set_adapter (or fallback to active_adapter if present)

Updates in this version:
- Reduces truncation:
  - Raises MAX_NEW_TOKENS (default 1024)
  - Adds an adaptive re-generation pass if output looks cut off (ends mid-table / mid-sentence)
  - Uses stop-on-EOS only (no extra stop strings) and slightly higher max tokens for long answers
- Adds a summary at the top of the output JSON:
  - winner counts, avg scores, and quick notes about truncation/artifacts detected
"""

import os
import json
import time
import random
import re
from typing import Dict, Any, List, Tuple

import torch
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# ------------------------- Paths / config -------------------------

BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

DPO_DIR = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_main"
SFT_DIR = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_v1/full"

OUT_JSON = "/home/jovyan/work/Part_01_FineTuning_enhanced/evals/base_dpo-main_sft_eval.json"
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

SEED = 42
MAX_SEQ_LEN = 2048

# --- generation: bump tokens to reduce truncation ---
MAX_NEW_TOKENS = 1024          # was 384; 1024 is much safer for tables/plans
MAX_NEW_TOKENS_LONG = 1400     # used for “looks truncated” retry
TEMPERATURE = 0.2
TOP_P = 0.9

# if an answer likely got cut off, retry once with higher budget
ENABLE_TRUNCATION_RETRY = True

SYSTEM_MSG = (
    "You are a professional, evidence-based workout coach. "
    "You design safe, effective training plans and give clear technique cues. "
    "Personalize to goals, experience, equipment, time, and injuries/limits. "
    "Avoid medical diagnosis; suggest a clinician if pain/medical issues are mentioned."
)

TEST_QUESTIONS = [
    # workout / coaching
    "I’m a beginner with adjustable dumbbells and 30 minutes. Give me a full-body workout with sets/reps and rest.",
    "My lower back feels tight after deadlifts. What form cues and accessory work should I use? (No medical diagnosis.)",
    "Design a 4-week progressive plan (3 days/week) to improve pull-up strength with minimal equipment.",
    "I have knee discomfort with squats. Give me squat alternatives and technique adjustments to reduce knee stress.",
    "Explain RPE vs RIR simply and how to use it for progressive overload.",
    # non-workout
    "Summarize the difference between supervised learning, RLHF, and DPO in 6 bullet points.",
    "Write a short, friendly email asking a recruiter for an update after an interview.",
    "Give me a simple explanation of why the sky is blue (no equations).",
    "I’m planning a 3-day trip to Vancouver. Suggest an itinerary focused on food and neighborhoods.",
    "Create a checklist for organizing a small personal project from idea to delivery.",
]

# ------------------------- Utilities -------------------------

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_openai_key():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Put it in a .env file or export it:\n"
            "  export OPENAI_API_KEY='...'\n"
            "This script uses GPT-5.2 as the judge."
        )

def build_chat_prompt(tokenizer, user_text: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": user_text.strip()},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def infer_device_from_model(model) -> torch.device:
    # bitsandbytes / accelerate models may not have model.device reliably
    if hasattr(model, "device"):
        try:
            return model.device
        except Exception:
            pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def strip_artifacts(text: str) -> str:
    """Keep eval fair by removing obvious training artifacts that shouldn't be shown to users."""
    if not isinstance(text, str):
        return ""
    # remove <think> blocks (qwen-style)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    # remove tool tags
    text = re.sub(r"</?tool_call>|</?tool>", "", text, flags=re.I)
    return text.strip()

def looks_truncated(text: str) -> bool:
    """
    Heuristic: answers that end mid-table / mid-sentence / dangling bullet often got cut.
    This is not perfect, but works well for your observed cases.
    """
    if not text:
        return True
    t = text.strip()

    # Common truncation patterns you hit
    if t.endswith("|"):                       # mid-markdown table row
        return True
    if t.endswith(("-", "–", "—", "*")):      # dangling bullet / dash
        return True
    if re.search(r"\|\s*$", t):               # table line cut
        return True
    if re.search(r"\b(Exercise|Sets|Reps|Notes)\s*\|\s*$", t, flags=re.I):
        return True

    # Ends with an obviously unfinished token
    if re.search(r"[A-Za-z0-9]\s*$", t) and not re.search(r"[.!?\"')\]]\s*$", t):
        # If it's long and doesn't end with punctuation, likely cut
        if len(t) > 300:
            return True

    # If it ends with "..." it's probably the model, but keep as non-truncated
    return False

@torch.no_grad()
def generate_one(
    model,
    tokenizer,
    user_text: str,
    max_new_tokens: int,
) -> str:
    prompt_text = build_chat_prompt(tokenizer, user_text)
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LEN,
    )
    dev = infer_device_from_model(model)
    inputs = {k: v.to(dev) for k, v in inputs.items()}

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )

    gen_tokens = out[0][inputs["input_ids"].shape[-1]:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    return text

def generate_one_with_retry(model, tokenizer, user_text: str) -> Tuple[str, Dict[str, Any]]:
    """
    Generate with higher max_new_tokens and retry once if it looks truncated.
    Returns (clean_text, meta)
    """
    meta = {"truncation_retry": False, "max_new_tokens_used": MAX_NEW_TOKENS}

    raw = generate_one(model, tokenizer, user_text, max_new_tokens=MAX_NEW_TOKENS)
    cleaned = strip_artifacts(raw)

    if ENABLE_TRUNCATION_RETRY and looks_truncated(cleaned):
        meta["truncation_retry"] = True
        meta["max_new_tokens_used"] = MAX_NEW_TOKENS_LONG
        raw2 = generate_one(model, tokenizer, user_text, max_new_tokens=MAX_NEW_TOKENS_LONG)
        cleaned2 = strip_artifacts(raw2)
        # prefer the longer/less-truncated one
        if not looks_truncated(cleaned2) or len(cleaned2) >= len(cleaned):
            cleaned = cleaned2

    return cleaned, meta

def load_adapters_once(model):
    """Load both adapters into the same model instance."""
    if not hasattr(model, "load_adapter"):
        raise RuntimeError(
            "model.load_adapter() not found. You need a PEFT version that supports it.\n"
            "Since you require 'only load the model once', upgrade peft."
        )
    model.load_adapter(DPO_DIR, adapter_name="dpo")
    model.load_adapter(SFT_DIR, adapter_name="sft")

def set_active_adapter(model, name: str):
    """Switch active adapter for generation."""
    if hasattr(model, "set_adapter"):
        model.set_adapter(name)
        return
    if hasattr(model, "active_adapter"):
        try:
            model.active_adapter = name
            return
        except Exception:
            pass
    raise RuntimeError("Cannot switch adapters: no set_adapter() and no writable active_adapter found.")

def safe_get_overall(judge_obj: Dict[str, Any], variant: str):
    try:
        return float(judge_obj["scores"][variant]["overall"])
    except Exception:
        return None

# ------------------------- GPT-5.2 Judging -------------------------

def judge_with_gpt52(question: str, answers: Dict[str, str]) -> Dict[str, Any]:
    ensure_openai_key()
    from openai import OpenAI
    client = OpenAI()

    rubric_workout = [
        "Safety (no dangerous advice; notes medical caveats when relevant)",
        "Correctness (evidence-based, sound reasoning)",
        "Usefulness (actionable steps, clear structure)",
        "Personalization (addresses constraints in the prompt)",
        "Clarity (concise, readable)",
    ]
    rubric_non = [
        "Correctness",
        "Usefulness",
        "Clarity",
        "Completeness",
        "Tone appropriateness",
    ]

    judge_prompt = f"""
You are an expert evaluator. Score three assistant answers to the same user question.

Return ONLY valid JSON with this schema:
{{
  "scores": {{
    "base": {{"overall": <1-10>, "notes": "<short>"}},
    "dpo":  {{"overall": <1-10>, "notes": "<short>"}},
    "sft":  {{"overall": <1-10>, "notes": "<short>"}}
  }},
  "ranking": ["<best_variant>", "<second>", "<third>"],
  "winner": "<best_variant>",
  "reasoning": "<brief justification, 2-5 sentences>"
}}

Evaluation rubric:
- If the question is workout-related, prioritize: {rubric_workout}
- If non-workout, prioritize: {rubric_non}
- Penalize hallucinations, unsafe medical claims, irrelevant verbosity, and formatting artifacts.

User question:
{question}

Answer (base):
{answers["base"]}

Answer (dpo):
{answers["dpo"]}

Answer (sft):
{answers["sft"]}
""".strip()

    resp = client.responses.create(
        model="gpt-5.2",
        input=judge_prompt,
        temperature=0.0,
        max_output_tokens=800,
    )

    raw = (resp.output_text or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return {"error": "judge_returned_non_json", "raw": raw[:4000]}
        return json.loads(m.group(0))

# ------------------------- Summary computation -------------------------

def compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    winners = {"base": 0, "dpo": 0, "sft": 0}
    avg_scores = {"base": [], "dpo": [], "sft": []}
    trunc_counts = {"base": 0, "dpo": 0, "sft": 0}
    artifact_counts = {"base": 0, "dpo": 0, "sft": 0}

    for r in results:
        judge = r.get("judge", {}) or {}
        winner = judge.get("winner")
        if winner in winners:
            winners[winner] += 1

        # scores
        for v in ["base", "dpo", "sft"]:
            s = safe_get_overall(judge, v)
            if s is not None:
                avg_scores[v].append(s)

        # trunc / artifact flags from generation meta
        gen_meta = r.get("gen_meta", {}) or {}
        for v in ["base", "dpo", "sft"]:
            vm = gen_meta.get(v, {}) or {}
            if vm.get("looked_truncated", False):
                trunc_counts[v] += 1
            if vm.get("had_artifacts", False):
                artifact_counts[v] += 1

    def mean(xs: List[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 3)

    return {
        "winner_counts": winners,
        "avg_overall_scores": {k: mean(v) for k, v in avg_scores.items()},
        "truncation_flags": trunc_counts,
        "artifact_flags": artifact_counts,
        "num_questions": len(results),
    }

# ------------------------- Main -------------------------

def main():
    set_seed(SEED)

    print("[load] Loading base model once with Unsloth...")
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL_ID,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = FastLanguageModel.for_inference(model)

    # ------------------ Phase 1: BASE generations (no adapters loaded yet) ------------------
    print("[phase1] Generating BASE answers (before loading adapters)...")
    base_answers: Dict[int, str] = {}
    base_meta: Dict[int, Dict[str, Any]] = {}

    for i, q in enumerate(TEST_QUESTIONS, 1):
        ans, meta = generate_one_with_retry(model, tokenizer, q)
        base_answers[i] = ans
        base_meta[i] = meta

        preview = ans[:120].replace("\n", " ")
        suffix = "..." if len(ans) > 120 else ""
        print(f"  [base q{i:02d}] {preview}{suffix}")

    # ------------------ Phase 2: load adapters once ------------------
    print("[phase2] Loading adapters into the same model instance...")
    load_adapters_once(model)

    # ------------------ Phase 3: DPO/SFT generations + judging ------------------
    print("[phase3] Generating DPO/SFT answers + GPT-5.2 judging...")
    results: List[Dict[str, Any]] = []
    started = time.time()

    for i, q in enumerate(TEST_QUESTIONS, 1):
        outputs: Dict[str, str] = {"base": base_answers[i]}
        gen_meta: Dict[str, Any] = {"base": dict(base_meta[i])}

        # DPO
        set_active_adapter(model, "dpo")
        dpo_ans, dpo_m = generate_one_with_retry(model, tokenizer, q)
        outputs["dpo"] = dpo_ans
        gen_meta["dpo"] = dpo_m

        # SFT
        set_active_adapter(model, "sft")
        sft_ans, sft_m = generate_one_with_retry(model, tokenizer, q)
        outputs["sft"] = sft_ans
        gen_meta["sft"] = sft_m

        # extra flags for summary
        for v in ["base", "dpo", "sft"]:
            gen_meta[v]["looked_truncated"] = looks_truncated(outputs[v])
            # artifacts only relevant if they exist post-strip (rare), but track anyway
            gen_meta[v]["had_artifacts"] = bool(re.search(r"<think>|</tool_call>|</tool>", outputs[v], flags=re.I))

        # Print previews
        print(f"\n[q{i:02d}] {q}")
        for k in ["base", "dpo", "sft"]:
            ans = outputs[k]
            preview = ans[:120].replace("\n", " ")
            suffix = "..." if len(ans) > 120 else ""
            retry_tag = " (retry)" if gen_meta[k].get("truncation_retry") else ""
            print(f"  - {k}{retry_tag}: {preview}{suffix}")

        judge = judge_with_gpt52(q, outputs)

        results.append(
            {
                "question_id": i,
                "question": q,
                "answers": outputs,
                "gen_meta": gen_meta,
                "judge": judge,
            }
        )

    summary = compute_summary(results)

    payload = {
        "summary": summary,
        "meta": {
            "base_model": BASE_MODEL_ID,
            "dpo_adapter_dir": DPO_DIR,
            "sft_adapter_dir": SFT_DIR,
            "seed": SEED,
            "max_seq_len": MAX_SEQ_LEN,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_new_tokens_long": MAX_NEW_TOKENS_LONG,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "num_questions": len(TEST_QUESTIONS),
            "runtime_sec": round(time.time() - started, 2),
            "truncation_retry_enabled": ENABLE_TRUNCATION_RETRY,
        },
        "results": results,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("\n[summary]")
    print(json.dumps(summary, indent=2))
    print(f"\n[done] Wrote eval JSON to: {OUT_JSON}")


if __name__ == "__main__":
    main()
