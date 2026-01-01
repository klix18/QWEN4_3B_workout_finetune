#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train Qwen3-4B-Instruct-2507 with Unsloth + LoRA using:
- DPO if dataset contains preference pairs (prompt+chosen+rejected)
- Otherwise fallback to SFT if dataset is chosen-only (messages triplets)

Output adapter dir:
  /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo

Input dataset (your current one):
  /home/jovyan/work/Part_01_FineTuning_enhanced/data/processed/alignment_data.json

Notes:
- TRUE DPO requires pairs. If your data is chosen-only, this script will do SFT automatically.
- Uses Unsloth (4-bit) + PEFT LoRA.
- Uses TRL trainers (DPOTrainer or SFTTrainer).
"""

import os
import json
from typing import Any, Dict, List, Optional

# ---------------------------- Paths / config ----------------------------

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATA_PATH  = "/home/jovyan/work/Part_01_FineTuning_enhanced/data/processed/alignment_data.json"
OUT_DIR    = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo"

# small data (100) -> keep it stable
SEED = 42
MAX_SEQ_LEN = 2048

# LoRA best practice for Unsloth speed: dropout 0.0
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

# Training
PER_DEVICE_BS = 1
GRAD_ACCUM = 8
LR = 2e-4
WARMUP_RATIO = 0.03
EPOCHS = 6  # tiny dataset; more epochs is typical
LOG_STEPS = 5
SAVE_STEPS = 50

# DPO-specific
BETA = 0.1  # common default


# ---------------------------- Utils ----------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def load_json_array(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected top-level JSON array.")
    return data

def looks_like_dpo_pairs(ex: Dict[str, Any]) -> bool:
    # Accept common pair schemas:
    # 1) {"prompt": "...", "chosen": "...", "rejected": "..."}
    # 2) {"messages": [...], "chosen": "...", "rejected": "..."} etc.
    if isinstance(ex.get("prompt"), str) and isinstance(ex.get("chosen"), str) and isinstance(ex.get("rejected"), str):
        return True
    # TRL can also work with "chosen"/"rejected" in various fields; keep simple.
    return False

def looks_like_messages_triplet(ex: Dict[str, Any]) -> bool:
    msgs = ex.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    # typical: system+user+assistant
    return all(isinstance(m, dict) and "role" in m and "content" in m for m in msgs)

def to_text_from_messages(tokenizer, messages: List[Dict[str, str]], add_generation_prompt: bool) -> str:
    # Use model's chat template if available
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    # Fallback
    s = []
    for m in messages:
        s.append(f"{m['role'].upper()}: {m['content']}")
    if add_generation_prompt:
        s.append("ASSISTANT:")
    return "\n".join(s)

def extract_prompt_and_answer_from_triplet(ex: Dict[str, Any]) -> Dict[str, str]:
    """
    Converts chosen-only chat triplet into SFT 'text' field using chat template later.
    We return raw messages so SFTTrainer can template it.
    """
    msgs = ex["messages"]
    # keep full messages; SFTTrainer can use dataset_text_field="text",
    # but we prefer to produce "text" ourselves for determinism.
    return {"messages": msgs}


# ---------------------------- Main training ----------------------------

def main():
    ensure_dir(OUT_DIR)

    # Load data
    raw = load_json_array(DATA_PATH)
    if len(raw) == 0:
        raise RuntimeError("Dataset is empty.")

    is_dpo = looks_like_dpo_pairs(raw[0])
    is_sft = looks_like_messages_triplet(raw[0])

    if not is_dpo and not is_sft:
        raise RuntimeError(
            "Dataset schema not recognized. Expected either:\n"
            '- DPO pairs: {"prompt","chosen","rejected"}\n'
            '- SFT triplets: {"messages":[...]}'
        )

    # ---- Load Unsloth base ----
    from unsloth import FastLanguageModel
    import torch
    from transformers import set_seed

    set_seed(SEED)

    print(f"[load] Base model (4-bit, Unsloth): {BASE_MODEL}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
        trust_remote_code=True,
    )

    # LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        target_modules=TARGET_MODULES,
        use_gradient_checkpointing=True,
        random_state=SEED,
    )

    # ---- Build dataset ----
    from datasets import Dataset

    if is_dpo:
        print("[mode] TRUE DPO (prompt/chosen/rejected detected)")
        # Expect each row: prompt/chosen/rejected already
        dpo_rows = []
        for ex in raw:
            if not looks_like_dpo_pairs(ex):
                continue
            dpo_rows.append({
                "prompt": ex["prompt"],
                "chosen": ex["chosen"],
                "rejected": ex["rejected"],
            })
        if len(dpo_rows) < 10:
            raise RuntimeError("Too few DPO rows found; check your dataset contains prompt/chosen/rejected.")

        ds = Dataset.from_list(dpo_rows)

        # ---- DPO Trainer ----
        from transformers import TrainingArguments
        from trl import DPOTrainer

        args = TrainingArguments(
            output_dir=OUT_DIR,
            per_device_train_batch_size=PER_DEVICE_BS,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=LR,
            num_train_epochs=EPOCHS,
            warmup_ratio=WARMUP_RATIO,
            logging_steps=LOG_STEPS,
            save_steps=SAVE_STEPS,
            save_total_limit=2,
            report_to=[],
            bf16=True,
            fp16=False,
            optim="paged_adamw_8bit",
            lr_scheduler_type="cosine",
        )

        # TRL DPO wants to tokenize prompt+chosen/rejected.
        # We let DPOTrainer handle formatting; for chat models, pass formatting_func.
        def formatting_func(ex):
            # Build a chat prompt with system+user, then chosen/rejected as assistant turns.
            # If your "prompt" is already chat-formatted, keep it as-is.
            # Here we treat it as a user question with a default system prompt.
            system = "You are a professional, evidence-based workout coach."
            prompt_msgs = [
                {"role": "system", "content": system},
                {"role": "user", "content": ex["prompt"]},
            ]
            prompt_text = to_text_from_messages(tokenizer, prompt_msgs, add_generation_prompt=True)
            return {
                "prompt": prompt_text,
                "chosen": ex["chosen"],
                "rejected": ex["rejected"],
            }

        # Map into final fields DPOTrainer expects
        ds2 = ds.map(lambda ex: formatting_func(ex), remove_columns=ds.column_names)

        trainer = DPOTrainer(
            model=model,
            ref_model=None,  # TRL will clone a reference from base weights for PEFT setups
            args=args,
            beta=BETA,
            train_dataset=ds2,
            tokenizer=tokenizer,
            max_length=MAX_SEQ_LEN,
            max_prompt_length=1024,
        )

        print("[train] starting DPO...")
        trainer.train()

    else:
        print("[mode] SFT fallback (chosen-only messages detected) -> training with SFTTrainer")
        # Convert each example into a single "text" field using the chat template.
        sft_rows = []
        for ex in raw:
            if not looks_like_messages_triplet(ex):
                continue
            msgs = ex["messages"]
            # Ensure the last message is assistant; if not, skip
            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                continue
            # Create full supervised text (no generation prompt)
            text = to_text_from_messages(tokenizer, msgs, add_generation_prompt=False)
            sft_rows.append({"text": text})

        if len(sft_rows) < 10:
            raise RuntimeError("Too few SFT rows after filtering; check your dataset.")

        ds = Dataset.from_list(sft_rows)

        # ---- SFT Trainer ----
        from transformers import TrainingArguments
        from trl import SFTTrainer

        args = TrainingArguments(
            output_dir=OUT_DIR,
            per_device_train_batch_size=PER_DEVICE_BS,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=LR,
            num_train_epochs=EPOCHS,
            warmup_ratio=WARMUP_RATIO,
            logging_steps=LOG_STEPS,
            save_steps=SAVE_STEPS,
            save_total_limit=2,
            report_to=[],
            bf16=True,
            fp16=False,
            optim="paged_adamw_8bit",
            lr_scheduler_type="cosine",
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=ds,
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LEN,
            args=args,
        )

        print("[train] starting SFT...")
        trainer.train()

    # ---- Save adapter + tokenizer ----
    print(f"[save] saving adapter + tokenizer to: {OUT_DIR}")
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    print("Done.")


if __name__ == "__main__":
    main()
