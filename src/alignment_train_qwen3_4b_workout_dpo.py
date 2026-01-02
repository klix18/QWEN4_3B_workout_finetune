#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DPO training (Unsloth + LoRA) for Qwen3-4B on a preference dataset.

Dataset format (JSON array):
[
  {"prompt": "...", "chosen": "...", "rejected": "...", "meta": {... optional ...}},
  ...
]

Output:
  /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo

Hard fixes:
- TrainingArguments kw compatibility across transformers versions
- Inject TRL/Unsloth-required args fields (model_init_kwargs, pad_token, etc)
- __getattr__ fallback to prevent future attr crashes
- Disable checkpoint saving (Unsloth compiled trainer may try to torch.save(args))
- Manual final save (adapter + tokenizer)
"""

import os
import re
import json
import inspect
from typing import Any, Dict, List


# ---------------------------- Paths / config ----------------------------

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATA_PATH  = "/home/jovyan/work/Part_01_FineTuning_enhanced/data/processed/alignment_data.json"
OUT_DIR    = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo"

SEED = 42
MAX_SEQ_LEN = 2048
MAX_PROMPT_LEN = 1024

# LoRA
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.0
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

# Training (tiny dataset)
PER_DEVICE_BS = 1
GRAD_ACCUM = 8
LR = 2e-4
WARMUP_RATIO = 0.03
EPOCHS = 6
LOG_STEPS = 1

# DPO
BETA = 0.1
DPO_LOSS_TYPE = "sigmoid"   # REQUIRED by Unsloth compiled DPO


# ---------------------------- Data cleaning ----------------------------

THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
TOOL_RE  = re.compile(r"</?tool_call>|</?tool>", re.I)

def clean_answer(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = THINK_RE.sub("", s)
    s = TOOL_RE.sub("", s)
    return s.strip()

def looks_like_dpo(ex: Dict[str, Any]) -> bool:
    return (
        isinstance(ex.get("prompt"), str)
        and isinstance(ex.get("chosen"), str)
        and isinstance(ex.get("rejected"), str)
    )

def load_json_array(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected top-level JSON array.")
    return data

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# ---------------------------- TrainingArguments compatibility ----------------------------

def make_training_args(TrainingArgumentsCls, **kwargs):
    """
    Filters kwargs to only those supported by installed transformers.TrainingArguments.
    Also handles evaluation_strategy -> eval_strategy rename.
    """
    sig = inspect.signature(TrainingArgumentsCls.__init__)
    allowed = set(sig.parameters.keys())

    # rename old -> new if needed
    if "evaluation_strategy" in kwargs and "evaluation_strategy" not in allowed and "eval_strategy" in allowed:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")

    # filter
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return TrainingArgumentsCls(**filtered)


# ---------------------------- Unsloth/TRL args shim ----------------------------

def install_args_fallback_getattr(args, defaults: Dict[str, Any]) -> None:
    """
    If Unsloth compiled trainer tries args.some_missing_field, return defaults[field] instead of crashing.
    """
    cls = args.__class__
    if getattr(cls, "_unsloth_getattr_installed", False):
        return

    def __getattr__(self, name: str):
        if name in defaults:
            return defaults[name]
        return None

    cls.__getattr__ = __getattr__  # type: ignore
    cls._unsloth_getattr_installed = True  # type: ignore


def patch_args_for_unsloth_dpo(args, tokenizer):
    """
    Unsloth compiled DPOTrainer expects many TRL-specific fields.
    We set them *and* provide __getattr__ fallback.
    """
    pad_tok = tokenizer.pad_token or tokenizer.eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        pad_tok = tokenizer.pad_token

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    eos_id = tokenizer.eos_token_id

    defaults = {
        # init kwargs hooks
        "model_init_kwargs": None,
        "ref_model_init_kwargs": None,

        # padding/labels
        "pad_token": pad_tok,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "label_pad_token_id": pad_id,
        "label_smoothing": 0.0,

        # adapters
        "model_adapter_name": "default",
        "ref_adapter_name": None,

        # toggles / extra knobs Unsloth asks for
        "use_liger_loss": False,
        "use_logits_to_keep": False,
        "logits_to_keep": None,

        # dataset/padding/truncation knobs
        "remove_unused_columns": False,
        "dataset_num_proc": None,
        "dataloader_num_workers": 0,
        "truncation_mode": "keep_end",
        "padding_free": False,

        # DPO essentials (Unsloth reads from args sometimes)
        "loss_type": DPO_LOSS_TYPE,
        "beta": BETA,
    }

    for k, v in defaults.items():
        if not hasattr(args, k):
            setattr(args, k, v)

    install_args_fallback_getattr(args, defaults)


# ---------------------------- Main ----------------------------

def main():
    ensure_dir(OUT_DIR)

    raw = load_json_array(DATA_PATH)
    if len(raw) == 0:
        raise RuntimeError("Dataset is empty.")
    if not looks_like_dpo(raw[0]):
        raise RuntimeError("Dataset is not DPO format. Expected keys: prompt, chosen, rejected")

    rows = []
    dropped = 0
    for ex in raw:
        if not looks_like_dpo(ex):
            dropped += 1
            continue
        prompt = ex["prompt"].strip()
        chosen = clean_answer(ex["chosen"])
        rejected = clean_answer(ex["rejected"])
        if not prompt or not chosen or not rejected or chosen == rejected:
            dropped += 1
            continue
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

    if len(rows) < 2:
        raise RuntimeError(f"Too few usable DPO rows: {len(rows)} (dropped={dropped})")

    print(f"[data] loaded={len(raw)} usable={len(rows)} dropped={dropped}")

    # ---- Load Unsloth model ----
    from unsloth import FastLanguageModel
    from transformers import set_seed, TrainingArguments
    from datasets import Dataset

    set_seed(SEED)

    print(f"[load] Base model (Unsloth 4-bit): {BASE_MODEL}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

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

    ds = Dataset.from_list(rows)

    # ---- Training args (version-safe) ----
    args = make_training_args(
        TrainingArguments,
        output_dir=OUT_DIR,
        per_device_train_batch_size=PER_DEVICE_BS,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        logging_steps=LOG_STEPS,
        report_to=[],
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        seed=SEED,
        remove_unused_columns=False,

        # DO NOT checkpoint-save (avoids args pickling crash)
        save_strategy="no",
        evaluation_strategy="no",  # will map to eval_strategy if needed
        save_steps=0,
        save_total_limit=0,
    )

    # Inject Unsloth/TRL fields BEFORE creating trainer
    patch_args_for_unsloth_dpo(args, tokenizer)

    print(f"[train] starting DPO... (loss_type={getattr(args,'loss_type',None)} beta={getattr(args,'beta',None)})")

    from trl import DPOTrainer

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=args,
        beta=BETA,
        train_dataset=ds,
        tokenizer=tokenizer,
        max_length=MAX_SEQ_LEN,
        max_prompt_length=MAX_PROMPT_LEN,
    )

    # If trainer.beta got overwritten somehow, force it
    trainer.beta = BETA

    # HARD disable any saving inside Trainer (checkpoint + args pickling)
    def _no_save(*_a, **_k):
        return None

    if hasattr(trainer, "_save_checkpoint"):
        trainer._save_checkpoint = _no_save  # type: ignore
    if hasattr(trainer, "_save"):
        trainer._save = _no_save  # type: ignore
    trainer.save_model = _no_save  # type: ignore
    if hasattr(trainer, "save_state"):
        trainer.save_state = _no_save  # type: ignore

    trainer.train()

    # ---- Manual final save ----
    print(f"[save] saving adapter + tokenizer to: {OUT_DIR}")
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
