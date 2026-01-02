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
  /home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_third

Notes / hardening:
- TrainingArguments kw compatibility across transformers versions
- Inject TRL/Unsloth-required args fields (model_init_kwargs, pad_token, etc)
- __getattr__ fallback to prevent future attr crashes
- Disable checkpoint saving (Unsloth compiled trainer may try to torch.save(args))
- Manual final save (adapter + tokenizer)
- IMPORTANT: Wraps raw user prompt into Qwen chat template (system + user + generation cue)
- Adds a small eval split to detect overfit
"""

import os
import re
import json
import inspect
from typing import Any, Dict, List


# ---------------------------- Paths / config ----------------------------

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATA_PATH  = "/home/jovyan/work/Part_01_FineTuning_enhanced/data/processed/alignment_data_main.json"
OUT_DIR    = "/home/jovyan/work/Part_01_FineTuning_enhanced/outputs/qwen3_4b_workout_lora_dpo_third"

# ---------------------------- Training configuration ----------------------------

SEED = 42
MAX_SEQ_LEN = 2048
MAX_PROMPT_LEN = 1024

# LoRA (capacity-controlled, Unsloth-friendly)
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0   # MUST be 0.0 to preserve Unsloth fast patching
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # keep MLP for expressiveness; remove if still overfitting
    "up_proj",
    "down_proj",
    "gate_proj",
]

# Training (small-data DPO, ~500 pairs)
PER_DEVICE_BS = 1
GRAD_ACCUM = 16               # effective batch size = 16
LR = 2e-5
WARMUP_RATIO = 0.03
EPOCHS = 1                   # increase to 2 only if still underfitting
LOG_STEPS = 5

# DPO (gentler preference push)
BETA = 0.05
DPO_LOSS_TYPE = "sigmoid"     # REQUIRED by Unsloth compiled DPO

# Evaluation
EVAL_RATIO = 0.09             # ~48 eval examples (stable signal)

# Chat template (IMPORTANT for Qwen Instruct alignment)
SYSTEM_MSG = (
    "You are a professional, evidence-based workout coach. "
    "You design safe, effective training plans and give clear exercise technique cues. "
    "You personalize recommendations based on goals, experience level, available equipment, "
    "time constraints, and injuries or limitations. "
    "Encourage progressive overload, appropriate recovery, and good form. "
    "If medical issues or pain are mentioned, advise consulting a qualified healthcare professional "
    "and avoid diagnosing conditions."
)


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


# ---------------------------- Prompt formatting ----------------------------

def to_chat_prompt(tokenizer, user_text: str) -> str:
    """
    Convert plain user prompt into Qwen chat-template prompt with generation cue.
    Ensures training distribution matches Qwen3-Instruct.
    """
    msgs = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": user_text.strip()},
    ]
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )


# ---------------------------- Main ----------------------------

def main():
    ensure_dir(OUT_DIR)

    raw = load_json_array(DATA_PATH)
    if len(raw) == 0:
        raise RuntimeError("Dataset is empty.")
    if not looks_like_dpo(raw[0]):
        raise RuntimeError("Dataset is not DPO format. Expected keys: prompt, chosen, rejected")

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

    # ---- Build dataset rows using chat template ----
    rows = []
    dropped = 0
    for ex in raw:
        if not looks_like_dpo(ex):
            dropped += 1
            continue

        user_prompt = ex["prompt"].strip()
        chosen = clean_answer(ex["chosen"])
        rejected = clean_answer(ex["rejected"])

        if not user_prompt or not chosen or not rejected or chosen == rejected:
            dropped += 1
            continue

        prompt = to_chat_prompt(tokenizer, user_prompt)
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

    if len(rows) < 2:
        raise RuntimeError(f"Too few usable DPO rows: {len(rows)} (dropped={dropped})")

    print(f"[data] loaded={len(raw)} usable={len(rows)} dropped={dropped}")

    # ---- Attach LoRA ----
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

    ds = Dataset.from_list(rows).shuffle(seed=SEED)
    split = ds.train_test_split(test_size=EVAL_RATIO, seed=SEED)
    train_ds, eval_ds = split["train"], split["test"]
    print(f"[data] train={len(train_ds)} eval={len(eval_ds)}")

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
        max_grad_norm=1.0,

        # DO NOT checkpoint-save (avoids args pickling crash)
        save_strategy="no",

        # small eval to catch overfit
        evaluation_strategy="steps",
        eval_steps=50,
    )

    # Inject Unsloth/TRL fields BEFORE creating trainer
    patch_args_for_unsloth_dpo(args, tokenizer)

    print(f"[train] starting DPO... (loss_type={getattr(args,'loss_type',None)} beta={getattr(args,'beta',None)})")
    import inspect

    def make_dpo_trainer_kwargs(DPOTrainerCls, tokenizer):
        sig = inspect.signature(DPOTrainerCls.__init__)
        params = set(sig.parameters.keys())

        kw = {}
        # tokenizer vs processing_class
        if "tokenizer" in params:
            kw["tokenizer"] = tokenizer
        elif "processing_class" in params:
            kw["processing_class"] = tokenizer  # TRL uses tokenizer-like processing class
        return kw

    def maybe_add_loss_type(DPOTrainerCls, kw, loss_type):
        sig = inspect.signature(DPOTrainerCls.__init__)
        if "loss_type" in sig.parameters:
            kw["loss_type"] = loss_type
        # else: rely on args.loss_type (you already set it)
        return kw

    from trl import DPOTrainer

    extra_kw = make_dpo_trainer_kwargs(DPOTrainer, tokenizer)
    extra_kw = maybe_add_loss_type(DPOTrainer, extra_kw, DPO_LOSS_TYPE)

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=args,
        beta=BETA,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        max_length=MAX_SEQ_LEN,
        max_prompt_length=MAX_PROMPT_LEN,
        **extra_kw,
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

    # Optional: final eval print
    try:
        metrics = trainer.evaluate()
        print("[eval] final:", metrics)
    except Exception as e:
        print("[eval] skipped due to:", repr(e))

    # ---- Manual final save ----
    print(f"[save] saving adapter + tokenizer to: {OUT_DIR}")
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
