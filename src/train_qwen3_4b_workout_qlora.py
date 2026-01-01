#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fast QLoRA fine-tuning for Qwen3-4B-Instruct-2507 on workout coach JSONL.

What this script guarantees:
- Tries Unsloth first for speed (TRL SFTTrainer).
- Works around the common Unsloth bug: `NameError: psutil is not defined`
  even when psutil is installed (by pre-injecting psutil into builtins).
- If Unsloth fails at any point, it RESTARTS the process cleanly and falls back to HF+PEFT
  (important because Unsloth patches Transformers globally, making same-process fallback unsafe).
- Runs a pilot first (default 5 examples), then full training (unless --no_full_train).

Data schema supported:
(A) {"messages":[{"role":"system|user|assistant","content":"..."} ...]}
(B) {"prompt"/"instruction"/"input"/"question": ..., "response"/"output"/"answer"/"completion": ...}

Usage:
  python train_qwen3_4b_workout_qlora.py \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --data /path/to/processed.jsonl \
    --config /path/to/lora_4b_qwen3-4b_v1.yaml \
    --output_dir ./outputs

Force HF-only:
  python train_qwen3_4b_workout_qlora.py --force_hf

Notes for maximum speed with Unsloth:
- Set `lora_dropout: 0.0` in your YAML. Non-zero dropout reduces Unsloth patching speed.
"""

import os
import sys
import json
import argparse
import inspect
from typing import Any, Dict, List


# ----------------------------- psutil injection -----------------------------

def preinject_psutil() -> bool:
    """
    Fixes: NameError("name 'psutil' is not defined") inside some Unsloth code paths.
    This can happen even when psutil is installed, if a module references `psutil`
    without importing it.
    """
    try:
        import builtins
        import psutil  # must be installed in env
        builtins.psutil = psutil
        return True
    except Exception:
        return False


# ----------------------------- small utils -----------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def pick(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default

def try_load_dotenv() -> bool:
    try:
        from dotenv import load_dotenv
        load_dotenv()
        return True
    except Exception:
        return False

def load_yaml(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def make_training_args(TrainingArgumentsCls, **kwargs):
    """
    Transformers arg compatibility:
    - Some versions use evaluation_strategy, some eval_strategy, some neither.
    """
    sig = inspect.signature(TrainingArgumentsCls.__init__)
    valid = set(sig.parameters.keys())

    if "evaluation_strategy" in kwargs and "evaluation_strategy" not in valid:
        if "eval_strategy" in valid:
            kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
        else:
            kwargs.pop("evaluation_strategy", None)

    if "eval_strategy" in kwargs and "eval_strategy" not in valid:
        kwargs.pop("eval_strategy", None)

    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return TrainingArgumentsCls(**filtered)


# ----------------------------- data formatting -----------------------------

def format_example(ex: Dict[str, Any]) -> List[Dict[str, str]]:
    if "messages" in ex and isinstance(ex["messages"], list) and len(ex["messages"]) > 0:
        msgs: List[Dict[str, str]] = []
        for m in ex["messages"]:
            role = m.get("role", "user")
            content = m.get("content", "")
            # If multimodal list content, keep only text blocks
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(item.get("text", ""))
                content = "\n".join([p for p in parts if p])
            msgs.append({"role": str(role), "content": str(content)})
        return msgs

    prompt = pick(ex, ["prompt", "instruction", "input", "question"], default=None)
    response = pick(ex, ["response", "output", "answer", "completion"], default=None)

    if prompt is None or response is None:
        prompt = json.dumps(ex, ensure_ascii=False)
        response = ""

    return [
        {"role": "user", "content": str(prompt)},
        {"role": "assistant", "content": str(response)},
    ]

def apply_chat_template(tokenizer, messages: List[Dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    # fallback
    s = []
    for m in messages:
        s.append(f"{m['role'].upper()}: {m['content']}")
    return "\n".join(s) + "\n"


# ----------------------------- HF+PEFT path -----------------------------

def train_with_hf_peft(
    model_name: str,
    data_path: str,
    output_dir: str,
    cfg: Dict[str, Any],
    pilot_n: int,
    do_full_train: bool,
):
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
        set_seed,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    seed = int(pick(cfg, ["seed"], 42))
    set_seed(seed)

    run_name = pick(cfg, ["run_name", "experiment_name"], "qwen3_4b_workout_qlora")
    save_dir = os.path.join(output_dir, run_name)
    ensure_dir(save_dir)

    # Training hyperparams
    learning_rate = float(pick(cfg, ["learning_rate", "lr"], 2e-4))
    num_train_epochs = float(pick(cfg, ["num_train_epochs", "epochs"], 3.0))
    per_device_train_batch_size = int(pick(cfg, ["per_device_train_batch_size", "train_batch_size"], 1))
    per_device_eval_batch_size = int(pick(cfg, ["per_device_eval_batch_size", "eval_batch_size"], 1))
    gradient_accumulation_steps = int(pick(cfg, ["gradient_accumulation_steps", "grad_accum"], 8))
    warmup_ratio = float(pick(cfg, ["warmup_ratio"], 0.03))
    weight_decay = float(pick(cfg, ["weight_decay"], 0.0))
    max_grad_norm = float(pick(cfg, ["max_grad_norm"], 1.0))
    logging_steps = int(pick(cfg, ["logging_steps"], 10))
    save_steps = int(pick(cfg, ["save_steps"], 200))
    eval_steps = int(pick(cfg, ["eval_steps"], 200))
    save_total_limit = int(pick(cfg, ["save_total_limit"], 2))
    bf16 = bool(pick(cfg, ["bf16"], True))
    fp16 = bool(pick(cfg, ["fp16"], False))
    gradient_checkpointing = bool(pick(cfg, ["gradient_checkpointing"], True))

    # Data/tokenization
    max_seq_length = int(pick(cfg, ["max_seq_length", "seq_length", "cutoff_len"], 2048))
    eval_ratio = float(pick(cfg, ["eval_ratio", "validation_split"], 0.02))

    # LoRA
    lora_r = int(pick(cfg, ["lora_r", "r"], 16))
    lora_alpha = int(pick(cfg, ["lora_alpha"], 32))
    lora_dropout = float(pick(cfg, ["lora_dropout"], 0.0))  # default 0 for speed
    lora_target_modules = pick(cfg, ["lora_target_modules", "target_modules"], None)
    if lora_target_modules is None:
        lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

    print(f"\n[HF] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[HF] Loading model in 4-bit (QLoRA): {model_name}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=str(pick(cfg, ["bnb_4bit_quant_type"], "nf4")),
        bnb_4bit_compute_dtype=getattr(torch, str(pick(cfg, ["bnb_4bit_compute_dtype"], "bfloat16"))),
        bnb_4bit_use_double_quant=bool(pick(cfg, ["bnb_4bit_use_double_quant"], True)),
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=bool(pick(cfg, ["trust_remote_code"], False)),
    )

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Trainable params
    trainable = 0
    total = 0
    for _, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f"[HF] Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.4f}%)")

    print(f"\n[DATA] Loading JSONL: {data_path}")
    ds = load_dataset("json", data_files=data_path, split="train")

    pilot_ds = ds.select(range(min(pilot_n, len(ds))))

    if eval_ratio > 0 and len(ds) > 10:
        split = ds.train_test_split(test_size=eval_ratio, seed=seed)
        train_ds = split["train"]
        eval_ds = split["test"]
    else:
        train_ds = ds
        eval_ds = None

    def tokenize_fn(ex):
        msgs = format_example(ex)
        text = apply_chat_template(tokenizer, msgs)
        out = tokenizer(text, truncation=True, max_length=max_seq_length, padding=False)
        out["labels"] = out["input_ids"].copy()
        return out

    print("[DATA] Tokenizing pilot set...")
    pilot_tok = pilot_ds.map(tokenize_fn, remove_columns=pilot_ds.column_names)

    print("[DATA] Tokenizing train set...")
    train_tok = train_ds.map(tokenize_fn, remove_columns=train_ds.column_names)

    eval_tok = None
    if eval_ds is not None:
        print("[DATA] Tokenizing eval set...")
        eval_tok = eval_ds.map(tokenize_fn, remove_columns=eval_ds.column_names)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # --- Pilot ---
    pilot_out = os.path.join(save_dir, "pilot_5pairs")
    ensure_dir(pilot_out)

    pilot_args = make_training_args(
        TrainingArguments,
        output_dir=pilot_out,
        run_name=f"{run_name}_pilot",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=learning_rate,
        warmup_ratio=0.0,
        num_train_epochs=1.0,
        max_steps=int(pick(cfg, ["pilot_max_steps"], 30)),
        logging_steps=1,
        save_steps=0,
        evaluation_strategy="no",
        report_to=[],
        bf16=bf16,
        fp16=fp16,
        optim=str(pick(cfg, ["optim"], "paged_adamw_8bit")),
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
    )

    print("\n=== PILOT (HF+PEFT): training on 5 examples ===")
    pilot_trainer = Trainer(
        model=model,
        args=pilot_args,
        train_dataset=pilot_tok,
        data_collator=collator,
        tokenizer=tokenizer,
    )
    pilot_trainer.train()

    print("[PILOT] Saving adapter...")
    model.save_pretrained(pilot_out)
    tokenizer.save_pretrained(pilot_out)

    if not do_full_train:
        print("\n[PILOT] Done. Full training disabled.")
        return

    # --- Full ---
    full_out = os.path.join(save_dir, "full")
    ensure_dir(full_out)

    max_steps = pick(cfg, ["max_steps"], None)
    if max_steps is not None:
        max_steps = int(max_steps)

    eval_strategy = "steps" if eval_tok is not None else "no"
    full_args = make_training_args(
        TrainingArguments,
        output_dir=full_out,
        run_name=run_name,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        num_train_epochs=num_train_epochs if max_steps is None else 1.0,
        max_steps=max_steps if max_steps is not None else -1,
        logging_steps=logging_steps,
        save_steps=save_steps,
        eval_steps=eval_steps,
        evaluation_strategy=eval_strategy,
        save_total_limit=save_total_limit,
        report_to=[],
        bf16=bf16,
        fp16=fp16,
        optim=str(pick(cfg, ["optim"], "paged_adamw_8bit")),
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        lr_scheduler_type=str(pick(cfg, ["lr_scheduler_type"], "cosine")),
    )

    print("\n=== FULL TRAIN (HF+PEFT): starting ===")
    full_trainer = Trainer(
        model=model,
        args=full_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=collator,
        tokenizer=tokenizer,
    )
    full_trainer.train()

    print("[FULL] Saving adapter + tokenizer...")
    model.save_pretrained(full_out)
    tokenizer.save_pretrained(full_out)

    eff_cfg_path = os.path.join(full_out, "effective_config.json")
    with open(eff_cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    print(f"\nDone.\nSaved to:\n- Pilot: {pilot_out}\n- Full:  {full_out}")


# ----------------------------- Unsloth path -----------------------------

def try_train_with_unsloth(
    model_name: str,
    data_path: str,
    output_dir: str,
    cfg: Dict[str, Any],
    pilot_n: int,
    do_full_train: bool,
) -> bool:
    """
    Try training with Unsloth for speed.
    Returns True if succeeded, else False.

    IMPORTANT:
    - Importing Unsloth patches Transformers globally.
      If Unsloth fails, the caller must restart process for clean HF fallback.
    """
    # Inject psutil into builtins BEFORE importing unsloth (fixes NameError even if psutil is installed)
    _ = preinject_psutil()

    try:
        from unsloth import FastLanguageModel
        from datasets import load_dataset
        from transformers import TrainingArguments
        from trl import SFTTrainer
    except Exception as e:
        print(f"[UNSLOTH] Not available (import failed): {repr(e)}")
        return False

    try:
        seed = int(pick(cfg, ["seed"], 42))
        max_seq_length = int(pick(cfg, ["max_seq_length", "seq_length", "cutoff_len"], 2048))
        run_name = pick(cfg, ["run_name", "experiment_name"], "qwen3_4b_workout_qlora_unsloth")
        save_dir = os.path.join(output_dir, run_name)
        ensure_dir(save_dir)

        # LoRA
        lora_r = int(pick(cfg, ["lora_r", "r"], 16))
        lora_alpha = int(pick(cfg, ["lora_alpha"], 32))
        lora_dropout = float(pick(cfg, ["lora_dropout"], 0.0))
        if lora_dropout != 0.0:
            print(
                f"[UNSLOTH] WARNING: lora_dropout={lora_dropout} reduces Unsloth speed.\n"
                "Set lora_dropout: 0.0 in YAML for best performance."
            )

        target_modules = pick(cfg, ["lora_target_modules", "target_modules"], None)
        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

        print(f"\n[UNSLOTH] Loading (4-bit): {model_name}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
            trust_remote_code=bool(pick(cfg, ["trust_remote_code"], False)),
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=target_modules,
            use_gradient_checkpointing=bool(pick(cfg, ["gradient_checkpointing"], True)),
            random_state=seed,
        )

        ds = load_dataset("json", data_files=data_path, split="train")
        pilot_ds = ds.select(range(min(pilot_n, len(ds))))

        def fmt(ex):
            msgs = format_example(ex)
            text = apply_chat_template(tokenizer, msgs)
            return {"text": text}

        pilot_text = pilot_ds.map(fmt, remove_columns=pilot_ds.column_names)

        bf16 = bool(pick(cfg, ["bf16"], True))
        fp16 = bool(pick(cfg, ["fp16"], False))

        pilot_out = os.path.join(save_dir, "pilot_5pairs")
        ensure_dir(pilot_out)

        print("\n=== PILOT (Unsloth): 5 examples ===")
        pilot_args = make_training_args(
            TrainingArguments,
            output_dir=pilot_out,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=float(pick(cfg, ["learning_rate", "lr"], 2e-4)),
            max_steps=int(pick(cfg, ["pilot_max_steps"], 30)),
            logging_steps=1,
            save_steps=0,
            report_to=[],
            bf16=bf16,
            fp16=fp16,
            optim=str(pick(cfg, ["optim"], "paged_adamw_8bit")),
            evaluation_strategy="no",   # shim will drop/rename
        )


        pilot_trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=pilot_text,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            args=pilot_args,
        )
        pilot_trainer.train()
        model.save_pretrained(pilot_out)
        tokenizer.save_pretrained(pilot_out)

        if not do_full_train:
            print("\n[PILOT] Done. Full training disabled.")
            return True

        # Full train split
        eval_ratio = float(pick(cfg, ["eval_ratio", "validation_split"], 0.02))
        if eval_ratio > 0 and len(ds) > 10:
            split = ds.train_test_split(test_size=eval_ratio, seed=seed)
            train_ds = split["train"].map(fmt, remove_columns=split["train"].column_names)
            eval_ds = split["test"].map(fmt, remove_columns=split["test"].column_names)
        else:
            train_ds = ds.map(fmt, remove_columns=ds.column_names)
            eval_ds = None

        full_out = os.path.join(save_dir, "full")
        ensure_dir(full_out)

        full_args = make_training_args(
            TrainingArguments,
            output_dir=full_out,
            per_device_train_batch_size=int(pick(cfg, ["per_device_train_batch_size", "train_batch_size"], 1)),
            per_device_eval_batch_size=int(pick(cfg, ["per_device_eval_batch_size", "eval_batch_size"], 1)),
            gradient_accumulation_steps=int(pick(cfg, ["gradient_accumulation_steps", "grad_accum"], 8)),
            learning_rate=float(pick(cfg, ["learning_rate", "lr"], 2e-4)),
            warmup_ratio=float(pick(cfg, ["warmup_ratio"], 0.03)),
            num_train_epochs=float(pick(cfg, ["num_train_epochs", "epochs"], 3.0)),
            logging_steps=int(pick(cfg, ["logging_steps"], 10)),
            save_steps=int(pick(cfg, ["save_steps"], 200)),
            eval_steps=int(pick(cfg, ["eval_steps"], 200)),
            evaluation_strategy="steps" if eval_ds is not None else "no",  # shim will drop/rename
            save_total_limit=int(pick(cfg, ["save_total_limit"], 2)),
            report_to=[],
            bf16=bf16,
            fp16=fp16,
            optim=str(pick(cfg, ["optim"], "paged_adamw_8bit")),
            weight_decay=float(pick(cfg, ["weight_decay"], 0.0)),
            lr_scheduler_type=str(pick(cfg, ["lr_scheduler_type"], "cosine")),
            max_grad_norm=float(pick(cfg, ["max_grad_norm"], 1.0)),
        )



        print("\n=== FULL TRAIN (Unsloth): starting ===")
        full_trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            args=full_args,
        )
        full_trainer.train()
        model.save_pretrained(full_out)
        tokenizer.save_pretrained(full_out)

        print(f"\nDone.\nSaved to:\n- Pilot: {pilot_out}\n- Full:  {full_out}")
        return True

    except Exception as e:
        # Includes mismatches like apply_qkv, etc.
        print(f"[UNSLOTH] Failed during training. Error: {repr(e)}")
        return False


# ----------------------------- main orchestration -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--data", type=str, default="/home/jovyan/work/Part_01_FineTuning_enhanced/data/processed/processed.jsonl")
    parser.add_argument("--config", type=str, default="/home/jovyan/work/Part_01_FineTuning_enhanced/configs/training/lora_4b_qwen3-4b_v1.yaml")
    parser.add_argument("--output_dir", type=str, default=os.getenv("OUTPUT_DIR", "./outputs"))
    parser.add_argument("--pilot_n", type=int, default=5)
    parser.add_argument("--no_full_train", action="store_true")
    parser.add_argument(
        "--force_hf",
        action="store_true",
        help="Skip Unsloth and run pure HF+PEFT (clean).",
    )
    parser.add_argument(
        "--_internal_restarted",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    loaded_env = try_load_dotenv()
    print("[ENV] Loaded .env" if loaded_env else "[ENV] No .env loaded (python-dotenv not installed or no .env present)")

    cfg = load_yaml(args.config)
    ensure_dir(args.output_dir)

    do_full_train = not args.no_full_train

    # 1) Prefer Unsloth for speed
    if not args.force_hf:
        ok = try_train_with_unsloth(
            model_name=args.model,
            data_path=args.data,
            output_dir=args.output_dir,
            cfg=cfg,
            pilot_n=args.pilot_n,
            do_full_train=do_full_train,
        )
        if ok:
            return

        # If Unsloth imported/ran and failed, the process is likely patched.
        # Clean fix: restart interpreter with --force_hf.
        if not args._internal_restarted:
            print("\n[RESTART] Unsloth failed. Restarting clean process for HF fallback (no Unsloth patches).")
            new_argv = [sys.executable] + sys.argv + ["--force_hf", "--_internal_restarted"]
            os.execv(sys.executable, new_argv)

    # 2) Clean HF+PEFT fallback
    train_with_hf_peft(
        model_name=args.model,
        data_path=args.data,
        output_dir=args.output_dir,
        cfg=cfg,
        pilot_n=args.pilot_n,
        do_full_train=do_full_train,
    )


if __name__ == "__main__":
    main()
