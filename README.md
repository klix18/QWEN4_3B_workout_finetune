# Workout Coach Fine-Tuning

## klix18/qwen3-4b-workout-lora-sft.
### just the SFT model, performance is not as good as base
## klix18/qwen3_4b_workout_lora_dpo_small
### dpo on like 20 preference pairs, did not do eval
## klix18/qwen3_4b_workout_lora_dpo_main
### dpo on like 500+ preference pairs, has the best performance but has overfitting issues
## qwen3_4b_workout_lora_dpo_second
### reducing hyperparameters in attempt to reduce overfitting, but ended up under training
## qwen3_4b_workout_lora_dpo_third
### slightely upped the hyperparamters, but very similar results to second

evals 
/home/jovyan/work/Part_01_FineTuning_enhanced/evals/3_dpo_evals.json
/home/jovyan/work/Part_01_FineTuning_enhanced/evals/base_dpo-second_evals.json
indicate that second performs best

Finetune a 4–8B parameter language model on workout coaching data. This skeleton keeps paths and scripts organized for data prep, LoRA/QLoRA training, and later serving.

## Layout
- `configs/` – training configs (LoRA hyperparameters, data/model paths).
- `data/` – raw and processed datasets (not tracked in git).
- `scripts/` – utilities for data prep and launching training.
- `src/` – training code.
- `experiments/` – run outputs, checkpoints, metrics.
- `logs/` – trainer logs.

## Quickstart
1) Create and activate a virtualenv, then install deps:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2) Build data via the pipeline in `data/README.md`:
   ```bash
   python scripts/scrape_data.py
   python scripts/format_data.py
   python scripts/normalize_filter.py
   # optional: copy data/processed/train.jsonl to data/train.jsonl for experiments
   ```
3) Pull or place a 4–8B instruction-tuned base model in `models/base_model` or set `model.base_model` to a Hugging Face ID (e.g., `mistralai/Mistral-7B-Instruct-v0.2`). For offline runs, download weights separately and point the path locally.
4) Update `configs/training/lora_4b.yaml` as needed (GPU count, sequence length, batch size).
5) Launch training:
   ```bash
   python src/train.py --config configs/training/lora_4b.yaml
   ```
6) Artifacts land in `experiments/<run_name>` with adapter weights in `adapter/`.

## Notes
- Default flow uses QLoRA (8-bit) for 4–8B models to save memory. Disable `model.use_qlora` if full fine-tuning is desired.
- Keep evaluation splits small for quick iterations; expand once stable.
- For distributed runs, wrap the launch with `accelerate launch src/train.py ...` and mirror keys from the YAML.
