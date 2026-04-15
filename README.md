# Qwen3-4B Workout Coach — SFT + DPO Fine-Tuning

End-to-end fine-tuning of **Qwen3-4B** as a personalized workout coach. The project covers the full LLM post-training lifecycle: data collection → SFT via QLoRA → synthetic preference-pair generation → DPO alignment → multi-model Elo evaluation.

## Motivation

General-purpose LLMs give generic fitness advice. This project adapts a small (4B-parameter) model to produce structured, safe, and personalized workout plans — including warm-ups, sets/reps, cues, progression, and injury-aware modifications — using domain-specific fine-tuning and preference alignment.

## Pipeline

```
Data Collection (HF + Kaggle + GPT-4o-mini synthetic)
        ↓
   Data Cleaning & ChatML Formatting
        ↓
   QLoRA SFT on Qwen3-4B (Unsloth)
        ↓
   Preference Data Generation (500+ pairs)
        ↓
   DPO Alignment (4 rounds of hyperparameter iteration)
        ↓
   Evaluation — Pairwise judging + Elo ranking (GPT-4o-mini judge)
```

## Key Results

| Model Variant | Description | Outcome |
|---|---|---|
| `qwen3-4b-workout-lora-sft` | SFT-only baseline | Functional but underperforms base on some prompts |
| `qwen3_4b_workout_lora_dpo_small` | DPO on ~20 pairs | Insufficient signal |
| `qwen3_4b_workout_lora_dpo_main` | DPO on 500+ pairs | Best overall quality; some overfitting observed |
| `qwen3_4b_workout_lora_dpo_second` | Reduced hyperparams to curb overfitting | Under-trained |
| `qwen3_4b_workout_lora_dpo_third` | Slightly increased hyperparams | Similar to second |

Elo evaluations (`evals/elo_base_sft_main_second.json`) across 50 questions indicate **dpo_second** performs best when balancing quality and generalization.

## Technical Details

- **Base model:** Qwen3-4B (4-bit via Unsloth)
- **SFT method:** QLoRA — LoRA r=16, alpha=16, targeting `q/k/v/o/gate/up/down_proj`
- **DPO:** TRL `DPOTrainer` with frozen reference model
- **Data sources:** HuggingFace datasets (GYM-Exercise, fitness-chat, generate-workouts), Kaggle (gym-exercise-data), GPT-4o-mini synthetic generation
- **Evaluation:** Pairwise A/B judging with GPT-4o-mini (temperature=0, deterministic flipping to reduce position bias), Elo rating system across 4 model variants

## Repository Structure

```
├── configs/training/       # LoRA and training YAML configs
├── data/                   # Data pipeline docs (raw data not tracked)
├── scripts/
│   ├── scrape_data.py      # Pull from HuggingFace + Kaggle
│   ├── format_data.py      # Unify to instruction/input/output schema
│   ├── normalize_data.py   # Dedup, filter, clean
│   └── cleanse_alignment_data.py
├── src/
│   ├── train_qwen3_4b_workout_qlora.py          # SFT training
│   ├── alignment_preference_data_generation*.py  # Preference pair synthesis
│   ├── alignment_train_qwen3_4b_workout_dpo*.py  # DPO training (4 variants)
│   ├── base_dpo-main_sft_eval.py                 # Pairwise evaluation
│   ├── dpo-second_base_eval.py
│   └── elo_base_sft_main_second*.py              # Elo tournament evaluation
├── evals/                  # All eval results (JSON) + analysis notebooks
├── requirements.txt
└── README.md
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Build dataset
python scripts/scrape_data.py
python scripts/format_data.py
python scripts/normalize_data.py

# 2. SFT
python src/train_qwen3_4b_workout_qlora.py

# 3. Generate preference pairs + DPO
python src/alignment_preference_data_generation_main.py
python src/alignment_train_qwen3_4b_workout_dpo_main.py

# 4. Evaluate
python src/elo_base_sft_main_second-50qs.py
```

## Lessons Learned

- **More DPO data helps, but overfitting is real.** The 500-pair run (dpo_main) had the best raw quality but showed memorization artifacts. Reducing hyperparameters too aggressively (dpo_second) under-trained.
- **Elo > pairwise win-rate.** A/B comparisons between two models can be misleading; the Elo tournament across all variants gave a clearer picture of relative strength.
- **Synthetic preference data works** when the base model is competent enough to generate meaningfully different responses. At 4B parameters, the variance was sometimes too low for clean chosen/rejected separation.

## HuggingFace Models

- [`klix18/qwen3-4b-workout-lora-sft`](https://huggingface.co/klix18/qwen3-4b-workout-lora-sft)
- [`klix18/qwen3_4b_workout_lora_dpo_main`](https://huggingface.co/klix18/qwen3_4b_workout_lora_dpo_main)
- [`klix18/qwen3_4b_workout_lora_dpo_second`](https://huggingface.co/klix18/qwen3_4b_workout_lora_dpo_second)

## Author

Kevin Li
