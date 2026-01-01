# Data layout

Default format is JSONL with instruction-style records:
```json
{"instruction": "Plan a 20-minute HIIT session", "input": "User can train 3x/week; has dumbbells", "output": "Here is a 20-minute HIIT workout..."}
```

- `instruction`: what the model should respond to (coach prompt).
- `input`: optional context (user profile, constraints, injuries). Leave empty string if not used.
- `output`: desired response (warmups, sets, cues, safety notes).

Files:
- `data/train.jsonl` – training split.
- `data/eval.jsonl` – held-out eval split (same schema).

Pipeline:
- Raw pulls land in `data/raw/` via `scripts/scrape_data.py` (Hugging Face + optional Kaggle).
- Formatting/unification to schema is done by `scripts/format_data.py` writing `data/formatted/formatted.jsonl`.
- Normalization, filtering, and dedup are run by `scripts/normalize_filter.py` writing `data/processed/train.jsonl`.

Sources targeted:
- onurSakar/GYM-Exercise
- PandurangMopgar/fitness_data
- chibbss/fitness-chat-prompt-completion-dataset
- Kolibri753/generate-workouts
- kaggle: niharika41298/gym-exercise-data (requires `KAGGLE_USERNAME` and `KAGGLE_KEY`)

Typical usage:
```bash
python scripts/scrape_data.py          # downloads raw
python scripts/format_data.py          # builds unified instruction schema
python scripts/normalize_filter.py     # cleans + dedups -> data/processed/train.jsonl
python generate_gpt4o_mini_data.py     # generate some more data
python normalized_generated_data       # add the generated data to the json
```

Tips:
- Keep entries concise but include safety checks and progression guidance.
- Balance examples across goals (strength, fat loss, mobility) and equipment constraints.
- Add refusal patterns for unsafe requests.
