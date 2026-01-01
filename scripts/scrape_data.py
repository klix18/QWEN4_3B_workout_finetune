#!/usr/bin/env python
"""
Download raw workout datasets into data/raw/.
- Hugging Face: onurSakar/GYM-Exercise, PandurangMopgar/fitness_data,
  chibbss/fitness-chat-prompt-completion-dataset, Kolibri753/generate-workouts
- Kaggle: niharika41298/gym-exercise-data (requires KAGGLE_USERNAME/KAGGLE_KEY)
"""
import argparse
import shutil
from pathlib import Path

from datasets import load_dataset


RAW_DIR = Path("data/raw")


def save_split(ds, name: str) -> None:
    path = RAW_DIR / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_json(path)
    print(f"Saved {len(ds)} rows to {path}")


def fetch_hf() -> None:
    # Each entry: (dataset_id, split, output_name)
    sources = [
        ("onurSakar/GYM-Exercise", "train", "gym_exercise_hf"),
        ("PandurangMopgar/fitness_data", "train", "fitness_data_hf"),
        ("chibbss/fitness-chat-prompt-completion-dataset", "train", "fitness_chat_hf"),
        ("Kolibri753/generate-workouts", "train", "generate_workouts_hf"),
    ]
    for ds_id, split, name in sources:
        print(f"Downloading {ds_id}:{split}")
        ds = load_dataset(ds_id, split=split)
        save_split(ds, name)


def fetch_kaggle() -> None:
    try:
        from kaggle import api
    except ImportError:
        print("kaggle package not installed; skip Kaggle download.")
        return

    dataset = "niharika41298/gym-exercise-data"
    out_dir = RAW_DIR / "kaggle_gym_exercise"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Kaggle dataset {dataset}")
    api.dataset_download_files(dataset, path=out_dir, unzip=True, quiet=False)
    # Normalize filename to jsonl for downstream formatting
    csv_files = list(out_dir.glob("*.csv"))
    if csv_files:
        target = out_dir / "gym_exercise_kaggle.csv"
        shutil.move(csv_files[0], target)
        print(f"Saved Kaggle CSV to {target}")
    else:
        print(f"No CSV found in {out_dir}; please check the download output.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-kaggle", action="store_true", help="Skip Kaggle download even if credentials exist.")
    args = parser.parse_args()

    fetch_hf()
    if not args.skip_kaggle:
        fetch_kaggle()


if __name__ == "__main__":
    main()
