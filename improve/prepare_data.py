#!/usr/bin/env python3
"""
prepare_data.py - Download and cache the ARC-Challenge dataset locally.

Saves train (for few-shots) and test (for evaluation) splits to improve/data/.

Usage:
  python improve/prepare_data.py
"""

import json
from pathlib import Path

DATA_DIR = Path("improve/data")


def download_arc():
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Run: pip install datasets")

    print("Downloading ARC-Challenge from HuggingFace...")
    ds = load_dataset("ai2_arc", "ARC-Challenge")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "validation", "test"):
        if split not in ds:
            continue
        records = []
        for item in ds[split]:
            # Normalize to a consistent schema
            choices = item["choices"]["text"]
            labels  = item["choices"]["label"]   # e.g. ["A","B","C","D"]
            # answerKey is a letter like "A"; map to index
            answer_letter = item["answerKey"]
            if answer_letter in labels:
                answer_idx = labels.index(answer_letter)
            else:
                # Occasionally answerKey is a digit string
                answer_idx = int(answer_letter) - 1

            records.append({
                "id":       item["id"],
                "question": item["question"],
                "choices":  choices,
                "labels":   labels,
                "answer_idx": answer_idx,
                "answer_letter": answer_letter,
            })

        out = DATA_DIR / f"{split}.json"
        with open(out, "w") as f:
            json.dump(records, f, indent=2)
        print(f"  Saved {len(records):>4} examples → {out}")

    print("Done.")


if __name__ == "__main__":
    download_arc()
