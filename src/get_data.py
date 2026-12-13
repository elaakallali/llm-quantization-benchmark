"""Download MMLU test questions and keep a fixed random sample per subject.

Uses only the Python standard library. Output: data/questions.csv
"""
import csv
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

API = "https://datasets-server.huggingface.co/rows"
PAGE = 100


def fetch_subject(subject):
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode({
            "dataset": "cais/mmlu", "config": subject, "split": "test",
            "offset": offset, "length": PAGE,
        })
        with urllib.request.urlopen(f"{API}?{query}", timeout=60) as resp:
            page = json.load(resp)
        batch = [r["row"] for r in page.get("rows", [])]
        rows.extend(batch)
        if len(batch) < PAGE:
            return rows
        offset += PAGE
        time.sleep(0.5)  # be polite to the API


def main():
    config.DATA_DIR.mkdir(exist_ok=True)
    rng = random.Random(config.SEED)
    out = []
    for subject in config.SUBJECTS:
        rows = fetch_subject(subject)
        sample = rng.sample(rows, min(config.N_PER_SUBJECT, len(rows)))
        for i, r in enumerate(sample):
            out.append({
                "id": f"{subject}-{i:03d}",
                "subject": subject,
                "question": r["question"],
                "A": r["choices"][0], "B": r["choices"][1],
                "C": r["choices"][2], "D": r["choices"][3],
                "answer": "ABCD"[int(r["answer"])],
            })
        print(f"{subject}: {len(rows)} available, kept {len(sample)}")

    path = config.DATA_DIR / "questions.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)
    print(f"Saved {len(out)} questions to {path}")


if __name__ == "__main__":
    main()
