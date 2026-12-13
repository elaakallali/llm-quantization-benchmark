"""Ask one Ollama model every question, then run a short speed test.

Usage:  python src/run_benchmark.py --model qwen2.5:3b-instruct-q4_K_M
Output: results/raw_<model>.csv and results/speed_<model>.csv
The run can be stopped and restarted: answered questions are skipped.
Uses only the Python standard library.
"""
import argparse
import csv
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SYSTEM = ("You are taking a multiple-choice exam. Reply with only the letter "
          "(A, B, C or D) of the correct answer. Do not explain.")
LETTER_TOKEN = re.compile(r"^\s*\(?([ABCDabcd])[\s.):]*$")  # "B", " B", "B.", "(B)"
FIELDS = ["id", "subject", "model", "answer", "predicted", "correct",
          "confidence", "raw_output", "prompt_tokens", "latency_s"]


def safe_name(model):
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def ollama(path, payload=None, timeout=600):
    url = config.OLLAMA_URL + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def build_prompt(q):
    return (f"{q['question']}\n\nA. {q['A']}\nB. {q['B']}\nC. {q['C']}\n"
            f"D. {q['D']}\n\nAnswer:")


def letter_confidence(logprobs, predicted):
    """Probability of the chosen letter, renormalised over A-D.

    Returns '' if this Ollama version gives no log-probabilities."""
    if not logprobs or not predicted:
        return ""

    def as_letter(token):
        m = LETTER_TOKEN.match(token or "")
        return m.group(1).upper() if m else ""

    for tok in logprobs:
        if as_letter(tok.get("token")):
            probs = {}
            for alt in tok.get("top_logprobs") or [tok]:
                letter = as_letter(alt.get("token"))
                if letter and letter not in probs:
                    probs[letter] = math.exp(alt["logprob"])
            total = sum(probs.values())
            if predicted in probs and total > 0:
                return round(probs[predicted] / total, 4)
            return ""
    return ""


def ask(model, q):
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": build_prompt(q)}],
        "stream": False,
        "options": {"temperature": 0, "seed": config.SEED, "num_predict": 8},
        "logprobs": True,
        "top_logprobs": 5,
    }
    start = time.perf_counter()
    resp = ollama("/api/chat", payload)
    latency = time.perf_counter() - start
    text = resp.get("message", {}).get("content", "")
    match = re.search(r"\b([ABCD])\b", text.upper())
    predicted = match.group(1) if match else ""
    return {
        "predicted": predicted,
        "correct": int(predicted == q["answer"]),
        "confidence": letter_confidence(resp.get("logprobs"), predicted),
        "raw_output": text.strip().replace("\n", " ")[:200],
        "prompt_tokens": resp.get("prompt_eval_count", ""),
        "latency_s": round(latency, 3),
    }


def speed_test(model):
    rows = []
    for i in range(config.SPEED_REPEATS):
        resp = ollama("/api/generate", {
            "model": model, "prompt": config.SPEED_PROMPT, "stream": False,
            "options": {"temperature": 0, "seed": config.SEED,
                        "num_predict": config.SPEED_TOKENS},
        })
        gen_s = resp.get("eval_duration", 0) / 1e9
        prompt_s = resp.get("prompt_eval_duration", 0) / 1e9
        rows.append({
            "model": model, "repeat": i,
            "gen_tokens": resp.get("eval_count", 0),
            "gen_tokens_per_s": round(resp.get("eval_count", 0) / gen_s, 2) if gen_s else "",
            "prompt_tokens_per_s": round(resp.get("prompt_eval_count", 0) / prompt_s, 2) if prompt_s else "",
            "load_s": round(resp.get("load_duration", 0) / 1e9, 2),
        })
        print(f"  speed run {i + 1}: {rows[-1]['gen_tokens_per_s']} tokens/s")
    return rows


def model_info(model):
    size_gb, ram_gb = "", ""
    for m in ollama("/api/tags").get("models", []):
        if m.get("name") == model or m.get("model") == model:
            size_gb = round(m.get("size", 0) / 1e9, 2)
    for m in ollama("/api/ps").get("models", []):
        if m.get("name") == model or m.get("model") == model:
            ram_gb = round(m.get("size", 0) / 1e9, 2)
    return size_gb, ram_gb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=0,
                        help="only ask the first N questions (for a quick test)")
    args = parser.parse_args()

    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.DATA_DIR / "questions.csv", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))
    if args.limit:
        questions = questions[:args.limit]

    raw_path = config.RESULTS_DIR / f"raw_{safe_name(args.model)}.csv"
    done = set()
    if raw_path.exists():
        with open(raw_path, encoding="utf-8") as f:
            done = {r["id"] for r in csv.DictReader(f)}
    todo = [q for q in questions if q["id"] not in done]
    print(f"{args.model}: {len(done)} already done, {len(todo)} to go")

    new_file = not raw_path.exists()
    with open(raw_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, q in enumerate(todo, 1):
            result = ask(args.model, q)
            writer.writerow({"id": q["id"], "subject": q["subject"],
                             "model": args.model, "answer": q["answer"], **result})
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} answered")

    print("Running speed test...")
    speed = speed_test(args.model)
    size_gb, ram_gb = model_info(args.model)
    for row in speed:
        row["file_size_gb"], row["ram_gb"] = size_gb, ram_gb
    speed_path = config.RESULTS_DIR / f"speed_{safe_name(args.model)}.csv"
    with open(speed_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(speed[0].keys()))
        writer.writeheader()
        writer.writerows(speed)
    print(f"Done. Results in {raw_path.name} and {speed_path.name}")


if __name__ == "__main__":
    main()
