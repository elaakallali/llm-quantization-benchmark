"""Turn the raw answers into summary tables and charts.

Usage:  python src/analyze.py
Output: results/summary.csv, per_subject.csv, flips.csv, results.md
        figures/*.png
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from run_benchmark import safe_name  # noqa: E402


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion (Wilson score)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def short(model):
    return model.split("-")[-1]  # "qwen2.5:3b-instruct-q4_K_M" -> "q4_K_M"


def load():
    raws, speeds = [], []
    for model in config.MODELS:
        raw = config.RESULTS_DIR / f"raw_{safe_name(model)}.csv"
        speed = config.RESULTS_DIR / f"speed_{safe_name(model)}.csv"
        if raw.exists():
            raws.append(pd.read_csv(raw))
        if speed.exists():
            speeds.append(pd.read_csv(speed))
    if not raws:
        sys.exit("No results yet. Run src/run_benchmark.py first.")
    raw = pd.concat(raws, ignore_index=True)
    speed = pd.concat(speeds, ignore_index=True) if speeds else pd.DataFrame()
    return raw, speed


def main():
    config.FIGURES_DIR.mkdir(exist_ok=True)
    raw, speed = load()
    models = [m for m in config.MODELS if m in set(raw["model"])]
    ref = models[0]
    questions = pd.read_csv(config.DATA_DIR / "questions.csv")

    wide = raw.pivot(index="id", columns="model", values="correct")
    common = wide.dropna().index  # questions answered by every model
    wide = wide.loc[common]

    rows = []
    for m in models:
        sub = raw[(raw["model"] == m) & raw["id"].isin(common)]
        k, n = int(sub["correct"].sum()), len(sub)
        lo, hi = wilson(k, n)
        broken = int(((wide[ref] == 1) & (wide[m] == 0)).sum())
        fixed = int(((wide[ref] == 0) & (wide[m] == 1)).sum())
        conf = pd.to_numeric(sub["confidence"], errors="coerce")
        row = {
            "level": short(m), "model": m, "n": n,
            "accuracy": k / n, "ci_low": lo, "ci_high": hi,
            "unparsed_answers": int((sub["predicted"].isna()).sum()),
            "broken_vs_ref": broken, "fixed_vs_ref": fixed,
            "changed_vs_ref": broken + fixed,
            "mean_latency_s": sub["latency_s"].mean(),
            "conf_when_right": conf[sub["correct"] == 1].mean(),
            "conf_when_wrong": conf[sub["correct"] == 0].mean(),
        }
        if not speed.empty and m in set(speed["model"]):
            s = speed[speed["model"] == m]
            row["gen_tokens_per_s"] = s["gen_tokens_per_s"].mean()
            row["file_size_gb"] = s["file_size_gb"].iloc[0]
            row["ram_gb"] = s["ram_gb"].iloc[0]
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["accuracy_kept_pct"] = 100 * summary["accuracy"] / summary["accuracy"].iloc[0]
    summary.to_csv(config.RESULTS_DIR / "summary.csv", index=False)

    per_subject = (raw[raw["id"].isin(common)]
                   .groupby(["subject", "model"])["correct"].mean()
                   .unstack("model")[models])
    per_subject.columns = [short(m) for m in models]
    per_subject.to_csv(config.RESULTS_DIR / "per_subject.csv")

    flips = []
    for m in models[1:]:
        changed = wide.index[wide[ref] != wide[m]]
        for qid in changed:
            q = questions.set_index("id").loc[qid]
            pred_ref = raw[(raw["model"] == ref) & (raw["id"] == qid)]["predicted"].iloc[0]
            pred_m = raw[(raw["model"] == m) & (raw["id"] == qid)]["predicted"].iloc[0]
            flips.append({
                "level": short(m), "id": qid, "subject": q["subject"],
                "direction": "broken" if wide.loc[qid, ref] == 1 else "fixed",
                "question": q["question"], "answer": q["answer"],
                "ref_said": pred_ref, "level_said": pred_m,
            })
    pd.DataFrame(flips).to_csv(config.RESULTS_DIR / "flips.csv", index=False)

    # Markdown table to paste into the README
    cols = ["level", "accuracy", "accuracy_kept_pct", "broken_vs_ref", "fixed_vs_ref"]
    cols += [c for c in ["gen_tokens_per_s", "file_size_gb", "ram_gb"] if c in summary]
    md = summary[cols].copy()
    md["accuracy"] = [f"{a:.1%} ({lo:.0%}-{hi:.0%})" for a, lo, hi
                      in zip(summary["accuracy"], summary["ci_low"], summary["ci_high"])]
    md["accuracy_kept_pct"] = md["accuracy_kept_pct"].round(1)
    (config.RESULTS_DIR / "results.md").write_text(md.to_markdown(index=False), encoding="utf-8")

    # Figure 1: accuracy with 95% CI per level
    fig, ax = plt.subplots(figsize=(6, 4))
    err = [summary["accuracy"] - summary["ci_low"], summary["ci_high"] - summary["accuracy"]]
    ax.bar(summary["level"], summary["accuracy"], yerr=err, capsize=4, color="#4C72B0")
    ax.set_ylabel("Accuracy"), ax.set_ylim(0, 1)
    ax.set_title("Accuracy by quantization level (95% CI)")
    fig.tight_layout(), fig.savefig(config.FIGURES_DIR / "accuracy.png", dpi=150)

    # Figure 2: accuracy vs speed trade-off
    if "gen_tokens_per_s" in summary:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(summary["gen_tokens_per_s"], summary["accuracy"], s=60)
        for _, r in summary.iterrows():
            ax.annotate(r["level"], (r["gen_tokens_per_s"], r["accuracy"]),
                        textcoords="offset points", xytext=(6, 4))
        ax.set_xlabel("Generation speed (tokens/s, CPU)"), ax.set_ylabel("Accuracy")
        ax.set_title("Speed vs accuracy")
        fig.tight_layout(), fig.savefig(config.FIGURES_DIR / "speed_vs_accuracy.png", dpi=150)

    # Figure 3: per-subject accuracy
    ax = per_subject.plot(kind="bar", figsize=(8, 4), rot=15)
    ax.set_ylabel("Accuracy"), ax.set_ylim(0, 1), ax.set_title("Accuracy by subject")
    ax.figure.tight_layout(), ax.figure.savefig(config.FIGURES_DIR / "per_subject.png", dpi=150)

    # Figure 4: flips vs the reference
    fl = summary.iloc[1:]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(fl["level"], fl["broken_vs_ref"], label="right -> wrong", color="#C44E52")
    ax.bar(fl["level"], fl["fixed_vs_ref"], bottom=fl["broken_vs_ref"],
           label="wrong -> right", color="#55A868")
    ax.set_ylabel("Questions"), ax.set_title(f"Answers that changed vs {short(ref)}")
    ax.legend()
    fig.tight_layout(), fig.savefig(config.FIGURES_DIR / "flips.png", dpi=150)

    print(summary[cols].round(3).to_string(index=False))
    print(f"\nTables in {config.RESULTS_DIR}, charts in {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
