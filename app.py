"""Interactive dashboard.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

import config

st.set_page_config(page_title="LLM Quantization Benchmark", layout="wide")
st.title("How much do you lose when you shrink an LLM?")
st.caption("Qwen2.5-3B-Instruct at several quantization levels, "
           f"{config.N_PER_SUBJECT * len(config.SUBJECTS)} MMLU questions, run on a laptop CPU.")

summary_path = config.RESULTS_DIR / "summary.csv"
if not summary_path.exists():
    st.warning("No results yet. Run the benchmark, then `python src/analyze.py`.")
    st.stop()

summary = pd.read_csv(summary_path)
per_subject = pd.read_csv(config.RESULTS_DIR / "per_subject.csv", index_col="subject")
flips_path = config.RESULTS_DIR / "flips.csv"
flips = pd.read_csv(flips_path) if flips_path.stat().st_size > 5 else pd.DataFrame()

ref = summary.iloc[0]
cols = st.columns(len(summary))
for col, (_, r) in zip(cols, summary.iterrows()):
    delta = None if r["level"] == ref["level"] else f"{(r['accuracy'] - ref['accuracy']) * 100:+.1f} pts"
    col.metric(r["level"], f"{r['accuracy']:.1%}", delta)
    if "gen_tokens_per_s" in r and pd.notna(r.get("gen_tokens_per_s")):
        col.caption(f"{r['gen_tokens_per_s']:.1f} tokens/s Â· {r.get('file_size_gb', float('nan')):.2f} GB")

left, right = st.columns(2)
with left:
    st.subheader("Accuracy by level")
    st.bar_chart(summary.set_index("level")["accuracy"])
with right:
    if "gen_tokens_per_s" in summary:
        st.subheader("Speed vs accuracy")
        st.scatter_chart(summary, x="gen_tokens_per_s", y="accuracy", color="level")

st.subheader("Accuracy by subject")
st.bar_chart(per_subject, stack=False)

st.subheader(f"Answers that changed compared with {ref['level']}")
st.write("Overall accuracy can hide this: a compressed model may score almost the same "
         "while getting *different* questions wrong.")
st.dataframe(summary.set_index("level")[["broken_vs_ref", "fixed_vs_ref", "changed_vs_ref"]]
             .iloc[1:].rename(columns={"broken_vs_ref": "right â†’ wrong",
                                       "fixed_vs_ref": "wrong â†’ right",
                                       "changed_vs_ref": "total changed"}))

if not flips.empty:
    level = st.selectbox("Show changed questions for", flips["level"].unique())
    subject = st.selectbox("Subject", ["all"] + sorted(flips["subject"].unique()))
    view = flips[flips["level"] == level]
    if subject != "all":
        view = view[view["subject"] == subject]
    st.dataframe(view[["direction", "subject", "question", "answer", "ref_said", "level_said"]],
                 width="stretch", hide_index=True)

if summary["conf_when_right"].notna().any():
    st.subheader("Is the model still confident when it is wrong?")
    st.dataframe(summary.set_index("level")[["conf_when_right", "conf_when_wrong"]].round(3))

st.subheader("Full summary")
st.dataframe(summary.round(3), width="stretch", hide_index=True)
