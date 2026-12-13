# How much do you lose when you shrink an LLM?

A small benchmark of **quantization**: the same model (Qwen2.5-3B-Instruct) at three
compression levels (about 8, 4 and 2 bits per weight), run entirely on a laptop CPU with
[Ollama](https://ollama.com).

For each level I measure:

- **Accuracy** on 200 MMLU multiple-choice questions (4 subjects × 50), with 95% confidence intervals
- **Speed** (tokens per second), **file size** and **RAM use**
- **Flips**: questions the 8-bit reference got right that a compressed level gets wrong,
  and the reverse. Overall accuracy can hide these: two models can score almost the same
  while getting *different* questions wrong.
- **Confidence** of the chosen answer, from Ollama's log-probabilities

## Results

| Level | Accuracy (95% CI) | Accuracy kept | Right → wrong | Wrong → right | Tokens/s | Size (GB) | RAM (GB) |
|---|---|---|---|---|---|---|---|
| q8_0 (reference) | 59.0% (52–66%) | 100% | – | – | 5.1 | 3.29 | 3.52 |
| q4_K_M | 57.5% (51–64%) | 97% | 13 | 10 | 8.1 | 1.93 | 2.17 |
| q2_K | 0.0% (0–2%) | 0% | 118 | 0 | 12.2 | 1.27 | 1.51 |

Accuracy by subject:

| Subject | q8_0 | q4_K_M | q2_K |
|---|---|---|---|
| Biology | 66% | 66% | 0% |
| Computer science | 66% | 66% | 0% |
| Macroeconomics | 62% | 60% | 0% |
| Mathematics | 42% | 38% | 0% |

![Accuracy](figures/accuracy.png)
![Speed vs accuracy](figures/speed_vs_accuracy.png)
![Flips](figures/flips.png)
![Per subject](figures/per_subject.png)

**Takeaways**

- **4-bit is a good trade.** It keeps 97% of the 8-bit accuracy while being 41% smaller and
  58% faster. The 1.5-point drop is well within the confidence intervals.
- **But the model's answers do change.** 23 of the 200 answers changed between 8-bit and 4-bit
  (13 right → wrong, 10 wrong → right). Overall accuracy almost cancels these out, so it
  understates how much compression changes the model's behaviour.
- **2-bit is unusable.** It is 2.4× faster and 61% smaller than 8-bit, but it did not give a
  single valid answer. Its replies were blank lines or digit strings such as `43333333`, and
  simple prompts fail the same way (asked for the capital of France, it answers `4333333…`).
  The other levels, run with the same code, answered every question with a clean letter,
  so the problem is the 2-bit model, not the test.
- **Confidence does not warn you about mistakes.** At 4-bit the average probability on the chosen
  answer was 0.98 when right and still 0.92 when wrong (8-bit: 0.96 vs 0.93).
- **Mathematics is the weakest subject** at every working level (42% at 8-bit, 38% at 4-bit,
  against a 25% guessing baseline).

## Method

- **Model:** `qwen2.5:3b-instruct` at `q8_0`, `q4_K_M` and `q2_K` (GGUF, via Ollama 0.40.21).
  A 3-bit level (`q3_K_M`) was left out to keep downloads manageable on a slow connection.
  `q8_0` is used as the reference because it is close to the original model and fits in RAM.
- **Questions:** MMLU test split, 50 random questions (seed 42) from each of
  high-school biology, computer science, macroeconomics and mathematics.
- **Prompting:** zero-shot, temperature 0, the model is asked to reply with a single letter.
  Answers that contain no A–D letter count as wrong (reported as `unparsed_answers`).
- **Speed:** a fixed 128-token generation, repeated 3 times per level.
- **Confidence intervals:** Wilson score intervals for accuracy.

## Limitations

- One small model, 200 questions and multiple-choice only: differences of a few points are
  within the confidence intervals.
- `q8_0` is itself slightly compressed; a full-precision reference was too large for this machine.
- The 2-bit collapse was seen with one runtime (Ollama 0.40.21 on CPU). Whether another
  runtime would do better was not tested.
- Speed numbers are for one laptop CPU (Intel i5-8265U, 16 GB RAM) and will differ elsewhere.

## How to run

Requires Python 3.11 and Ollama.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\run_all.ps1                 # downloads questions, runs each level (add -Remove to delete models after)
streamlit run app.py          # interactive dashboard
```

Quick test on 10 questions with one model:

```powershell
python src\get_data.py
ollama pull qwen2.5:3b-instruct-q4_K_M
python src\run_benchmark.py --model qwen2.5:3b-instruct-q4_K_M --limit 10
```

## Project structure

```
config.py              models, subjects, sample size, seed
src/get_data.py        downloads and samples the MMLU questions
src/run_benchmark.py   asks one model every question + speed test (resumable)
src/analyze.py         summary tables, flips, charts
app.py                 Streamlit dashboard
run_all.ps1            runs everything, one model at a time
```
