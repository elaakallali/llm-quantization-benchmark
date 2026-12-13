"""Settings shared by every script. Change things here, not in the scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Windows refuses paths over 260 characters unless they start with \\?\.
# Adding the prefix lets the project live in a deeply nested folder.
if os.name == "nt" and not str(ROOT).startswith("\\\\?\\"):
    ROOT = Path("\\\\?\\" + str(ROOT))
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

OLLAMA_URL = "http://localhost:11434"

# Same model, different compression levels. The first one is the reference
# (closest to the original model); every other level is compared against it.
MODELS = [
    "qwen2.5:3b-instruct-q8_0",    # ~8 bits per weight (reference)
    "qwen2.5:3b-instruct-q4_K_M",  # ~4-5 bits, the usual default
    "qwen2.5:3b-instruct-q2_K",    # ~2-3 bits, very aggressive
    # q3_K_M left out to save download time on a slow connection
]

# MMLU subjects: a mix of science, computing, social science and maths.
SUBJECTS = [
    "high_school_biology",
    "high_school_computer_science",
    "high_school_macroeconomics",
    "high_school_mathematics",
]
N_PER_SUBJECT = 50
SEED = 42

# Speed test: one fixed prompt, generated several times per model.
SPEED_PROMPT = "Explain in about 150 words how a neural network learns from data."
SPEED_TOKENS = 128
SPEED_REPEATS = 3
