"""Project-wide settings in one place, so every script uses the same windows and paths."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _p in (DATA, RAW, MODELS, REPORTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Linked PRs are collected if they were *created* in this window.
PR_WINDOW_START = "2023-01-01"
PR_WINDOW_END = "2026-10-31"

# Repo-level statistics look back this many days before the prediction time.
# The PR listing therefore starts one lookback before the PR window.
REPO_STATS_LOOKBACK_DAYS = 365
LISTING_START = "2022-01-01"

# Languages we target (the brief asks for mostly Python and JavaScript; TypeScript is JS with types).
TARGET_LANGUAGES = ["Python", "JavaScript", "TypeScript"]

RANDOM_STATE = 42
