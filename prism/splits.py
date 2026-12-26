"""Time-based train / validation / test split (one place, so every script uses the same dates).

Rule: a row's time is the moment its PR was opened (the prediction time).
  train       : PR opened before TRAIN_END
  validation  : TRAIN_END <= opened < VAL_END     (used to choose models and hyper-parameters)
  test        : opened >= VAL_END                 (touched once, at the very end)
An issue may have several PR attempts. If an issue already appeared in an earlier split, its later
rows are dropped, so the test set never contains an issue the model has seen.

PRs opened after DATASET_END are dropped entirely: at collection time (late Nov 2026) they had too
little time to be merged or rejected, and keeping only the quickly-decided ones would bias the test
set (right-censoring).
"""
import pandas as pd

TRAIN_END = "2025-07-01"
VAL_END = "2026-01-01"
DATASET_END = "2026-07-31"


def assign_split(df):
    t = pd.to_datetime(df["pr_created"], utc=True)
    split = pd.Series("train", index=df.index)
    split[t >= pd.Timestamp(TRAIN_END, tz="UTC")] = "val"
    split[t >= pd.Timestamp(VAL_END, tz="UTC")] = "test"
    key = df["repo"] + "#" + df["issue_number"].astype(str)
    order = {"train": 0, "val": 1, "test": 2}
    first_split = split.map(order).groupby(key).transform("min")
    split[(split.map(order) > first_split)] = "drop"
    return split
