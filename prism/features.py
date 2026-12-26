"""Features shared by training scripts and by the live backend.

`add_engineered(df)` turns raw columns into model inputs. It is a pure function of each row, so
the backend can call it on a live issue and get exactly the features the model was trained on.

Feature groups (used for the ablations "with / without text", "with / without repo context"):
  TEXT    issue title + body                               -> TF-IDF (optionally reduced by SVD)
  ISSUE   label flags, age, comments, code/traceback, ...  -> numbers
  REPO    repo statistics as of the prediction time        -> numbers (+ language one-hot)
  AUTHOR  is the PR author a maintainer / returning contributor
"""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .repo_stats import STAT_COLUMNS

TRACEBACK_RX = re.compile(r"traceback \(most recent call last\)|\w+error:|\w+exception\b|\bat \w+ \(|stack trace", re.I)

ISSUE_COLS = ["label_gfi", "label_help_wanted", "label_bug", "label_feature", "label_docs", "n_labels",
              "log_issue_age_days", "log_issue_comments_before", "issue_assigned_before", "issue_other_prs_before",
              "self_issue", "issue_author_insider", "log_body_len", "log_title_len", "n_code_blocks", "has_traceback",
              "n_file_mentions"]
REPO_COLS = ["log_repo_n_prs_year", "repo_outsider_merge_rate", "repo_merge_rate", "log_repo_median_days_to_merge",
             "log_repo_median_hours_first_response", "repo_no_response_rate", "repo_stale_open_rate",
             "repo_outsider_share", "log_repo_n_outsider_decided", "log_repo_median_pr_lines", "repo_history_missing"]
REPO_CAT_COLS = ["repo_language"]
AUTHOR_COLS = ["author_insider", "log_author_prior_prs_in_repo", "log_author_prior_merged_in_repo"]
TEXT_COL = "text"

FILE_MENTION_RX = re.compile(r"\b[\w\-/]+\.(py|js|ts|tsx|jsx|vue|md|rst|yml|yaml|json|toml|css|html)\b")


def _log1p_clip(x, upper=None):
    """log(1+x) tames heavy tails (outliers like a 3,000-day-old issue); optional clip first."""
    x = pd.to_numeric(x, errors="coerce").astype(float)
    if upper is not None:
        x = x.clip(upper=upper)
    return np.log1p(x.clip(lower=0))


def add_engineered(df):
    """Return a copy of df with all model input columns. Works for training rows and live issues."""
    d = df.copy()
    title = d["issue_title"].fillna("")
    body = d["issue_body"].fillna("")
    d[TEXT_COL] = title + " . " + title + " . " + body   # title twice: it is short but very informative
    d["log_body_len"] = np.log1p(body.str.len())
    d["log_title_len"] = np.log1p(title.str.len())
    d["n_code_blocks"] = (body.str.count("```") // 2).clip(upper=10)
    d["has_traceback"] = body.str.contains(TRACEBACK_RX).astype(int)
    d["n_file_mentions"] = body.str.count(FILE_MENTION_RX).clip(upper=20)
    d["log_issue_age_days"] = _log1p_clip(d["issue_age_days"], upper=3650)
    # capped at 30 because historical issues were downloaded with their first 30 comments only;
    # live issues report the full count, so the cap keeps training and live features identical
    d["log_issue_comments_before"] = _log1p_clip(d["issue_comments_before"], upper=30)
    d["issue_other_prs_before"] = pd.to_numeric(d["issue_other_prs_before"]).clip(upper=10)
    for c in ("repo_n_prs_year", "repo_median_days_to_merge", "repo_median_hours_first_response",
              "repo_n_outsider_decided", "repo_median_pr_lines"):
        d["log_" + c] = _log1p_clip(d[c])
    d["log_author_prior_prs_in_repo"] = _log1p_clip(d["author_prior_prs_in_repo"])
    d["log_author_prior_merged_in_repo"] = _log1p_clip(d["author_prior_merged_in_repo"])
    for c in ISSUE_COLS + REPO_COLS + AUTHOR_COLS:
        if c not in d:
            d[c] = np.nan
    return d


def make_preprocessor(text=True, issue=True, repo=True, author=True, svd_components=None,
                      max_features=30000, min_df=3, extra_numeric=()):
    """Build the ColumnTransformer that turns a DataFrame into the model matrix.

    svd_components=None -> sparse TF-IDF (good for linear models / Naive Bayes)
    svd_components=k    -> TF-IDF reduced to k dense dimensions with TruncatedSVD (LSA); needed for
                           trees, kNN and the MLP, which do badly on 30,000 sparse columns.
    Numbers: median imputation with a missing-indicator column, then standard scaling.
    """
    parts = []
    if text:
        tfidf = TfidfVectorizer(min_df=min_df, max_df=0.9, ngram_range=(1, 2), max_features=max_features,
                                sublinear_tf=True, strip_accents="unicode", lowercase=True)
        if svd_components:
            text_pipe = Pipeline([("tfidf", tfidf), ("svd", TruncatedSVD(svd_components, random_state=42))])
        else:
            text_pipe = tfidf
        parts.append(("text", text_pipe, TEXT_COL))
    num_cols = (ISSUE_COLS if issue else []) + (REPO_COLS if repo else []) + (AUTHOR_COLS if author else []) + list(extra_numeric)
    if num_cols:
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                             ("scale", StandardScaler())])
        parts.append(("num", num_pipe, num_cols))
    if repo:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), REPO_CAT_COLS))
    return ColumnTransformer(parts, sparse_threshold=0.3 if not svd_components else 0.0)


# ---------------------------------------------------------------- repo prior for requirements
def repo_tag_prior(fixes, repo, t, vocab, min_fixes=1):
    """Share of this repo's earlier fixes (merged before t) that involved each tag in `vocab`.

    fixes: DataFrame of merged pairs with columns repo, merged_at, tags.
    Only fixes MERGED before t are used, so the prior never sees the future.
    """
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    f = fixes[(fixes.repo == repo) & (fixes.merged_at < t)]
    vec = np.zeros(len(vocab))
    if len(f) < min_fixes:
        return vec, 0
    index = {tag: i for i, tag in enumerate(vocab)}
    for tags in f.tags:
        for tg in tags:
            if tg in index:
                vec[index[tg]] += 1
    return vec / len(f), len(f)
