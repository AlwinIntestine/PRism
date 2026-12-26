"""Step 7: predict the HIDDEN REQUIREMENTS of an issue (multi-label classification).

Question: from the issue text and the repository's history, which tags will the real fix involve?
  lang:*  languages of the touched files   (lang:python, lang:typescript, lang:yaml, ...)
  area:*  generic parts of the codebase    (area:tests, area:docs, area:ci, area:source, ...)
  lib:*   libraries imported by the touched code files (lib:pytest, lib:react, lib:numpy, ...)
The answer key comes from the merged PR that fixed each issue (column `tags`).

Rows: merged fixes whose repository code was downloaded (code_read == 1). Only for those rows are
lib:* tags known; on the other rows a missing lib tag means "unknown", not "no", so training on them
would teach the model that libraries are never needed.

Features:
  text   TF-IDF of issue title + body (optionally reduced with TruncatedSVD)
  prior  for each tag, the share of the same repo's fixes MERGED BEFORE this PR was opened that had
         the tag (prism.requirements.add_prior_columns), plus prior_n = log1p(number of such fixes)

Compared on the validation split (all choices are made there):
  baselines  (1) global training frequency of each tag  (2) the repo prior alone
  models     (3) one-vs-rest logistic regression (binary cross-entropy)   (4) one-vs-rest linear SVM
             (squared hinge loss)   (5) one-vs-rest Naive Bayes on text   (6) cosine kNN on TF-IDF->SVD
             (7) multilayer perceptron on SVD(text) + prior
             (8) blend: weighted average of a text-only logistic regression and the repo prior
Then: ablations (text only / prior only / text + prior / with SVD), a refit of the chosen model on
train + val, ONE evaluation on test, and a small kNN "likely folder" predictor (top-level directory).

Output: reports/s7_requirements.json/.md, reports/figures/s7_*.png, models/requirements.joblib
Run:    python pipeline/s7_requirements.py
"""
import json
import sys
import textwrap
import time
from collections import Counter
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                       # no window; we only save PNG files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, label_ranking_average_precision_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prism.config import DATA, FIGURES, MODELS, RANDOM_STATE, REPORTS
from prism.splits import DATASET_END, TRAIN_END, VAL_END
from prism.features import TEXT_COL, add_engineered, make_preprocessor, repo_tag_prior
from prism.requirements import (CosineKNNTagger, MIN_TAG_REPOS, MIN_TAG_ROWS, PriorBlend, add_prior_columns,
                                build_vocab, prior_column_names, rank_dirs, tag_group, tag_matrix)

NAME = "s7_requirements"
N_JOBS = 4                    # other jobs share this machine
SVD_DIM = 150                 # dense text size for kNN / MLP / the SVD ablation
DIR_K_GRID = [1, 3, 5, 10, 20]
GROUPS = ["lib", "lang", "area"]
np.random.seed(RANDOM_STATE)
# Logistic regression on rare labels sometimes needs many iterations; the warning would flood the log.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


# ======================================================================== metrics
def roc_auc_safe(y, s):
    """ROC-AUC, or None when only one class is present (AUC is undefined then)."""
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def precision_at_3(Y, S):
    """Mean share of the 3 highest-scored tags that are real, over rows with >= 1 real tag."""
    keep = Y.sum(axis=1) > 0
    if keep.sum() == 0:
        return None
    top3 = np.argsort(-S[keep], axis=1)[:, :3]
    hits = np.take_along_axis(Y[keep], top3, axis=1)
    return float(hits.mean())


def group_metrics(Y, S):
    """Ranking metrics for one block of tag columns."""
    keep = Y.sum(axis=1) > 0                     # LRAP is meaningless (=1) for rows with no real tag
    aucs = [roc_auc_safe(Y[:, j], S[:, j]) for j in range(Y.shape[1])]
    aucs = [a for a in aucs if a is not None]
    return {
        "micro_auc": roc_auc_safe(Y.ravel(), S.ravel()),
        "macro_auc": float(np.mean(aucs)) if aucs else None,
        "n_labels_with_auc": len(aucs),
        "lrap": float(label_ranking_average_precision_score(Y[keep], S[keep])) if keep.sum() else None,
        "n_rows_with_tag": int(keep.sum()),
    }


def choose_threshold(Y, S):
    """Single score threshold that maximises micro-F1 (only ever called on VALIDATION scores)."""
    candidates = np.unique(np.quantile(S.ravel(), np.linspace(0.40, 0.995, 120)))
    y, s = Y.ravel().astype(bool), S.ravel()
    f1s = []
    for c in candidates:
        pred = s >= c
        tp = np.sum(pred & y)
        # F1 = 2TP / (2TP + FP + FN) = 2TP / (predicted positives + real positives); same as sklearn's f1_score
        f1s.append(2 * tp / max(pred.sum() + y.sum(), 1))
    best = int(np.argmax(f1s))
    return float(candidates[best])


def evaluate(Y, S, vocab, threshold):
    """All metrics, overall and per tag group. `threshold` must come from validation."""
    groups = np.array([tag_group(t) for t in vocab])
    out = {"overall": group_metrics(Y, S)}
    out["overall"]["micro_f1"] = float(f1_score(Y.ravel(), (S.ravel() >= threshold).astype(int), zero_division=0))
    out["overall"]["threshold"] = threshold
    for g in GROUPS:
        cols = groups == g
        out[g] = group_metrics(Y[:, cols], S[:, cols])
        out[g]["micro_f1"] = float(f1_score(Y[:, cols].ravel(), (S[:, cols].ravel() >= threshold).astype(int),
                                            zero_division=0))
    out["lib"]["precision_at_3"] = precision_at_3(Y[:, groups == "lib"], S[:, groups == "lib"])
    return out


def score(pipe, X):
    """predict_proba when the model has it (an (n, L) array for multi-label), else the SVM margin."""
    if hasattr(pipe, "predict_proba"):
        P = pipe.predict_proba(X)
        return np.column_stack(P) if isinstance(P, list) else np.asarray(P)
    return pipe.decision_function(X)


# ======================================================================== models
def build(family, params, prior_cols, text=True, prior=True, svd=None):
    """One sklearn Pipeline per candidate. Input: add_engineered DataFrame with prior columns."""
    extra = prior_cols if prior else []
    # issue / repo / author numbers are off: the question here is text vs repo history (the prior).
    prep = make_preprocessor(text=text, issue=False, repo=False, author=False, svd_components=svd,
                             extra_numeric=extra)
    if family == "blend":
        # (8) text-only logistic regression, averaged with the raw prior shares (prism.requirements.PriorBlend)
        text_model = build("logreg", {"C": params["C"]}, prior_cols, text=True, prior=False, svd=svd)
        return Pipeline([("blend", PriorBlend(text_model, prior_cols[:-1], params["weight"]))])
    if family == "logreg":
        # one binary logistic regression per tag = minimising binary cross-entropy for each tag
        # default solver (lbfgs). "liblinear" was tried: same scores, but slower here and it crashed on
        # joblib's read-only shared matrices when the tags are fitted in parallel.
        clf = OneVsRestClassifier(LogisticRegression(C=params["C"], class_weight=params.get("class_weight"),
                                                     max_iter=3000), n_jobs=N_JOBS)
    elif family in ("linsvc", "linsvc_calibrated"):
        # loss="hinge": the plain hinge max(0, 1 - y*f(x)); sklearn only solves it in the dual form.
        # loss="squared_hinge" (LinearSVC's default): max(0, 1 - y*f(x))^2, solvable in the faster primal form.
        # Both are compared on validation (see CANDIDATES).
        svm = LinearSVC(C=params["C"], loss=params["loss"], dual=(params["loss"] == "hinge"), max_iter=5000)
        if family == "linsvc_calibrated":
            # same SVM, wrapped so it outputs probabilities (Platt / sigmoid scaling on internal CV folds)
            svm = CalibratedClassifierCV(svm, method="sigmoid", cv=3)
        clf = OneVsRestClassifier(svm, n_jobs=N_JOBS)
    elif family == "mnb":
        clf = OneVsRestClassifier(MultinomialNB(alpha=params["alpha"]), n_jobs=N_JOBS)
    elif family == "cnb":
        clf = OneVsRestClassifier(ComplementNB(alpha=params["alpha"]), n_jobs=N_JOBS)
    elif family == "knn":
        clf = CosineKNNTagger(k=params["k"])
    elif family == "mlp":
        # Mini-batch Adam (200 rows per step) on binary cross-entropy (sklearn uses a logistic output per tag
        # for multi-label targets).
        # No early_stopping: for multi-label it would monitor exact-match accuracy, a bad signal here.
        clf = MLPClassifier(hidden_layer_sizes=params["hidden"], alpha=params["alpha"], max_iter=params["epochs"],
                            learning_rate_init=1e-3, batch_size=200, random_state=RANDOM_STATE)
    else:
        raise ValueError(family)
    return Pipeline([("prep", prep), ("clf", clf)])


# Candidate grids (small on purpose: few rows, and each choice must be explainable).
# NB and kNN see text only (NB needs non-negative counts-like inputs; kNN is a pure text-similarity model).
CANDIDATES = (
    [("logreg", {"C": C, "class_weight": None}, dict(text=True, prior=True, svd=None)) for C in (0.01, 0.03, 0.1)]
    # (C = 0.3 ... 10 lost on earlier data slices: with text + prior together, strong regularisation wins)
    + [("logreg", {"C": 0.03, "class_weight": "balanced"}, dict(text=True, prior=True, svd=None))]
    # (SVM: larger C (0.03 ... 1.0) was worse and slower on earlier data slices)
    + [("linsvc", {"C": C, "loss": loss}, dict(text=True, prior=True, svd=None))
       for loss in ("hinge", "squared_hinge") for C in (0.001, 0.003)]
    + [(nb, {"alpha": a}, dict(text=True, prior=False, svd=None)) for nb in ("mnb", "cnb") for a in (0.1, 0.3, 1.0)]
    + [("knn", {"k": k}, dict(text=True, prior=False, svd=SVD_DIM)) for k in (5, 10, 20, 40)]
    # (64- and 256-unit layers and alpha=0.1 were tried on earlier data builds: slower and not better)
    + [("mlp", {"hidden": (32,), "alpha": 1e-3, "epochs": 200}, dict(text=True, prior=True, svd=SVD_DIM))]
    + [("blend", {"C": C, "weight": w}, dict(text=True, prior=True, svd=None))
       for C in (3.0, 30.0) for w in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)]
)


def describe(family, params, flags):
    p = ",".join(f"{k}={v}" for k, v in params.items())
    f = "+".join([x for x, on in (("text", flags["text"]), ("prior", flags["prior"])) if on])
    svd = f"+svd{flags['svd']}" if flags.get("svd") else ""
    return f"{family}({p})[{f}{svd}]"


# ======================================================================== likely folder (kNN)
def evaluate_dirs(merged, vectorizer, eval_mask, k_values):
    """hit@1 / hit@3 of the folder kNN and of the "most common earlier folder" baseline.

    For each evaluation row: past = same-repo merged fixes merged before that row's PR was opened.
    Rows whose repo has no earlier fix with a known folder are skipped (counted in n_no_history).
    """
    V = vectorizer.transform(merged[TEXT_COL])               # rows are unit length (TF-IDF default)
    repo = merged["repo"].to_numpy()
    merged_t = merged["merged_at"].dt.as_unit("ns").astype("int64").to_numpy()   # nanoseconds, fast comparisons
    t = merged["pr_created"].dt.as_unit("ns").astype("int64").to_numpy()
    dirs = list(merged["dirs"])
    has_dirs = np.array([len(d) > 0 for d in dirs])
    res = {k: {"hit1": [], "hit3": []} for k in k_values}
    base = {"hit1": [], "hit3": []}
    n_no_history = 0
    for i in np.where(eval_mask & has_dirs)[0]:
        past = np.where((repo == repo[i]) & (merged_t < t[i]) & has_dirs)[0]
        if len(past) == 0:
            n_no_history += 1
            continue
        truth = set(dirs[i])
        past_dirs = [dirs[j] for j in past]
        # baseline: rank folders by how often earlier fixes touched them (k = all, similarity ignored)
        freq = Counter(d for ds in past_dirs for d in ds)
        ranked = [d for d, _ in freq.most_common()]
        base["hit1"].append(ranked[0] in truth)
        base["hit3"].append(bool(truth & set(ranked[:3])))
        sims = (V[past] @ V[i].T).toarray().ravel()           # cosine similarity to each earlier fix
        for k in k_values:
            ranked = rank_dirs(sims, past_dirs, k=k)
            res[k]["hit1"].append(ranked[0] in truth)
            res[k]["hit3"].append(bool(truth & set(ranked[:3])))
    summary = {"n_rows": len(base["hit1"]), "n_no_history": n_no_history,
               "baseline_most_common": {m: float(np.mean(v)) for m, v in base.items()}}
    for k in k_values:
        summary[f"knn_k{k}"] = {m: float(np.mean(v)) for m, v in res[k].items()}
    return summary


def dir_vectorizer():
    # same TF-IDF settings as the shared text features, so the student only has to explain one
    return TfidfVectorizer(min_df=3, max_df=0.9, ngram_range=(1, 2), max_features=30000, sublinear_tf=True,
                           strip_accents="unicode", lowercase=True)


# ======================================================================== figures
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"lib": "#2a78d6", "lang": "#eb6834", "area": "#1baf7a"}   # fixed order: slot 1, 2, 3


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_model_comparison(rows, path):
    """Horizontal bars: val LRAP of the best configuration of each family and the baselines."""
    rows = sorted(rows, key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.2), facecolor=SURFACE)
    style(ax)
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=SERIES["lib"], height=0.6)
    for yi, (_, v) in zip(y, rows):
        ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], color=INK)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.15)
    ax.set_xlabel("validation label ranking average precision (higher is better)", color=INK2)
    ax.set_title("Hidden requirements: baselines vs models (validation)", color=INK, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_ablation(abl, path):
    """Grouped bars: macro ROC-AUC per tag group for each feature set (validation)."""
    names = list(abl)
    fig, ax = plt.subplots(figsize=(7.5, 3.8), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    width = 0.26
    x = np.arange(len(names))
    for gi, g in enumerate(GROUPS):
        vals = [abl[n]["val"][g]["macro_auc"] or 0 for n in names]
        ax.bar(x + (gi - 1) * (width + 0.02), vals, width=width, color=SERIES[g], label=g + ":* tags")
    ax.axhline(0.5, color=INK2, linewidth=1, linestyle="--")
    ax.text(-0.45, 0.505, "chance", color=INK2, fontsize=8, ha="left", va="bottom")
    ax.set_xticks(x, [textwrap.fill(n, 14) for n in names], color=INK, fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("validation macro ROC-AUC", color=INK2)
    ax.set_title("Does the text add anything beyond the repo's history?", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_per_label(vocab, Y_val, S_val, train_counts, path):
    """Each dot = one tag: training frequency vs validation ROC-AUC of the chosen model."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for g in GROUPS:
        xs, ys = [], []
        for j, t in enumerate(vocab):
            a = roc_auc_safe(Y_val[:, j], S_val[:, j])
            if tag_group(t) == g and a is not None:
                xs.append(train_counts[j])
                ys.append(a)
        ax.scatter(xs, ys, s=36, color=SERIES[g], edgecolor=SURFACE, linewidth=1.5, label=g + ":*", zorder=3)
    ax.axhline(0.5, color=INK2, linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("number of training fixes with the tag (log scale)", color=INK2)
    ax.set_ylabel("validation ROC-AUC", color=INK2)
    ax.set_title("Per-tag quality of the chosen model (validation)", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


# ======================================================================== report
def fmt(x):
    return "n/a" if x is None else f"{x:.3f}"


def metric_row(name, m):
    return (f"| {name} | {fmt(m['overall']['micro_auc'])} | {fmt(m['overall']['macro_auc'])} | "
            f"{fmt(m['overall']['lrap'])} | {fmt(m['lib']['precision_at_3'])} | {fmt(m['overall']['micro_f1'])} | "
            f"{fmt(m['lib']['macro_auc'])} | {fmt(m['lang']['macro_auc'])} | {fmt(m['area']['macro_auc'])} |")


TABLE_HEAD = ("| model | micro AUC | macro AUC | LRAP | lib P@3 | micro-F1 | lib macro AUC | lang macro AUC | "
              "area macro AUC |\n|---|---|---|---|---|---|---|---|---|")


def write_markdown(rep, path):
    c = rep["counts"]
    ch = rep["chosen"]
    L = []
    L.append("# Step 7: hidden requirements (which languages, areas and libraries a fix needs)\n")
    L.append("Script: `pipeline/s7_requirements.py`; shared helpers: `prism/requirements.py`; "
             "model: `models/requirements.joblib`.\n")
    L.append("## What was done\n")
    L.append("For every merged fix we know the *tags* of the real pull request: languages of the touched files "
             "(`lang:*`), generic areas (`area:tests`, `area:docs`, `area:ci`, ...) and libraries imported by the "
             "touched code (`lib:*`). The task is **multi-label classification**: from the issue text and the "
             "repository's earlier fixes, give every tag a probability.\n")
    L.append(f"- **Rows.** Merged fixes whose repository code was downloaded (`code_read == 1`), because only "
             f"there are library tags known (elsewhere a missing `lib:` tag means *unknown*, not *no*). "
             f"Train {c['train']} / validation {c['val']} / test {c['test']} rows from {c['repos']} repos "
             f"(out of {c['merged_all']} merged rows in total). Split by the time the PR was opened: train before "
             f"{TRAIN_END}, validation until {VAL_END}, test until {DATASET_END} (`prism/splits.py`).")
    L.append(f"- **Tags predicted (vocabulary).** Tags present in at least {MIN_TAG_ROWS} training fixes from at "
             f"least {MIN_TAG_REPOS} different repos, minus `lang:text`: {rep['vocab_size']} tags "
             f"({rep['vocab_by_group']['lib']} lib, {rep['vocab_by_group']['lang']} lang, "
             f"{rep['vocab_by_group']['area']} area). Rarer tags cannot be learned from so few examples, and a tag "
             f"seen in only one or two repos is really the identity of a repo, not a skill.")
    L.append("- **Features.** (a) TF-IDF of issue title (twice) + body, unigrams and bigrams (`make_preprocessor`); "
             "(b) the **repo prior**: for each tag, the share of the same repo's fixes *merged before this PR was "
             "opened* that had the tag, plus `prior_n = log1p(number of those fixes)` "
             "(`add_prior_columns`, per-repo cumulative counts + `np.searchsorted`, so it never sees the future). "
             "When a repo has no earlier fixes, the prior falls back to the global training frequency.")
    L.append("- **Choice.** Every model and hyper-parameter was chosen on validation by **label ranking average "
             "precision (LRAP)**: for each issue, how high the real tags are ranked among all tags. That is what "
             "the web page uses (it shows the top tags). The chosen configuration was refit on train + validation "
             "and evaluated **once** on test.\n")
    L.append("## Metrics in one line each\n")
    L.append("- **micro AUC**: ROC-AUC over all (issue, tag) pairs pooled. Rewards knowing that common tags are "
             "common, so even the global-frequency baseline scores well on it.")
    L.append("- **macro AUC**: ROC-AUC per tag, averaged over tags that have both classes in the split. A constant "
             "guess gets 0.5 here, so this shows whether the model tells issues apart.")
    L.append("- **LRAP**: per issue, average precision of the tag ranking (1 = all real tags ranked first).")
    L.append("- **lib P@3**: among the 3 highest-scored library tags, the share that the fix really used (rows "
             "with at least one library tag only).")
    L.append("- **micro-F1**: F1 after turning scores into yes/no with one threshold chosen on validation.\n")
    L.append("## Validation results (models trained on train only)\n")
    L.append("Best configuration of each family (all configurations are in the JSON).\n")
    L.append(TABLE_HEAD)
    for name, m in rep["val_table"]:
        L.append(metric_row(name, m))
    L.append(f"\n**Chosen:** `{ch['name']}`. {ch['why']}\n")
    L.append("## Ablation: does the text add anything beyond the repo's history?\n")
    if ch["family"] == "blend":
        L.append("Variants with different inputs: the blend's own text-only logistic regression; a logistic "
                 "regression on the prior columns only and one on text + prior together (both with the C tuned "
                 "for the single logistic regression above); the blend; the blend with SVD-reduced text. "
                 "Validation numbers are from models trained on train; test numbers from the same configurations "
                 "refit on train + val (reported only, nothing was chosen with them).\n")
    else:
        L.append(f"Same model family as the chosen one ({ch['family']}), different inputs. Validation numbers are "
                 "from models trained on train; test numbers from the same configurations refit on train + val "
                 "(reported only, nothing was chosen with them).\n")
    L.append("| inputs | val LRAP | val macro AUC | val lib P@3 | test LRAP | test macro AUC | test lib P@3 |\n"
             "|---|---|---|---|---|---|---|")
    for name, a in rep["ablation"].items():
        L.append(f"| {name} | {fmt(a['val']['overall']['lrap'])} | {fmt(a['val']['overall']['macro_auc'])} | "
                 f"{fmt(a['val']['lib']['precision_at_3'])} | {fmt(a['test']['overall']['lrap'])} | "
                 f"{fmt(a['test']['overall']['macro_auc'])} | {fmt(a['test']['lib']['precision_at_3'])} |")
    L.append("\n" + rep["ablation_reading"] + "\n")
    L.append("## Test results (chosen model refit on train + val; touched once)\n")
    L.append(TABLE_HEAD)
    for name, m in rep["test_table"]:
        L.append(metric_row(name, m))
    L.append("\n" + rep["test_reading"] + "\n")
    d = rep["dirs"]
    L.append("## Likely folder (kNN over the same repo's earlier fixes)\n")
    L.append("For an issue, take the k most similar earlier fixes **in the same repo** (cosine similarity of "
             "TF-IDF vectors; only fixes merged before the PR was opened) and vote for their top-level folders, "
             "each vote weighted by similarity (`predict_dirs`, `rank_dirs`). Baseline: the folder the repo's "
             "earlier fixes touched most often. hit@1 = the top folder is one the fix touched; hit@3 = one of the "
             f"top 3 is. All merged rows are used here (folders are known for every merged fix). k = {d['k']} was "
             "chosen on validation by hit@1.\n")
    L.append("| split | rows | no earlier fix (skipped) | baseline hit@1 | kNN hit@1 | baseline hit@3 | kNN hit@3 |\n"
             "|---|---|---|---|---|---|---|")
    for s in ("val", "test"):
        e = d[s]
        kk = e[f"knn_k{d['k']}"]
        L.append(f"| {s} | {e['n_rows']} | {e['n_no_history']} | {fmt(e['baseline_most_common']['hit1'])} | "
                 f"{fmt(kk['hit1'])} | {fmt(e['baseline_most_common']['hit3'])} | {fmt(kk['hit3'])} |")
    L.append("\n" + d["reading"] + "\n")
    L.append("## Honest caveats\n")
    for cv in rep["caveats"]:
        L.append(f"- {cv}")
    L.append("\n## Syllabus topics covered\n")
    L.append("- **Data preprocessing / feature engineering:** TF-IDF (`make_preprocessor` in `prism/features.py`), "
             "time-safe repo prior (`add_prior_columns` in `prism/requirements.py`), scaling (`StandardScaler`), "
             "missing data (prior falls back to the training frequency; `SimpleImputer`).")
    L.append("- **Dimensionality reduction:** `TruncatedSVD` (LSA) for kNN, the MLP and the SVD ablation.")
    L.append("- **Train/test splitting:** time-based train / validation / test (`prism/splits.py`); all choices on "
             "validation, one refit, one test run.")
    L.append("- **Logistic regression, binary cross-entropy, regularisation (ridge / L2, parameter C):** "
             "`OneVsRestClassifier(LogisticRegression)` in `build()`.")
    sv = rep["svm_losses"]
    L.append("- **Support vector machines, hinge loss:** `OneVsRestClassifier(LinearSVC())`, plain hinge "
             f"(best val LRAP {fmt(sv['hinge'])}) vs squared hinge (best val LRAP {fmt(sv['squared_hinge'])}); "
             "ranked by `decision_function`.")
    L.append("- **Naive Bayes:** `MultinomialNB`, `ComplementNB` (one-vs-rest, text only).")
    L.append("- **k-nearest neighbours, similarity measures (cosine):** `CosineKNNTagger` and `rank_dirs` / "
             "`predict_dirs` in `prism/requirements.py`.")
    L.append("- **Multilayer perceptron, backpropagation, Adam:** `MLPClassifier` on SVD(text) + prior.")
    L.append("- **Ensembles (averaging two models):** `PriorBlend` in `prism/requirements.py`: weight x text-only "
             "logistic regression + (1 - weight) x repo prior, weight chosen on validation.")
    cw = rep["class_weight_check"]
    L.append("- **Handling imbalanced data:** `class_weight='balanced'` tried for logistic regression (most tags "
             f"are rare): at the same C, val LRAP {fmt(cw['balanced_lrap'])} vs {fmt(cw['none_lrap'])} without it, "
             f"val macro AUC {fmt(cw['balanced_macro_auc'])} vs {fmt(cw['none_macro_auc'])}. Re-weighting each tag "
             "separately inflates the scores of rare tags: it changes the per-tag ranking (macro AUC) little but "
             "mixes up the ranking ACROSS tags (LRAP).")
    L.append("- **Evaluation with ROC and AUC:** micro / macro ROC-AUC per tag group (`group_metrics`), plus "
             "ranking precision and F1 at a validation-chosen threshold.")
    L.append("- **Overfitting and how to detect it:** compare train-only validation scores with the test scores; "
             "C / alpha tuned on validation.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ======================================================================== main
def main():
    t0 = time.time()
    pairs = pd.read_pickle(DATA / "pairs.pkl")
    merged = pairs[(pairs["merged"] == 1) & pairs["split"].isin(["train", "val", "test"])].copy()
    merged = add_engineered(merged).reset_index(drop=True)
    rows = merged[merged["code_read"] == 1].reset_index(drop=True)
    sp = rows["split"]
    counts = {s: int((sp == s).sum()) for s in ("train", "val", "test")}
    counts.update({"repos": int(rows["repo"].nunique()), "merged_all": int(len(merged)),
                   "merged_by_split": merged["split"].value_counts().to_dict(),
                   "merged_code_read_0": int((merged["code_read"] != 1).sum())})
    print("rows", counts)

    # ---- vocabulary from TRAIN fixes only
    vocab = build_vocab(rows[sp == "train"])
    L = len(vocab)
    prior_cols = prior_column_names(vocab)
    groups = np.array([tag_group(t) for t in vocab])
    vocab_by_group = {g: int((groups == g).sum()) for g in GROUPS}
    print("vocab", L, vocab_by_group)
    Y = tag_matrix(rows["tags"], vocab)
    tr, va, te = (sp == "train").to_numpy(), (sp == "val").to_numpy(), (sp == "test").to_numpy()
    trva = tr | va

    # ---- global frequency (baseline 1 and fallback of the prior). Two versions:
    #      train only (for validation) and train + val (for the final refit / test).
    freq_tr = Y[tr].mean(axis=0)
    freq_trva = Y[trva].mean(axis=0)
    # The prior counts every merged fix (all splits) merged BEFORE each row's time: that is exactly what
    # was known at prediction time, so it is not leakage.
    X_val_world = add_prior_columns(rows, merged, vocab, fallback=freq_tr)      # features for train/val runs
    X_test_world = add_prior_columns(rows, merged, vocab, fallback=freq_trva)   # features for the refit/test
    # Sanity check: the fast prior (cumulative counts + searchsorted) equals the slow, obvious version in
    # prism.features.repo_tag_prior on a random sample of rows. (These rows come from repos with downloaded
    # code, so every earlier fix of the repo can show lib tags and the two denominators agree.)
    rng = np.random.RandomState(RANDOM_STATE)
    for i in rng.choice(len(rows), size=min(50, len(rows)), replace=False):
        slow, n = repo_tag_prior(merged, rows.at[i, "repo"], rows.at[i, "pr_created"], vocab)
        if n > 0:
            fast = X_val_world.loc[i, prior_cols[:-1]].to_numpy(dtype=float)
            assert np.allclose(slow, fast), f"prior mismatch on row {i}"
    no_hist = {s: float((X_val_world.loc[sp == s, "prior_n"] == 0).mean()) for s in ("train", "val", "test")}
    print("share of rows with no earlier fix in repo", no_hist, f"[{time.time() - t0:.0f}s]")

    # ======================= validation comparison
    results = []           # every configuration
    thresholds = {}
    S_base1 = np.tile(freq_tr, (va.sum(), 1))
    S_base2 = X_val_world.loc[va, prior_cols[:-1]].to_numpy()
    for name, S in (("baseline: global tag frequency", S_base1), ("baseline: repo prior only", S_base2)):
        thr = choose_threshold(Y[va], S)
        thresholds[name] = thr
        results.append({"name": name, "family": "baseline", "val": evaluate(Y[va], S, vocab, thr)})
        print(f"{name:55s} LRAP {results[-1]['val']['overall']['lrap']:.3f}")

    val_scores = {}
    text_cache = {}        # blends with the same C share one fitted text model (only the weight differs)
    for family, params, flags in CANDIDATES:
        name = describe(family, params, flags)
        t1 = time.time()
        if family == "blend":
            if params["C"] not in text_cache:
                text_pipe = build("logreg", {"C": params["C"]}, prior_cols, text=True, prior=False)
                text_cache[params["C"]] = score(text_pipe.fit(X_val_world[tr], Y[tr]), X_val_world[va])
            w = params["weight"]
            S = w * text_cache[params["C"]] + (1 - w) * S_base2      # exactly what PriorBlend computes
        elif family == "knn":
            # TF-IDF -> SVD is the same for every k, so fit it once and only redo the neighbour search
            if "knn" not in text_cache:
                prep = build("knn", params, prior_cols, **flags).named_steps["prep"].fit(X_val_world[tr])
                text_cache["knn"] = (prep.transform(X_val_world[tr]), prep.transform(X_val_world[va]))
            Z_tr, Z_va = text_cache["knn"]
            S = CosineKNNTagger(k=params["k"]).fit(Z_tr, Y[tr]).predict_proba(Z_va)
        else:
            pipe = build(family, params, prior_cols, **flags)
            pipe.fit(X_val_world[tr], Y[tr])
            S = score(pipe, X_val_world[va])
        thr = choose_threshold(Y[va], S)
        thresholds[name] = thr
        val_scores[name] = S
        results.append({"name": name, "family": family, "params": params, "flags": flags,
                        "val": evaluate(Y[va], S, vocab, thr), "seconds": round(time.time() - t1, 1)})
        print(f"{name:55s} LRAP {results[-1]['val']['overall']['lrap']:.3f}  "
              f"macroAUC {fmt(results[-1]['val']['overall']['macro_auc'])}  ({time.time() - t1:.0f}s)")

    # best configuration per family (for the table) and the overall winner, by validation LRAP
    models_only = [r for r in results if r["family"] != "baseline"]
    best = max(models_only, key=lambda r: r["val"]["overall"]["lrap"])
    best_per_family = {}
    for r in models_only:
        f = r["family"]
        if f not in best_per_family or r["val"]["overall"]["lrap"] > best_per_family[f]["val"]["overall"]["lrap"]:
            best_per_family[f] = r
    base2 = results[1]["val"]["overall"]["lrap"]
    # two side questions for the report: plain vs squared hinge, and class_weight="balanced" vs none (same C)
    svm_losses = {loss: max(r["val"]["overall"]["lrap"] for r in models_only
                            if r["family"] == "linsvc" and r["params"]["loss"] == loss)
                  for loss in ("hinge", "squared_hinge")}
    lr_c003 = {str(r["params"]["class_weight"]): r["val"]["overall"] for r in models_only
               if r["family"] == "logreg" and r["params"]["C"] == 0.03}
    class_weight_check = {"C": 0.03, "balanced_lrap": lr_c003["balanced"]["lrap"],
                          "none_lrap": lr_c003["None"]["lrap"],
                          "balanced_macro_auc": lr_c003["balanced"]["macro_auc"],
                          "none_macro_auc": lr_c003["None"]["macro_auc"]}
    family, params, flags = best["family"], best["params"], best["flags"]
    final_family = "linsvc_calibrated" if family == "linsvc" else family   # backend needs predict_proba
    why = (f"Highest validation LRAP ({best['val']['overall']['lrap']:.3f}) of all {len(models_only)} "
           f"configurations; the repo-prior baseline reaches {base2:.3f} and the global-frequency baseline "
           f"{results[0]['val']['overall']['lrap']:.3f}.")
    if best["val"]["overall"]["lrap"] <= base2:
        why += " NOTE: it does NOT beat the repo-prior baseline on LRAP."
    if final_family != family:
        why += " The SVM is wrapped in CalibratedClassifierCV (sigmoid) for the saved model so it outputs probabilities."
    print("chosen", best["name"], f"[{time.time() - t0:.0f}s]")

    # ======================= ablations (same family and hyper-parameters, different inputs)
    # Each variant: (family, params, flags). "prior only (model)" = a model trained on the prior columns;
    # "prior shares (baseline 2)" = the raw shares used directly as scores.
    abl_family = family if family in ("logreg", "linsvc", "mlp", "blend") else "logreg"
    abl_params = params if abl_family == family else best_per_family["logreg"]["params"]
    if abl_family == "blend":
        lr_text = {"C": params["C"]}                        # the blend's own text model
        lr_joint = best_per_family["logreg"]["params"]      # the tuned "one LR on everything" candidate
        variants = {"text only (LR)": ("logreg", lr_text, dict(text=True, prior=False, svd=None)),
                    "prior only (LR)": ("logreg", lr_joint, dict(text=False, prior=True, svd=None)),
                    "text + prior, one LR": ("logreg", lr_joint, dict(text=True, prior=True, svd=None)),
                    "text + prior, blend": ("blend", params, dict(text=True, prior=True, svd=None)),
                    f"SVD{SVD_DIM}(text) + prior, blend": ("blend", params, dict(text=True, prior=True, svd=SVD_DIM))}
    elif abl_family == "mlp":     # the MLP needs dense input, so it always uses SVD
        variants = {"text only": ("mlp", params, dict(text=True, prior=False, svd=SVD_DIM)),
                    "prior only (model)": ("mlp", params, dict(text=False, prior=True, svd=None)),
                    "text + prior": ("mlp", params, dict(text=True, prior=True, svd=SVD_DIM))}
    else:
        variants = {"text only": (abl_family, abl_params, dict(text=True, prior=False, svd=None)),
                    "prior only (model)": (abl_family, abl_params, dict(text=False, prior=True, svd=None)),
                    "text + prior": (abl_family, abl_params, dict(text=True, prior=True, svd=None)),
                    f"SVD{SVD_DIM}(text) + prior": (abl_family, abl_params, dict(text=True, prior=True, svd=SVD_DIM))}
    ablation = {"prior shares (baseline 2)": {}}
    for vname, (vfam, vparams, vflags) in variants.items():
        pipe = build(vfam, vparams, prior_cols, **vflags)
        pipe.fit(X_val_world[tr], Y[tr])
        S = score(pipe, X_val_world[va])
        thr = choose_threshold(Y[va], S)
        ablation[vname] = {"family": vfam, "params": vparams, "flags": vflags,
                           "val": evaluate(Y[va], S, vocab, thr), "threshold": thr}
        # test column: same configuration refit on train+val (reporting only)
        pipe = build(vfam, vparams, prior_cols, **vflags)
        pipe.fit(X_test_world[trva], Y[trva])
        ablation[vname]["test"] = evaluate(Y[te], score(pipe, X_test_world[te]), vocab, thr)
        print(f"ablation {vname:30s} val LRAP {ablation[vname]['val']['overall']['lrap']:.3f}")

    # ======================= final model: refit on train + val, ONE test evaluation
    final_pipe = build(final_family, params, prior_cols, **flags)
    final_pipe.fit(X_test_world[trva], Y[trva])
    S_test = score(final_pipe, X_test_world[te])
    if final_family != family:
        # the calibrated SVM outputs probabilities, so the threshold is re-chosen for it on validation
        p = build(final_family, params, prior_cols, **flags).fit(X_val_world[tr], Y[tr])
        thresholds[best["name"]] = choose_threshold(Y[va], score(p, X_val_world[va]))
    thr_final = thresholds[best["name"]]
    test_final = evaluate(Y[te], S_test, vocab, thr_final)
    S_t1 = np.tile(freq_trva, (te.sum(), 1))
    S_t2 = X_test_world.loc[te, prior_cols[:-1]].to_numpy()
    test_b1 = evaluate(Y[te], S_t1, vocab, thresholds["baseline: global tag frequency"])
    test_b2 = evaluate(Y[te], S_t2, vocab, thresholds["baseline: repo prior only"])
    ablation["prior shares (baseline 2)"] = {"val": results[1]["val"], "test": test_b2}
    print("test", json.dumps(test_final["overall"]), f"[{time.time() - t0:.0f}s]")

    # ======================= likely folder (kNN, same repo, earlier fixes)
    msp = merged["split"].to_numpy()
    vec_tr = dir_vectorizer().fit(merged.loc[msp == "train", TEXT_COL])
    dirs_val = evaluate_dirs(merged, vec_tr, msp == "val", DIR_K_GRID)
    best_k = max(DIR_K_GRID, key=lambda k: (dirs_val[f"knn_k{k}"]["hit1"], -k))   # ties -> smaller k
    vec_trva = dir_vectorizer().fit(merged.loc[msp != "test", TEXT_COL])
    dirs_test = evaluate_dirs(merged, vec_trva, msp == "test", [best_k])
    print("dirs k", best_k, dirs_val[f"knn_k{best_k}"], dirs_test[f"knn_k{best_k}"])
    # bundle vectorizer = the train + val one, i.e. exactly the vectorizer whose test numbers are reported
    # (like the tag model, which is refit on train + val)
    dir_vec_final = vec_trva

    # ======================= readings (plain-language, built from the numbers)
    a = ablation
    keys = list(variants)              # order: text only, prior only, text + prior, ...
    both_key = "text + prior, blend" if abl_family == "blend" else "text + prior"
    t_only, p_only, both = (a[keys[0]]["val"]["overall"]["lrap"], a[keys[1]]["val"]["overall"]["lrap"],
                            a[both_key]["val"]["overall"]["lrap"])
    ablation_reading = (
        f"On validation, text alone gives LRAP {t_only:.3f}, the repo history alone {p_only:.3f} "
        f"(raw prior shares: {base2:.3f}) and both together {both:.3f}. "
        + ("Adding the text to the prior helps" if both > max(p_only, base2) + 0.005 else
           "Adding the text to the prior gives little or nothing")
        + f" (difference to the best prior-only variant: {both - max(p_only, base2):+.3f} LRAP). "
        "Most of what a fix touches is predictable from what the same repo's earlier fixes touched; the text "
        "mainly helps to tell which of the repo's usual tags apply to this particular issue.")
    tb2 = test_b2["overall"]["lrap"]
    test_reading = (f"On test the chosen model reaches LRAP {test_final['overall']['lrap']:.3f} against "
                    f"{tb2:.3f} for the repo-prior baseline and {test_b1['overall']['lrap']:.3f} for the global "
                    f"frequency. " + ("It beats both baselines." if test_final['overall']['lrap'] > tb2 else
                                      "It does NOT beat the repo-prior baseline on test; the honest conclusion "
                                      "is that the repo history carries most of the signal."))
    kk_v, kk_t = dirs_val[f"knn_k{best_k}"], dirs_test[f"knn_k{best_k}"]
    dirs_reading = (f"On test the kNN gets hit@1 {kk_t['hit1']:.3f} vs {dirs_test['baseline_most_common']['hit1']:.3f} "
                    f"for the most-common-folder baseline (hit@3 {kk_t['hit3']:.3f} vs "
                    f"{dirs_test['baseline_most_common']['hit3']:.3f}). "
                    + ("Similar past issues point to the right folder more often than the repo's habit does."
                       if kk_t["hit1"] > dirs_test["baseline_most_common"]["hit1"] else
                       "The text-similarity vote does not beat simply guessing the repo's usual folder; "
                       "the folder hint shown to users is therefore mostly the repo's habit."))
    caveats = [
        f"Small data on this run: {counts['train']} training fixes from {counts['repos']} repos, "
        f"{counts['val']} validation and {counts['test']} test fixes. Many tags have only a handful of positives "
        "in validation, so per-tag AUCs are noisy (see `reports/figures/s7_per_label_auc.png`).",
        (f"Only repos with downloaded code are used ({counts['merged_code_read_0']} merged fixes from other repos "
         "are left out of the tag model, but they are used for the repo prior of lang/area tags and for the "
         "folder predictor)." if counts["merged_code_read_0"] else
         "Every merged fix in this run comes from a repo whose code was downloaded, so no row had to be dropped "
         "for unknown library tags."),
        "Library tags come from the imports of the touched files, not only from lines the fix added, so a tag "
        "like `lib:pytest` means 'the fix touched a file that uses pytest'. That is the skill a contributor needs "
        "to read the code, but it is a loose label.",
        "The prior uses only fixes in this dataset (PRs linked to an issue), not every PR of the repo, so for "
        "small repos it rests on few examples (prior_n tells the model how many).",
        f"Rows with no earlier fix in the same repo: train {no_hist['train']:.1%}, val {no_hist['val']:.1%}, "
        f"test {no_hist['test']:.1%}. For them the prior is the global frequency.",
        "micro AUC looks high for every method, including the constant global-frequency baseline, because it "
        "pools all tags and common tags are easy. Judge the models by macro AUC, LRAP and lib P@3.",
        "The threshold for micro-F1 was chosen on validation by a model trained on train only and reused for "
        "the model refit on train + val.",
    ]
    if family == "blend":
        same_c = [r for r in results if r["family"] == "blend" and r["params"]["C"] == params["C"]]
        lo = min(r["val"]["overall"]["lrap"] for r in same_c)
        hi = max(r["val"]["overall"]["lrap"] for r in same_c)
        aucs = [r["val"]["overall"]["macro_auc"] for r in same_c]
        caveats.append(
            f"The blend weight is not sharply determined: with C={params['C']}, validation LRAP only moves between "
            f"{lo:.3f} and {hi:.3f} across weights {[r['params']['weight'] for r in same_c]} (macro AUC between "
            f"{min(aucs):.3f} and {max(aucs):.3f}). A small weight is enough to matter: issues of the same repo at "
            "about the same time share almost the same prior, so the text term is what orders them differently.")
        # gain of the blend over the raw prior, per tag group (validation macro AUC) -- built from the numbers
        gain = {g: best["val"][g]["macro_auc"] - results[1]["val"][g]["macro_auc"] for g in GROUPS}
        caveats.append(
            "Gain of the blend over the prior alone, by tag group (validation macro AUC): "
            + ", ".join(f"{g} {gain[g]:+.3f}" for g in GROUPS)
            + f"; validation lib P@3 {best['val']['lib']['precision_at_3']:.3f} vs "
            f"{results[1]['val']['lib']['precision_at_3']:.3f} (test: {test_final['lib']['precision_at_3']:.3f} vs "
            f"{test_b2['lib']['precision_at_3']:.3f}). "
            + ("Library tags gain least: which libraries a fix touches is mostly a property of the repo."
               if min(gain, key=gain.get) == "lib" else
               f"The smallest gain is for {min(gain, key=gain.get)} tags."))

    # ======================= tables, JSON, markdown, figures, bundle
    val_table = [(r["name"], r["val"]) for r in results[:2]]
    val_table += [(r["name"], r["val"]) for r in sorted(best_per_family.values(),
                                                        key=lambda r: -r["val"]["overall"]["lrap"])]
    test_table = [("baseline: global tag frequency (train+val)", test_b1),
                  ("baseline: repo prior only", test_b2),
                  (f"chosen: {best['name']}" + (" (calibrated)" if final_family != family else ""), test_final)]
    chosen = {"name": best["name"], "family": family, "saved_family": final_family, "params": params,
              "flags": flags, "selection_metric": "validation LRAP (overall)", "why": why, "threshold": thr_final}
    report = {
        "counts": counts, "vocab_size": L, "vocab_by_group": vocab_by_group, "vocab": vocab,
        "min_tag_rows": MIN_TAG_ROWS, "min_tag_repos": MIN_TAG_REPOS,
        "train_tag_counts": dict(zip(vocab, Y[tr].sum(axis=0).astype(int).tolist())),
        "share_rows_without_repo_history": no_hist,
        "val_all_configurations": results, "val_table": val_table, "chosen": chosen,
        "svm_losses": svm_losses, "class_weight_check": class_weight_check,
        "ablation_family": abl_family, "ablation": ablation, "ablation_reading": ablation_reading,
        "test_table": test_table, "test": {"chosen": test_final, "baseline_global": test_b1, "baseline_prior": test_b2},
        "test_reading": test_reading,
        "dirs": {"k": best_k, "k_grid": DIR_K_GRID, "val": dirs_val, "test": dirs_test, "reading": dirs_reading,
                 "selection": "k chosen on validation hit@1 (ties -> smaller k)"},
        "caveats": caveats, "runtime_seconds": round(time.time() - t0, 1),
    }
    (REPORTS / f"{NAME}.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    write_markdown(report, REPORTS / f"{NAME}.md")

    fam_label = {"blend": "blend: text LR + prior", "logreg": "logistic regression", "linsvc": "linear SVM", "mnb": "multinomial NB",
                 "cnb": "complement NB", "knn": "cosine kNN", "mlp": "MLP"}
    bars = [("global frequency", results[0]["val"]["overall"]["lrap"]), ("repo prior", base2)]
    bars += [(fam_label[f], r["val"]["overall"]["lrap"]) for f, r in best_per_family.items()]
    fig_model_comparison(bars, FIGURES / f"{NAME}_val_models.png")
    fig_ablation({k: v for k, v in ablation.items()}, FIGURES / f"{NAME}_ablation.png")
    fig_per_label(vocab, Y[va], val_scores[best["name"]], Y[tr].sum(axis=0), FIGURES / f"{NAME}_per_label_auc.png")

    bundle = {
        "vocab": vocab,
        "pipe": final_pipe,                    # input: add_engineered(df) + add_prior_columns(...)
        "prior_cols": prior_cols,
        "global_freq": freq_trva,              # fallback prior for repos with no earlier fixes
        "dir_vectorizer": dir_vec_final,
        "dir_k": best_k,
        "threshold": thr_final,
        "metrics": {"chosen": chosen, "val": best["val"], "test": test_final,
                    "test_baseline_prior": test_b2, "dirs_test": dirs_test},
    }
    joblib.dump(bundle, MODELS / "requirements.joblib")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
