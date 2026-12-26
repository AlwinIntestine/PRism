"""Step 8: predict how big the fix for an issue will be (the EFFORT bucket).

What it does, in plain words
----------------------------
For every merged (issue, PR) pair we know how many lines the fix changed. labels.py turns that
into a bucket: small (<= 30 lines), medium (31-200) or large (> 200). Here we learn to predict
that bucket from what is known when the PR is opened:
    * the issue text (title + body -> TF-IDF, optionally reduced by SVD),
    * issue features (labels, age, comments, code blocks, tracebacks, ...),
    * repo features as of that time (how big this repo's merged PRs usually are, how busy it is).
We do NOT use author features: effort should describe the issue, and in the app the "author"
is the user asking for recommendations, so author history would leak the wrong thing.

How we evaluate (brief section 6)
---------------------------------
The split is by time (prism/splits.py): train = PR opened before 2025-07, val = 2025-07..2025-12,
test = 2026. Every choice (model family, hyper-parameter) is made on val macro-F1. The chosen
configuration is then refit on train+val and evaluated ONCE on test.

Parts of the script
-------------------
 1. Baselines: majority class, repo-only (bucket of the repo's median merged-PR size), label-only.
 2. Classifiers (each with a small hyper-parameter grid on val): multinomial logistic regression,
    Multinomial / Complement Naive Bayes, linear SVM (hinge loss), kNN, decision tree (entropy =
    information gain, as in ID3), random forest, bagging, AdaBoost, histogram gradient boosting,
    multilayer perceptron.
 3. Overfitting demo: decision-tree train vs val macro-F1 for max_depth 1..25.
 4. Regression view: predict log1p(lines changed) with simple / multiple linear regression,
    ridge, lasso and SGD with three loss functions (MSE, Huber, MAE); residual plots; then turn
    the regression predictions into buckets and compare with the classifiers.
 5. Final model (must give probabilities, the UI shows "small fix (72%)"), refit on train+val,
    test once, ablations (text only / repo only / issue only / all), save models/effort.joblib.

Run:  python pipeline/s8_effort.py
"""
import json
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")   # gradient boosting uses OpenMP threads; share the machine
import matplotlib
matplotlib.use("Agg")   # no window: we only save PNG files
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge, SGDRegressor
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, FIGURES, MODELS, RANDOM_STATE, REPORTS  # noqa: E402
from prism.features import ISSUE_COLS, REPO_COLS, add_engineered, make_preprocessor  # noqa: E402
from prism.labels import EFFORT_CLASSES, MEDIUM_MAX_LINES, SMALL_MAX_LINES, effort_bucket  # noqa: E402

NAME = "s8_effort"
SVD_COMPONENTS = 100     # dense text size for trees / kNN / MLP / regression (LSA)
N_JOBS = 4               # other jobs share this machine
SLOW_MAX_ROWS = 6000     # slow models (bagging, gradient boosting, MLP) are tuned on at most this many
                         # random train rows, so the script stays under ~10 minutes on the full data
SLOW_MODELS = ("bagging_trees", "hist_gradient_boosting", "mlp")
# Issue features WITHOUT self_issue: self_issue = "the PR author also opened the issue", i.e. it depends on
# WHO fixes the issue. Effort must describe the issue only (in the app the author is the user, who rarely
# opened the issue), so it is treated as an author feature and left out like the AUTHOR_COLS.
EFFORT_ISSUE_COLS = [c for c in ISSUE_COLS if c != "self_issue"]
np.random.seed(RANDOM_STATE)
warnings.filterwarnings("ignore", message="X does not have valid feature names")   # harmless sklearn notice

# Plot colours (first three slots of a colour-blind-checked palette) and ink colours.
C_BLUE, C_ORANGE, C_AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2 = "#0b0b0b", "#52514e"


# ============================================================================ helpers
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def class_metrics(y_true, y_pred, proba=None, proba_classes=None):
    """All classification numbers we report. Confusion matrix rows = true, columns = predicted,
    both in the order small, medium, large."""
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=EFFORT_CLASSES)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_per_class": dict(zip(EFFORT_CLASSES, map(float, f1_score(y_true, y_pred, average=None,
                                                                    labels=EFFORT_CLASSES)))),
        "log_loss": None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=EFFORT_CLASSES).tolist(),
    }
    if proba is not None:
        out["log_loss"] = float(log_loss(y_true, proba, labels=list(proba_classes)))
    return out


def reg_metrics(y_true, y_pred):
    return {"r2": float(r2_score(y_true, y_pred)),
            "mse": float(mean_squared_error(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred))}


def bucket_from_log_lines(pred_log_lines):
    """Turn a predicted log1p(lines) into a bucket with the SAME thresholds as the labels."""
    lo, hi = np.log1p(SMALL_MAX_LINES), np.log1p(MEDIUM_MAX_LINES)
    return np.where(pred_log_lines <= lo, "small", np.where(pred_log_lines <= hi, "medium", "large"))


def oversample(df, y, seed=RANDOM_STATE):
    """Random oversampling (syllabus: imbalanced data): copy rows of the smaller classes at random
    until every class has as many rows as the largest one. Used for models with no class_weight."""
    df = df.reset_index(drop=True)
    y = pd.Series(np.asarray(y))
    n_max = y.value_counts().max()
    idx = []
    for c in sorted(y.unique()):
        rows = np.flatnonzero(y.values == c)
        idx.extend(resample(rows, replace=True, n_samples=n_max, random_state=seed) if len(rows) < n_max else rows)
    idx = np.array(idx)
    return df.iloc[idx].reset_index(drop=True), y.values[idx]


def prep_for(family, text=True, issue=True, repo=True):
    """Which preprocessor a model family needs. author=False always, and the issue columns are passed
    as EFFORT_ISSUE_COLS (no self_issue), see above."""
    issue_cols = EFFORT_ISSUE_COLS if issue else []
    if family == "nb":        # Naive Bayes needs non-negative counts -> TF-IDF text only
        return make_preprocessor(text=True, issue=False, repo=False, author=False)
    if family == "sparse":    # linear models handle 30,000 sparse TF-IDF columns well
        return make_preprocessor(text=text, issue=False, repo=repo, author=False, extra_numeric=issue_cols)
    return make_preprocessor(text=text, issue=False, repo=repo, author=False, extra_numeric=issue_cols,
                             svd_components=SVD_COMPONENTS)


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ============================================================================ 0. data
t0 = time.time()
pairs = pd.read_pickle(DATA / "pairs.pkl")
# Effort only exists for merged PRs (a rejected PR does not tell us how big the real fix is).
d = pairs[(pairs["merged"] == 1) & pairs["effort"].notna() & pairs["split"].isin(["train", "val", "test"])].copy()
d = add_engineered(d)
d["y_log_lines"] = np.log1p(pd.to_numeric(d["lines_changed"], errors="coerce").clip(lower=0))
tr, va, te = (d[d.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
trva = pd.concat([tr, va], ignore_index=True)
y_tr, y_va, y_te, y_trva = tr["effort"].values, va["effort"].values, te["effort"].values, trva["effort"].values
log(f"rows: train {len(tr)}  val {len(va)}  test {len(te)}  (merged pairs with an effort label)")

report = {
    "task": "effort bucket (small <=30 / medium 31-200 / large >200 lines changed), merged pairs only",
    "rows": {"all_pairs": int(len(pairs)), "train": len(tr), "val": len(va), "test": len(te)},
    "class_counts": {s: pd.Series(y).value_counts().reindex(EFFORT_CLASSES, fill_value=0).to_dict()
                     for s, y in (("train", y_tr), ("val", y_va), ("test", y_te))},
    "features_used": {"text": "issue title + body (TF-IDF)", "issue": EFFORT_ISSUE_COLS, "repo": REPO_COLS + ["repo_language"],
                      "author": "NOT used, and neither is self_issue (PR author opened the issue): effort describes "
                                "the issue; at inference the author is the user"},
    "main_metric": "macro-F1 on val (every class counts equally, so 'always small' cannot look good)",
}


# ============================================================================ 1. baselines
def majority_of(y):
    return pd.Series(y).value_counts().idxmax()


def baseline_predictions(train_y, frame):
    """The three simple rules. 'train_y' is whatever the rule may learn from (train, or train+val)."""
    maj = majority_of(train_y)
    # log_loss expects probability columns in sorted label order, so sort the prior by class name
    prior = pd.Series(train_y).value_counts(normalize=True).sort_index()
    prior_classes = list(prior.index)
    majority = np.full(len(frame), maj)
    # repo-only: the repo's typical merged-PR size as of t, put in the same buckets; majority if unknown
    repo_lines = pd.to_numeric(frame["repo_median_pr_lines"], errors="coerce")
    repo_only = np.array([maj if pd.isna(v) else effort_bucket(v) for v in repo_lines])
    # label-only: 'good first issue' or 'docs' label -> small, anything else -> majority
    small_label = (frame["label_gfi"].fillna(0).astype(int) == 1) | (frame["label_docs"].fillna(0).astype(int) == 1)
    label_only = np.where(small_label, "small", maj)
    prior_proba = np.tile(prior.values, (len(frame), 1))
    return {"majority": (majority, prior_proba, prior_classes),
            "repo_only": (repo_only, None, None),
            "label_only": (label_only, None, None)}, maj, float(repo_lines.notna().mean())


base_va, maj_tr, repo_cov_va = baseline_predictions(y_tr, va)
report["baselines_val"] = {k: class_metrics(y_va, p, pr, pc) for k, (p, pr, pc) in base_va.items()}
report["baselines_val"]["majority"]["note"] = (f"always '{maj_tr}'; log loss uses the train class frequencies "
                                                "as the probabilities")
report["baselines_val"]["repo_only"]["note"] = (f"repo_median_pr_lines known for {repo_cov_va:.0%} of val rows; "
                                                "the rest fall back to the majority class")
if maj_tr == "small":
    report["baselines_val"]["label_only"]["note"] = ("majority class is 'small' already, so this rule predicts "
                                                     "the same as the majority baseline")
for k, m in report["baselines_val"].items():
    log(f"baseline {k:<11} val macro-F1 {m['macro_f1']:.3f}  acc {m['accuracy']:.3f}")


# ============================================================================ 2. classifiers on val
# Fit each preprocessor ONCE on train and reuse the matrices for every candidate: much faster,
# and identical to fitting Pipeline(prep, model) on train for each candidate.
log("building feature matrices (TF-IDF, SVD) on train ...")
mats, preps = {}, {}
for fam in ("sparse", "dense", "nb"):
    preps[fam] = prep_for(fam).fit(tr)
    mats[fam] = (preps[fam].transform(tr), preps[fam].transform(va))
log(f"  sparse {mats['sparse'][0].shape}  dense {mats['dense'][0].shape}  nb {mats['nb'][0].shape}")

# Random subset of train rows for the slow models (all rows if train is small enough).
rng = np.random.RandomState(RANDOM_STATE)
slow_idx = np.sort(rng.choice(len(tr), SLOW_MAX_ROWS, replace=False)) if len(tr) > SLOW_MAX_ROWS else np.arange(len(tr))
# Oversampled copy of those rows for the MLP (it has no class_weight). We oversample the ROWS and
# transform them with the same train-fitted preprocessor.
tr_os, y_tr_os = oversample(tr.iloc[slow_idx], y_tr[slow_idx])
X_dense_os = preps["dense"].transform(tr_os)
report["slow_models_subsample"] = {"models": list(SLOW_MODELS), "max_rows": SLOW_MAX_ROWS,
                                   "train_rows_used": int(len(slow_idx))}

BAL = "balanced"   # class_weight='balanced': weight each class by 1 / its frequency (imbalanced data)
CANDIDATES = {
    # name: (family, list of estimators to try = the hyper-parameter grid, short description)
    "logreg_multinomial": ("sparse", [LogisticRegression(C=c, class_weight=BAL, max_iter=3000) for c in (0.1, 0.3, 1, 3)],
                           "multinomial logistic regression, categorical cross-entropy, L2, class_weight=balanced"),
    "logreg_unweighted": ("sparse", [LogisticRegression(C=c, max_iter=3000) for c in (0.3, 1, 3)],
                          "same, no class weights (shows the effect of handling imbalance)"),
    "multinomial_nb": ("nb", [MultinomialNB(alpha=a, fit_prior=fp) for a in (0.1, 0.3, 1.0) for fp in (True, False)],
                       "Multinomial Naive Bayes on TF-IDF text"),
    "complement_nb": ("nb", [ComplementNB(alpha=a) for a in (0.1, 0.3, 1.0)],
                      "Complement Naive Bayes on TF-IDF text (made for imbalanced text classes)"),
    "linear_svm_hinge": ("sparse", [LinearSVC(loss="hinge", C=c, class_weight=BAL, dual=True, max_iter=20000,
                                              random_state=RANDOM_STATE) for c in (0.003, 0.01, 0.03, 0.1)],
                         "linear SVM, hinge loss, one-vs-rest, class_weight=balanced (no probabilities)"),
    "knn": ("dense", [KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=N_JOBS) for k in (5, 15, 31, 61)],
            "k-nearest neighbours, Euclidean distance on scaled SVD + numeric features"),
    "decision_tree_entropy": ("dense", [DecisionTreeClassifier(criterion="entropy", max_depth=md, min_samples_leaf=5,
                                                               class_weight=BAL, random_state=RANDOM_STATE)
                                        for md in (2, 3, 4, 5, 6, 8, 10, 12, 15)],
                              "decision tree, information gain (entropy, as in ID3), class_weight=balanced"),
    "random_forest": ("dense", [RandomForestClassifier(n_estimators=300, max_depth=md, min_samples_leaf=ml,
                                                       class_weight=BAL, n_jobs=N_JOBS, random_state=RANDOM_STATE)
                                for md in (8, 16, None) for ml in (1, 5)],
                      "random forest = bagging + random feature subsets at each split"),
    "bagging_trees": ("dense", [BaggingClassifier(DecisionTreeClassifier(criterion="entropy", min_samples_leaf=ml,
                                                                         class_weight=BAL, random_state=RANDOM_STATE),
                                                  n_estimators=50, n_jobs=N_JOBS, random_state=RANDOM_STATE)
                                for ml in (5, 20)],
                      "bagging: 50 entropy trees, each on a bootstrap sample, majority vote"),
    "adaboost": ("dense", [AdaBoostClassifier(DecisionTreeClassifier(max_depth=md, class_weight=BAL,
                                                                     random_state=RANDOM_STATE),
                                              n_estimators=200, learning_rate=lr, random_state=RANDOM_STATE)
                           for md in (1, 2) for lr in (0.1, 0.5)],
                 "AdaBoost (boosting) of shallow trees: each new tree focuses on the rows the last ones got wrong"),
    "hist_gradient_boosting": ("dense", [HistGradientBoostingClassifier(learning_rate=lr, max_iter=150, max_depth=md,
                                                                        l2_regularization=1.0, class_weight=BAL,
                                                                        early_stopping=False,
                                                                        random_state=RANDOM_STATE)
                                         for lr in (0.1,) for md in (3, 6)],
                               "gradient boosting (histogram version): trees fit to the gradient of the log loss"),
    "mlp": ("dense_os", [MLPClassifier(hidden_layer_sizes=h, alpha=a, solver="adam", early_stopping=True,
                                       validation_fraction=0.1, max_iter=300, random_state=RANDOM_STATE)
                         for h in ((64,), (128, 64)) for a in (1e-3, 1e-1)],
            "multilayer perceptron (ReLU, Adam, backpropagation), trained on randomly oversampled train rows"),
}

report["candidates_val"] = {}
fitted_best = {}
for name, (fam, grid, desc) in CANDIDATES.items():
    ts = time.time()
    if fam == "dense_os":
        X_fit, y_fit, X_val = X_dense_os, y_tr_os, mats["dense"][1]
    elif name in SLOW_MODELS:
        X_fit, y_fit, X_val = mats[fam][0][slow_idx], y_tr[slow_idx], mats[fam][1]
    else:
        X_fit, y_fit, X_val = mats[fam][0], y_tr, mats[fam][1]
    # the hyper-parameters we report = the ones that take different values across this grid
    all_params = [e.get_params() for e in grid]
    grid_keys = [k for k, v in all_params[0].items()
                 if isinstance(v, (int, float, str, tuple, type(None)))
                 and len({repr(q[k]) for q in all_params}) > 1]
    tried = []
    best = None
    for est in grid:
        m = clone(est).fit(X_fit, y_fit)
        f1 = f1_score(y_va, m.predict(X_val), average="macro", labels=EFFORT_CLASSES)
        params = {k.replace("estimator__", "tree_"): est.get_params()[k] for k in grid_keys}
        tried.append({"params": params, "val_macro_f1": float(f1)})
        if best is None or f1 > best[0]:
            best = (f1, m, est, params)
    f1, m, est, params = best
    proba = m.predict_proba(X_val) if hasattr(m, "predict_proba") else None
    res = class_metrics(y_va, m.predict(X_val), proba, m.classes_ if proba is not None else None)
    res.update({"description": desc, "best_params": params, "grid": tried, "gives_probabilities": proba is not None,
                "seconds": round(time.time() - ts, 1)})
    report["candidates_val"][name] = res
    fitted_best[name] = (fam, est)
    log(f"{name:<24} val macro-F1 {res['macro_f1']:.3f}  acc {res['accuracy']:.3f}  "
        f"logloss {res['log_loss'] if res['log_loss'] is None else round(res['log_loss'], 3)}  "
        f"best {params}  ({res['seconds']}s)")


# ============================================================================ 3. overfitting curve
log("decision-tree depth curve (overfitting demo) ...")
depths = list(range(1, 26))
curve = {"max_depth": depths, "train_macro_f1": [], "val_macro_f1": []}
X_tr_d, X_va_d = mats["dense"]
for md in depths:
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=md, class_weight=BAL,
                                  random_state=RANDOM_STATE).fit(X_tr_d, y_tr)
    curve["train_macro_f1"].append(float(f1_score(y_tr, tree.predict(X_tr_d), average="macro")))
    curve["val_macro_f1"].append(float(f1_score(y_va, tree.predict(X_va_d), average="macro")))
best_depth = depths[int(np.argmax(curve["val_macro_f1"]))]
curve["best_val_depth"] = best_depth
curve["note"] = "no min_samples_leaf here, so deep trees can memorise single training rows"
report["overfitting_tree_curve"] = curve

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(depths, curve["train_macro_f1"], color=C_BLUE, lw=2, marker="o", ms=4, label="train")
ax.plot(depths, curve["val_macro_f1"], color=C_ORANGE, lw=2, marker="o", ms=4, label="validation")
ax.axvline(best_depth, color=INK2, lw=1, ls="--")
ax.text(best_depth + 0.3, 0.02 + min(curve["val_macro_f1"]), f"best val depth = {best_depth}", color=INK2, fontsize=9)
ax.set_xlabel("max_depth of the decision tree (criterion = entropy)")
ax.set_ylabel("macro-F1")
ax.set_title("Overfitting: train keeps improving, validation does not", color=INK, fontsize=11)
ax.grid(alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / f"{NAME}_tree_depth_curve.png", dpi=130)
plt.close(fig)


# ============================================================================ 4. regression view
log("regression view: y = log1p(lines_changed) ...")
yr_tr, yr_va, yr_trva, yr_te = tr["y_log_lines"].values, va["y_log_lines"].values, trva["y_log_lines"].values, te["y_log_lines"].values
reg = {"target": "log1p(lines_changed)",
       "why_log": "lines changed is extremely skewed (median ~45, max > 100,000); the log makes the errors "
                  "comparable and the bucket thresholds become log1p(30) and log1p(200)"}

# (a) simple linear regression: one input
x1_tr, x1_va = tr[["log_body_len"]].values, va[["log_body_len"]].values
slr = LinearRegression().fit(x1_tr, yr_tr)
reg["simple_linear_log_body_len"] = {
    "slope": float(slr.coef_[0]), "intercept": float(slr.intercept_),
    "train": reg_metrics(yr_tr, slr.predict(x1_tr)), "val": reg_metrics(yr_va, slr.predict(x1_va))}

# (b)-(d) all features: dense SVD text + scaled numeric (issue + repo) = the 'dense' matrix
Xr_tr, Xr_va = mats["dense"]
regressors = {
    "linear_least_squares": [LinearRegression()],
    "ridge": [Ridge(alpha=a) for a in (0.01, 0.1, 1, 10, 100, 1000)],
    "lasso": [Lasso(alpha=a, max_iter=20000) for a in (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)],
    # SGD = stochastic gradient descent; the loss decides what is being minimised
    "sgd_mse": [SGDRegressor(loss="squared_error", alpha=1e-4, max_iter=2000, random_state=RANDOM_STATE)],
    "sgd_huber": [SGDRegressor(loss="huber", epsilon=1.0, alpha=1e-4, max_iter=2000, random_state=RANDOM_STATE)],
    "sgd_mae": [SGDRegressor(loss="epsilon_insensitive", epsilon=0.0, alpha=1e-4, max_iter=2000,
                             random_state=RANDOM_STATE)],
}
reg["models_val"] = {}
reg_fitted = {}
for name, grid in regressors.items():
    tried, best = [], None
    for est in grid:
        m = clone(est).fit(Xr_tr, yr_tr)
        r2 = r2_score(yr_va, m.predict(Xr_va))
        tried.append({"alpha": getattr(est, "alpha", None), "val_r2": float(r2),
                      "n_zero_coefficients": int(np.sum(m.coef_ == 0))})
        if best is None or r2 > best[0]:
            best = (r2, m, est)
    r2, m, est = best
    pred = m.predict(Xr_va)
    res = reg_metrics(yr_va, pred)
    res["train"] = reg_metrics(yr_tr, m.predict(Xr_tr))
    res["bucketed_val"] = class_metrics(y_va, bucket_from_log_lines(pred))
    if len(grid) > 1:
        res["alpha_grid"] = tried
        res["best_alpha"] = float(est.alpha)
    if name == "lasso":
        res["n_coefficients"] = int(m.coef_.size)
        res["n_zero_coefficients"] = int(np.sum(m.coef_ == 0))
    reg["models_val"][name] = res
    reg_fitted[name] = (est, pred)
    log(f"  {name:<22} val R2 {res['r2']:.3f}  MSE {res['mse']:.3f}  MAE {res['mae']:.3f}  "
        f"-> bucket macro-F1 {res['bucketed_val']['macro_f1']:.3f}")

best_reg = max(reg["models_val"], key=lambda k: reg["models_val"][k]["r2"])
best_bucket_reg = max(reg["models_val"], key=lambda k: reg["models_val"][k]["bucketed_val"]["macro_f1"])
reg["best_regressor_by_val_r2"] = best_reg
reg["best_regressor_by_val_bucket_macro_f1"] = best_bucket_reg

# residual checks for the best regressor (checking model adequacy)
pred_best = reg_fitted[best_reg][1]
resid = yr_va - pred_best
reg["residuals_val"] = {"mean": float(resid.mean()), "std": float(resid.std()),
                        "corr_with_fitted": float(np.corrcoef(pred_best, resid)[0, 1])}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(pred_best, resid, s=8, alpha=0.35, color=C_BLUE, edgecolors="none")
axes[0].axhline(0, color=INK2, lw=1)
axes[0].set_xlabel("fitted value  (predicted log1p lines)")
axes[0].set_ylabel("residual  (true - predicted)")
axes[0].set_title(f"Residuals vs fitted ({best_reg}, val)", color=INK, fontsize=10)
axes[1].hist(resid, bins=40, color=C_BLUE, edgecolor="white")
axes[1].set_xlabel("residual")
axes[1].set_ylabel("rows")
axes[1].set_title("Residual histogram (val)", color=INK, fontsize=10)
for a in axes:
    a.grid(alpha=0.25)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES / f"{NAME}_residuals.png", dpi=130)
plt.close(fig)
report["regression"] = reg


# ============================================================================ 5. choose, refit, test
# The deployed model must output probabilities, so we choose among classifiers that have
# predict_proba. We still record the overall best (which may be the SVM or a bucketed regressor).
cands = report["candidates_val"]
best_overall = max(cands, key=lambda k: cands[k]["macro_f1"])
prob_cands = [k for k in cands if cands[k]["gives_probabilities"]]
chosen = max(prob_cands, key=lambda k: cands[k]["macro_f1"])
chosen_fam, chosen_est = fitted_best[chosen]
best_bucket_f1 = reg["models_val"][best_bucket_reg]["bucketed_val"]["macro_f1"]
report["choice"] = {
    "chosen_model": chosen,
    "chosen_params": cands[chosen]["best_params"],
    "chosen_val_macro_f1": cands[chosen]["macro_f1"],
    "best_classifier_overall_on_val": best_overall,
    "best_classifier_overall_val_macro_f1": cands[best_overall]["macro_f1"],
    "best_regression_to_bucket_on_val": best_bucket_reg,
    "best_regression_to_bucket_val_macro_f1": best_bucket_f1,
    "why": ("highest val macro-F1 among classifiers that give class probabilities (the UI shows "
            "'small fix (72%)'); hyper-parameters were also chosen on val, so the val number is slightly "
            "optimistic and the test number is the honest one"),
}
log(f"chosen: {chosen} {cands[chosen]['best_params']} (best overall classifier: {best_overall}; "
    f"best regression->bucket: {best_bucket_reg} {best_bucket_f1:.3f})")


def build_pipe(fam, est, text=True, issue=True, repo=True):
    fam_prep = "dense" if fam == "dense_os" else fam
    return Pipeline([("prep", prep_for(fam_prep, text=text, issue=issue, repo=repo)), ("model", clone(est))])


def fit_pipe(pipe, fam, frame, y, max_rows=None):
    """Fit a Pipeline; max_rows = random subset (only used to keep the ablations of slow models quick)."""
    if max_rows is not None and len(frame) > max_rows:
        keep = np.sort(np.random.RandomState(RANDOM_STATE).choice(len(frame), max_rows, replace=False))
        frame, y = frame.iloc[keep].reset_index(drop=True), np.asarray(y)[keep]
    if fam == "dense_os":
        frame, y = oversample(frame, y)
    return pipe.fit(frame, y)


log("refitting the chosen model on train+val and testing once ...")
final_pipe = fit_pipe(build_pipe(chosen_fam, chosen_est), chosen_fam, trva, y_trva)
proba_te = final_pipe.predict_proba(te)
pred_te = final_pipe.predict(te)
test_metrics = class_metrics(y_te, pred_te, proba_te, final_pipe.classes_)
report["test"] = {"chosen_model": test_metrics}

# baselines on test, learned from train+val (no choice is made here; just the comparison row)
base_te, maj_trva, repo_cov_te = baseline_predictions(y_trva, te)
report["test"]["baselines"] = {k: class_metrics(y_te, p, pr, pc) for k, (p, pr, pc) in base_te.items()}
report["test"]["repo_median_pr_lines_coverage"] = repo_cov_te
# how often the repo history window was empty (< 5 PRs) -> explains weak repo features
report["repo_history_missing_share"] = {s: float(f["repo_history_missing"].mean()) for s, f in
                                        (("train", tr), ("val", va), ("test", te))}
log(f"TEST {chosen}: macro-F1 {test_metrics['macro_f1']:.3f}  acc {test_metrics['accuracy']:.3f}  "
    f"logloss {test_metrics['log_loss']:.3f}")
for k, m in report["test"]["baselines"].items():
    log(f"TEST baseline {k:<11} macro-F1 {m['macro_f1']:.3f}  acc {m['accuracy']:.3f}")

# best bucketed regressor on test too (one fit, reported for the comparison only)
reg_est = reg_fitted[best_bucket_reg][0]
reg_pipe = Pipeline([("prep", prep_for("dense")), ("model", clone(reg_est))]).fit(trva, yr_trva)
reg_pred_te = reg_pipe.predict(te)
report["test"]["regression_to_bucket"] = {"model": best_bucket_reg, **reg_metrics(yr_te, reg_pred_te),
                                          "bucketed": class_metrics(y_te, bucket_from_log_lines(reg_pred_te))}

# confusion matrices figure (val with train fit, test with train+val fit)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for ax, (title, cm) in zip(axes, (("validation", cands[chosen]["confusion_matrix"]),
                                  ("test", test_metrics["confusion_matrix"]))):
    cm = np.array(cm)
    row_share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{row_share[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if row_share[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), EFFORT_CLASSES)
    ax.set_yticks(range(3), EFFORT_CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{chosen} - {title}", color=INK, fontsize=10)
fig.tight_layout()
fig.savefig(FIGURES / f"{NAME}_confusion.png", dpi=130)
plt.close(fig)

# ablations: same model and hyper-parameters, different input groups
log("ablations ...")
abl_fam, abl_est, abl_model = chosen_fam, chosen_est, chosen
if chosen_fam == "nb":   # NB only reads text, so ablate with the best logistic regression instead
    abl_fam, abl_est = fitted_best["logreg_multinomial"]
    abl_model = "logreg_multinomial"
abl_rows = SLOW_MAX_ROWS if abl_model in SLOW_MODELS else None
ablations = {"model": abl_model, "max_train_rows": abl_rows}
for label, groups in (("text_only", dict(text=True, issue=False, repo=False)),
                      ("repo_only", dict(text=False, issue=False, repo=True)),
                      ("issue_only", dict(text=False, issue=True, repo=False)),
                      ("text_plus_issue_no_repo", dict(text=True, issue=True, repo=False)),
                      ("all", dict(text=True, issue=True, repo=True))):
    p_va = fit_pipe(build_pipe(abl_fam, abl_est, **groups), abl_fam, tr, y_tr, abl_rows)
    p_te = fit_pipe(build_pipe(abl_fam, abl_est, **groups), abl_fam, trva, y_trva, abl_rows)
    ablations[label] = {"val_macro_f1": float(f1_score(y_va, p_va.predict(va), average="macro", labels=EFFORT_CLASSES)),
                        "test_macro_f1": float(f1_score(y_te, p_te.predict(te), average="macro", labels=EFFORT_CLASSES))}
    log(f"  {label:<24} val {ablations[label]['val_macro_f1']:.3f}  test {ablations[label]['test_macro_f1']:.3f}")
report["ablations"] = ablations

# model comparison figure (val macro-F1)
rows = [(f"baseline: {k}", v["macro_f1"], C_ORANGE) for k, v in report["baselines_val"].items()]
rows += [(k, v["macro_f1"], C_BLUE) for k, v in sorted(cands.items(), key=lambda kv: kv[1]["macro_f1"])]
rows += [(f"regression->bucket: {best_bucket_reg}", best_bucket_f1, C_AQUA)]
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.2))
ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows], height=0.7)
for i, r in enumerate(rows):
    ax.text(r[1] + 0.005, i, f"{r[1]:.3f}", va="center", fontsize=8, color=INK2)
ax.set_xlabel("validation macro-F1")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_ORANGE, C_BLUE, C_AQUA)],
          labels=["baseline", "classifier", "regression, bucketed"], frameon=False, loc="lower right", fontsize=8)
ax.set_title("Effort bucket: models vs baselines on validation", color=INK, fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(0, max(r[1] for r in rows) + 0.08)
fig.tight_layout()
fig.savefig(FIGURES / f"{NAME}_model_comparison.png", dpi=130)
plt.close(fig)


# ============================================================================ 6. save
bundle_metrics = {"model": chosen, "params": cands[chosen]["best_params"], "val": {k: cands[chosen][k] for k in
                  ("macro_f1", "accuracy", "log_loss")}, "test": {k: test_metrics[k] for k in
                  ("macro_f1", "accuracy", "log_loss")}, "trained_on": "train+val", "n_train": len(trva),
                  "thresholds_lines": {"small_max": SMALL_MAX_LINES, "medium_max": MEDIUM_MAX_LINES}}
# Bundle format agreed with the backend (prism/scoring.py): exactly these three keys. classes_ is in
# alphabetical order (large, medium, small); the backend reorders the probability columns by name.
joblib.dump({"pipe": final_pipe, "classes": list(final_pipe.classes_), "metrics": bundle_metrics},
            MODELS / "effort.joblib")
report["bundle"] = {"path": "models/effort.joblib", "keys": ["pipe", "classes", "metrics"],
                    "classes": list(final_pipe.classes_)}
report["seconds_total"] = round(time.time() - t0, 1)
with open(REPORTS / f"{NAME}.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, default=jsonable)


# ============================================================================ 7. markdown summary
def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


bv, tv = report["baselines_val"], report["test"]["baselines"]
best_base_val = max(bv, key=lambda k: bv[k]["macro_f1"])
best_base_te = max(tv, key=lambda k: tv[k]["macro_f1"])
cc = report["class_counts"]
L = []
L.append("# Effort prediction (step 8)\n")
L.append(f"Script: `pipeline/s8_effort.py`. Model: `models/effort.joblib`. Numbers: `reports/{NAME}.json`.\n")
L.append("## What is predicted\n")
L.append(f"For merged issue-PR pairs, the size of the real fix: **small** (<= {SMALL_MAX_LINES} lines changed), "
         f"**medium** ({SMALL_MAX_LINES + 1}-{MEDIUM_MAX_LINES}) or **large** (> {MEDIUM_MAX_LINES}). Inputs: issue text "
         "(TF-IDF), issue features and repo features as of the moment the PR was opened. Author features are "
         "deliberately left out: effort should describe the issue, and in the app the 'author' is the user.\n")
L.append("Rows (time split, merged pairs only):\n")
L.append("| split | rows | small | medium | large |\n|---|---|---|---|---|")
for s in ("train", "val", "test"):
    L.append(f"| {s} | {report['rows'][s]} | {cc[s]['small']} | {cc[s]['medium']} | {cc[s]['large']} |")
share_large = {sp: cc[sp]["large"] / max(sum(cc[sp].values()), 1) for sp in ("train", "val", "test")}
L.append(f"\nShare of large fixes: train {share_large['train']:.0%}, val {share_large['val']:.0%}, test "
         f"{share_large['test']:.0%}. When the class mix moves over time, test scores (and especially the majority "
         "baseline) can differ from validation.\n")
L.append("Main metric: **macro-F1** (the average of the F1 of each class), so a model cannot look good by "
         "always saying 'small'. We also report accuracy, log loss (only for models that give probabilities) "
         "and confusion matrices.\n")
L.append("## Validation results (models fit on train, scored on val)\n")
L.append("| model | val macro-F1 | val accuracy | val log loss | best hyper-parameters |\n|---|---|---|---|---|")
for k, v in bv.items():
    L.append(f"| baseline: {k} | {f3(v['macro_f1'])} | {f3(v['accuracy'])} | {f3(v['log_loss'])} | - |")
for k, v in sorted(cands.items(), key=lambda kv: -kv[1]["macro_f1"]):
    L.append(f"| {k} | {f3(v['macro_f1'])} | {f3(v['accuracy'])} | {f3(v['log_loss'])} | `{v['best_params']}` |")
for k, v in reg["models_val"].items():
    L.append(f"| regression->bucket: {k} | {f3(v['bucketed_val']['macro_f1'])} | {f3(v['bucketed_val']['accuracy'])} | n/a | "
             f"{'alpha=' + str(v['best_alpha']) if 'best_alpha' in v else '-'} |")
L.append(f"\nBaseline notes: {bv['majority']['note']}. Repo-only: {bv['repo_only']['note']}."
         + (f" Label-only: {bv['label_only']['note']}." if "note" in bv["label_only"] else ""))
gap = cands[chosen]["macro_f1"] - bv[best_base_val]["macro_f1"]
L.append(f"\nBest baseline on val: {best_base_val} ({f3(bv[best_base_val]['macro_f1'])}). Chosen model "
         f"{chosen}: {f3(cands[chosen]['macro_f1'])} (difference {gap:+.3f}).\n")
L.append("Figure: `reports/figures/s8_effort_model_comparison.png`.\n")
L.append("## Chosen model and the honest comparison\n")
L.append(f"* Deployed: **{chosen}** with `{cands[chosen]['best_params']}`, chosen because it has the highest val "
         "macro-F1 among classifiers that output class probabilities (the UI needs 'small fix (72%)').")
if best_overall != chosen:
    L.append(f"* The best classifier overall on val was **{best_overall}** ({f3(cands[best_overall]['macro_f1'])}), "
             "but it gives no probabilities, so it was not deployed.")
if best_bucket_f1 > cands[chosen]["macro_f1"]:
    L.append(f"* Regression then bucketing (**{best_bucket_reg}**) scored **higher** on val macro-F1 "
             f"({f3(best_bucket_f1)} vs {f3(cands[chosen]['macro_f1'])}). We still deploy the classifier because a "
             "regression prediction has no class probabilities.")
else:
    L.append(f"* Regression then bucketing (best: **{best_bucket_reg}**, {f3(best_bucket_f1)}) did not beat the "
             f"chosen classifier ({f3(cands[chosen]['macro_f1'])}).")
if chosen_fam == "nb":
    L.append("* Note: the deployed Naive Bayes model uses the issue TEXT only; issue and repo features are not "
             "inputs to it. The ablation below shows whether that loses anything.")
L.append("* The hyper-parameters were picked on val, so the val score is a little optimistic; the test score is the "
         "honest one.\n")
L.append("## Test results (chosen model refit on train+val, test used once)\n")
L.append("| model | test macro-F1 | test accuracy | test log loss |\n|---|---|---|---|")
L.append(f"| **{chosen}** | {f3(test_metrics['macro_f1'])} | {f3(test_metrics['accuracy'])} | {f3(test_metrics['log_loss'])} |")
for k, v in tv.items():
    L.append(f"| baseline: {k} | {f3(v['macro_f1'])} | {f3(v['accuracy'])} | {f3(v['log_loss'])} |")
rt = report["test"]["regression_to_bucket"]
L.append(f"| regression->bucket: {rt['model']} (not deployed) | {f3(rt['bucketed']['macro_f1'])} | "
         f"{f3(rt['bucketed']['accuracy'])} | n/a |")
gap_te = test_metrics["macro_f1"] - tv[best_base_te]["macro_f1"]
verdict = ("beats" if gap_te > 0.02 else "is only about level with" if gap_te > -0.02 else "does NOT beat")
L.append(f"\nOn test the model {verdict} the best baseline ({best_base_te}, {f3(tv[best_base_te]['macro_f1'])}); "
         f"difference {gap_te:+.3f} macro-F1.\n")
cm = test_metrics["confusion_matrix"]
L.append("Test confusion matrix (rows = true, columns = predicted; small / medium / large):\n")
L.append("| true \\ pred | small | medium | large |\n|---|---|---|---|")
for c, row in zip(EFFORT_CLASSES, cm):
    L.append(f"| {c} | {row[0]} | {row[1]} | {row[2]} |")
L.append(f"\nPer-class test F1: " + ", ".join(f"{c} {f3(v)}" for c, v in test_metrics["f1_per_class"].items())
         + ". Figure: `reports/figures/s8_effort_confusion.png`.\n")
L.append("## Ablations (same model and hyper-parameters, different inputs)\n")
L.append(f"Model used: {ablations['model']}. Val = fit on train; test = fit on train+val. Not used for any choice.\n")
if ablations["model"] != chosen:
    L.append(f"The deployed {chosen} reads only the TF-IDF text (Naive Bayes needs non-negative count-like "
             "inputs, so scaled numeric features cannot be fed to it), so the input ablation is run with the best "
             "logistic regression, which can take every input group.\n")
L.append("| inputs | val macro-F1 | test macro-F1 |\n|---|---|---|")
for k, v in ablations.items():
    if k not in ("model", "max_train_rows"):
        L.append(f"| {k} | {f3(v['val_macro_f1'])} | {f3(v['test_macro_f1'])} |")
L.append("\nRead it as: how much each input group carries on its own, and whether adding repo context helps on top "
         "of text + issue features. The repo PR history window is empty (repo_history_missing = 1) for "
         + ", ".join(f"{v:.1%} of {k}" for k, v in report["repo_history_missing_share"].items())
         + " rows, and repo_median_pr_lines is known for "
         f"{repo_cov_va:.0%} of val / {repo_cov_te:.0%} of test rows; missing values are imputed (median + a "
         "missing-indicator column). (The 'all' row "
         "can differ from the validation table above in the third decimal: the Pipeline computes the same features "
         "with fit_transform, which stores the sparse matrix in a different order, and the lbfgs solver stops at a "
         "tolerance, so the result is not bit-identical.)\n")
L.append("## Overfitting demonstration (decision tree, entropy)\n")
L.append(f"Train vs val macro-F1 for max_depth 1..25 (`reports/figures/s8_effort_tree_depth_curve.png`). "
         f"Depth 1: train {f3(curve['train_macro_f1'][0])} / val {f3(curve['val_macro_f1'][0])}; best val at depth "
         f"{best_depth}: train {f3(curve['train_macro_f1'][best_depth - 1])} / val {f3(curve['val_macro_f1'][best_depth - 1])}; "
         f"depth 25: train {f3(curve['train_macro_f1'][-1])} / val {f3(curve['val_macro_f1'][-1])}. "
         "As the tree gets deeper the training score keeps rising towards 1 (it memorises the training rows) "
         "while the validation score stops improving and falls. The growing gap between the two curves is how we "
         "detect overfitting; the depth where val peaks is where to stop. (This curve uses no min_samples_leaf, so its "
         "best depth can differ from the tuned tree in the table above, which also requires 5 rows per leaf.)\n")
L.append("## Regression view: predicting log1p(lines changed)\n")
s = reg["simple_linear_log_body_len"]
L.append(f"**Simple linear regression** (one input, y ~ log_body_len): slope {s['slope']:.3f}, intercept "
         f"{s['intercept']:.3f}, R^2 train {f3(s['train']['r2'])}, val {f3(s['val']['r2'])}. R^2 is the share of the "
         "variance of y explained by the line (1 = perfect, 0 = no better than predicting the mean, negative = worse "
         "than the mean).\n")
L.append("| regressor (all features) | val R^2 | val MSE | val MAE | train R^2 | bucketed val macro-F1 |\n|---|---|---|---|---|---|")
for k, v in reg["models_val"].items():
    extra = f" (alpha={v['best_alpha']})" if "best_alpha" in v else ""
    L.append(f"| {k}{extra} | {f3(v['r2'])} | {f3(v['mse'])} | {f3(v['mae'])} | {f3(v['train']['r2'])} | "
             f"{f3(v['bucketed_val']['macro_f1'])} |")
la = reg["models_val"]["lasso"]
L.append(f"\n* **Least squares** (`LinearRegression`) minimises MSE; if the noise is Gaussian this is exactly the "
         "maximum-likelihood estimate, which is why MSE is the 'default' regression loss.")
if reg["models_val"]["ridge"]["best_alpha"] <= 0.1 or la["best_alpha"] <= 0.001:
    ls = reg["models_val"]["linear_least_squares"]
    L.append(f"* Small alphas won on val: with {la['n_coefficients']} dense inputs and {len(tr)} rows, plain least "
             f"squares overfits only mildly (train R^2 {ls['train']['r2']:.3f} vs val {ls['r2']:.3f}; part of that gap "
             "is the time shift between train and val), so strong regularisation only removes useful signal.")
L.append(f"* **Ridge** (L2) shrinks all coefficients; **Lasso** (L1) set **{la['n_zero_coefficients']} of "
         f"{la['n_coefficients']}** coefficients exactly to zero at alpha={la['best_alpha']} - embedded feature selection. "
         "Zeros per alpha (stronger penalty = fewer features kept): "
         + ", ".join(f"alpha {g['alpha']}: {g['n_zero_coefficients']} zero (val R^2 {g['val_r2']:.3f})"
                     for g in la["alpha_grid"]) + ".")
L.append("* **SGDRegressor** compares loss functions with the same optimiser (stochastic gradient descent): "
         "`squared_error` = MSE, `huber` (epsilon=1.0 in log-lines units: squared for small errors, linear for big "
         "ones, so outliers pull less), `epsilon_insensitive` with epsilon=0 = absolute error (MAE), which aims at "
         "the median rather than the mean."
         + (" All three SGD runs score below the exact least-squares solution on val R^2: SGD takes noisy steps "
            "with a shrinking learning rate and stops before reaching the optimum, and it also adds a small L2 "
            "penalty, so this compares the losses under one optimiser rather than finding the best line."
            if all(reg["models_val"][k]["r2"] < reg["models_val"]["linear_least_squares"]["r2"]
                   for k in ("sgd_mse", "sgd_huber", "sgd_mae")) else ""))
rv = reg["residuals_val"]
L.append(f"* **Checking model adequacy** (`reports/figures/s8_effort_residuals.png`, best regressor {best_reg}): "
         f"residual mean {rv['mean']:.3f}, std {rv['std']:.3f}, correlation with fitted {rv['corr_with_fitted']:.3f}. "
         "A good linear model shows a structureless cloud around 0 with constant spread and a roughly bell-shaped "
         "histogram. A funnel shape would mean the error grows with the prediction (non-constant variance); a curve "
         "would mean a missing non-linear effect; a skewed or two-humped histogram would mean the Gaussian-noise "
         "assumption behind least squares does not hold. A clear slope (residuals above 0 at one end, below at the "
         "other) is regression to the mean: the model is too timid and predicts close to the average. The thin "
         "diagonal stripes in the lower-left of the scatter are not a modelling problem: rows whose fix changed "
         "exactly 0, 1, 2, ... lines have the same true y, so their residual (y - fitted) falls on a line of slope -1.")
L.append(f"* Test (refit on train+val, {rt['model']}): R^2 {f3(rt['r2'])}, MSE {f3(rt['mse'])}, MAE {f3(rt['mae'])}.\n")
L.append("## Caveats\n")
L.append("* Fix size is noisy: the same issue can be fixed in 10 lines or 300 depending on the contributor, tests, "
         "and refactoring, so a modest macro-F1 is expected. Text alone rarely says how big a change will be.")
L.append("* Only merged PRs have an effort label, so the model learns 'size of fixes that got merged'.")
L.append("* `self_issue` (the PR author also opened the issue) is left out on purpose: it depends on who fixes the "
         "issue, i.e. it is an author feature. In the app the author is the user, who has rarely opened the issue.")
L.append("* Test rows are touched once for the chosen model. The test columns of the ablation table and the "
         "regression->bucket test row are extra read-outs for the report; none of them was used for any choice.")
ll_bal, ll_unw = cands["logreg_multinomial"]["log_loss"], cands["logreg_unweighted"]["log_loss"]
L.append("* class_weight='balanced' (and oversampling for the MLP) raise minority-class recall, but in principle "
         "make the probabilities behave as if the classes were equally common, which can hurt calibration. Here "
         f"the val log loss of logistic regression is {ll_bal:.3f} balanced vs {ll_unw:.3f} unweighted"
         + (" - balanced is NOT worse on val, probably because val has more large fixes than train (the class mix "
            "drifts towards the rarer classes over time)." if ll_bal <= ll_unw else
            " - the balanced model pays a small calibration cost."))
L.append("* The MLP's early stopping uses a random 10% of the training rows internally; this only decides when "
         "to stop training, all model selection is on the time-based val split.")
L.append("* kNN has no class_weight; it is left unweighted.")
L.append("* liblinear may warn that the hinge-loss SVM did not fully converge for the largest C in its grid; the "
         "SVM gives no probabilities and is not deployed, so this does not affect the shipped model.")
L.append(f"* To keep run time under ~10 minutes, {', '.join(SLOW_MODELS)} were tuned on at most {SLOW_MAX_ROWS} random "
         f"train rows (used here: {len(slow_idx)}), which may slightly handicap them. The deployed model is always "
         "refit on all train+val rows.")
L.append("* Results are on the current data slice and will change when the full dataset is built.\n")
L.append("## Syllabus topics covered (and where)\n")
L.append("| topic | where in `pipeline/s8_effort.py` |\n|---|---|")
L.append("| Categorical cross-entropy (softmax) | `LogisticRegression` (multinomial by default with lbfgs). With integer "
         "class labels this is what deep-learning libraries call *sparse* categorical cross-entropy |")
L.append("| Hinge loss, SVM | `LinearSVC(loss='hinge')` |")
L.append("| MSE, MAE, Huber losses | `SGDRegressor(loss='squared_error' / 'epsilon_insensitive', epsilon=0 / 'huber')`, "
         "`mean_squared_error`, `mean_absolute_error` |")
L.append("| Stochastic gradient descent, Adam | `SGDRegressor`; `MLPClassifier(solver='adam')` |")
L.append("| Linear regression (simple, multiple), least squares, maximum likelihood, R^2 | `LinearRegression`, `r2_score` |")
L.append("| Checking model adequacy | residual-vs-fitted plot and residual histogram |")
L.append("| Regularisation (ridge, lasso), feature selection | `Ridge`, `Lasso` (zero coefficients) |")
L.append("| Overfitting and how to detect it | decision-tree depth curve (train vs val) |")
L.append("| Logistic regression | `LogisticRegression` |")
L.append("| Naive Bayes | `MultinomialNB`, `ComplementNB` |")
L.append("| k-nearest neighbours, distance measures | `KNeighborsClassifier` (Euclidean on scaled features) |")
L.append("| Decision trees, information gain, ID3 | `DecisionTreeClassifier(criterion='entropy')` |")
L.append("| Ensembles: bagging, random forest, boosting | `BaggingClassifier`, `RandomForestClassifier`, "
         "`AdaBoostClassifier`, `HistGradientBoostingClassifier` |")
L.append("| Neural networks (MLP, backpropagation) | `MLPClassifier` |")
L.append("| Confusion matrix | `confusion_matrix`, `s8_effort_confusion.png` |")
L.append("| Preprocessing: missing data, scaling, encoding, feature engineering, dimensionality reduction | "
         "`make_preprocessor` (median imputation + indicator, `StandardScaler`, `OneHotEncoder`, TF-IDF, `TruncatedSVD`), "
         "`add_engineered` (log transforms of skewed counts) |")
L.append("| Imbalanced data (oversampling) | `class_weight='balanced'`; `oversample()` (random oversampling with `resample`) for the MLP |")
L.append("| Train/test splitting | time-based train / val / test from `prism/splits.py` |")
with open(REPORTS / f"{NAME}.md", "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
log(f"done in {report['seconds_total']}s -> reports/{NAME}.json, reports/{NAME}.md, models/effort.joblib")
