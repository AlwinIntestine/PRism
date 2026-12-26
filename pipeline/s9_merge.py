"""Step 9: merge likelihood. Estimate P(merged | a PR is submitted for this issue).

What it does, in plain words
----------------------------
Our dataset only contains issues that received a pull request (PR). So the question this model
answers is: "IF someone submits a PR for this issue, how likely is it to be merged?" (not "will
anybody ever fix this issue").

Main population = PRs by OUTSIDE contributors (author_insider == 0). PRISM recommends issues to
outsiders, and maintainers' own PRs are merged ~80-85% of the time, so mixing them in would teach the
model mostly "is the author a maintainer?". The same pipeline is also run on ALL PRs for comparison.

Steps (all model choices are made on the VALIDATION split; the TEST split is used once at the end):
  1. baselines: majority class, good-first-issue label alone, repo outsider merge rate alone,
     logistic regression on the repo columns only
  2. candidates from the syllabus classification list, each with a tiny hyper-parameter grid
  3. feature selection (SelectKBest chi2 on the TF-IDF block) and SVD size for the best dense model
  4. imbalanced data: none / class_weight / random oversampling / random undersampling
  5. refit the chosen configuration on train+val, evaluate once on test, ablations, figures
  6. save models/merge.joblib, reports/s9_merge.json and reports/s9_merge.md

Run:  python pipeline/s9_merge.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")   # cap threads (HistGradientBoosting, BLAS): other jobs share this machine
import json
import pathlib
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")  # write PNG files, no window
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, recall_score, roc_auc_score, roc_curve)
from sklearn.naive_bayes import ComplementNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from prism.config import DATA, FIGURES, MODELS, RANDOM_STATE, REPORTS  # noqa: E402
from prism.features import TEXT_COL, add_engineered, make_preprocessor  # noqa: E402

NAME = "s9_merge"
N_JOBS = 4                   # other scripts train on the same machine
SVD_K = 100                  # default SVD size for trees / kNN / MLP (compared with 50 and 300 later)
PREFER_LR_WITHIN = 0.01      # if logistic regression is this close (val AUC) to the best model, take LR:
                             # it is calibrated, interpretable and the val set is small (AUC noise ~0.02)
N_BOOT = 1000                # bootstrap resamples for confidence intervals on test AUC
np.random.seed(RANDOM_STATE)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")   # e.g. chi2 on empty columns

# palette (light surface) for the figures
C_MAIN, C_B1, C_B2, C_B3, C_GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"


# ====================================================================== data
def load_data():
    df = pd.read_pickle(DATA / "pairs.pkl")
    df = df[df["split"].isin(["train", "val", "test"])].copy()   # 'drop' rows = repeated issues
    df = add_engineered(df)
    df["merged"] = df["merged"].astype(int)
    return df


def add_cluster_columns(df):
    """OPTIONAL: one-hot repo cluster from the as-of-t repo stats of each row (another agent's model).

    Returns (df, cluster_cols, note). If the clustering model is not there yet we skip it.
    """
    path = MODELS / "repo_clusters.joblib"
    try:
        from prism.clustering import assign_repo_cluster
    except ImportError:
        return df, [], "prism/clustering.py not found: '+cluster' ablation skipped"
    if not path.exists():
        return df, [], "models/repo_clusters.joblib not found yet: '+cluster' ablation skipped"
    bundle = joblib.load(path)
    ids, _ = assign_repo_cluster(bundle, df)      # each row's OWN as-of-t stats -> no look-ahead
    df = df.copy()
    cols = []
    for k in list(range(len(bundle["centers"]))) + [-1]:     # -1 = "not enough history"
        col = f"cluster_{k}" if k >= 0 else "cluster_unknown"
        df[col] = (ids == k).astype(int)
        cols.append(col)
    return df, cols, f"cluster model found ({len(bundle['centers'])} clusters + unknown)"


# ====================================================================== metrics
def metrics(y, score, is_proba=True, threshold=0.5):
    """All the numbers we report for one model on one split.

    score: probability of 'merged' (is_proba=True) or any ranking score (e.g. decision_function).
    Log loss / Brier only make sense for probabilities. Threshold-based metrics use `threshold`.
    'not merged' (class 0) is the minority class in training, so we report its recall and F1.
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    out = {"n": int(len(y)), "merge_rate": float(y.mean()),
           "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(score)) > 1 else 0.5}
    if is_proba:
        p = np.clip(score, 1e-6, 1 - 1e-6)
        out["log_loss"] = float(log_loss(y, p, labels=[0, 1]))
        out["brier"] = float(brier_score_loss(y, p))
        out["mean_pred"] = float(p.mean())
    else:
        out["log_loss"] = out["brier"] = out["mean_pred"] = None
    out["threshold"] = float(threshold)
    out["accuracy"] = float(accuracy_score(y, pred))
    out["balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
    out["f1_not_merged"] = float(f1_score(y, pred, pos_label=0, zero_division=0))
    out["recall_not_merged"] = float(recall_score(y, pred, pos_label=0, zero_division=0))
    return out


def model_score(pipe, X):
    """Probability of merged if the model has predict_proba, else the decision function (Perceptron)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1], True
    return pipe.decision_function(X), False


def best_threshold(y, p):
    """Threshold that maximises balanced accuracy (chosen on VALIDATION, then reused on test)."""
    grid = np.unique(np.round(p, 3))
    scores = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def bootstrap_auc(y, scores, n_boot=N_BOOT, seed=RANDOM_STATE):
    """95% bootstrap interval of AUC for each score, plus of the difference to the first score.

    The same resampled rows are used for every model (paired bootstrap), so the difference interval
    tells us whether model 1 really beats the others on this test set or the gap could be noise.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    names = list(scores)
    aucs = {n: [] for n in names}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for n in names:
            s = np.asarray(scores[n])[idx]
            aucs[n].append(roc_auc_score(y[idx], s) if len(np.unique(s)) > 1 else 0.5)
    first = np.array(aucs[names[0]])
    out = {}
    for n in names:
        a = np.array(aucs[n])
        out[n] = {"auc_ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]}
        if n != names[0]:
            d = first - a
            out[n]["diff_vs_chosen_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return out


# ====================================================================== resampling (training split only)
def resample(train, how, seed=RANDOM_STATE):
    """Random over/under-sampling with numpy. Never applied to val or test.

    over : duplicate random 'not merged' rows (with replacement) until both classes are equal
    under: drop random 'merged' rows (without replacement) until both classes are equal
    """
    if how in ("none", "balanced"):
        return train
    rng = np.random.default_rng(seed)
    y = train["merged"].to_numpy()
    counts = np.bincount(y, minlength=2)
    minority, majority = int(np.argmin(counts)), int(np.argmax(counts))
    min_idx, maj_idx = np.where(y == minority)[0], np.where(y == majority)[0]
    if how == "over":
        extra = rng.choice(min_idx, size=len(maj_idx) - len(min_idx), replace=True)
        keep = np.concatenate([np.arange(len(train)), extra])
    elif how == "under":
        keep = np.concatenate([min_idx, rng.choice(maj_idx, size=len(min_idx), replace=False)])
    else:
        raise ValueError(how)
    return train.iloc[np.sort(keep)]


def set_balanced(pipe):
    """Turn on class_weight='balanced' (loss of each class weighted by 1 / its frequency), if possible."""
    clf = pipe.named_steps["clf"]
    if "class_weight" in clf.get_params():
        pipe.set_params(clf__class_weight="balanced")
        return True
    if isinstance(clf, CalibratedClassifierCV) and "class_weight" in clf.estimator.get_params():
        pipe.set_params(clf__estimator__class_weight="balanced")
        return True
    return False


# ====================================================================== candidate models
def sparse_pre(**kw):
    """TF-IDF (sparse) + numbers: for linear models."""
    return make_preprocessor(svd_components=None, **kw)


def dense_pre(k=SVD_K, **kw):
    """TF-IDF -> SVD(k) (dense) + numbers: for trees, kNN, Gaussian NB and the MLP."""
    return make_preprocessor(svd_components=k, **kw)


def chi2_pre(k, **kw):
    """Like sparse_pre, but keep only the k TF-IDF words with the highest chi-square score vs 'merged'."""
    pre = make_preprocessor(svd_components=None, **kw)
    tfidf = pre.transformers[0][1]
    pre.set_params(text=Pipeline([("tfidf", tfidf), ("chi2", SelectKBest(chi2, k=k))]))
    return pre


def lr(C, l1=False):
    # l1_ratio=0 -> ridge (L2) penalty, l1_ratio=1 -> lasso (L1) penalty (sets weak words to exactly 0
    # = embedded feature selection). liblinear supports both and is fast on sparse data.
    return LogisticRegression(C=C, l1_ratio=1.0 if l1 else 0.0, solver="liblinear", max_iter=2000,
                              random_state=RANDOM_STATE)


def candidates():
    """(name, family, factory) for every candidate. A factory builds a fresh unfitted Pipeline."""
    c = []
    for C in (0.03, 0.1, 0.3, 1.0, 3.0):
        c.append((f"logreg_l2 C={C}", "logreg_l2", lambda C=C: Pipeline([("pre", sparse_pre()), ("clf", lr(C))])))
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        c.append((f"logreg_l1 C={C}", "logreg_l1", lambda C=C: Pipeline([("pre", sparse_pre()), ("clf", lr(C, l1=True))])))
    for C in (0.003, 0.01, 0.1, 1.0):
        # hinge loss has no probabilities -> Platt scaling (sigmoid) fitted with 3-fold CV inside train
        c.append((f"linear_svc C={C}", "linear_svc", lambda C=C: Pipeline([
            ("pre", sparse_pre()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=C, max_iter=5000, random_state=RANDOM_STATE),
                                           method="sigmoid", cv=3))])))
    for a in (1e-4, 1e-3):
        c.append((f"perceptron alpha={a}", "perceptron", lambda a=a: Pipeline([
            ("pre", sparse_pre()),
            ("clf", Perceptron(penalty="l2", alpha=a, max_iter=50, random_state=RANDOM_STATE))])))
    for a in (0.1, 0.3, 1.0):
        # Complement NB needs non-negative counts -> TF-IDF text only
        c.append((f"complement_nb alpha={a}", "complement_nb", lambda a=a: Pipeline([
            ("pre", sparse_pre(issue=False, repo=False, author=False)), ("clf", ComplementNB(alpha=a))])))
    c.append(("gaussian_nb", "gaussian_nb", lambda: Pipeline([("pre", dense_pre()), ("clf", GaussianNB())])))
    for k in (15, 50, 150):
        c.append((f"knn k={k}", "knn", lambda k=k: Pipeline([
            ("pre", dense_pre()), ("clf", KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=N_JOBS))])))
    for d in (4, 6, 10):
        # criterion='entropy' -> splits chosen by information gain (the ID3 idea)
        c.append((f"decision_tree depth={d}", "decision_tree", lambda d=d: Pipeline([
            ("pre", dense_pre()),
            ("clf", DecisionTreeClassifier(criterion="entropy", max_depth=d, min_samples_leaf=20,
                                           random_state=RANDOM_STATE))])))
    for leaf in (1, 5):
        c.append((f"random_forest leaf={leaf}", "random_forest", lambda leaf=leaf: Pipeline([
            ("pre", dense_pre()),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt",
                                           n_jobs=N_JOBS, random_state=RANDOM_STATE))])))
    c.append(("bagging trees", "bagging", lambda: Pipeline([
        ("pre", dense_pre()),
        ("clf", BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=5), n_estimators=50,
                                  n_jobs=N_JOBS, random_state=RANDOM_STATE))])))
    for rate in (0.5, 1.0):
        c.append((f"adaboost lr={rate}", "adaboost", lambda rate=rate: Pipeline([
            ("pre", dense_pre()),
            ("clf", AdaBoostClassifier(n_estimators=200, learning_rate=rate, random_state=RANDOM_STATE))])))
    for leaves in (7, 15):
        c.append((f"hist_gb leaves={leaves}", "hist_gb", lambda leaves=leaves: Pipeline([
            ("pre", dense_pre()),
            ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=leaves,
                                                   l2_regularization=1.0, early_stopping=False,
                                                   random_state=RANDOM_STATE))])))
    for a in (1e-3, 1e-1):
        # MLP trained with Adam on log loss (backpropagation); early stopping on a 10% inner split
        c.append((f"mlp alpha={a}", "mlp", lambda a=a: Pipeline([
            ("pre", dense_pre()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64,), alpha=a, max_iter=300, early_stopping=True,
                                  random_state=RANDOM_STATE))])))
    return c


# ====================================================================== helpers
def fit_eval(pipe, train, evals, threshold=0.5):
    """Fit on `train`, return {split_name: metrics} for every DataFrame in `evals`."""
    pipe.fit(train, train["merged"])
    out = {}
    for name, d in evals.items():
        s, is_p = model_score(pipe, d)
        out[name] = metrics(d["merged"], s, is_p, threshold if is_p else 0.0)
    return out


def baselines(train, evals, med_rate):
    """The simple guesses a real model has to beat. Returns ({split: {baseline: metrics}}, test scores)."""
    out = {name: {} for name in evals}
    scores = {}
    rate = train["merged"].mean()
    repo_lr = Pipeline([("pre", make_preprocessor(text=False, issue=False, author=False)),
                        ("clf", lr(1.0))]).fit(train, train["merged"])
    for name, d in evals.items():
        y = d["merged"]
        s_major = np.full(len(d), rate)                                    # same probability for everyone
        s_gfi = d["label_gfi"].to_numpy(dtype=float)                       # 1 = good first issue
        s_repo = d["repo_outsider_merge_rate"].fillna(med_rate).to_numpy()  # repo track record only
        s_repo_lr = repo_lr.predict_proba(d)[:, 1]
        out[name]["majority"] = metrics(y, s_major)
        out[name]["gfi_label"] = metrics(y, s_gfi, is_proba=False, threshold=0.5)
        out[name]["repo_outsider_rate"] = metrics(y, s_repo)
        out[name]["repo_logreg"] = metrics(y, s_repo_lr)
        scores[name] = {"majority": s_major, "gfi_label": s_gfi, "repo_outsider_rate": s_repo,
                        "repo_logreg": s_repo_lr}
    return out, scores


def build_chosen(cfg, **pre_kw):
    """Rebuild the chosen configuration (optionally with some feature groups switched off)."""
    if cfg["pre"] == "sparse":
        pre = sparse_pre(**pre_kw)
    elif cfg["pre"] == "chi2":
        pre = chi2_pre(cfg["chi2_k"], **pre_kw) if pre_kw.get("text", True) else sparse_pre(**pre_kw)
    else:
        pre = dense_pre(cfg["svd_k"], **pre_kw)
    pipe = cfg["factory"]()
    pipe.steps[0] = ("pre", pre)
    if cfg["imbalance"] == "balanced":
        set_balanced(pipe)
    return pipe


def fit_cfg(cfg, train, **pre_kw):
    """Fit the chosen config, applying its resampling to the training rows only.

    cfg["pre_kw"] holds the chosen feature settings (e.g. the cluster columns); pre_kw overrides them
    for the ablations.
    """
    pipe = build_chosen(cfg, **{**cfg.get("pre_kw", {}), **pre_kw})
    tr = resample(train, cfg["imbalance"])
    return pipe.fit(tr, tr["merged"])


def r3(x):
    return None if x is None else round(float(x), 3)


# ====================================================================== main
def main():
    t0 = time.time()
    df = load_data()
    df, cluster_cols, cluster_note = add_cluster_columns(df)
    print(cluster_note)

    # ---------------- merge rate per split (drift) and populations
    drift = {}
    for pop, d in (("outsider", df[df.author_insider == 0]), ("all", df), ("insider", df[df.author_insider == 1])):
        drift[pop] = {s: {"n": int((d.split == s).sum()), "merge_rate": float(d.loc[d.split == s, "merged"].mean())}
                      for s in ("train", "val", "test")}
    quarterly = (df.assign(q=df["pr_created"].dt.tz_localize(None).dt.to_period("Q").astype(str),
                           pop=np.where(df.author_insider == 1, "insider", "outsider"))
                 .groupby(["q", "pop"])["merged"].agg(["mean", "size"]).reset_index())
    print(json.dumps(drift, indent=1))

    out = (df.author_insider == 0)
    train, val, test = (df[out & (df.split == s)] for s in ("train", "val", "test"))
    trainval = pd.concat([train, val])
    med_rate_train = float(train["repo_outsider_merge_rate"].median())
    med_rate_trainval = float(trainval["repo_outsider_merge_rate"].median())
    if np.isnan(med_rate_train):
        med_rate_train = med_rate_trainval = float(train["merged"].mean())

    # quarterly outsider merge rate (quarters with >= 20 PRs) -> stated in the report instead of guessed
    q_out = quarterly[(quarterly["pop"] == "outsider") & (quarterly["size"] >= 20)]
    report = {"task": "P(merged | a PR is submitted), outside contributors", "population": "outsider",
              "rows": drift, "cluster_note": cluster_note,
              "quarterly_outsider": [{"quarter": q, "n": int(n), "merge_rate": float(m)}
                                     for q, m, n in zip(q_out["q"], q_out["mean"], q_out["size"])],
              # how many repos have ANY repo statistics in data/pairs.pkl (needs the step-3 PR history)
              "repos_total": int(df["repo"].nunique()),
              "repos_with_repo_stats": int((df.groupby("repo")["repo_n_prs_year"].max() > 0).sum()),
              "repo_stats_missing_share": {s: float(d["repo_history_missing"].fillna(1).mean())
                                           for s, d in (("train", train), ("val", val), ("test", test))}}

    # ---------------- 1. baselines on val (fit on train)
    base_val, _ = baselines(train, {"val": val}, med_rate_train)
    report["baselines_val"] = base_val["val"]
    print("baselines val:", {k: r3(v["roc_auc"]) for k, v in base_val["val"].items()})

    # ---------------- 2. candidates on val
    cand_results = []
    for name, family, factory in candidates():
        t = time.time()
        pipe = factory()
        res = fit_eval(pipe, train, {"val": val})["val"]
        res.update(name=name, family=family, seconds=round(time.time() - t, 1))
        cand_results.append((res, factory))
        print(f"  {name:28s} val AUC {res['roc_auc']:.3f}  ({res['seconds']}s)")
    report["candidates_val"] = [r for r, _ in cand_results]

    # best configuration per family (by val AUC)
    best_per_family = {}
    for res, factory in cand_results:
        f = res["family"]
        if f not in best_per_family or res["roc_auc"] > best_per_family[f][0]["roc_auc"]:
            best_per_family[f] = (res, factory)
    ranking = sorted(best_per_family.values(), key=lambda rf: -rf[0]["roc_auc"])
    best_res, best_factory = ranking[0]

    # ---------------- 3a. SelectKBest(chi2) for logistic regression (best L2 C)
    lr_res, lr_factory = best_per_family["logreg_l2"]
    C_best = lr_factory().named_steps["clf"].C
    chi2_results = []
    for k in (500, 2000, 5000):
        pipe = Pipeline([("pre", chi2_pre(k)), ("clf", lr(C_best))])
        res = fit_eval(pipe, train, {"val": val})["val"]
        res.update(name=f"logreg_l2 C={C_best} + chi2 k={k}", k=k)
        chi2_results.append(res)
        print(f"  chi2 k={k}: val AUC {res['roc_auc']:.3f}")
    report["chi2_selection_val"] = chi2_results
    best_chi2 = max(chi2_results, key=lambda r: r["roc_auc"])

    # ---------------- 3b. SVD size for the best dense (SVD-based) family
    dense_families = ["gaussian_nb", "knn", "decision_tree", "random_forest", "bagging", "adaboost", "hist_gb", "mlp"]
    best_dense_res, best_dense_factory = max((best_per_family[f] for f in dense_families),
                                             key=lambda rf: rf[0]["roc_auc"])
    svd_results = []
    for k in (50, 100, 300):
        pipe = best_dense_factory()
        pipe.steps[0] = ("pre", dense_pre(k))
        res = fit_eval(pipe, train, {"val": val})["val"]
        res.update(name=f"{best_dense_res['name']} svd={k}", k=k)
        svd_results.append(res)
        print(f"  {best_dense_res['name']} SVD k={k}: val AUC {res['roc_auc']:.3f}")
    report["svd_size_val"] = svd_results
    best_svd = max(svd_results, key=lambda r: r["roc_auc"])

    # ---------------- choose: best val AUC over all options; prefer logistic regression if it is close
    options = [{"name": r["name"], "family": r["family"], "val_auc": r["roc_auc"], "factory": f,
                "pre": "dense" if r["family"] in dense_families else "sparse", "svd_k": SVD_K}
               for r, f in best_per_family.values() if r["family"] != "complement_nb"]   # NB is text-only
    options.append({"name": best_chi2["name"], "family": "logreg_l2", "val_auc": best_chi2["roc_auc"],
                    "factory": lr_factory, "pre": "chi2", "chi2_k": best_chi2["k"]})
    options.append({"name": best_svd["name"], "family": best_dense_res["family"], "val_auc": best_svd["roc_auc"],
                    "factory": best_dense_factory, "pre": "dense", "svd_k": best_svd["k"]})
    options.sort(key=lambda o: -o["val_auc"])
    top = options[0]
    lr_options = [o for o in options if o["family"] in ("logreg_l2", "logreg_l1")]
    chosen = top
    why = f"highest validation AUC ({top['val_auc']:.3f})"
    if top["family"] not in ("logreg_l2", "logreg_l1") and lr_options and \
            top["val_auc"] - lr_options[0]["val_auc"] <= PREFER_LR_WITHIN:
        chosen = lr_options[0]
        why = (f"logistic regression is within {PREFER_LR_WITHIN} val AUC of the best model "
               f"({top['name']}, {top['val_auc']:.3f} vs {chosen['val_auc']:.3f}); we prefer it because it is "
               f"calibrated, interpretable and the validation set is too small to separate them")
    print("chosen:", chosen["name"], "-", why)

    # ---------------- 4. imbalanced data for the chosen configuration
    imb_results = {}
    for how in ("none", "balanced", "over", "under"):
        cfg = dict(chosen, imbalance=how)
        if how == "balanced" and not set_balanced(cfg["factory"]()):
            imb_results[how] = "not supported by this model"
            continue
        pipe = fit_cfg(cfg, train)
        s, is_p = model_score(pipe, val)
        imb_results[how] = metrics(val["merged"], s, is_p, 0.5 if is_p else 0.0)
        print(f"  imbalance={how}: val AUC {imb_results[how]['roc_auc']:.3f} log loss {r3(imb_results[how]['log_loss'])}")
    report["imbalance_val"] = imb_results
    valid = {k: v for k, v in imb_results.items() if isinstance(v, dict)}
    if all(v["log_loss"] is not None for v in valid.values()):
        imbalance = min(valid, key=lambda k: valid[k]["log_loss"])   # log loss checks ranking AND calibration
        imb_why = "lowest validation log loss (AUC hardly changes; log loss also rewards calibration)"
    else:
        imbalance = max(valid, key=lambda k: valid[k]["roc_auc"])
        imb_why = "highest validation AUC (model has no probabilities)"
    chosen["imbalance"] = imbalance

    # ---------------- val predictions of the final config -> threshold (balanced accuracy on val)
    pipe_tr = fit_cfg(chosen, train)
    p_val, chosen_is_proba = model_score(pipe_tr, val)
    threshold = best_threshold(val["merged"].to_numpy(), p_val)
    val_metrics = metrics(val["merged"], p_val, chosen_is_proba, threshold)
    val_metrics_05 = metrics(val["merged"], p_val, chosen_is_proba, 0.5 if chosen_is_proba else 0.0)
    report["chosen"] = {"name": chosen["name"], "family": chosen["family"], "preprocessing": chosen["pre"],
                        "svd_k": chosen.get("svd_k") if chosen["pre"] == "dense" else None,
                        "chi2_k": chosen.get("chi2_k") if chosen["pre"] == "chi2" else None,
                        "imbalance": imbalance, "why": why, "imbalance_why": imb_why,
                        "threshold": threshold, "threshold_why": "maximises balanced accuracy on validation",
                        "val_metrics_at_threshold": val_metrics, "val_metrics_at_0.5": val_metrics_05}

    # ---------------- optional repo cluster: keep it only if it helps on VALIDATION
    uses_cluster = False
    cluster_val = None
    if cluster_cols:
        s_c, _ = model_score(fit_cfg(chosen, train, extra_numeric=tuple(cluster_cols)), val)
        cluster_val = float(roc_auc_score(val["merged"], s_c))
        uses_cluster = cluster_val > val_metrics["roc_auc"] + 0.005     # must help by more than noise-ish
        if uses_cluster:
            chosen["pre_kw"] = {"extra_numeric": tuple(cluster_cols)}
            pipe_tr = fit_cfg(chosen, train)
            p_val, _ = model_score(pipe_tr, val)
            threshold = best_threshold(val["merged"].to_numpy(), p_val)
            val_metrics = metrics(val["merged"], p_val, chosen_is_proba, threshold)
            val_metrics_05 = metrics(val["merged"], p_val, chosen_is_proba, 0.5 if chosen_is_proba else 0.0)
            report["chosen"].update(threshold=threshold, val_metrics_at_threshold=val_metrics,
                                    **{"val_metrics_at_0.5": val_metrics_05})
    report["chosen"]["uses_cluster"] = uses_cluster
    report["chosen"]["cluster_val_auc"] = cluster_val
    print("uses_cluster:", uses_cluster, cluster_val)

    # ---------------- 5. refit on train+val, evaluate ONCE on test
    final = fit_cfg(chosen, trainval)
    p_test, _ = model_score(final, test)
    test_metrics = metrics(test["merged"], p_test, chosen_is_proba, threshold)
    test_metrics_05 = metrics(test["merged"], p_test, chosen_is_proba, 0.5 if chosen_is_proba else 0.0)
    base_test, base_scores = baselines(trainval, {"test": test}, med_rate_trainval)
    report["test"] = {"chosen_at_threshold": test_metrics, "chosen_at_0.5": test_metrics_05,
                      "baselines": base_test["test"]}
    boot_scores = {"chosen": p_test, **base_scores["test"]}
    report["test_bootstrap"] = bootstrap_auc(test["merged"].to_numpy(), boot_scores)
    print(f"TEST: chosen AUC {test_metrics['roc_auc']:.3f}; baselines",
          {k: r3(v["roc_auc"]) for k, v in base_test["test"].items()})

    # ---------------- ablations (train -> val AUC; train+val -> test AUC)
    variants = {"all": {}, "-text": {"text": False}, "-repo": {"repo": False}, "-issue": {"issue": False},
                "-author": {"author": False}, "text only": {"issue": False, "repo": False, "author": False},
                "repo only": {"text": False, "issue": False, "author": False}}
    if cluster_cols and uses_cluster:
        variants["-cluster"] = {"extra_numeric": ()}
    elif cluster_cols:
        variants["+cluster"] = {"extra_numeric": tuple(cluster_cols)}
    ablations = {}
    for vname, kw in variants.items():
        if vname == "all":
            ablations[vname] = {"val_auc": val_metrics["roc_auc"], "test_auc": test_metrics["roc_auc"]}
        else:
            v_s, _ = model_score(fit_cfg(chosen, train, **kw), val)
            t_s, _ = model_score(fit_cfg(chosen, trainval, **kw), test)
            ablations[vname] = {"val_auc": float(roc_auc_score(val["merged"], v_s)),
                                "test_auc": float(roc_auc_score(test["merged"], t_s))}
        print(f"  ablation {vname:10s} val {ablations[vname]['val_auc']:.3f} test {ablations[vname]['test_auc']:.3f}")
    if not cluster_cols:
        ablations["+cluster"] = cluster_note
    report["ablations"] = ablations

    # ---------------- comparison: the same pipeline on ALL PRs (insiders included)
    tr_all, va_all, te_all = (df[df.split == s] for s in ("train", "val", "test"))
    trva_all = pd.concat([tr_all, va_all])
    med_all = trva_all["repo_outsider_merge_rate"].median()
    med_all = float(trva_all["merged"].mean()) if np.isnan(med_all) else float(med_all)
    pipe_all_tr = fit_cfg(chosen, tr_all)
    pipe_all = fit_cfg(chosen, trva_all)
    s_va, _ = model_score(pipe_all_tr, va_all)
    s_te, _ = model_score(pipe_all, te_all)
    s_te_out, _ = model_score(pipe_all, test)
    base_all, _ = baselines(trva_all, {"test": te_all}, med_all)
    report["all_prs_comparison"] = {
        "val": metrics(va_all["merged"], s_va, chosen_is_proba, threshold),
        "test": metrics(te_all["merged"], s_te, chosen_is_proba, threshold),
        "test_baselines": base_all["test"],
        "all_model_on_outsider_test": metrics(test["merged"], s_te_out, chosen_is_proba, threshold),
        "author_insider_alone_test_auc": float(roc_auc_score(te_all["merged"], te_all["author_insider"])),
    }

    # ---------------- figures
    figs = make_figures(test, p_test, base_scores["test"], threshold, final, chosen, trainval, quarterly)
    report["figures"] = figs

    # ---------------- bundle
    bundle_metrics = {"val_auc": val_metrics["roc_auc"], "test_auc": test_metrics["roc_auc"],
                      "test_log_loss": test_metrics["log_loss"], "test_brier": test_metrics["brier"],
                      "test_balanced_accuracy": test_metrics["balanced_accuracy"],
                      "train_val_merge_rate": float(trainval["merged"].mean()),   # the final model is fit on train+val
                      "test_baseline_auc": {k: v["roc_auc"] for k, v in base_test["test"].items()},
                      "n_train_val": int(len(trainval)), "n_test": int(len(test)), "model": chosen["name"],
                      "imbalance": imbalance}
    bundle = {"pipe": final, "population": "outsider", "threshold": threshold,
              "uses_cluster": uses_cluster, "cluster_cols": cluster_cols if uses_cluster else [],
              "metrics": bundle_metrics,
              "note": "input = add_engineered(DataFrame of issues); predict_proba(X)[:, 1] = P(merged | PR submitted)"}
    joblib.dump(bundle, MODELS / "merge.joblib")
    report["bundle"] = {k: v for k, v in bundle.items() if k != "pipe"}
    report["seconds"] = round(time.time() - t0, 1)

    with open(REPORTS / f"{NAME}.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=lambda o: None)
    write_markdown(report)
    print(f"done in {report['seconds']}s")


# ====================================================================== figures
def style(ax, title):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(alpha=0.25)


def top_coefficients(chosen, final, trainval):
    """Words / features with the largest logistic-regression weights.

    If the shipped model is a logistic regression we read its own weights (no refit); otherwise we fit a
    plain L2 logistic regression on train+val only for this figure.
    """
    if chosen["family"] in ("logreg_l2", "logreg_l1") and chosen["pre"] in ("sparse", "chi2"):
        pipe = final
    else:
        pipe = Pipeline([("pre", sparse_pre()), ("clf", lr(0.3))]).fit(trainval, trainval["merged"])
    names = pipe.named_steps["pre"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_.ravel()
    order = np.argsort(coef)
    neg = [(names[i], float(coef[i])) for i in order[:12]]
    pos = [(names[i], float(coef[i])) for i in order[::-1][:12]]
    return pos, neg


def make_figures(test, p_test, base_scores, threshold, final, chosen, trainval, quarterly):
    y = test["merged"].to_numpy()
    figs = {}

    # ROC curves on test
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, s, col in (("chosen model", p_test, C_MAIN), ("repo logreg", base_scores["repo_logreg"], C_B1),
                          ("repo outsider merge rate", base_scores["repo_outsider_rate"], C_B2),
                          ("good-first-issue label", base_scores["gfi_label"], C_B3)):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=col, lw=2, label=f"{label} (AUC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=C_GREY, lw=1.5, label="majority class (AUC 0.500)")
    ax.set_xlabel("false positive rate (not-merged PRs predicted merged)", color=INK2)
    ax.set_ylabel("true positive rate (merged PRs found)", color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax, "ROC on test, outside contributors")
    fig.tight_layout()
    figs["roc"] = f"reports/figures/{NAME}_roc_test.png"
    fig.savefig(FIGURES / f"{NAME}_roc_test.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)

    # confusion matrix on test at the val-chosen threshold
    pred = (p_test >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["not merged", "merged"])
    ax.set_yticks([0, 1], ["not merged", "merged"])
    ax.set_xlabel("predicted", color=INK2)
    ax.set_ylabel("actual", color=INK2)
    ax.set_title(f"Test confusion matrix (threshold {threshold:.2f} from val)", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    figs["confusion"] = f"reports/figures/{NAME}_confusion_test.png"
    fig.savefig(FIGURES / f"{NAME}_confusion_test.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)

    # calibration (reliability) curve on test
    frac, mean_pred = calibration_curve(y, p_test, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color=C_GREY, lw=1.5, label="perfect calibration")
    ax.plot(mean_pred, frac, "o-", color=C_MAIN, lw=2, ms=8, label="chosen model")
    ax.axhline(y.mean(), color=C_B1, lw=1.5, ls=":", label=f"test merge rate {y.mean():.2f}")
    ax.set_xlabel("mean predicted P(merged) in bin", color=INK2)
    ax.set_ylabel("actual share merged in bin", color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax, "Reliability curve on test")
    fig.tight_layout()
    figs["calibration"] = f"reports/figures/{NAME}_calibration_test.png"
    fig.savefig(FIGURES / f"{NAME}_calibration_test.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)

    # top logistic regression coefficients
    pos, neg = top_coefficients(chosen, final, trainval)
    items = neg[::-1] + pos[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    labels = [n.replace("text__", "word: ").replace("num__", "").replace("cat__", "") for n, _ in items]
    vals = [v for _, v in items]
    ax.barh(range(len(items)), vals, color=[C_MAIN if v > 0 else C_B1 for v in vals], height=0.7)
    ax.set_yticks(range(len(items)), labels, fontsize=8)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("logistic regression weight (right = more likely merged)", color=INK2)
    style(ax, "Strongest inputs (logistic regression, train+val)")
    fig.tight_layout()
    figs["coefficients"] = f"reports/figures/{NAME}_coefficients.png"
    fig.savefig(FIGURES / f"{NAME}_coefficients.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)
    figs["top_positive"] = pos
    figs["top_negative"] = neg

    # merge rate over time (distribution shift)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for pop, col in (("outsider", C_MAIN), ("insider", C_B1)):
        q = quarterly[(quarterly["pop"] == pop) & (quarterly["size"] >= 20)]
        ax.plot(q["q"], q["mean"], "o-", color=col, lw=2, ms=6, label=f"{pop} PRs")
    ax.set_ylim(0, 1)
    ax.set_ylabel("share merged", color=INK2)
    ax.tick_params(axis="x", rotation=60, labelsize=7)
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Merge rate per quarter (quarters with >= 20 PRs)")
    fig.tight_layout()
    figs["drift"] = f"reports/figures/{NAME}_merge_rate_by_quarter.png"
    fig.savefig(FIGURES / f"{NAME}_merge_rate_by_quarter.png", dpi=130, facecolor="#fcfcfb")
    plt.close(fig)
    return figs


# ====================================================================== markdown report
def write_markdown(r):
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"   # noqa: E731
    ch, te, cv = r["chosen"], r["test"], r["chosen"]["val_metrics_at_threshold"]
    tm = te["chosen_at_threshold"]
    L = []
    L.append("# Merge likelihood (step 9): P(merged | a PR is submitted)\n")
    L.append("Script: `pipeline/s9_merge.py` | model: `models/merge.joblib` | numbers: `reports/s9_merge.json`\n")
    L.append("## What the model answers\n")
    L.append("The dataset only contains issues that **received a pull request**, so this model answers "
             "*\"if someone submits a PR for this issue, how likely is it to be merged?\"*. It cannot say whether an "
             "issue will attract a PR at all. The main model is trained and tested on PRs by **outside "
             "contributors** (author is not OWNER/MEMBER/COLLABORATOR), because PRISM recommends issues to "
             "outsiders and maintainers' own PRs are merged most of the time. Label: `merged` (1 = merged, "
             "0 = closed without merge). Split by time (train < 2025-07-01 <= val < 2026-01-01 <= test).\n")
    L.append("## Rows and merge rate per split (distribution shift)\n")
    L.append("| population | train n | train merged | val n | val merged | test n | test merged |")
    L.append("|---|---|---|---|---|---|---|")
    for pop, d in r["rows"].items():
        L.append(f"| {pop} | {d['train']['n']} | {d['train']['merge_rate']:.1%} | {d['val']['n']} | "
                 f"{d['val']['merge_rate']:.1%} | {d['test']['n']} | {d['test']['merge_rate']:.1%} |")
    o = r["rows"]["outsider"]
    L.append(f"\nThe outsider merge rate falls from {o['train']['merge_rate']:.1%} (train) to "
             f"{o['val']['merge_rate']:.1%} (val) and {o['test']['merge_rate']:.1%} (test). This is a real "
             "distribution shift (prior / label shift): later PRs are merged less often. Part of it is probably "
             "real (more drive-by PRs, busier maintainers), part is a collection artefact (the most recent PRs "
             "that were closed quickly are more often rejections; slow merges of recent PRs may still be open "
             "and so are missing). A model trained on the past tends to be **over-optimistic on the future**. "
             f"On test the shipped model's average prediction is {f3(tm['mean_pred'])} against a real rate of "
             f"{tm['merge_rate']:.3f} ({'too high' if (tm['mean_pred'] or 0) > tm['merge_rate'] else 'not too high'}). "
             "AUC (ranking) is not affected by a shift in the base rate, but calibration and the threshold are. See "
             "`reports/figures/s9_merge_merge_rate_by_quarter.png`. Outsider merge rate per quarter (quarters with "
             ">= 20 PRs): " + ", ".join(f"{q['quarter']} {q['merge_rate']:.0%} (n={q['n']})" for q in r["quarterly_outsider"]) +
             ". Quarter-to-quarter jumps are partly a collection artefact (each repo's linked PRs were capped and "
             "spread over time windows), so small differences between splits should not be over-read.\n")
    miss = r["repo_stats_missing_share"]
    L.append(f"Share of outsider rows with no usable repo history (< 5 PRs in the year before t): train {miss['train']:.0%}, "
             f"val {miss['val']:.0%}, test {miss['test']:.0%}; {r['repos_with_repo_stats']} of {r['repos_total']} repos "
             "have repo statistics (missing ones are median-imputed with a missing-indicator column).\n")
    L.append(f"Note: 'not merged' is the minority class in training ({1 - o['train']['merge_rate']:.0%} of rows) but, "
             f"because of the drift, it is {1 - o['test']['merge_rate']:.0%} of the test rows. We still report its "
             "recall and F1.\n")

    L.append("## Baselines and candidates on validation (trained on train)\n")
    L.append("Main metric: ROC AUC (probability that a random merged PR gets a higher score than a random "
             "not-merged one; 0.5 = guessing). Threshold metrics use 0.5 (0 for the Perceptron's decision "
             "function); 'not merged' recall/F1 is for the minority class.\n")
    L.append("| model | val AUC | log loss | Brier | accuracy | bal. acc. | F1 not merged | recall not merged |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, m in r["baselines_val"].items():
        L.append(f"| baseline: {name} | {f3(m['roc_auc'])} | {f3(m['log_loss'])} | {f3(m['brier'])} | "
                 f"{f3(m['accuracy'])} | {f3(m['balanced_accuracy'])} | {f3(m['f1_not_merged'])} | "
                 f"{f3(m['recall_not_merged'])} |")
    best = {}
    for m in r["candidates_val"]:
        if m["family"] not in best or m["roc_auc"] > best[m["family"]]["roc_auc"]:
            best[m["family"]] = m
    for m in sorted(best.values(), key=lambda m: -m["roc_auc"]):
        L.append(f"| {m['name']} | {f3(m['roc_auc'])} | {f3(m['log_loss'])} | {f3(m['brier'])} | "
                 f"{f3(m['accuracy'])} | {f3(m['balanced_accuracy'])} | {f3(m['f1_not_merged'])} | "
                 f"{f3(m['recall_not_merged'])} |")
    L.append("\n(Best setting per family shown; every grid point is in the JSON under `candidates_val`.)\n")
    L.append("**Feature selection** (SelectKBest with chi-square on the TF-IDF block, L2 logistic regression): " +
             ", ".join(f"k={m['k']}: {m['roc_auc']:.3f}" for m in r["chi2_selection_val"]) + " val AUC.\n")
    L.append("**Dimensionality reduction** (TruncatedSVD size for the best SVD-based model, "
             f"`{r['svd_size_val'][0]['name'].rsplit(' svd=', 1)[0]}`): " +
             ", ".join(f"k={m['k']}: {m['roc_auc']:.3f}" for m in r["svd_size_val"]) + " val AUC.\n")
    L.append(f"**Chosen:** `{ch['name']}` ({ch['preprocessing']} features) - {ch['why']}.\n")

    L.append("## Imbalanced data (chosen model, validation)\n")
    L.append("| handling | val AUC | log loss | Brier | mean predicted | bal. acc. @0.5 | recall not merged @0.5 |")
    L.append("|---|---|---|---|---|---|---|")
    for how, m in r["imbalance_val"].items():
        if isinstance(m, str):
            L.append(f"| {how} | {m} | | | | | |")
        else:
            L.append(f"| {how} | {f3(m['roc_auc'])} | {f3(m['log_loss'])} | {f3(m['brier'])} | {f3(m['mean_pred'])} | "
                     f"{f3(m['balanced_accuracy'])} | {f3(m['recall_not_merged'])} |")
    L.append(f"\nChosen handling: **{ch['imbalance']}** ({ch['imbalance_why']}). AUC only looks at the ranking, "
             "so resampling barely moves it; what resampling changes is the *level* of the probabilities (and so "
             "the best threshold). PRISM multiplies P(merged) with the fit and availability scores, so the "
             "probability itself should be honest (calibrated) - that is why log loss, not AUC, decides here. "
             "Over-/under-sampling is done with numpy on the training rows only; val and test are never resampled. "
             "Caution: balancing the classes pushes the average prediction towards 0.5; because the merge rate "
             f"changes over time (val {o['val']['merge_rate']:.1%} vs train {o['train']['merge_rate']:.1%}), part of "
             "the log-loss gain of a balancing method can come from that shift rather than from the imbalance itself.\n")

    L.append("## Final result on test (refit on train+val, evaluated once)\n")
    L.append(f"Threshold {ch['threshold']:.3f} = the one that maximised balanced accuracy on validation.\n")
    L.append("| model | test AUC (95% CI) | log loss | Brier | accuracy | bal. acc. | F1 not merged | recall not merged |")
    L.append("|---|---|---|---|---|---|---|---|")
    bs = r["test_bootstrap"]
    ci = lambda n: f"[{bs[n]['auc_ci95'][0]:.3f}, {bs[n]['auc_ci95'][1]:.3f}]"   # noqa: E731
    L.append(f"| **chosen** (thr {tm['threshold']:.2f}) | **{f3(tm['roc_auc'])}** {ci('chosen')} | {f3(tm['log_loss'])} | "
             f"{f3(tm['brier'])} | {f3(tm['accuracy'])} | {f3(tm['balanced_accuracy'])} | {f3(tm['f1_not_merged'])} | "
             f"{f3(tm['recall_not_merged'])} |")
    t5 = te["chosen_at_0.5"]
    L.append(f"| chosen (thr 0.50) | {f3(t5['roc_auc'])} | {f3(t5['log_loss'])} | {f3(t5['brier'])} | {f3(t5['accuracy'])} | "
             f"{f3(t5['balanced_accuracy'])} | {f3(t5['f1_not_merged'])} | {f3(t5['recall_not_merged'])} |")
    for name, m in te["baselines"].items():
        L.append(f"| baseline: {name} | {f3(m['roc_auc'])} {ci(name)} | {f3(m['log_loss'])} | {f3(m['brier'])} | "
                 f"{f3(m['accuracy'])} | {f3(m['balanced_accuracy'])} | {f3(m['f1_not_merged'])} | "
                 f"{f3(m['recall_not_merged'])} |")
    L.append(f"\nValidation AUC of the chosen model (trained on train only): {f3(cv['roc_auc'])}.\n")
    # honest verdict against each baseline (paired bootstrap)
    verdict = []
    for name, m in te["baselines"].items():
        lo, hi = bs[name]["diff_vs_chosen_ci95"]
        gap = tm["roc_auc"] - m["roc_auc"]
        if lo > 0:
            v = "beats it (the 95% interval of the AUC gain is above 0)"
        elif gap > 0:
            v = "is higher but the gain is NOT clearly beyond noise (interval includes 0)"
        else:
            v = "does NOT beat it"
        verdict.append(f"- vs **{name}**: AUC gain {gap:+.3f} (95% CI [{lo:+.3f}, {hi:+.3f}]) - the model {v}.")
    L.append("**Does the model beat the baselines?** (paired bootstrap over test rows, "
             f"{N_BOOT} resamples)\n")
    L += verdict
    strength = ("weak" if tm["roc_auc"] < 0.6 else "modest" if tm["roc_auc"] < 0.7 else "reasonable")
    L.append(f"\n**What it means.** Test AUC {tm['roc_auc']:.3f} is {strength}: a random merged PR gets a higher "
             f"score than a random rejected one {tm['roc_auc']:.0%} of the time (50% = coin flip). Validation AUC was "
             f"{cv['roc_auc']:.3f}; the change on test ({tm['roc_auc'] - cv['roc_auc']:+.3f}) is most likely a mix of "
             "drift (the future differs from the past) and optimism from picking the best of ~45 configurations on a "
             "small val set (the winner's val score is biased upwards). "
             "Whether an outsider's PR gets merged depends a lot on things we cannot see before the PR exists (the "
             "quality of the PR, whether a maintainer was already fixing it). In PRISM, P(merged) should therefore be "
             "a gentle re-ranking factor, not a hard filter.\n")
    L.append("\nCalibration on test: mean predicted P(merged) "
             f"{f3(tm['mean_pred'])} vs real merge rate {tm['merge_rate']:.3f}"
             " (see the reliability curve). Note: with class_weight='balanced' or resampling the average prediction "
             "is pulled towards 0.5 on purpose, so a small gap here partly reflects that choice offsetting the "
             "downward drift, not a guarantee of calibration on future data.\n")

    L.append("## Ablations (chosen model; val = trained on train, test = trained on train+val)\n")
    L.append("| variant | val AUC | test AUC |")
    L.append("|---|---|---|")
    for vname, m in r["ablations"].items():
        if isinstance(m, str):
            L.append(f"| {vname} | {m} | |")
        else:
            L.append(f"| {vname} | {f3(m['val_auc'])} | {f3(m['test_auc'])} |")
    ab = {k: v for k, v in r["ablations"].items() if isinstance(v, dict)}
    drops = {k: ab["all"]["test_auc"] - v["test_auc"] for k, v in ab.items() if k.startswith("-")}
    top_drop = max(drops.values())
    most = [k[1:] for k, d in drops.items() if d >= top_drop - 0.001]   # report ties, not just the first one
    L.append(f"\nRemoving a group and watching AUC fall shows how much it contributes. The largest test drop "
             f"comes from removing **{' / '.join(most)}** (test AUC falls by {top_drop:.3f}). Differences below ~0.02 "
             "are within noise for a test set of this size.\n")
    no_help = [k for k, d in drops.items() if d <= 0]
    if no_help:
        L.append("Removing " + ", ".join(f"**{k[1:]}**" for k in no_help) + " did not lower test AUC: "
                 "on test it adds nothing measurable here (val and test can disagree; both are small).\n")
    if ch.get("cluster_val_auc") is not None:
        L.append("Repo cluster (one-hot, from `prism.clustering.assign_repo_cluster` on each row's as-of-t stats): "
                 f"val AUC {ch['cluster_val_auc']:.3f} with it vs {r['ablations'].get('-cluster', r['ablations']['all'])['val_auc']:.3f} without. "
                 "Rule (fixed before looking at test): keep it only if it adds more than 0.005 val AUC -> "
                 f"**{'used' if ch['uses_cluster'] else 'not used'}** in the shipped model.\n")

    a = r["all_prs_comparison"]
    L.append("## Same pipeline on ALL PRs (insiders included), for comparison\n")
    L.append("| | AUC | log loss | merge rate |")
    L.append("|---|---|---|---|")
    L.append(f"| all PRs, val | {f3(a['val']['roc_auc'])} | {f3(a['val']['log_loss'])} | {a['val']['merge_rate']:.3f} |")
    L.append(f"| all PRs, test | {f3(a['test']['roc_auc'])} | {f3(a['test']['log_loss'])} | {a['test']['merge_rate']:.3f} |")
    for name, m in a["test_baselines"].items():
        L.append(f"| all PRs, test, baseline {name} | {f3(m['roc_auc'])} | {f3(m['log_loss'])} | |")
    L.append(f"| all-PR model scored on outsider test only | {f3(a['all_model_on_outsider_test']['roc_auc'])} | "
             f"{f3(a['all_model_on_outsider_test']['log_loss'])} | {a['all_model_on_outsider_test']['merge_rate']:.3f} |")
    L.append(f"\n`author_insider` alone gives test AUC {a['author_insider_alone_test_auc']:.3f} on all PRs: much of "
             "the 'all PRs' AUC comes from simply knowing whether the author is a maintainer, which is useless for "
             "an outside contributor choosing an issue. That is why the shipped model is the outsider one.\n")

    L.append("## Most informative inputs (logistic regression weights)\n")
    pos = ", ".join(f"`{n.split('__', 1)[-1]}`" for n, _ in r["figures"]["top_positive"][:8])
    neg = ", ".join(f"`{n.split('__', 1)[-1]}`" for n, _ in r["figures"]["top_negative"][:8])
    L.append(f"Towards merged: {pos}.\n\nTowards not merged: {neg}.\n\n"
             "(Weights on standardised numbers / TF-IDF words; correlation, not cause. Words that name one project, e.g. a library name, mostly act as a stand-in for 'which repository' rather than for the issue content.)\n")

    L.append("## Honest caveats\n")
    L.append("- Selection bias: only issues that got a PR are in the data; the per-repo collection cap (max 50 merged "
             "+ 50 unmerged linked PRs) also makes the overall merge rate differ from GitHub as a whole.\n"
             "- Label noise: 'not merged' includes PRs closed because someone else's PR won, PRs superseded by a "
             "maintainer's commit, and abandoned drafts - not only rejections.\n"
             "- Distribution shift: merge rates fall over time, so probabilities trained on the past are too high for "
             "the future; the threshold chosen on val may not be optimal on test.\n"
             "- The validation set is small, so differences of ~0.02 AUC between candidates are noise; we prefer the "
             "simpler, calibrated model when results are close.\n"
             "- The threshold was chosen with a model trained on train only, then reused for the model refit on "
             "train+val (standard practice, slightly mismatched).\n"
             f"- Repo clustering: {r['cluster_note']}.\n"
             "- Repo context is known for almost every row, yet removing the REPO group barely changes the AUC (see "
             "the ablation): what the repo statistics say is largely captured already by the author's own record in "
             "the repo and by the text.\n"
             "- Insider/outsider comes from GitHub's `authorAssociation` as returned at collection time, not as it "
             "was when the PR was opened; a contributor who later became a member is counted as an insider, which "
             "slightly shifts the outsider population.\n")

    L.append("## Syllabus topics covered (and where in `pipeline/s9_merge.py`)\n")
    L.append("- **Logistic regression, binary cross-entropy (log loss), regularization ridge / lasso**: `lr()` with "
             "`l1_ratio=0` (L2) or `1` (L1); `candidates()`.\n"
             "- **Support vector machines, hinge loss**: `LinearSVC` + `CalibratedClassifierCV` (Platt scaling).\n"
             "- **Perceptron**: `Perceptron` (AUC from `decision_function`).\n"
             "- **Naive Bayes**: `GaussianNB` (dense SVD features), `ComplementNB` (TF-IDF words).\n"
             "- **k-nearest neighbours**: `KNeighborsClassifier` on SVD features.\n"
             "- **Decision trees (information gain, ID3 idea)**: `DecisionTreeClassifier(criterion='entropy')`.\n"
             "- **Ensembles: bagging, random forests, boosting**: `BaggingClassifier`, `RandomForestClassifier`, "
             "`AdaBoostClassifier`, `HistGradientBoostingClassifier`.\n"
             "- **Multilayer perceptron, backpropagation, Adam**: `MLPClassifier` (solver adam by default).\n"
             "- **Feature selection**: `SelectKBest(chi2)` in `chi2_pre()`; L1 penalty as embedded selection.\n"
             "- **Dimensionality reduction**: TF-IDF -> `TruncatedSVD` (k = 50 / 100 / 300) in `dense_pre()`.\n"
             "- **Handling imbalanced data (oversampling, undersampling)**: `resample()`, `set_balanced()`.\n"
             "- **Missing data, scaling, encoding, feature engineering**: `prism/features.py` (median imputation + "
             "missing indicator, StandardScaler, OneHotEncoder, log1p).\n"
             "- **Train/test splitting (by time)**: `prism/splits.py`; choices on val, one final test.\n"
             "- **Evaluation: confusion matrix, ROC, AUC**: `metrics()`, `make_figures()`; bootstrap CIs in "
             "`bootstrap_auc()`.\n"
             "- **Overfitting detection**: val vs test AUC, regularisation strength C chosen on val.\n")
    L.append("## Figures\n")
    for k in ("roc", "confusion", "calibration", "coefficients", "drift"):
        L.append(f"- `{r['figures'][k]}`")
    L.append("")
    with open(REPORTS / f"{NAME}.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    main()
