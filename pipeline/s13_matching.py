"""Step 13: test the MATCHING idea itself (brief section 6).

For merged fixes in the validation and test periods we downloaded the fixer's EARLIER merged PRs
(step 12) and build the profile PRISM would have built on that day. Then:

Test A - "does the real fixer look like the right person?"
    For an issue, score the real fixer's profile and 49 other developers' profiles (same period) with
    the fit formula; where does the real fixer rank?  Random would give MRR ~0.09, hit@5 = 0.10.
    Variants: several similarity measures (coverage, cosine, Jaccard, Euclidean), a language-only
    baseline, the true fix tags instead of predicted ones (upper bound), and profiles that leave out the
    developer's earlier work in the same repository (does the match generalise across repos?).

Test B - "would PRISM have recommended the issue this person went on to solve?"
    For a developer, rank the issue they really fixed among 49 other issues of the same period.
    Rankers: random, label-only (good-first-issue first), merge model only, fit only, full PRISM score
    (fit x P(merge); availability is 1 for everyone because we cannot reconstruct it historically).

Test C - cold start: the same ranking when the developer only typed 3 skills, with and without the
    k-nearest-neighbour expansion (prism/profile.py knn_expand).

Triplet loss: learn one non-negative weight per tag so that s(issue, real fixer) > s(issue, other) + margin
    (loss = max(0, margin - s_pos + s_neg)), trained with mini-batch SGD + momentum on VALIDATION fixers
    (whose requirement predictions come from a model trained on train only), compared with the
    hand-set weights by 5-fold cross-validation on validation, and reported on test.

Choices (similarity measure, whether to use learned weights) are made on validation only.
Outputs: reports/s13_matching.json/.md, reports/figures/s13_*.png, models/match_weights.joblib
"""
import json
import sys
from collections import Counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, FIGURES, MODELS, RANDOM_STATE, RAW, REPORTS  # noqa: E402
from prism.features import add_engineered  # noqa: E402
from prism.fit import coverage, cosine, jaccard_top, neg_euclidean, size_match, tag_weights  # noqa: E402
from prism.profile import knn_expand, profile_from_prs, profile_from_skills, profile_vector  # noqa: E402
from prism.repo_stats import author_history_asof, load_history  # noqa: E402
from prism.requirements import add_prior_columns, tag_matrix  # noqa: E402

N_NEG = 49            # 1 real + 49 others = 50 candidates, a common setting for ranking tests
MIN_PRS = 1           # a profile needs at least one earlier merged PR (results for >= 3 also reported)
EFFORT_ORDER = ["small", "medium", "large"]
rng_global = np.random.default_rng(RANDOM_STATE)


# ---------------------------------------------------------------- ranking metrics
def rank_metrics(true_scores, neg_scores_list):
    """true_scores[i]: score of the right answer; neg_scores_list[i]: scores of the 49 others.
    Ties count half (so a constant score gives the random expectation)."""
    rr, h1, h5, h10, auc = [], [], [], [], []
    for s, negs in zip(true_scores, neg_scores_list):
        negs = np.asarray(negs)
        higher = (negs > s).sum()
        ties = (negs == s).sum()
        rank = 1 + higher + ties / 2.0          # expected rank with random tie-breaking
        rr.append(1.0 / rank)
        h1.append(rank <= 1)
        h5.append(rank <= 5)
        h10.append(rank <= 10)
        auc.append(((negs < s).sum() + ties / 2.0) / len(negs))
    return {"n": len(rr), "MRR": float(np.mean(rr)), "hit@1": float(np.mean(h1)), "hit@5": float(np.mean(h5)),
            "hit@10": float(np.mean(h10)), "AUC": float(np.mean(auc))}


def random_expectation(n_cand=N_NEG + 1):
    return {"MRR": float(np.mean(1.0 / np.arange(1, n_cand + 1))), "hit@1": 1 / n_cand, "hit@5": 5 / n_cand,
            "hit@10": 10 / n_cand, "AUC": 0.5}


def bootstrap_diff(a_rr, b_rr, n=2000, seed=RANDOM_STATE):
    """95% interval of mean(a) - mean(b) for paired per-item reciprocal ranks."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a_rr), np.asarray(b_rr)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def per_item_rr(true_scores, neg_scores_list):
    out = []
    for s, negs in zip(true_scores, neg_scores_list):
        negs = np.asarray(negs)
        out.append(1.0 / (1 + (negs > s).sum() + (negs == s).sum() / 2.0))
    return out


# ---------------------------------------------------------------- data
def load_histories():
    """pair_id -> list of earlier PRs (with file imports as sets)."""
    out = {}
    base = RAW / "dev_histories"
    for split in ("train", "val", "test"):
        for f in (base / split).glob("*.json") if (base / split).exists() else []:
            d = json.loads(f.read_text(encoding="utf-8"))
            for pr in d["prs"]:
                pr["file_imports"] = {k: set(v) for k, v in pr.get("file_imports", {}).items()}
            out[d["pair_id"]] = d["prs"]
    return out


def requirement_predictions(merged, bundle):
    """Out-of-sample requirement probabilities: val rows from a model fitted on TRAIN only (refit here
    with the same configuration as the saved bundle), test rows from the saved train+val bundle."""
    vocab = list(bundle["vocab"])
    rows_cr = merged[merged.code_read == 1]
    tr = rows_cr[rows_cr.split == "train"]
    freq_tr = tag_matrix(tr["tags"], vocab).mean(axis=0)
    pipe_tr = clone(bundle["pipe"])
    X_tr = add_prior_columns(tr, merged, vocab, fallback=freq_tr)
    pipe_tr.fit(X_tr, tag_matrix(tr["tags"], vocab))
    preds = {}
    for split, pipe, fb in (("val", pipe_tr, freq_tr), ("test", bundle["pipe"], bundle["global_freq"])):
        rows = merged[merged.split == split]
        X = add_prior_columns(rows, merged, vocab, fallback=fb)
        P = np.asarray(pipe.predict_proba(X))
        for pid, p in zip(rows.pair_id, P):
            preds[pid] = p
    return preds


# ---------------------------------------------------------------- similarity measures
def make_scorers(w_default, vocab, w_learned=None):
    is_lang = np.array([t.startswith("lang:") for t in vocab], dtype=float)
    w_liblang = np.array([0.0 if t.startswith("area:") else 1.0 for t in vocab])
    sc = {
        "coverage (PRISM default)": lambda r, s: coverage(r, s, w_default),
        "coverage, libs+langs only": lambda r, s: coverage(r, s, w_liblang),
        "cosine": lambda r, s: cosine(r, s, w_default),
        "jaccard top-5": lambda r, s: jaccard_top(r, s, 5),
        "neg. euclidean": lambda r, s: neg_euclidean(r, s),
        "baseline: languages only": lambda r, s: coverage(r, s, is_lang),
    }
    if w_learned is not None:
        sc["coverage, triplet-learned weights"] = lambda r, s: coverage(r, s, w_learned)
    return sc


# ---------------------------------------------------------------- test A
def test_a(items, prof_vec, req, scorers, seed_offset=0, oracle=None, prof_vec_alt=None):
    """items: DataFrame of pairs (one per fixer). For each, the real fixer vs N_NEG other fixers."""
    ids = items.pair_id.tolist()
    results, rr = {}, {}
    neg_sets = []
    for i, pid in enumerate(ids):
        rng = np.random.default_rng(RANDOM_STATE + seed_offset + i)
        others = [x for x in ids if x != pid]
        neg_sets.append(list(rng.choice(others, size=min(N_NEG, len(others)), replace=False)))
    for name, f in scorers.items():
        t_s, n_s = [], []
        for pid, negs in zip(ids, neg_sets):
            r = req[pid] if oracle is None else oracle[pid]
            own = prof_vec_alt[pid] if prof_vec_alt is not None else prof_vec[pid]
            t_s.append(f(r, own))
            n_s.append([f(r, prof_vec[n]) for n in negs])
        results[name] = rank_metrics(t_s, n_s)
        rr[name] = per_item_rr(t_s, n_s)
    return results, rr


# ---------------------------------------------------------------- triplet loss
def triplet_train(R, P_pos, P_neg_list, w0, margin=0.2, lr=0.05, momentum=0.9, lam=0.01, epochs=150,
                  batch=32, seed=RANDOM_STATE):
    """Learn non-negative per-tag weights w for s(r, p) = sum_j w_j r_j p_j with the triplet loss
        L = mean( max(0, margin - s(r, p_pos) + s(r, p_neg)) ) + lam * ||w - w0||^2
    using mini-batch stochastic gradient descent with momentum. The gradient of one active triplet
    w.r.t. w is -r * (p_pos - p_neg) (a hinge: zero when the triplet is already satisfied).
    For a fixed issue, sum_j w_j r_j p_j ranks profiles exactly like the weighted coverage, so the
    learned w can be plugged straight into prism/fit.py's coverage().
    """
    rng = np.random.default_rng(seed)
    triplets = [(i, k) for i in range(len(R)) for k in range(len(P_neg_list[i]))]
    w = w0.astype(float).copy()
    v = np.zeros_like(w)
    curve = []
    for ep in range(epochs):
        order = rng.permutation(len(triplets))
        total = 0.0
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            grad = np.zeros_like(w)
            for t in idx:
                i, k = triplets[t]
                diff = R[i] * (P_pos[i] - P_neg_list[i][k])     # s_pos - s_neg = w . diff
                loss = margin - w @ diff
                if loss > 0:
                    total += loss
                    grad -= diff
            grad = grad / len(idx) + 2 * lam * (w - w0)
            v = momentum * v - lr * grad
            w = np.clip(w + v, 0.0, None)                        # keep weights non-negative
        reg = lam * float(((w - w0) ** 2).sum())
        curve.append(total / len(triplets) + reg)
    return w, curve


def triplet_data(items, prof_vec, req, n_neg=10, seed=RANDOM_STATE):
    ids = items.pair_id.tolist()
    R, Pp, Pn = [], [], []
    for i, pid in enumerate(ids):
        rng = np.random.default_rng(seed + i)
        others = [x for x in ids if x != pid]
        negs = rng.choice(others, size=min(n_neg, len(others)), replace=False)
        R.append(req[pid])
        Pp.append(prof_vec[pid])
        Pn.append([prof_vec[n] for n in negs])
    return np.array(R), np.array(Pp), Pn


# ---------------------------------------------------------------- test B
def fit_value(r, pv, w, measure):
    """The fit formula used to rank ISSUES for one developer: weighted coverage or weighted cosine."""
    return coverage(r, pv, w) if measure == "coverage" else cosine(r, pv, w)


def test_b(fixers, pool, req, eff, pmerge_fn, prof_vec, prof_level, w, same_language=False, seed_offset=1000,
           measure="coverage"):
    """For each fixer, rank their real issue among N_NEG other issues of the same period."""
    rankers = ["random", "baseline: good-first-issue label only", "merge model only", "fit only", "PRISM: fit x P(merge)"]
    out_scores = {k: ([], []) for k in rankers}
    for i, row in enumerate(fixers.itertuples()):
        rng = np.random.default_rng(RANDOM_STATE + seed_offset + i)
        cand = pool[(pool.pr_author != row.pr_author) & (pool.pair_id != row.pair_id)]
        if same_language:
            cand = cand[cand.repo_language == row.repo_language]
        if len(cand) < N_NEG:
            continue
        negs = cand.iloc[rng.choice(len(cand), size=N_NEG, replace=False)]
        allc = pd.concat([pool[pool.pair_id == row.pair_id], negs])
        pv = prof_vec[row.pair_id]
        lvl = prof_level[row.pair_id]
        fits = np.array([fit_value(req[p], pv, w, measure) * size_match(eff[p], lvl) for p in allc.pair_id])
        pm = pmerge_fn(allc, row)
        gfi = allc.label_gfi.to_numpy().astype(float)
        rand = rng.random(len(allc))
        scores = {"random": rand, "baseline: good-first-issue label only": gfi + 1e-6 * rand,
                  "merge model only": pm, "fit only": fits, "PRISM: fit x P(merge)": fits * pm}
        for k in rankers:
            out_scores[k][0].append(scores[k][0])
            out_scores[k][1].append(scores[k][1:])
    res = {k: rank_metrics(*out_scores[k]) for k in rankers}
    rr = {k: per_item_rr(*out_scores[k]) for k in rankers}
    return res, rr


def main():
    pairs = pd.read_pickle(DATA / "pairs.pkl")
    merged = add_engineered(pairs[pairs.merged == 1].copy()).reset_index(drop=True)
    bundle = joblib.load(MODELS / "requirements.joblib")
    vocab = list(bundle["vocab"])
    w_default = tag_weights(vocab)
    effort_b = joblib.load(MODELS / "effort.joblib")
    merge_b = joblib.load(MODELS / "merge.joblib")

    hist = load_histories()
    print("histories:", len(hist))
    req = requirement_predictions(merged, bundle)
    oracle = {pid: tag_matrix([tags], vocab)[0].astype(float) for pid, tags in zip(merged.pair_id, merged.tags)}

    # ----- profiles as of each fix (all earlier PRs, and without the same repository)
    prof, prof_vec, prof_vec_norepo, prof_level, n_prs = {}, {}, {}, {}, {}
    for row in merged[merged.pair_id.isin(hist.keys())].itertuples():
        prs = hist[row.pair_id]
        p = profile_from_prs(prs)
        prof[row.pair_id] = p
        prof_vec[row.pair_id] = profile_vector(p, vocab)
        prof_vec_norepo[row.pair_id] = profile_vector(profile_from_prs([x for x in prs if x["repo"] != row.repo]), vocab)
        prof_level[row.pair_id] = p["size_level"]
        n_prs[row.pair_id] = p["n_prs"]
    have = merged[merged.pair_id.isin(prof_vec.keys())].copy()
    have["n_prs"] = have.pair_id.map(n_prs)
    have["n_prs_norepo"] = have.pair_id.map(lambda pid: int(prof_vec_norepo[pid].any()))
    report = {"n_histories": len(hist), "fixers_by_split": have.split.value_counts().to_dict(),
              "share_with_no_earlier_pr": {s: float((have[have.split == s].n_prs == 0).mean()) for s in ("val", "test")},
              "random_expectation": random_expectation()}
    print(report)

    # ===================== Test A on validation (choose the similarity measure) and test
    items = {s: have[(have.split == s) & (have.n_prs >= MIN_PRS) & have.pair_id.isin(req.keys())] for s in ("val", "test")}
    scorers = make_scorers(w_default, vocab)
    resA_val, rrA_val = test_a(items["val"], prof_vec, req, scorers)
    best_measure = max([k for k in resA_val if not k.startswith("baseline")], key=lambda k: resA_val[k]["MRR"])
    print("Test A val:", {k: round(v["MRR"], 3) for k, v in resA_val.items()}, "best:", best_measure)

    # ----- triplet-loss weights: 5-fold CV on validation fixers decides whether they help
    val_items = items["val"].reset_index(drop=True)
    folds = np.arange(len(val_items)) % 5
    cv_default, cv_learned = [], []
    for k in range(5):
        tr_items, ho_items = val_items[folds != k], val_items[folds == k]
        R, Pp, Pn = triplet_data(tr_items, prof_vec, req)
        w_k, _ = triplet_train(R, Pp, Pn, w_default)
        # held-out fold: rank each held-out fixer among ALL validation fixers' profiles
        for name, w in (("default", w_default), ("learned", w_k)):
            res, _ = test_a_fold(ho_items, val_items, prof_vec, req, w)
            (cv_default if name == "default" else cv_learned).append(res)
    R, Pp, Pn = triplet_data(val_items, prof_vec, req)
    w_learned, curve = triplet_train(R, Pp, Pn, w_default)
    use_learned = float(np.mean(cv_learned)) > float(np.mean(cv_default)) + 0.005
    report["triplet"] = {"cv_mrr_default": float(np.mean(cv_default)), "cv_mrr_learned": float(np.mean(cv_learned)),
                         "use_learned_weights": bool(use_learned), "final_train_loss": curve[-1], "loss_curve": curve,
                         "mean_weight_by_group": {g: float(w_learned[[t.startswith(g + ":") for t in vocab]].mean())
                                                  for g in ("lib", "lang", "area")},
                         "top_weighted_tags": sorted(zip(vocab, w_learned.round(3).tolist()), key=lambda x: -x[1])[:15]}
    print("triplet CV:", report["triplet"]["cv_mrr_default"], report["triplet"]["cv_mrr_learned"], "use:", use_learned)

    scorers_test = make_scorers(w_default, vocab, w_learned)
    resA_test, rrA_test = test_a(items["test"], prof_vec, req, scorers_test)
    oracleA, _ = test_a(items["test"], prof_vec, req, {"coverage, TRUE fix tags (upper bound)": scorers_test["coverage (PRISM default)"]},
                        oracle=oracle)
    # only fixers who HAVE earlier work outside the fix repo (an empty profile would just rank last)
    items_norepo = items["test"][items["test"].n_prs_norepo == 1]
    norepoA, _ = test_a(items_norepo, prof_vec, req, {"coverage, profile WITHOUT same-repo PRs": scorers_test["coverage (PRISM default)"]},
                        prof_vec_alt=prof_vec_norepo)
    report["share_test_fixers_with_only_same_repo_history"] = float(1 - items["test"].n_prs_norepo.mean())
    items3 = items["test"][items["test"].n_prs >= 3]
    resA3, _ = test_a(items3, prof_vec, req, {"coverage (PRISM default)": scorers_test["coverage (PRISM default)"]})
    report["test_a"] = {"val": resA_val, "chosen_measure": best_measure, "test": resA_test, "test_oracle": oracleA,
                        "test_no_same_repo": norepoA, "test_min3prs": resA3,
                        "test_ci_mrr_coverage_minus_random": bootstrap_diff(
                            rrA_test["coverage (PRISM default)"], [random_expectation()["MRR"]] * len(rrA_test["coverage (PRISM default)"]))}

    # ===================== Test B: rank the issue the developer really solved
    effort_probs = {}
    pmerge_rows = {}
    for split in ("val", "test"):
        rows = merged[merged.split == split]
        E = effort_b["pipe"].predict_proba(rows)
        order = [list(effort_b["classes"]).index(c) for c in EFFORT_ORDER]
        for pid, e in zip(rows.pair_id, E[:, order]):
            effort_probs[pid] = e
    hist_cache = {}

    def pmerge_fn(cands, fixer_row):
        """P(merge) of each candidate issue IF this developer submitted the PR: author features are the
        developer's own record in that repo before the time they were looking (their fix time)."""
        c = cands.copy()
        for j, repo in enumerate(c.repo):
            if repo not in hist_cache:
                hist_cache[repo] = load_history(repo)[0]
            a = author_history_asof(hist_cache[repo], fixer_row.pr_author, fixer_row.pr_created)
            c.iloc[j, c.columns.get_loc("author_prior_prs_in_repo")] = a["author_prior_prs_in_repo"]
            c.iloc[j, c.columns.get_loc("author_prior_merged_in_repo")] = a["author_prior_merged_in_repo"]
        c["author_insider"] = 0
        # did THIS developer open the candidate issue? (live: 1 only if the user opened it)
        c["self_issue"] = (c["issue_author"] == fixer_row.pr_author).astype(int)
        c = add_engineered(c)
        return merge_b["pipe"].predict_proba(c)[:, 1]

    pool = {sp: merged[(merged.split == sp) & merged.pair_id.isin(req.keys())] for sp in ("val", "test")}
    # learned weights may compete only if they won the OUT-OF-FOLD comparison above: they were fitted on all
    # validation fixers, so comparing them on those same fixers would favour them unfairly
    w_app_options = {"hand-set weights": w_default}
    if use_learned:
        w_app_options["triplet-learned weights"] = w_learned

    # ----- choose the app's fit formula ON VALIDATION with the task the app really does (rank issues
    #       for one developer = Test B, fit only). Effort probabilities on validation come from the saved
    #       model (trained on train+val), the same for every variant, so the comparison stays fair.
    fit_choice_val = {}
    for measure in ("coverage", "cosine"):
        for wname, w in w_app_options.items():
            r, _ = test_b(items["val"], pool["val"], req, effort_probs, pmerge_fn, prof_vec, prof_level, w,
                          measure=measure)
            fit_choice_val[f"{measure}, {wname}"] = r["fit only"]
    best_fit = max(fit_choice_val, key=lambda k: fit_choice_val[k]["MRR"])
    app_measure = best_fit.split(",")[0]
    app_w = w_app_options[best_fit.split(", ", 1)[1]]
    print("fit formula chosen on validation:", best_fit, {k: round(v["MRR"], 3) for k, v in fit_choice_val.items()})

    fixers = items["test"]
    resB, rrB = test_b(fixers, pool["test"], req, effort_probs, pmerge_fn, prof_vec, prof_level, app_w, measure=app_measure)
    resB_lang, _ = test_b(fixers, pool["test"], req, effort_probs, pmerge_fn, prof_vec, prof_level, app_w,
                          same_language=True, measure=app_measure)
    resB_norepo, _ = test_b(fixers[fixers.n_prs_norepo == 1], pool["test"], req, effort_probs, pmerge_fn,
                            prof_vec_norepo, prof_level, app_w, measure=app_measure)
    resB_other_fits = {}
    for k in fit_choice_val:
        mk, wk = k.split(", ", 1)
        r, _ = test_b(fixers, pool["test"], req, effort_probs, pmerge_fn, prof_vec, prof_level, w_app_options[wk], measure=mk)
        resB_other_fits[k] = r["fit only"]
    report["test_b"] = {"fit_choice_val": fit_choice_val, "chosen_fit": best_fit,
                        "test_any_issue": resB, "test_same_language": resB_lang,
                        "test_profile_without_same_repo": resB_norepo, "test_fit_variants_reported_only": resB_other_fits,
                        "ci_mrr_prism_minus_label": bootstrap_diff(rrB["PRISM: fit x P(merge)"], rrB["baseline: good-first-issue label only"]),
                        "ci_mrr_prism_minus_random": bootstrap_diff(rrB["PRISM: fit x P(merge)"], rrB["random"]),
                        "ci_mrr_fit_minus_merge": bootstrap_diff(rrB["fit only"], rrB["merge model only"])}

    # ===================== Test C: cold start (3 typed skills, with and without kNN expansion)
    # The kNN expansion is switched on in the app only if it helps on VALIDATION.
    neighbours = [profile_from_prs(prs) for pid, prs in hist.items()
                  if pid in set(merged[merged.split == "train"].pair_id)]
    neighbours = [p for p in neighbours if p["n_prs"] >= 3]

    def cold_start(split):
        fx = items[split][items[split].n_prs >= 3]
        cold_vec, knn_vec = {}, {}
        for row in fx.itertuples():
            counts = prof[row.pair_id]["tag_counts"]
            top = [t for t, _ in Counter({t: c for t, c in counts.items()
                                          if t.startswith(("lib:", "lang:")) and t in vocab}).most_common(3)]
            manual = profile_from_skills([t.split(":", 1)[1] for t in top])
            cold_vec[row.pair_id] = profile_vector(manual, vocab)
            knn_vec[row.pair_id] = profile_vector(knn_expand(manual, neighbours, vocab), vocab)
        res = {}
        for name, vecs in (("full profile (earlier PRs)", prof_vec), ("3 typed skills", cold_vec),
                           ("3 typed skills + kNN expansion", knn_vec)):
            lv = prof_level if vecs is prof_vec else {p: 0 for p in vecs}
            r, _ = test_b(fx, pool[split], req, effort_probs, pmerge_fn, vecs, lv, app_w, measure=app_measure)
            res[name] = {"fit only": r["fit only"], "PRISM: fit x P(merge)": r["PRISM: fit x P(merge)"]}
        return len(fx), res

    n_val_c, resC_val = cold_start("val")
    use_knn = resC_val["3 typed skills + kNN expansion"]["fit only"]["MRR"] > resC_val["3 typed skills"]["fit only"]["MRR"] + 0.005
    n_test_c, resC = cold_start("test")
    report["test_c"] = {"n_fixers": int(n_test_c), "n_fixers_val": int(n_val_c), "n_neighbour_profiles": len(neighbours),
                        "val": resC_val, "use_knn_expansion": bool(use_knn), "results": resC}

    # what the app uses (read by prism/scoring.py)
    joblib.dump({"vocab": vocab, "w": app_w, "w_learned": w_learned, "w_default": w_default, "measure": app_measure,
                 "use_learned": bool(app_w is w_learned), "use_knn_expansion": bool(use_knn), "chosen_fit": best_fit},
                MODELS / "match_weights.joblib")

    (REPORTS / "s13_matching.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    make_figures(report)
    write_markdown(report)
    print(json.dumps({k: report[k] for k in ("test_a", "test_b")}, indent=1, default=float)[:3000])


def test_a_fold(ho_items, all_items, prof_vec, req, w):
    """MRR of held-out fixers ranked among all validation fixers (for the triplet CV)."""
    ids = all_items.pair_id.tolist()
    t_s, n_s = [], []
    for i, pid in enumerate(ho_items.pair_id):
        rng = np.random.default_rng(RANDOM_STATE + 7 + i)
        others = [x for x in ids if x != pid]
        negs = rng.choice(others, size=min(N_NEG, len(others)), replace=False)
        t_s.append(coverage(req[pid], prof_vec[pid], w))
        n_s.append([coverage(req[pid], prof_vec[n], w) for n in negs])
    return rank_metrics(t_s, n_s)["MRR"], None


def make_figures(rep):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    a = rep["test_a"]["test"]
    names = list(a.keys()) + list(rep["test_a"]["test_no_same_repo"]) + list(rep["test_a"]["test_oracle"])
    vals = [a[k]["MRR"] for k in a] + [v["MRR"] for v in rep["test_a"]["test_no_same_repo"].values()] + \
           [v["MRR"] for v in rep["test_a"]["test_oracle"].values()]
    axes[0].barh(names, vals, color="#4c6ef5")
    axes[0].axvline(rep["random_expectation"]["MRR"], color="#c92a2a", ls="--", label="random")
    axes[0].set_xlabel("MRR (test)"); axes[0].set_title("Test A: real fixer among 50 profiles"); axes[0].legend()
    b = rep["test_b"]["test_any_issue"]
    axes[1].barh(list(b.keys()), [v["MRR"] for v in b.values()], color="#2b8a3e")
    axes[1].axvline(rep["random_expectation"]["MRR"], color="#c92a2a", ls="--", label="random")
    axes[1].set_xlabel("MRR (test)"); axes[1].set_title("Test B: solved issue among 50 issues"); axes[1].legend()
    for ax in axes:
        ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES / "s13_matching.png", dpi=130)
    plt.close()
    plt.figure(figsize=(5, 3.2))
    plt.plot(rep["triplet"]["loss_curve"])
    plt.xlabel("epoch"); plt.ylabel("triplet loss (+ L2)"); plt.title("Triplet-loss training (validation fixers)")
    plt.tight_layout()
    plt.savefig(FIGURES / "s13_triplet_loss.png", dpi=130)
    plt.close()


def _table(res, cols=("n", "MRR", "hit@1", "hit@5", "hit@10", "AUC")):
    lines = ["| method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, v in res.items():
        lines.append(f"| {k} | " + " | ".join(f"{v[c]:.3f}" if c != "n" else str(v[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_markdown(rep):
    r0 = rep["random_expectation"]
    t = rep["triplet"]
    md = [
        "# Step 13: does the matching idea work?",
        "",
        "Script: `pipeline/s13_matching.py`. Profiles: each fixer's PRs already **merged before** the fix was opened (step 12), "
        "built with the same `prism.profile.profile_from_prs` and `prism.fit` formula as the web app. "
        "Requirement predictions are out-of-sample: validation issues from a model trained on train only, test issues "
        "from the saved model (train + validation). 1 right answer among 50 candidates; random gives "
        f"MRR {r0['MRR']:.3f}, hit@5 {r0['hit@5']:.2f}, hit@10 {r0['hit@10']:.2f}, AUC 0.5. MRR = mean of 1/rank.",
        "",
        f"Fixers with a downloaded history: {rep['fixers_by_split']}. Share with no earlier merged PR at all "
        f"(no profile possible -> cold start): {rep['share_with_no_earlier_pr']}.",
        "",
        "## Test A: is the real fixer's profile closer to the issue than other developers' profiles?",
        "",
        "Validation (used to compare similarity measures):",
        "", _table(rep["test_a"]["val"]), "",
        f"Best measure on validation: **{rep['test_a']['chosen_measure']}**.",
        "", "Test:", "", _table(rep["test_a"]["test"]), "",
        "Variants on test (same coverage formula):", "",
        _table({**rep["test_a"]["test_no_same_repo"], **rep["test_a"]["test_oracle"], **{"coverage, fixers with >= 3 earlier PRs": v for v in rep["test_a"]["test_min3prs"].values()}}),
        "",
        f"95% bootstrap interval of (coverage MRR - random MRR) on test: {rep['test_a']['test_ci_mrr_coverage_minus_random']}.",
        "",
        "## Triplet loss: learned tag weights",
        "",
        f"5-fold cross-validation on validation fixers, MRR: hand-set weights {t['cv_mrr_default']:.3f} vs learned "
        f"{t['cv_mrr_learned']:.3f} (Test A task). Whether the app uses them is decided below with the app's own task "
        f"(ranking issues, validation). Mean learned weight by tag type: {t['mean_weight_by_group']}.",
        "",
        "## Test B: would PRISM have ranked the issue the developer really solved near the top?",
        "",
        "Candidates: the solved issue + 49 random other merged issues of the same period (by other people).", "",
        "**Choosing the app's fit formula on validation** (fit only, this ranking task):", "",
        _table(rep["test_b"]["fit_choice_val"]), "",
        f"Chosen: **{rep['test_b']['chosen_fit']}** (highest validation MRR); the web app uses it.", "",
        "Test (chosen fit formula):", "",
        _table(rep["test_b"]["test_any_issue"]), "",
        "Same test, profile built WITHOUT the developer's earlier PRs in the same repository (only fixers who have "
        f"earlier work elsewhere; {rep['share_test_fixers_with_only_same_repo_history']:.0%} of test fixers had earlier merged "
        "PRs only in the fix repo):", "",
        _table(rep["test_b"]["test_profile_without_same_repo"]), "",
        "All fit variants on test (reported only, nothing chosen here):", "",
        _table(rep["test_b"]["test_fit_variants_reported_only"]), "",
        "Harder pool: the 49 others come from repositories of the same language:", "",
        _table(rep["test_b"]["test_same_language"]), "",
        f"95% bootstrap intervals for MRR differences: PRISM - label-only {rep['test_b']['ci_mrr_prism_minus_label']}, "
        f"PRISM - random {rep['test_b']['ci_mrr_prism_minus_random']}, fit-only - merge-only {rep['test_b']['ci_mrr_fit_minus_merge']}.",
        "",
        "## Test C: cold start (the developer only types 3 skills)",
        "",
        f"Fixers with >= 3 earlier PRs: {rep['test_c']['n_fixers']}; their 3 most frequent library/language tags are used as the "
        f"'typed' skills. kNN expansion uses {rep['test_c']['n_neighbour_profiles']} training-period developer profiles.",
        "",
        "Validation (decides whether the app uses the kNN expansion):", "",
        _table({f"{k} / {m}": v for k, d in rep["test_c"]["val"].items() for m, v in d.items()}), "",
        f"kNN expansion {'IS' if rep['test_c']['use_knn_expansion'] else 'is NOT'} used by the app "
        "(it must beat plain typed skills by more than 0.005 validation MRR, fit only).", "",
        "Test:", "",
        _table({f"{k} / {m}": v for k, d in rep["test_c"]["results"].items() for m, v in d.items()}),
        "",
    ]
    (REPORTS / "s13_matching.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
