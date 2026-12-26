"""Step 6: group repositories by how they treat pull requests (unsupervised clustering).

What it does, in plain words:
  1. For every repository in data/repos.csv, compute its PR statistics as of TRAIN_END (2025-07-01)
     from its PR history: outsider merge rate, merge rate, time to first response, time to merge,
     share of PRs with no response, share of stale open PRs, share of PRs from outsiders, PR volume.
     Using TRAIN_END means nothing from the validation or test period is used to build the groups.
  2. Keep repos with at least 10 PRs in that year for fitting (fewer = the rates are mostly noise), and
     whose stored PR listing covers that whole year (big repos' listings stop at the newest 2000 PRs).
     Response-time stats come from the step-2 linked PRs, exactly as in s5 / s9 / the backend.
  3. log1p the heavy-tailed columns, fill missing values with the median, standardise (z-scores),
     because every distance-based method needs features on the same scale.
  4. Compare the syllabus clustering methods: K-means (k = 2..8, elbow + silhouette), K-medoids with
     Euclidean and Manhattan distance, CLARA, agglomerative clustering with four linkages, DBSCAN.
  5. Deploy K-means or K-medoids (both assign a new repo to the nearest centre) with a small k, chosen
     by silhouette with a fixed rule (preferring k = 3 or 4 when close, no tiny clusters), and name
     each cluster with a fixed rule on its centre (e.g. "welcoming & fast"), so names are reproducible.
  6. Sanity check that the groups mean something: assign every (issue, PR) pair to a cluster using the
     repo stats known at that PR's own time, and report the merge rate per cluster on train / val / test.
     This is only a description, nothing is chosen from it.

Outputs: models/repo_clusters.joblib, data/repo_clusters.csv, reports/s6_repo_clusters.json/.md,
reports/figures/s6_*.png.
Run: python pipeline/s6_repo_clusters.py
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")                      # no window: just write PNG files
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from prism.clustering import (LOG_COLS, RAW_COLS, UNKNOWN_ID, UNKNOWN_NAME, assign_repo_cluster, clara,
                              kmedoids, pairwise_distances, repo_feature_matrix)
from prism.config import DATA, FIGURES, MODELS, RANDOM_STATE, REPO_STATS_LOOKBACK_DAYS, REPORTS
from prism.repo_stats import STAT_COLUMNS, load_history, load_responses, stats_asof
from prism.splits import DATASET_END, TRAIN_END

NAME = "s6_repo_clusters"
MIN_PRS_YEAR = 10          # a repo needs this many PRs in the year before the snapshot to be used for fitting
K_RANGE = range(2, 9)      # k = 2..8 as asked
PREFERRED_K = (3, 4)       # small k is easier to explain; chosen if its silhouette is close to the best
SIL_TOLERANCE = 0.05       # "close" = within 0.05 silhouette of the best k
MIN_CLUSTER_SHARE = 0.05   # a "repo type" with fewer than 5% of repos is really an outlier, not a type
DBSCAN_MIN_SAMPLES = 5     # common default; a core point needs 5 repos (itself included) within eps

np.random.seed(RANDOM_STATE)

SHORT = {"repo_outsider_merge_rate": "outsider merge rate", "repo_merge_rate": "merge rate",
         "repo_median_hours_first_response": "median hours to first response",
         "repo_median_days_to_merge": "median days to merge", "repo_no_response_rate": "no-response rate (14 d)",
         "repo_stale_open_rate": "stale open rate (30 d)", "repo_outsider_share": "outsider share of PRs",
         "repo_n_prs_year": "PRs in last year"}


# ------------------------------------------------------------------ 1. snapshot
def window_is_partial(meta, t):
    """True if the stored listing was cut off (newest-first, max 2000 PRs) inside the 365-day window
    before t. Then the stats only describe the last few weeks/months and would be misleading
    (same rule as repo_history_partial in pipeline/s5_build_dataset.py)."""
    # complete listing, or older quarters filled by the per-quarter sample (pipeline/s3b_fill_history.py)
    if meta.get("complete", False) or meta.get("sampled_before") or not meta.get("oldest"):
        return False
    return pd.Timestamp(meta["oldest"]) > pd.Timestamp(t, tz="UTC") - pd.Timedelta(days=REPO_STATS_LOOKBACK_DAYS)


def snapshot_all_repos(repos):
    """Repo stats as of TRAIN_END (used for fitting) and as of DATASET_END (only to label young repos)."""
    rows = []
    for repo in repos:
        row = {"repo": repo, "history_file": False}
        try:
            hist, meta = load_history(repo)
            # WHY resp: the response-time stats must come from the same source as in the training pairs
            # (s5), the merge model (s9) and the backend, i.e. the detailed linked PRs of step 2.
            # The stored step-3 listing has no reviews/comments for most repos.
            resp = load_responses(repo)
            row["history_file"] = len(hist) > 0
        except Exception as e:   # a file still being downloaded can end in a half-written line
            print(f"  could not read history for {repo}: {e}")
            hist, meta, resp = None, {}, None
        for tag, t in (("train_end", TRAIN_END), ("latest", DATASET_END)):
            s = stats_asof(hist, t, resp=resp) if hist is not None else dict.fromkeys(STAT_COLUMNS, np.nan)
            for c in RAW_COLS:
                row[f"{tag}__{c}"] = s[c]
            row[f"{tag}__partial"] = hist is not None and window_is_partial(meta, t)
        rows.append(row)
    return pd.DataFrame(rows)


def snapshot_frame(snap, tag):
    """Pick one snapshot's stat columns and give them their plain names."""
    return snap[[f"{tag}__{c}" for c in RAW_COLS]].set_axis(RAW_COLS, axis=1)


# ------------------------------------------------------------------ scoring helpers
def cluster_scores(Z, labels, metric="euclidean"):
    """Silhouette (higher = better separated) and Davies-Bouldin (lower = better) + cluster sizes."""
    labels = np.asarray(labels)
    sizes = sorted(np.bincount(labels[labels >= 0]).tolist(), reverse=True) if (labels >= 0).any() else []
    out = {"sizes": sizes, "silhouette": None, "davies_bouldin": None}
    k = len(set(labels[labels >= 0]))
    mask = labels >= 0                     # DBSCAN noise (-1) is left out of the scores
    if 2 <= k <= mask.sum() - 1:
        out["silhouette"] = float(silhouette_score(Z[mask], labels[mask], metric=metric))
        out["davies_bouldin"] = float(davies_bouldin_score(Z[mask], labels[mask]))
    return out


def knee_point(y):
    """Index of the 'elbow' of an increasing curve: the point farthest from the straight line joining
    the first and last points. A simple, deterministic way to read a k-distance plot."""
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    x1, y1, x2, y2 = x[0], y[0], x[-1], y[-1]
    dist = np.abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1) / np.hypot(y2 - y1, x2 - x1)
    return int(np.argmax(dist))


# ------------------------------------------------------------------ naming
def name_clusters(mean_z, profiles):
    """Give each cluster a plain-words name, with a fixed (reproducible) greedy rule.

    mean_z   : per cluster, the average standardised value (z-score) of its member repos
    profiles : per cluster, the median raw stats of its members (rates 0..1, hours, days, counts)
    Each candidate name has a score (how strongly the cluster shows that trait, in standard deviations,
    relative to the other repos) and a plain sanity check in raw units, so that e.g. a group that merges
    75% of outside PRs is never called "rarely merges" just because the others merge 90%.
    All allowed (cluster, name) pairs are sorted by score and taken greedily, each name used once.
    A cluster left without a name (weak traits, score < 0.25 sd) is called "middle of the road".
    """
    i = {c: j for j, c in enumerate(RAW_COLS)}
    traits = {   # name: (score from z-scores, sanity check on raw medians)
        "welcoming & fast": (lambda z: (z[i["repo_outsider_merge_rate"]] - z[i["repo_median_hours_first_response"]]
                                        - z[i["repo_no_response_rate"]]) / 3,
                             lambda p: p["repo_outsider_merge_rate"] >= 0.6 and p["repo_median_hours_first_response"] <= 48),
        "slow to respond": (lambda z: (z[i["repo_median_hours_first_response"]] + z[i["repo_no_response_rate"]]) / 2,
                            lambda p: p["repo_median_hours_first_response"] >= 24 or p["repo_no_response_rate"] >= 0.4),
        "rarely merges outside PRs": (lambda z: -z[i["repo_outsider_merge_rate"]],
                                      lambda p: p["repo_outsider_merge_rate"] < 0.5),
        "maintainer-driven": (lambda z: -z[i["repo_outsider_share"]],
                              lambda p: p["repo_outsider_share"] < 0.5),
        "busy, high-volume": (lambda z: z[i["repo_n_prs_year"]],
                              lambda p: p["repo_n_prs_year"] >= 200),
        "stale backlog": (lambda z: (z[i["repo_stale_open_rate"]] + z[i["repo_median_days_to_merge"]]) / 2,
                          lambda p: p["repo_stale_open_rate"] >= 0.15 or p["repo_median_days_to_merge"] >= 7),
    }
    pairs = []
    for cid, z in enumerate(mean_z):
        for name, (score_fn, check_fn) in traits.items():
            if check_fn(profiles[cid]):        # NaN comparisons are False, so missing stats never earn a name
                pairs.append((float(score_fn(z)), cid, name))
    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))   # strongest first; ties broken by id and name -> deterministic
    names, used = {}, set()
    for score, cid, name in pairs:
        if cid in names or name in used or score < 0.25:
            continue
        names[cid] = name
        used.add(name)
    n_mid = 0
    for cid in range(len(mean_z)):
        if cid not in names:
            n_mid += 1
            names[cid] = "middle of the road" if n_mid == 1 else f"middle of the road ({n_mid})"
    return names


def describe(profile):
    """One short human sentence from a cluster's median raw stats (for the recommendation reason)."""
    parts = []
    if profile["repo_outsider_merge_rate"] == profile["repo_outsider_merge_rate"]:   # x == x is False only for NaN
        parts.append(f"merges {profile['repo_outsider_merge_rate']:.0%} of outside PRs")
    if profile["repo_median_hours_first_response"] == profile["repo_median_hours_first_response"]:
        parts.append(f"first reply ~{profile['repo_median_hours_first_response']:.0f} h")
    if profile["repo_median_days_to_merge"] == profile["repo_median_days_to_merge"]:
        parts.append(f"merge ~{profile['repo_median_days_to_merge']:.1f} days")
    return ", ".join(parts)


def to_py(o):
    """json.dump helper for numpy types."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# ------------------------------------------------------------------ main
def main():
    repos = pd.read_csv(DATA / "repos.csv")["repo"].tolist()
    print(f"snapshotting {len(repos)} repos as of {TRAIN_END} ...")
    snap = snapshot_all_repos(repos)
    S = snapshot_frame(snap, "train_end")
    # fit only on repos with enough PRs in the year AND a full (not cut-off) year of listing
    partial_train = snap["train_end__partial"].to_numpy(bool)
    fit_mask = (S["repo_n_prs_year"] >= MIN_PRS_YEAR).to_numpy() & ~partial_train
    n_fit = int(fit_mask.sum())
    counts = {"repos_listed": len(repos), "repos_with_history_file": int(snap.history_file.sum()),
              "repos_used_for_fitting": n_fit,
              "repos_skipped_partial_history_window": int(partial_train.sum()),
              "repos_skipped_too_little_history": int(snap.history_file.sum() - n_fit - partial_train.sum())}
    print(counts)
    if n_fit < 6:
        raise SystemExit("too few repos with history to cluster; wait for s3 to finish downloading")

    # --- 3. preprocessing (fitted on the fitting repos only)
    X_fit = repo_feature_matrix(S[fit_mask])
    missing_share = X_fit.isna().mean().round(3).to_dict()
    imputer = SimpleImputer(strategy="median").fit(X_fit)   # median: robust to the skewed stats
    scaler = StandardScaler().fit(imputer.transform(X_fit))
    Z = scaler.transform(imputer.transform(X_fit))
    fit_repos = snap.loc[fit_mask, "repo"].tolist()
    ks = [k for k in K_RANGE if k <= n_fit - 1]

    # --- 4a. K-means for every k: inertia (elbow) and silhouette
    kmeans_rows, kmeans_models = [], {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        kmeans_models[k] = km
        kmeans_rows.append({"k": k, "inertia": float(km.inertia_), **cluster_scores(Z, km.labels_)})

    # --- 4b. K-medoids (Euclidean / Manhattan) and CLARA, same k range
    medoid_rows = []
    medoid_fits = {}
    for metric in ("euclidean", "manhattan"):
        for k in ks:
            res = kmedoids(Z, k, metric=metric, random_state=RANDOM_STATE)
            medoid_fits[("kmedoids", metric, k)] = res
            medoid_rows.append({"method": "K-medoids", "metric": metric, "k": k, "cost": res["cost"],
                                **cluster_scores(Z, res["labels"], metric)})
            res = clara(Z, k, metric=metric, random_state=RANDOM_STATE)
            medoid_fits[("clara", metric, k)] = res
            medoid_rows.append({"method": "CLARA", "metric": metric, "k": k, "cost": res["cost"],
                                **cluster_scores(Z, res["labels"], metric)})

    # --- 4c. agglomerative clustering with four linkages
    agg_rows = []
    for link in ("ward", "complete", "average", "single"):
        for k in ks:
            lab = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(Z)
            agg_rows.append({"linkage": link, "k": k, **cluster_scores(Z, lab)})

    # --- 4d. DBSCAN: eps from the k-distance plot
    min_samples = min(DBSCAN_MIN_SAMPLES, n_fit - 1)
    nn = NearestNeighbors(n_neighbors=min_samples).fit(Z)   # first neighbour is the point itself
    kdist = np.sort(nn.kneighbors(Z)[0][:, -1])
    eps_knee = float(kdist[knee_point(kdist)])
    dbscan_rows = []
    for factor in (0.75, 1.0, 1.25):                       # show how sensitive DBSCAN is to eps
        eps = eps_knee * factor
        lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
        sc = cluster_scores(Z, lab)
        dbscan_rows.append({"eps": eps, "eps_factor": factor, "min_samples": min_samples,
                            "n_clusters": len(set(lab[lab >= 0])), "noise_share": float((lab == -1).mean()), **sc})

    # --- 5. choose the deployed model. Only methods that can assign a NEW repo by "nearest centre" are
    # candidates: K-means and K-medoids (Euclidean, so their silhouettes are on the same scale).
    # Rule (fixed before looking at results): drop solutions with a tiny cluster (an outlier, not a "type");
    # among the rest, prefer k = 3 or 4 if its silhouette is within SIL_TOLERANCE of the best; else best silhouette.
    # On ties K-means comes first (it is listed first and max() keeps the first maximum).
    def ok_size(r):
        return min(r["sizes"]) >= max(2, MIN_CLUSTER_SHARE * n_fit)
    candidates = [{"kind": "kmeans", **r} for r in kmeans_rows] + [
        {"kind": "kmedoids", **r} for r in medoid_rows if r["method"] == "K-medoids" and r["metric"] == "euclidean"]
    candidates = [r for r in candidates if r["silhouette"] is not None]
    sized = [r for r in candidates if ok_size(r)]
    if not sized:
        sized = candidates
        size_note = "Every solution had a tiny cluster, so the size rule was dropped. "
    else:
        size_note = ""
    best_sil = max(r["silhouette"] for r in sized)
    small = [r for r in sized if r["k"] in PREFERRED_K and r["silhouette"] >= best_sil - SIL_TOLERANCE]
    if small:
        chosen = max(small, key=lambda r: r["silhouette"])
        why = (f"{size_note}{chosen['kind']} k={chosen['k']} is one of the preferred small k (3-4) and its silhouette "
               f"{chosen['silhouette']:.3f} is within {SIL_TOLERANCE} of the best acceptable silhouette ({best_sil:.3f}).")
    else:
        chosen = max(sized, key=lambda r: r["silhouette"])
        why = (f"{size_note}No k in 3-4 was within {SIL_TOLERANCE} of the best acceptable silhouette, so the best one was "
               f"taken: {chosen['kind']} k={chosen['k']} (silhouette {chosen['silhouette']:.3f}).")
    k_star, kind = chosen["k"], chosen["kind"]
    if kind == "kmeans":
        km = kmeans_models[k_star]
        labels, centers, model = km.labels_, km.cluster_centers_, km
    else:
        res = medoid_fits[("kmedoids", "euclidean", k_star)]
        labels, centers, model = res["labels"], res["centers"], None   # no sklearn object for K-medoids

    # other methods at the same k: do they find the same groups? (adjusted Rand index)
    alternatives = {"kmeans": kmeans_models[k_star].labels_,
                    "agglomerative_ward": AgglomerativeClustering(n_clusters=k_star, linkage="ward").fit_predict(Z)}
    for m in ("kmedoids", "clara"):
        for metric in ("euclidean", "manhattan"):
            alternatives[f"{m}_{metric}"] = medoid_fits[(m, metric, k_star)]["labels"]
    agree = {a: float(adjusted_rand_score(labels, lab)) for a, lab in alternatives.items()}

    # cluster profiles in raw units (median of the member repos) -> readable descriptions
    raw_fit = S[fit_mask].reset_index(drop=True)
    profiles, descriptions = {}, {}
    for cid in range(k_star):
        prof = raw_fit[labels == cid][RAW_COLS].median().to_dict()
        profiles[cid] = {c: float(v) for c, v in prof.items()}
        descriptions[cid] = describe(profiles[cid])
    # name from the members' average z-scores (for K-means this is exactly the centre; for K-medoids it is
    # steadier than the single medoid repo)
    mean_z = np.array([Z[labels == cid].mean(axis=0) for cid in range(k_star)])
    names = name_clusters(mean_z, profiles)
    descriptions = {cid: f"{names[cid]}: {d}" for cid, d in descriptions.items()}
    print(f"chosen {kind} k={k_star}: {names}")

    bundle = {"raw_cols": list(RAW_COLS), "log_cols": list(LOG_COLS), "imputer": imputer, "scaler": scaler,
              "kind": kind, "metric": "euclidean", "centers": centers, "names": names, "model": model,
              "min_prs_year": MIN_PRS_YEAR, "descriptions": descriptions, "profiles": profiles,
              "snapshot_date": TRAIN_END}
    joblib.dump(bundle, MODELS / "repo_clusters.joblib")

    # check: the bundle's nearest-centre rule reproduces the fitted labels exactly
    ids_check, _ = assign_repo_cluster(bundle, S[fit_mask].reset_index(drop=True))
    assert (ids_check == labels).all(), "assign_repo_cluster does not reproduce the fitted labels"

    def fit_same_kind(V):
        """Refit the deployed kind of model on a variant feature matrix (for the ablations)."""
        if kind == "kmeans":
            return KMeans(n_clusters=k_star, n_init=10, random_state=RANDOM_STATE).fit_predict(V)
        return kmedoids(V, k_star, metric="euclidean", random_state=RANDOM_STATE)["labels"]

    # --- ablations: does the preprocessing matter? (silhouette in each variant's own space + agreement)
    ablations = {}
    X_imp = imputer.transform(X_fit)
    variants = {
        "no_scaling": X_imp,
        "no_log1p": StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(
            repo_feature_matrix(S[fit_mask], log_cols=[]))),
        "drop_n_prs_year": Z[:, [j for j, c in enumerate(RAW_COLS) if c != "repo_n_prs_year"]],
    }
    for vname, V in variants.items():
        lab = fit_same_kind(V)
        ablations[vname] = {**cluster_scores(V, lab), "ari_vs_deployed": float(adjusted_rand_score(labels, lab))}

    # --- write data/repo_clusters.csv (every repo, labelled if possible)
    ids_train, names_train = assign_repo_cluster(bundle, S)
    ids_train = np.where(partial_train, UNKNOWN_ID, ids_train)            # a cut-off window is not a profile
    names_train = [UNKNOWN_NAME if p else n for p, n in zip(partial_train, names_train)]
    L = snapshot_frame(snap, "latest")
    ids_latest, names_latest = assign_repo_cluster(bundle, L)
    ids_latest = np.where(snap["latest__partial"].to_numpy(bool), UNKNOWN_ID, ids_latest)
    names_latest = [UNKNOWN_NAME if i < 0 else n for i, n in zip(ids_latest, names_latest)]
    out = pd.DataFrame({"repo": snap.repo})
    out["cluster"] = np.where(ids_train >= 0, ids_train, ids_latest)
    out["cluster_name"] = np.where(ids_train >= 0, names_train, names_latest)
    out["snapshot"] = np.where(ids_train >= 0, TRAIN_END, np.where(ids_latest >= 0, DATASET_END, "none"))
    out["used_in_fit"] = fit_mask.astype(int)
    out["history_partial_at_snapshot"] = np.where(ids_train >= 0, partial_train,
                                                  snap["latest__partial"].to_numpy(bool)).astype(int)
    stats_used = S.copy()                                  # the stats each label came from
    stats_used.loc[ids_train < 0] = L.loc[ids_train < 0].to_numpy()
    out = pd.concat([out, stats_used.reset_index(drop=True)], axis=1)
    out.to_csv(DATA / "repo_clusters.csv", index=False)
    counts["repos_labelled_from_train_end_snapshot"] = int((out.snapshot == TRAIN_END).sum())
    counts["repos_labelled_from_latest_snapshot"] = int((out.snapshot == DATASET_END).sum())
    counts["repos_unlabelled"] = int((out.snapshot == "none").sum())

    # --- 6. does the repo type relate to merging? (each pair uses its own as-of-t repo stats)
    pairs = pd.read_pickle(DATA / "pairs.pkl")
    pairs = pairs[pairs.split.isin(["train", "val", "test"])].copy()
    pairs["cluster"], pairs["cluster_name"] = assign_repo_cluster(bundle, pairs)
    split_counts = pairs.split.value_counts().reindex(["train", "val", "test"]).fillna(0).astype(int).to_dict()
    merge_by_cluster = {}
    for split in ("train", "val", "test"):
        p = pairs[pairs.split == split]
        rows = []
        for (cid, cname), g in p.groupby(["cluster", "cluster_name"]):
            outs = g[g.author_insider == 0]
            rows.append({"cluster": int(cid), "name": cname, "n_pairs": len(g), "merge_rate": float(g.merged.mean()),
                         "n_outsider_pairs": len(outs),
                         "outsider_merge_rate": float(outs.merged.mean()) if len(outs) else None})
        merge_by_cluster[split] = {"overall_merge_rate": float(p.merged.mean()) if len(p) else None,
                                   "share_with_cluster": float((p.cluster >= 0).mean()) if len(p) else None,
                                   "by_cluster": rows}

    # --- figures
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot([r["k"] for r in kmeans_rows], [r["inertia"] for r in kmeans_rows], "o-")
    ax[0].set(title="K-means elbow", xlabel="k", ylabel="inertia (within-cluster SSE)")
    ax[1].plot([r["k"] for r in kmeans_rows], [r["silhouette"] for r in kmeans_rows], "o-", label="K-means")
    for metric, style in (("euclidean", "s--"), ("manhattan", "^--")):
        rr = [r for r in medoid_rows if r["method"] == "K-medoids" and r["metric"] == metric]
        ax[1].plot([r["k"] for r in rr], [r["silhouette"] for r in rr], style, label=f"K-medoids ({metric})")
    rr = [r for r in agg_rows if r["linkage"] == "ward"]
    ax[1].plot([r["k"] for r in rr], [r["silhouette"] for r in rr], "d:", label="agglomerative (ward)")
    ax[1].axvline(k_star, color="grey", lw=0.8)
    ax[1].set(title="Silhouette vs k (higher = better)", xlabel="k", ylabel="silhouette")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "s6_elbow_silhouette.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(kdist)
    ax.axhline(eps_knee, color="red", lw=0.8, label=f"knee eps = {eps_knee:.2f}")
    ax.set(title=f"DBSCAN k-distance plot (k = {min_samples})", xlabel="repos sorted by distance",
           ylabel=f"distance to {min_samples - 1}th neighbour")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "s6_kdistance.png", dpi=120)
    plt.close(fig)

    svd = TruncatedSVD(n_components=2, random_state=RANDOM_STATE).fit(Z)   # Z is centred, so this equals PCA
    P, C = svd.transform(Z), svd.transform(centers)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for cid in range(k_star):
        ax.scatter(P[labels == cid, 0], P[labels == cid, 1], s=18, alpha=0.75, label=f"{cid}: {names[cid]}")
    ax.scatter(C[:, 0], C[:, 1], marker="X", s=140, c="black", label="centres (medoids)" if kind == "kmedoids" else "centres")
    ev = svd.explained_variance_ratio_
    ax.set(title=f"Repo clusters ({kind}, k={k_star}) on 2 SVD components",
           xlabel=f"component 1 ({ev[0]:.0%} of variance)", ylabel=f"component 2 ({ev[1]:.0%} of variance)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "s6_scatter.png", dpi=120)
    plt.close(fig)

    Lk = linkage(Z, method="ward")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    if n_fit <= 40:
        dendrogram(Lk, labels=[r.split("/")[-1][:18] for r in fit_repos], leaf_rotation=90, leaf_font_size=7, ax=ax)
    else:
        dendrogram(Lk, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=7, ax=ax)
    ax.set(title="Agglomerative clustering of repos (ward linkage)", ylabel="merge distance")
    fig.tight_layout()
    fig.savefig(FIGURES / "s6_dendrogram.png", dpi=120)
    plt.close(fig)

    # --- report json
    def summary_row(method, metric, rows):
        """Best k by silhouette for one method, plus how it does at the chosen k."""
        with_sil = [r for r in rows if r["silhouette"] is not None]
        b = max(with_sil, key=lambda r: r["silhouette"]) if with_sil else {"k": None, "silhouette": None, "sizes": None}
        at = next(r for r in rows if r["k"] == k_star)
        return {"method": method, "metric": metric, "best_k": b["k"], "best_silhouette": b["silhouette"],
                "sizes_at_best_k": b["sizes"],
                "silhouette_at_chosen_k": at["silhouette"], "sizes_at_chosen_k": at["sizes"]}

    method_summary = [summary_row("K-means", "euclidean", kmeans_rows)]
    for m in ("K-medoids", "CLARA"):
        for metric in ("euclidean", "manhattan"):
            method_summary.append(summary_row(m, metric, [r for r in medoid_rows if r["method"] == m and r["metric"] == metric]))
    for link in ("ward", "complete", "average", "single"):
        method_summary.append(summary_row(f"agglomerative ({link})", "euclidean", [r for r in agg_rows if r["linkage"] == link]))

    report = {
        "what": "repository clustering by PR-handling behaviour; snapshot as of TRAIN_END",
        "snapshot_date": TRAIN_END, "min_prs_year_for_fit": MIN_PRS_YEAR, "features": RAW_COLS, "log1p_on": LOG_COLS,
        "missing_share_before_imputation": missing_share,
        "counts": counts, "pair_rows_per_split": split_counts,
        "kmeans": kmeans_rows, "kmedoids_and_clara": medoid_rows, "agglomerative": agg_rows,
        "dbscan": {"min_samples": min_samples, "eps_from_knee": eps_knee, "runs": dbscan_rows},
        "method_summary": method_summary,
        "chosen": {"kind": kind, "k": k_star, "why": why, "silhouette": chosen["silhouette"],
                   "davies_bouldin": chosen["davies_bouldin"], "sizes": chosen["sizes"],
                   "size_by_cluster": {str(c): int((labels == c).sum()) for c in range(k_star)},
                   "names": {str(c): n for c, n in names.items()},
                   "descriptions": {str(c): d for c, d in descriptions.items()},
                   "centers_z": {str(c): dict(zip(RAW_COLS, np.round(centers[c], 3).tolist())) for c in range(k_star)},
                   "member_mean_z": {str(c): dict(zip(RAW_COLS, np.round(mean_z[c], 3).tolist())) for c in range(k_star)},
                   "profiles_raw_median": {str(c): p for c, p in profiles.items()}},
        "agreement_ari_with_deployed": agree,
        "ablations": ablations,
        "merge_rate_by_cluster": merge_by_cluster,
        "note": "Unsupervised: no labels were used to fit or choose. The val/test merge rates are descriptive only.",
    }
    (REPORTS / f"{NAME}.json").write_text(json.dumps(report, indent=2, default=to_py), encoding="utf-8")
    write_markdown(report)
    print(f"wrote {REPORTS / (NAME + '.json')}, {REPORTS / (NAME + '.md')}, models/repo_clusters.joblib, data/repo_clusters.csv")


def write_markdown(r):
    c = r["counts"]
    ch = r["chosen"]
    k = ch["k"]
    L = []
    L.append("# Step 6: repository types (clustering)\n")
    L.append("**Goal.** Group repositories by how they treat pull requests, so the recommendation reason can say e.g. "
             "\"repo type: welcoming & fast\", and so the merge model can optionally use the group as a feature.\n")
    L.append(f"**Data.** Each repo is described by its PR statistics as of {r['snapshot_date']} (the end of the training "
             "period, so nothing from validation or test is used), over the previous 365 days: "
             + ", ".join(SHORT[x] for x in r["features"]) + ". "
             f"The time / volume columns get log1p (heavy tails), missing values the median, then standard scaling.\n")
    L.append(f"Repos listed: {c['repos_listed']}; with a downloaded PR history: {c['repos_with_history_file']}; "
             f"used for fitting (>= {r['min_prs_year_for_fit']} PRs in the year): **{c['repos_used_for_fitting']}**; "
             f"skipped for too little history: {c['repos_skipped_too_little_history']}; skipped because the stored "
             f"listing (newest 2000 PRs) does not reach back a full year before {r['snapshot_date']}: "
             f"{c['repos_skipped_partial_history_window']}. "
             f"After fitting, {c['repos_labelled_from_train_end_snapshot']} repos get a type from the {r['snapshot_date']} "
             f"snapshot, {c['repos_labelled_from_latest_snapshot']} more (young repos, or listings cut off before "
             f"{r['snapshot_date']}) from a {DATASET_END} snapshot (only if that year is fully covered), "
             f"{c['repos_unlabelled']} stay unlabelled. Response-time stats come from the detailed linked PRs of step 2, "
             "the same source the training pairs, the merge model and the backend use.\n")
    L.append("## What was compared\n")
    L.append("All methods run on the same standardised features. Silhouette: how much closer a repo is to its own "
             "cluster than to the next one (-1..1, higher better). Davies-Bouldin: average similarity of each cluster "
             "to its closest neighbour (lower better). K-medoids with Manhattan distance is scored with a Manhattan "
             "silhouette (Davies-Bouldin is always Euclidean; sklearn offers no other distance for it).\n")
    L.append("### K-means, k = 2..8 (elbow + silhouette)\n")
    L.append("| k | inertia | silhouette | Davies-Bouldin | cluster sizes |\n|---|---|---|---|---|")
    for row in r["kmeans"]:
        L.append(f"| {row['k']} | {row['inertia']:.1f} | {fmt(row['silhouette'])} | {fmt(row['davies_bouldin'])} | {row['sizes']} |")
    L.append("\n### Best k per method, and each method at the chosen k\n")
    L.append(f"| method | distance | best k (silhouette) | best silhouette | sizes at best k | silhouette at k={k} | sizes at k={k} |\n|---|---|---|---|---|---|---|")
    for m in r["method_summary"]:
        L.append(f"| {m['method']} | {m['metric']} | {m['best_k']} | {fmt(m['best_silhouette'])} | {m['sizes_at_best_k']} | "
                 f"{fmt(m['silhouette_at_chosen_k'])} | {m['sizes_at_chosen_k']} |")
    L.append("\nA high silhouette with sizes like [21, 1] only means one outlier repo was split off; that is not a "
             "useful \"repo type\", which is why the selection rule rejects solutions with tiny clusters.")
    L.append("\nAgreement with the deployed grouping (adjusted Rand index, 1 = identical, 0 = chance): "
             + ", ".join(f"{a} {v:.2f}" for a, v in r["agreement_ari_with_deployed"].items()) + ".\n")
    d = r["dbscan"]
    L.append(f"### DBSCAN (min_samples = {d['min_samples']}, eps from the knee of the k-distance plot = {d['eps_from_knee']:.2f})\n")
    L.append("| eps | clusters | noise share | silhouette (non-noise) | sizes |\n|---|---|---|---|---|")
    for row in d["runs"]:
        L.append(f"| {row['eps']:.2f} ({row['eps_factor']}x knee) | {row['n_clusters']} | {row['noise_share']:.0%} | "
                 f"{fmt(row['silhouette'])} | {row['sizes']} |")
    knee_run = next(x for x in d["runs"] if x["eps_factor"] == 1.0)
    L.append(f"\nDBSCAN looks for dense regions and calls everything else noise. At the knee eps it found "
             f"{knee_run['n_clusters']} cluster(s) with {knee_run['noise_share']:.0%} noise. It is not deployed: repo "
             "behaviour is more of a continuum than separated dense blobs, the result swings a lot with eps, noise "
             "repos would get no type, and it has no rule for assigning a new repo.\n")
    kind_name = "K-means" if ch["kind"] == "kmeans" else "K-medoids (Euclidean)"
    L.append(f"## Chosen model: {kind_name}, k = {k}\n")
    L.append(f"Why: {ch['why']} Only K-means and K-medoids were candidates for deployment, because both assign a "
             "new repo with the simple nearest-centre rule (`prism/clustering.py: assign_repo_cluster`). The selection "
             f"rule (no cluster smaller than {MIN_CLUSTER_SHARE:.0%} of repos or 2 repos; prefer k = 3-4 within "
             f"{SIL_TOLERANCE} silhouette of the best) was fixed before looking at the results. Silhouette "
             f"{fmt(ch['silhouette'])}, Davies-Bouldin {fmt(ch['davies_bouldin'])}.\n")
    L.append("Cluster names come from a fixed rule (`name_clusters`): each name has a score from the cluster's average "
             "z-scores (e.g. \"rarely merges outside PRs\" = minus the outsider-merge-rate z-score) and a sanity check in "
             "raw units (e.g. that name needs an outsider merge rate below 50%). The best allowed (cluster, name) pairs "
             "are taken greedily, each name once, so re-running gives the same names.\n")
    L.append("| cluster | name | repos | " + " | ".join(SHORT[x] for x in RAW_COLS) + " |")
    L.append("|---|---|---|" + "---|" * len(RAW_COLS))
    for cid_s, prof in ch["profiles_raw_median"].items():
        L.append(f"| {cid_s} | {ch['names'][cid_s]} | {ch['size_by_cluster'][cid_s]} | " + " | ".join(
            (f"{prof[x]:.0%}" if "rate" in x or "share" in x else f"{prof[x]:.1f}") if prof[x] == prof[x] else "-"
            for x in RAW_COLS) + " |")
    L.append("\n(Values are the median over the repos in each cluster, in raw units. Cluster sizes, largest first: "
             f"{ch['sizes']}.)\n")
    L.append("## Does the repo type relate to merging? (descriptive check only)\n")
    L.append("Every (issue, PR) pair is assigned to a type using the repo stats known when that PR was opened. "
             f"Pairs whose repo had fewer than {r['min_prs_year_for_fit']} PRs in the previous year get \"{UNKNOWN_NAME}\". "
             "Nothing was chosen from these numbers.\n")
    L.append("| split | cluster | n pairs | merge rate | n outsider pairs | outsider merge rate |\n|---|---|---|---|---|---|")
    for split in ("train", "val", "test"):
        m = r["merge_rate_by_cluster"][split]
        for row in m["by_cluster"]:
            L.append(f"| {split} | {row['name']} | {row['n_pairs']} | {row['merge_rate']:.0%} | {row['n_outsider_pairs']} | "
                     f"{'-' if row['outsider_merge_rate'] is None else format(row['outsider_merge_rate'], '.0%')} |")
        if m["overall_merge_rate"] is not None:
            L.append(f"| {split} | *all* | {sum(x['n_pairs'] for x in m['by_cluster'])} | {m['overall_merge_rate']:.0%} | | |")
    L.append(f"\n## Ablations ({kind_name}, same k, preprocessing changed)\n")
    L.append("| variant | silhouette (own space) | ARI vs deployed |\n|---|---|---|")
    for v, a in r["ablations"].items():
        L.append(f"| {v} | {fmt(a['silhouette'])} | {a['ari_vs_deployed']:.2f} |")
    L.append("\nARI vs deployed shows how much the grouping changes (1 = same groups). Without scaling, columns with a "
             "larger numeric range (log PR count, log hours: 0 to about 8) carry more weight in the distance than the "
             "rates (0 to 1). Silhouettes computed in a different feature space are not directly comparable, so a higher "
             "silhouette for a variant does not make it the better choice.\n")
    L.append("## Honest caveats\n")
    caveats = []
    if c["repos_used_for_fitting"] < 100:
        caveats.append(f"Only {c['repos_used_for_fitting']} repos had enough history at this run (histories were still "
                       "downloading), so the clusters and names may change when the full data is in.")
    if ch["silhouette"] is not None and ch["silhouette"] < 0.25:
        caveats.append(f"The silhouette of the chosen model is {ch['silhouette']:.2f}, which is weak structure: repo "
                       "behaviour is a continuum, and the clusters are a convenient summary, not natural groups.")
    if min(ch["sizes"]) <= 3:
        small_c = [cid for cid, n in ch["size_by_cluster"].items() if n == min(ch["sizes"])]
        caveats.append(f"The smallest cluster (\"{ch['names'][small_c[0]]}\") has only {min(ch['sizes'])} repos, so its "
                       "centre and name rest on very few projects.")
    # flag any cluster whose name says "low merging" but whose later PRs merged at least as often as average
    for split in ("val", "test"):
        m = r["merge_rate_by_cluster"][split]
        for row in m["by_cluster"]:
            if row["name"] == "rarely merges outside PRs" and m["overall_merge_rate"] is not None \
                    and row["merge_rate"] >= m["overall_merge_rate"]:
                caveats.append(f"On {split}, pairs in the \"rarely merges outside PRs\" group were merged "
                               f"{row['merge_rate']:.0%} of the time (n = {row['n_pairs']}) vs {m['overall_merge_rate']:.0%} "
                               "overall, so on this data the name does not hold up for later PRs.")
    for split in ("val", "test"):
        rows = [x for x in r["merge_rate_by_cluster"][split]["by_cluster"] if x["cluster"] >= 0]
        welcoming = [x for x in rows if x["name"] == "welcoming & fast"]
        if welcoming and rows and welcoming[0]["merge_rate"] < max(x["merge_rate"] for x in rows):
            top = max(rows, key=lambda x: x["merge_rate"])
            caveats.append(f"On {split}, the \"welcoming & fast\" group's PRs were merged {welcoming[0]['merge_rate']:.0%} "
                           f"of the time (n = {welcoming[0]['n_pairs']}), less than \"{top['name']}\" ({top['merge_rate']:.0%}, "
                           f"n = {top['n_pairs']}). The groups describe past repo behaviour; they do not by themselves "
                           "predict whether a given PR is merged (small n per group, and issue/author factors matter).")
    caveats.append("The snapshot is taken at the end of the training period. For the merge model, the cluster of a "
                   "training row should be computed from that row's own as-of-t repo stats with assign_repo_cluster "
                   "(as done in the descriptive check), not taken from data/repo_clusters.csv, which would use "
                   "statistics from after early training rows.")
    caveats.append("Names are a rule-of-thumb summary of the centre (relative to the other repos in the data), not a "
                   "judgement about any project.")
    caveats.append("Silhouette is computed on the same points that were clustered; there is no labelled ground truth.")
    L += [f"- {x}" for x in caveats]
    L.append("\n## Syllabus topics covered\n")
    L.append("- **Clustering / similarity and distance measures**: Euclidean and Manhattan distance "
             "(`prism/clustering.py: pairwise_distances`).")
    L.append("- **K-means**: `sklearn.cluster.KMeans`, elbow on inertia + silhouette (`pipeline/s6_repo_clusters.py: main`).")
    L.append("- **Choosing the model**: silhouette (`sklearn.metrics.silhouette_score`), Davies-Bouldin, cluster sizes; "
             "agreement between methods with the adjusted Rand index (`adjusted_rand_score`).")
    L.append("- **K-medoids**: PAM-style alternating assign/update in plain numpy (`prism/clustering.py: kmedoids`).")
    L.append("- **CLARA**: K-medoids on random subsamples, best medoids judged on all points (`prism/clustering.py: clara`).")
    L.append("- **Hierarchical agglomerative clustering with linkage methods**: `sklearn.cluster.AgglomerativeClustering` "
             "(ward / complete / average / single) and `scipy.cluster.hierarchy.linkage` + `dendrogram`.")
    L.append("- **DBSCAN**: `sklearn.cluster.DBSCAN`, eps from the k-distance plot (`knee_point`).")
    L.append("- **Data preprocessing**: missing data (`SimpleImputer(strategy='median')`), outliers / heavy tails (log1p), "
             "scaling (`StandardScaler`), dimensionality reduction for the plot (`TruncatedSVD`).")
    L.append("\nFigures: `reports/figures/s6_elbow_silhouette.png`, `s6_kdistance.png`, `s6_scatter.png`, `s6_dendrogram.png`.\n")
    (REPORTS / f"{NAME}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
