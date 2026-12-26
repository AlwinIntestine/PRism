"""Clustering helpers for grouping repositories by how they treat pull requests.

Contents (all plain numpy, so every line can be explained):
  pairwise_distances(A, B, metric)  Euclidean or Manhattan distance between every row of A and every row of B
  kmedoids(X, k, metric, ...)       K-medoids with the simple alternating ("Voronoi iteration") form of PAM
  clara(X, k, metric, ...)          CLARA: K-medoids on several random subsamples, keep the best medoids for ALL points
  repo_feature_matrix(stats, ...)   raw repo stats -> the model's input columns (log1p on the heavy-tailed ones)
  assign_repo_cluster(bundle, stats) nearest-centre rule used by the backend and by other scripts

Why K-medoids at all when K-means exists? A medoid is a real repository (not an average of several),
so it is robust to outliers and works with any distance, e.g. Manhattan, which is less dominated by a
single extreme feature than Euclidean distance.
"""
import numpy as np
import pandas as pd

# Raw repo statistics the clustering uses (names as produced by prism.repo_stats.stats_asof).
RAW_COLS = ["repo_outsider_merge_rate", "repo_merge_rate", "repo_median_hours_first_response",
            "repo_median_days_to_merge", "repo_no_response_rate", "repo_stale_open_rate",
            "repo_outsider_share", "repo_n_prs_year"]
# Heavy-tailed counts / durations: log1p first, so one repo taking 300 days does not dominate the distance.
LOG_COLS = ["repo_median_hours_first_response", "repo_median_days_to_merge", "repo_n_prs_year"]

UNKNOWN_ID = -1
UNKNOWN_NAME = "not enough history"


# ---------------------------------------------------------------- distances
def pairwise_distances(A, B, metric="euclidean"):
    """Distance from every row of A to every row of B -> array of shape (len(A), len(B))."""
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    diff = A[:, None, :] - B[None, :, :]          # shape (nA, nB, n_features)
    if metric == "euclidean":
        return np.sqrt((diff ** 2).sum(axis=2))    # straight-line distance
    if metric == "manhattan":
        return np.abs(diff).sum(axis=2)            # sum of absolute differences ("city block")
    raise ValueError("metric must be 'euclidean' or 'manhattan'")


# ---------------------------------------------------------------- K-medoids
def _kmedoids_once(D, k, rng, max_iter):
    """One run of K-medoids on a precomputed distance matrix D (n x n). Returns (medoid indices, labels, cost)."""
    n = D.shape[0]
    medoids = rng.choice(n, size=k, replace=False)          # start from k random points
    for _ in range(max_iter):
        labels = np.argmin(D[:, medoids], axis=1)           # step 1: each point joins its nearest medoid
        new_medoids = medoids.copy()
        for c in range(k):                                  # step 2: in each cluster pick the member with
            members = np.where(labels == c)[0]              #   the smallest total distance to the others
            if len(members) == 0:
                continue                                    # empty cluster: keep the old medoid
            within = D[np.ix_(members, members)].sum(axis=1)
            new_medoids[c] = members[np.argmin(within)]
        if np.array_equal(np.sort(new_medoids), np.sort(medoids)):
            break                                           # nothing changed -> converged
        medoids = new_medoids
    labels = np.argmin(D[:, medoids], axis=1)
    cost = D[np.arange(n), medoids[labels]].sum()           # total distance of points to their medoid
    return medoids, labels, cost


def kmedoids(X, k, metric="euclidean", n_init=10, max_iter=100, random_state=42):
    """K-medoids (PAM-style alternating assign / update). Several random starts, keep the lowest cost.

    Returns a dict: medoid_idx (row numbers in X), centers (the medoid rows), labels, cost.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(random_state)
    D = pairwise_distances(X, X, metric)                    # fine for a few hundred repos
    best = None
    for _ in range(n_init):
        medoids, labels, cost = _kmedoids_once(D, k, rng, max_iter)
        if best is None or cost < best[2]:
            best = (medoids, labels, cost)
    medoids, labels, cost = best
    return {"medoid_idx": medoids, "centers": X[medoids], "labels": labels, "cost": float(cost), "metric": metric}


def clara(X, k, metric="euclidean", n_samples=5, sample_size=None, random_state=42):
    """CLARA (Clustering LARge Applications).

    K-medoids needs the full n x n distance matrix, which is too big for large n. CLARA instead runs
    K-medoids on several random subsamples and, for each medoid set found, measures the total cost on
    ALL points (that only needs n x k distances). The medoid set with the lowest full cost wins.
    """
    X = np.asarray(X, dtype=float)
    n = len(X)
    if sample_size is None:
        sample_size = min(n, 40 + 2 * k)                    # the size suggested by Kaufman & Rousseeuw
    rng = np.random.default_rng(random_state)
    best = None
    for s in range(n_samples):
        idx = rng.choice(n, size=sample_size, replace=False)
        res = kmedoids(X[idx], k, metric=metric, n_init=3, random_state=random_state + s)
        centers = res["centers"]
        D_all = pairwise_distances(X, centers, metric)      # n x k only
        labels = np.argmin(D_all, axis=1)
        cost = D_all[np.arange(n), labels].sum()
        if best is None or cost < best["cost"]:
            best = {"medoid_idx": idx[res["medoid_idx"]], "centers": centers, "labels": labels,
                    "cost": float(cost), "metric": metric}
    return best


# ---------------------------------------------------------------- inference
def repo_feature_matrix(stats, raw_cols=RAW_COLS, log_cols=LOG_COLS):
    """Raw stat columns -> DataFrame of model inputs (same order as raw_cols), log1p on the heavy-tailed ones."""
    if isinstance(stats, dict):
        stats = pd.DataFrame([stats])
    X = pd.DataFrame(index=stats.index)
    for c in raw_cols:
        x = pd.to_numeric(stats[c], errors="coerce").astype(float) if c in stats else pd.Series(np.nan, index=stats.index)
        if c in log_cols:
            x = np.log1p(x.clip(lower=0))
        X[c] = x
    return X


def assign_repo_cluster(bundle, stats, require_history=True):
    """Assign repositories to the nearest cluster centre.

    bundle : the dict saved in models/repo_clusters.joblib
    stats  : dict (one repo) or DataFrame (many) with the raw stat columns of bundle["raw_cols"]
    Applies exactly the training transformation: log1p -> median imputation -> standard scaling ->
    nearest centre (Euclidean for K-means; the bundle's metric for K-medoids).
    If require_history, repos with fewer than bundle["min_prs_year"] PRs in the last year get
    cluster -1 ("not enough history"): imputing them to the median would invent a repo type.
    Returns (numpy array of cluster ids, list of names).
    """
    X = repo_feature_matrix(stats, bundle["raw_cols"], bundle["log_cols"])
    Z = bundle["scaler"].transform(bundle["imputer"].transform(X))
    D = pairwise_distances(Z, bundle["centers"], bundle.get("metric", "euclidean"))
    ids = np.argmin(D, axis=1)
    if require_history:
        if isinstance(stats, dict):
            n_prs = pd.Series([stats.get("repo_n_prs_year", np.nan)])
        else:
            n_prs = pd.to_numeric(stats.get("repo_n_prs_year", pd.Series(np.nan, index=stats.index)), errors="coerce")
        too_little = ~(np.asarray(n_prs, dtype=float) >= bundle.get("min_prs_year", 0))   # NaN counts as too little
        ids = np.where(too_little, UNKNOWN_ID, ids)
    names = [bundle["names"].get(int(i), UNKNOWN_NAME) for i in ids]
    return ids, names
