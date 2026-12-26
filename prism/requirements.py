"""Hidden requirements of an issue: helpers shared by training (pipeline/s7_requirements.py) and the backend.

A "requirement" is a tag of the real fix: a language ('lang:python'), a generic area ('area:tests')
or a library ('lib:pandas'). This module holds the pieces that must be computed IDENTICALLY at
training time and at live time:

  build_vocab        which tags the model predicts (frequent enough in the training fixes)
  tag_matrix         list-of-tags column -> 0/1 matrix (rows x tags)
  add_prior_columns  the REPO PRIOR features: share of the repo's earlier fixes that had each tag
  CosineKNNTagger    k-nearest-neighbour tagger (cosine similarity), a small sklearn-style estimator
  PriorBlend         average of a text model's probabilities and the repo prior (a simple ensemble)
  predict_dirs       "likely folder" kNN: which top-level directory the fix will probably touch

Time safety: a prior or a folder guess for a row at time t only uses fixes MERGED BEFORE t.
Live use: t = now and fixes_df = all merged rows of data/pairs.pkl (after add_engineered for the
folder predictor, which needs the 'text' column).
"""
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import normalize

# A tag must appear in at least this many TRAIN fixes, from at least this many repos, to be predicted.
# Rows: too rare tags cannot be learned (and their AUC is pure noise).
# Repos: a tag that lives in only one or two repos is really a repo identity, not a skill.
MIN_TAG_ROWS = 10
MIN_TAG_REPOS = 3
DROP_TAGS = {"lang:text"}          # plain .txt files: not a skill anyone looks for


def tag_group(tag):
    """'lib:pandas' -> 'lib'."""
    return tag.split(":", 1)[0]


def build_vocab(train_fixes, min_rows=MIN_TAG_ROWS, min_repos=MIN_TAG_REPOS):
    """Tags present in >= min_rows training fixes and >= min_repos distinct repos (sorted)."""
    n_rows = Counter()
    repos = defaultdict(set)
    for repo, tags in zip(train_fixes["repo"], train_fixes["tags"]):
        for tag in set(tags):
            n_rows[tag] += 1
            repos[tag].add(repo)
    vocab = [t for t in n_rows if n_rows[t] >= min_rows and len(repos[t]) >= min_repos and t not in DROP_TAGS]
    return sorted(vocab)


def tag_matrix(tags_series, vocab):
    """Column of tag lists -> (n, L) 0/1 int matrix in vocab order (tags outside vocab ignored)."""
    index = {t: j for j, t in enumerate(vocab)}
    Y = np.zeros((len(tags_series), len(vocab)), dtype=int)
    for i, tags in enumerate(tags_series):
        for t in tags:
            j = index.get(t)
            if j is not None:
                Y[i, j] = 1
    return Y


def prior_column_names(vocab):
    return [f"prior_{j}" for j in range(len(vocab))] + ["prior_n"]


def _utc_ns(values):
    """Datetimes (tz-aware or naive, assumed UTC) -> int64 nanoseconds, so searchsorted works."""
    # as_unit("ns"): a column made from pd.Timestamp.now() can be in microseconds, and mixing units would
    # silently compare numbers 1,000 times apart.
    return pd.to_datetime(pd.Series(values), utc=True).dt.as_unit("ns").astype("int64").to_numpy()


def add_prior_columns(rows_df, fixes_df, vocab, fallback=None, t_col="pr_created"):
    """Return a copy of rows_df with columns prior_0..prior_{L-1} and prior_n.

    prior_j = (earlier fixes of the same repo that had tag j) / (earlier fixes where tag j could be seen)
    "earlier" = merged strictly before the row's time t (rows_df[t_col]), so no future information.
    Library tags are only known for repos whose code was downloaded (code_read == 1), so for lib:*
    tags the denominator counts only those fixes; lang:* and area:* use all earlier fixes.
    When the denominator is 0 (no history), prior_j = fallback[j] (the global training frequency,
    like imputing a missing value with a training statistic). prior_n = log1p(number of earlier fixes).

    Efficient version: per repo, sort fixes by merge time, take cumulative tag counts, and find the
    number of fixes merged before each t with np.searchsorted (one binary search per row).
    """
    L = len(vocab)
    fallback = np.zeros(L) if fallback is None else np.asarray(fallback, dtype=float)
    is_lib = np.array([tag_group(t) == "lib" for t in vocab])

    fixes = fixes_df[fixes_df["merged_at"].notna()]
    code_read = fixes["code_read"].fillna(0).to_numpy() if "code_read" in fixes else np.ones(len(fixes))
    Y_fix = tag_matrix(fixes["tags"], vocab)
    fix_time = _utc_ns(fixes["merged_at"])
    fix_repo = fixes["repo"].to_numpy()

    # one sorted cumulative table per repo
    tables = {}
    for repo in np.unique(fix_repo):
        idx = np.where(fix_repo == repo)[0]
        idx = idx[np.argsort(fix_time[idx], kind="stable")]
        # a leading row of zeros so that "0 earlier fixes" -> counts of 0
        cum_tags = np.vstack([np.zeros((1, L)), np.cumsum(Y_fix[idx], axis=0)])
        cum_code = np.concatenate([[0], np.cumsum(code_read[idx])])
        tables[repo] = (fix_time[idx], cum_tags, cum_code)

    out = rows_df.copy()
    row_time = _utc_ns(out[t_col])
    prior = np.tile(fallback, (len(out), 1))
    n_before = np.zeros(len(out))
    for i, repo in enumerate(out["repo"].to_numpy()):
        if repo not in tables:
            continue
        times, cum_tags, cum_code = tables[repo]
        k = np.searchsorted(times, row_time[i], side="left")     # fixes merged strictly before t
        n_before[i] = k
        denom = np.where(is_lib, cum_code[k], k)                  # per-tag "how many could show it"
        counts = cum_tags[k]
        prior[i] = np.where(denom > 0, counts / np.maximum(denom, 1), fallback)

    # add all new columns in one go (adding them one by one fragments the DataFrame and is slow)
    new = pd.DataFrame(prior, columns=[f"prior_{j}" for j in range(L)], index=out.index)
    new["prior_n"] = np.log1p(n_before)
    return pd.concat([out.drop(columns=new.columns, errors="ignore"), new], axis=1)


# ---------------------------------------------------------------- kNN tagger
class CosineKNNTagger(BaseEstimator, ClassifierMixin):
    """k-nearest neighbours for multi-label tags, with cosine similarity.

    Input X: dense vectors (here TF-IDF reduced by SVD). Y: (n, L) 0/1 matrix.
    predict_proba(x)[j] = sum of similarity of the k nearest training rows that have tag j
                          / sum of similarity of the k nearest training rows.
    Negative similarities are clipped to 0 (an opposite-direction text is not evidence).
    """

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, Y):
        self.X_ = normalize(np.asarray(X, dtype=float))   # unit length -> dot product = cosine similarity
        self.Y_ = np.asarray(Y, dtype=float)
        self.classes_ = np.arange(self.Y_.shape[1])
        self.base_rate_ = self.Y_.mean(axis=0)              # used if all k similarities are 0
        return self

    def predict_proba(self, X):
        sims = normalize(np.asarray(X, dtype=float)) @ self.X_.T
        k = min(self.k, sims.shape[1])
        out = np.zeros((sims.shape[0], self.Y_.shape[1]))
        for i in range(sims.shape[0]):
            nn = np.argpartition(-sims[i], k - 1)[:k]        # indices of the k most similar rows
            w = np.clip(sims[i, nn], 0, None)
            out[i] = (w @ self.Y_[nn]) / w.sum() if w.sum() > 0 else self.base_rate_
        return out

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ---------------------------------------------------------------- text model + prior, averaged
class PriorBlend(BaseEstimator, ClassifierMixin):
    """Weighted average of two opinions about each tag (a simple averaging ensemble):

        p(tag j) = weight * text_model's probability  +  (1 - weight) * prior_j

    text_model: an unfitted sklearn Pipeline that reads only the text (e.g. TF-IDF + logistic regression).
    prior_cols: the columns prior_0..prior_{L-1} made by add_prior_columns (raw shares, no prior_n).
    Why not one model with both inputs? With one-vs-rest, each tag's model sees all L prior columns
    and must learn that "its own" column matters; with a few thousand training rows and ~200 tags it
    does not (on validation the joint logistic regression is no better than the prior alone, see
    reports/s7_requirements.md). Averaging keeps the prior exactly as it is and lets the text move it
    up or down. `weight` is chosen on validation.
    """

    def __init__(self, text_model=None, prior_cols=(), weight=0.3):
        self.text_model = text_model
        self.prior_cols = prior_cols
        self.weight = weight

    def fit(self, X, Y):
        self.text_model_ = clone(self.text_model).fit(X, Y)
        self.classes_ = np.arange(np.asarray(Y).shape[1])
        return self

    def predict_proba(self, X):
        text_p = np.asarray(self.text_model_.predict_proba(X))
        prior = X[list(self.prior_cols)].to_numpy(dtype=float)
        return self.weight * text_p + (1 - self.weight) * prior

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


# ---------------------------------------------------------------- likely folder (kNN)
def rank_dirs(sims, past_dirs, k=5):
    """Rank top-level directories by a similarity-weighted vote of the k most similar past fixes.

    sims: cosine similarity of the issue to each earlier fix of the same repo (1-D array, length m);
    past_dirs: list of m lists of directory names. Ties (e.g. all similarities 0) are broken by how
    often the directory appears among ALL earlier fixes, so with no textual match the answer falls
    back to "the repo's most common folder".
    """
    if len(sims) == 0:
        return []
    nn = np.argsort(-sims, kind="stable")[:min(k, len(sims))]   # the k most similar earlier fixes
    freq = Counter(d for dirs in past_dirs for d in dirs)
    score = defaultdict(float)
    for i in nn:
        for d in past_dirs[i]:
            score[d] += sims[i]
    return sorted(freq, key=lambda d: (score[d], freq[d]), reverse=True)


def predict_dirs(vectorizer, repo, issue_text, past_fixes_df, t, k=5):
    """Likely top-level folders for an issue of `repo` at time t, best first.

    vectorizer: fitted TfidfVectorizer (saved in models/requirements.joblib as 'dir_vectorizer').
    past_fixes_df: merged fixes with columns repo, merged_at, dirs and 'text' (from add_engineered).
    Only fixes of the same repo merged before t are used.
    Returns a list of (directory, share_of_vote) pairs; empty if the repo has no earlier fixes.
    """
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    past = past_fixes_df[(past_fixes_df["repo"] == repo) & (past_fixes_df["merged_at"] < t)]
    past = past[past["dirs"].apply(len) > 0]
    if len(past) == 0:
        return []
    q = vectorizer.transform([issue_text])
    P = vectorizer.transform(past["text"])
    past_dirs = list(past["dirs"])
    sims = (P @ q.T).toarray().ravel()        # TF-IDF rows have unit length, so dot product = cosine
    ranked = rank_dirs(sims, past_dirs, k=k)
    # a readable confidence: share of the k neighbours whose fix touched that folder
    nn = np.argsort(-sims, kind="stable")[:min(k, len(sims))]
    share = {d: sum(d in past_dirs[i] for i in nn) / len(nn) for d in ranked}
    return [(d, round(share[d], 2)) for d in ranked]
