"""s11 - Claim detector: is an issue comment a "claim" ("I'd like to work on this", "/assign")?

Why: the availability estimate (free / claimed / claimed-but-gone-quiet, prism.labels.availability)
needs to know which comments are claims. prism.labels already has a hand-written regex rule
(CLAIM_RX). Here we build a small ML text classifier and compare it with that rule honestly.

Steps
 1. Collect every unique issue comment from data/raw/linked_prs/*.jsonl (read only), clean it with
    prism.text.clean_text and drop empty ones.
 2. Hand-labelled set: a reproducible stratified sample (~600) of comments. Claims are rare, so we
    over-sample comments the regex calls claims, plus "hard" regex-negative comments that contain
    trigger words (work / assign / take / PR / fix / try). The labels live in
    labels/claims_labeled.csv. If that file does not exist yet, the script writes the sample with
    an empty label column and stops, so a person can label it. If it exists, it is just read.
 3. Compare, with stratified 5-fold cross-validation on the labelled set:
      regex rule (no training), Multinomial Naive Bayes on word TF-IDF, Complement Naive Bayes on
      character n-grams, Naive Bayes / Logistic Regression with the regex as an extra feature,
      Logistic Regression, linear SVM, k-nearest neighbours.
    Cross-validation (not the time split used elsewhere) because this task is about language
    ("can I take this?"), which does not drift much over a few years, and 600 rows is too small to
    give a separate test set of useful size.
    Because the sample is claim-enriched on purpose, every metric is reported twice: on the sample
    as it is, and re-weighted to the NATURAL mix of comments (each labelled row counts for the
    number of comments of its stratum it represents). The natural-mix numbers are what the
    detector really meets, so model choice uses them.
 4. Weak supervision check: train Naive Bayes on the regex's OUTPUT for all unlabelled comments
    and test it on the hand labels. Does it learn more than the regex, or just copy it?
 5. Pick the final model, choose the probability threshold that maximises (natural-mix) F1 on the
    cross-validated (out-of-fold) probabilities, refit on all labelled rows and save
    models/claims.joblib = {"pipe", "threshold", "metrics"}.
 6. Two checks without hand labels (no network needed): (a) are flagged comments followed by a PR
    from the same person more often? (b) does availability() computed just before a historical PR
    relate to another person's PR attempt and to the merge outcome?
 Outputs: reports/s11_claims.json, reports/s11_claims.md (generated from the same numbers),
 reports/figures/s11_claims_*.png, models/claims.joblib.
"""
import hashlib
import json
import pathlib
import re
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from prism.claims import TEXT_CHARS, normalise_comment, regex_flag_feature  # noqa: E402
from prism.config import DATA, FIGURES, MODELS, RANDOM_STATE, RAW, REPORTS, ROOT  # noqa: E402
from prism.labels import availability, is_claim_rule  # noqa: E402
from prism.text import clean_text  # noqa: E402

NAME = "s11_claims"
LABELS_CSV = ROOT / "labels" / "claims_labeled.csv"
# TEXT_CHARS (1500, from prism.claims): claims are short; keeping 1500 chars is plenty, keeps the CSV
# small, and the backend's detector cuts its input the same way.
INSIDER = {"OWNER", "MEMBER", "COLLABORATOR"}

# Sample sizes for the hand-labelled set (fixed seed -> the same sample every time).
N_REGEX_POS = 290          # comments the regex calls claims
N_HARD_NEG = 160           # regex says "no", but they contain a trigger word (the hard cases)
N_OTHER_NEG = 150          # regex says "no" and no trigger word (mostly easy negatives)
TRIGGER_RX = re.compile(r"\b(?:work\w*|assign\w*|tak(?:e|ing)|pr|prs|pull request|fix\w*|try\w*|tried)\b", re.I)

# "is anyone working on this?" / "is this assigned to someone?" - a question, not a claim
ASKING_RX = re.compile(r"\b(?:is|are) (?:any|some) ?(?:one|body) (?:else )?(?:already )?(?:working|assigned|on this)"
                       r"|\bis (?:this|it) (?:still )?(?:being worked|assigned|taken)", re.I)
OFFER_RX = re.compile(r"\b(?:i|i'd|i'll|i'm|me|my)\b", re.I)   # any first-person word = maybe an offer

np.random.seed(RANDOM_STATE)


# ============================================================ 1. collect comments
def comment_key(repo, issue_number, created_at, login):
    """Short stable id for a comment (dedupe key = repo + issue + time + author)."""
    raw = f"{repo}|{issue_number}|{created_at}|{login}"
    return f"{repo}#{issue_number}/" + hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]


def collect_comments():
    """One row per unique issue comment found in the raw linked-PR files."""
    rows = {}
    for path in sorted((RAW / "linked_prs").glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            pr = json.loads(line)
            for issue in (pr.get("closingIssuesReferences") or {}).get("nodes") or []:
                repo = issue["repository"]["nameWithOwner"]
                for c in issue["comments"]["nodes"]:
                    author = c.get("author") or {}
                    login = (author.get("login") or "ghost").lower()
                    cid = comment_key(repo, issue["number"], c["createdAt"], login)
                    if cid in rows:          # the same issue can be linked from several PRs
                        continue
                    text = clean_text(c.get("body"))[:TEXT_CHARS]
                    if not text:
                        continue
                    rows[cid] = {"comment_id": cid, "repo": repo, "issue_number": issue["number"],
                                 "created_at": c["createdAt"], "author": login,
                                 "assoc": c.get("authorAssociation"),
                                 "is_bot": int(author.get("__typename") == "Bot"), "text": text}
    df = pd.DataFrame(list(rows.values())).sort_values("comment_id").reset_index(drop=True)
    df["regex_label"] = df["text"].map(is_claim_rule).astype(int)
    df["stratum"] = np.where(df["regex_label"] == 1, "regex_pos",
                             np.where(df["text"].str.contains(TRIGGER_RX), "hard_neg", "other_neg"))
    return df


# ============================================================ 2. hand-labelled sample
def draw_label_sample(comments):
    """Stratified random sample with a fixed seed (reproducible)."""
    parts = []
    for stratum, n in [("regex_pos", N_REGEX_POS), ("hard_neg", N_HARD_NEG), ("other_neg", N_OTHER_NEG)]:
        pool = comments[comments["stratum"] == stratum]
        parts.append(pool.sample(n=min(n, len(pool)), random_state=RANDOM_STATE))
    sample = pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE)   # shuffle so labelling is blind-ish
    out = sample[["comment_id", "text", "regex_label"]].copy()
    out.insert(2, "label", "")
    return out


def stratum_of(text):
    """Same stratum rule as in collect_comments, for one text (used for the CSV rows)."""
    if is_claim_rule(text):
        return "regex_pos"
    return "hard_neg" if TRIGGER_RX.search(text) else "other_neg"


# ============================================================ 3. candidate models
# Word tokens: the default sklearn pattern drops 1-letter words and the "/" of "/assign", but
# "I" and "/assign" are exactly the words that matter for claims, so we keep them.
# Both vectorizers first run prism.claims.normalise_comment (lower-case, @user, #num).
WORD_TOKENS = r"(?u)/?\b\w+\b"


def word_tfidf():
    # 1-2 grams so "assign me", "i ll", "work on" become features; sublinear tf so a long
    # comment that repeats "fix" 20 times does not dominate. No stop-word list: pronouns matter.
    return TfidfVectorizer(preprocessor=normalise_comment, token_pattern=WORD_TOKENS, ngram_range=(1, 2),
                           min_df=2, sublinear_tf=True)


def char_tfidf():
    # character 2-5 grams inside word boundaries: robust to typos ("assing me", "wanna", "i'l")
    return TfidfVectorizer(preprocessor=normalise_comment, analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                           sublinear_tf=True)


def word_and_char():
    return FeatureUnion([("word", word_tfidf()), ("char", char_tfidf())])


def word_char_regex():
    # feature engineering: the hand-written rule becomes ONE extra 0/1 column next to the TF-IDF
    # columns, so the model can learn how much to trust it and correct it with the words.
    return FeatureUnion([("word", word_tfidf()), ("char", char_tfidf()),
                         ("regex", FunctionTransformer(regex_flag_feature))])


def candidates():
    """name -> unfitted Pipeline. Hyper-parameters are fixed, common defaults (not tuned on CV),
    except a small Naive Bayes alpha comparison which is reported as such."""
    return {
        "nb_word_a0.1": Pipeline([("tfidf", word_tfidf()), ("clf", MultinomialNB(alpha=0.1))]),
        "nb_word_a0.3": Pipeline([("tfidf", word_tfidf()), ("clf", MultinomialNB(alpha=0.3))]),
        "nb_word_a1.0": Pipeline([("tfidf", word_tfidf()), ("clf", MultinomialNB(alpha=1.0))]),
        "cnb_char": Pipeline([("tfidf", char_tfidf()), ("clf", ComplementNB(alpha=0.3))]),
        "nb_word_char": Pipeline([("tfidf", word_and_char()), ("clf", MultinomialNB(alpha=0.1))]),
        "nb_word_char_regex": Pipeline([("tfidf", word_char_regex()), ("clf", MultinomialNB(alpha=0.1))]),
        "logreg_word_char": Pipeline([("tfidf", word_and_char()),
                                      ("clf", LogisticRegression(C=10.0, max_iter=2000))]),
        "logreg_word_char_regex": Pipeline([("tfidf", word_char_regex()),
                                            ("clf", LogisticRegression(C=10.0, max_iter=2000))]),
        "linear_svm_word_char": Pipeline([("tfidf", word_and_char()), ("clf", LinearSVC(C=1.0))]),
        # kNN with cosine distance on TF-IDF: "a comment is a claim if similar comments are"
        "knn_word_k15": Pipeline([("tfidf", word_tfidf()),
                                  ("clf", KNeighborsClassifier(n_neighbors=15, metric="cosine",
                                                               weights="distance", n_jobs=4))]),
    }


def scores_of(pipe, texts):
    """A continuous score for ROC AUC / thresholds: probability if the model has one, else the
    SVM's signed distance to the margin (decision_function)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(texts)[:, 1]
    return pipe.decision_function(texts)


def binary_metrics(y, pred, score=None, weight=None):
    out = {"precision": precision_score(y, pred, zero_division=0, sample_weight=weight),
           "recall": recall_score(y, pred, zero_division=0, sample_weight=weight),
           "f1": f1_score(y, pred, zero_division=0, sample_weight=weight)}
    if score is not None:
        out["roc_auc"] = roc_auc_score(y, score, sample_weight=weight)
    return {k: round(float(v), 4) for k, v in out.items()}


def fold_f1s(y, pred, folds, weight):
    """F1 in each test fold: plain (on the sample) and re-weighted to the natural mix."""
    plain = [f1_score(y[te], pred[te], zero_division=0) for _, te in folds]
    natural = [f1_score(y[te], pred[te], zero_division=0, sample_weight=weight[te]) for _, te in folds]
    return plain, natural


def cross_validate(pipe, texts, y, folds):
    """Out-of-fold predictions and scores. Every row is predicted by a model that never saw it."""
    pred = np.zeros(len(y), dtype=int)
    score = np.zeros(len(y))
    for train_idx, test_idx in folds:
        model = clone(pipe).fit(texts[train_idx], y[train_idx])
        pred[test_idx] = model.predict(texts[test_idx])
        score[test_idx] = scores_of(model, texts[test_idx])
    return pred, score


def best_f1_threshold(y, prob, weight=None):
    """Threshold on P(claim) that maximises F1 (sweep over every distinct probability)."""
    precision, recall, thresholds = precision_recall_curve(y, prob, sample_weight=weight)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = int(np.argmax(f1[:-1]))            # the last point has no threshold
    return float(thresholds[i]), float(f1[i])


def nested_threshold_cv(pipe, texts, y, folds, weight):
    """Fair estimate of "model + tuned threshold". Choosing the threshold on the same out-of-fold
    probabilities we then score is optimistic (the cut is fitted to those rows). Here, for each
    outer fold, the threshold is chosen by an inner 5-fold CV on the outer TRAINING rows only and
    then applied, unchanged, to the outer test rows."""
    pred, score, cuts = np.zeros(len(y), dtype=int), np.zeros(len(y)), []
    for train_idx, test_idx in folds:
        inner = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
                     .split(texts[train_idx], y[train_idx]))
        _, inner_prob = cross_validate(pipe, texts[train_idx], y[train_idx], inner)
        cut, _ = best_f1_threshold(y[train_idx], inner_prob, weight[train_idx])
        model = clone(pipe).fit(texts[train_idx], y[train_idx])
        score[test_idx] = model.predict_proba(texts[test_idx])[:, 1]
        pred[test_idx] = (score[test_idx] >= cut).astype(int)
        cuts.append(round(cut, 4))
    return pred, score, cuts


# ============================================================ 6. end-to-end availability check
def replay_assignees(issue, t, exclude):
    """Who was assigned just before t, and when (replays assign / unassign events)."""
    state, when = {}, {}
    events = [e for e in issue["timelineItems"]["nodes"]
              if e and e["__typename"] in ("AssignedEvent", "UnassignedEvent") and e.get("assignee")]
    for e in sorted(events, key=lambda e: e["createdAt"]):
        if pd.Timestamp(e["createdAt"]) < t:
            login = (e["assignee"].get("login") or "?").lower()
            state[login] = e["__typename"] == "AssignedEvent"
            when[login] = e["createdAt"]
    who = [k for k, on in state.items() if on and k != exclude]
    return who, {k: when[k] for k in who}


def issue_pr_attempts(issue):
    """(author, createdAt) of every PR in the same repo that referenced the issue (timeline)."""
    out = []
    for e in issue["timelineItems"]["nodes"]:
        if e and e["__typename"] == "CrossReferencedEvent":
            src = e.get("source") or {}
            if src.get("number") and (src.get("repository") or {}).get("nameWithOwner") == issue["repository"]["nameWithOwner"]:
                out.append((src.get("number"), ((src.get("author") or {}).get("login") or "").lower(), src.get("createdAt")))
    return out


class LookupDetector:
    """Detector for the offline check: looks up a precomputed decision per cleaned text
    (predicting 30k comments one by one would be slow)."""

    def __init__(self, decisions):
        self.decisions = decisions

    def __call__(self, body):
        return self.decisions.get(clean_text(body)[:TEXT_CHARS], False)


def availability_check(detectors):
    """For every (issue, PR) pair in data/pairs.pkl, compute availability() as it would have looked
    just before the PR was opened (comments and assignments before t, from the PR author's point
    of view: their own comments/assignment are ignored), WITHOUT telling it about other PRs.
    Then see whether the state relates to (a) another person's PR attempt existing before t and
    (b) whether this PR got merged."""
    pairs = pd.read_pickle(DATA / "pairs.pkl")[["pair_id", "merged", "pr_author", "pr_created"]]
    wanted = dict(zip(pairs.pair_id, zip(pairs.merged, pairs.pr_author, pairs.pr_created)))
    rows = []
    for path in sorted((RAW / "linked_prs").glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            pr = json.loads(line)
            pid = f"{pr.get('repo')}#{pr['number']}"
            if pid not in wanted:
                continue
            merged, author, t = wanted[pid]
            issue = pr["closingIssuesReferences"]["nodes"][0]
            comments = [{"author": (c.get("author") or {}).get("login"), "createdAt": c["createdAt"],
                         "body": c.get("body") or ""}
                        for c in issue["comments"]["nodes"]
                        if pd.Timestamp(c["createdAt"]) < t
                        and ((c.get("author") or {}).get("login") or "").lower() != author
                        and (c.get("author") or {}).get("__typename") != "Bot"]
            # maintainers = insiders seen commenting BEFORE t only (no information from after the PR)
            maintainers = {(c.get("author") or {}).get("login", "").lower() for c in issue["comments"]["nodes"]
                           if c.get("authorAssociation") in INSIDER and c.get("author")
                           and pd.Timestamp(c["createdAt"]) < t}
            assignees, assigned_at = replay_assignees(issue, t, exclude=author)
            other_pr = any(num != pr["number"] and who != author and created and pd.Timestamp(created) < t
                           for num, who, created in issue_pr_attempts(issue))
            row = {"pair_id": pid, "merged": merged, "other_pr_before": int(other_pr)}
            for name, det in detectors.items():
                full = {"comments": comments, "assignees": assignees, "assigned_at": assigned_at, "open_prs": []}
                only_comments = {"comments": comments, "assignees": [], "open_prs": []}
                row[f"{name}_state"] = availability(full, now=t, claim_detector=det, maintainers=maintainers)[0]
                row[f"{name}_comment_state"] = availability(only_comments, now=t, claim_detector=det,
                                                            maintainers=maintainers)[0]
            rows.append(row)
    return pd.DataFrame(rows)


def summarise_states(df, col):
    g = df.groupby(col).agg(n=("pair_id", "size"), other_pr_before_rate=("other_pr_before", "mean"),
                            merge_rate=("merged", "mean"))
    return {state: {"n": int(r.n), "other_pr_before_rate": round(float(r.other_pr_before_rate), 4),
                    "merge_rate": round(float(r.merge_rate), 4)} for state, r in g.iterrows()}


def behaviour_check(comments, decisions_by_name):
    """Validation without hand labels: AFTER a comment, did THE SAME PERSON open a PR that
    references the issue? Real claims should be followed by a PR from the claimer more often than
    other comments. Only non-maintainer, non-bot comments count."""
    prs_of_issue = {}
    for path in sorted((RAW / "linked_prs").glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            pr = json.loads(line)
            for issue in (pr.get("closingIssuesReferences") or {}).get("nodes") or []:
                key = (issue["repository"]["nameWithOwner"], issue["number"])
                s = prs_of_issue.setdefault(key, set())
                s.add((((pr.get("author") or {}).get("login") or "").lower(), pr["createdAt"]))
                s.update((who, created) for _, who, created in issue_pr_attempts(issue) if created)
    c = comments[(comments.is_bot == 0) & (~comments.assoc.isin(INSIDER))].copy()
    c["pr_after"] = [int(any(who == a and created > t for who, created in prs_of_issue.get((r, n), ())))
                     for a, r, n, t in zip(c.author, c.repo, c.issue_number, c.created_at)]  # ISO strings compare in time order
    out = {"n_comments": int(len(c)), "base_rate": round(float(c.pr_after.mean()), 4)}
    for name, flags in decisions_by_name.items():
        f = c["text"].map(flags).astype(bool)
        out[name] = {"n_flagged": int(f.sum()),
                     "pr_after_rate_if_flagged": round(float(c.pr_after[f].mean()), 4),
                     "pr_after_rate_if_not_flagged": round(float(c.pr_after[~f].mean()), 4)}
    return out


# ============================================================ main
def main():
    comments = collect_comments()
    print(f"unique non-empty comments: {len(comments)}  regex positives: {comments.regex_label.sum()}")
    print(comments["stratum"].value_counts().to_string())
    if not LABELS_CSV.exists():
        LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
        draw_label_sample(comments).to_csv(LABELS_CSV, index=False, encoding="utf-8")
        print(f"wrote an UNLABELLED sample to {LABELS_CSV}: fill the 'label' column (1 claim / 0 not) and re-run")
        return

    lab = pd.read_csv(LABELS_CSV, encoding="utf-8")
    if lab["label"].isna().any():
        sys.exit(f"{LABELS_CSV} has rows without a label; label them first")
    lab["label"] = lab["label"].astype(int)
    lab["stratum"] = lab["text"].map(stratum_of)
    lab["repo"] = lab["comment_id"].str.split("#").str[0]
    texts, y = lab["text"].to_numpy(), lab["label"].to_numpy()
    print(f"hand-labelled rows: {len(lab)}  claims: {y.sum()}")

    # Sampling weights: each labelled row stands for (stratum size in all comments) / (rows sampled
    # from that stratum). With them we can estimate precision/recall on the NATURAL mix of comments,
    # where claims are rare, not only on our claim-enriched sample.
    pop = comments["stratum"].value_counts()
    sampled = lab["stratum"].value_counts()
    weight = lab["stratum"].map(lambda s: pop.get(s, 0) / sampled[s]).to_numpy()

    report = {"n_comments_collected": int(len(comments)),
              "n_comments_regex_positive": int(comments.regex_label.sum()),
              "strata_population": {k: int(v) for k, v in pop.items()},
              "strata_labelled": {k: int(v) for k, v in sampled.items()},
              "n_labelled": int(len(lab)), "n_labelled_claims": int(y.sum()),
              "labelled_claims_per_stratum": {k: int(v) for k, v in lab.groupby("stratum")["label"].sum().items()},
              "estimated_claim_share_natural_mix": round(float((weight * y).sum() / weight.sum()), 4),
              "labelled_crosstab_regex_vs_hand": {f"regex{r}_hand{h}": int(((lab.regex_label == r) & (lab.label == h)).sum())
                                                  for r in (0, 1) for h in (0, 1)}}

    # ---------------- 3. stratified 5-fold CV on the labelled set
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = list(skf.split(texts, y))
    results, oof = {}, {}
    regex_pred = lab["regex_label"].to_numpy()
    plain, natural = fold_f1s(y, regex_pred, folds, weight)
    results["regex_rule"] = {"sample": binary_metrics(y, regex_pred),
                             "natural_mix": binary_metrics(y, regex_pred, weight=weight),
                             "fold_f1_mean": round(float(np.mean(plain)), 4), "fold_f1_std": round(float(np.std(plain)), 4),
                             "natural_fold_f1_mean": round(float(np.mean(natural)), 4),
                             "natural_fold_f1_std": round(float(np.std(natural)), 4)}
    for name, pipe in candidates().items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)   # kNN warns about sparse+cosine brute force
            pred, score = cross_validate(pipe, texts, y, folds)
        oof[name] = (pred, score)
        plain, natural = fold_f1s(y, pred, folds, weight)
        results[name] = {"sample": binary_metrics(y, pred, score),
                         "natural_mix": binary_metrics(y, pred, score, weight=weight),
                         "fold_f1_mean": round(float(np.mean(plain)), 4), "fold_f1_std": round(float(np.std(plain)), 4),
                         "natural_fold_f1_mean": round(float(np.mean(natural)), 4),
                         "natural_fold_f1_std": round(float(np.std(natural)), 4)}
    for name, r in results.items():
        print(f"{name:24s} sample F1 {r['fold_f1_mean']:.3f}+-{r['fold_f1_std']:.3f}   "
              f"natural-mix F1 {r['natural_fold_f1_mean']:.3f}+-{r['natural_fold_f1_std']:.3f}   "
              f"P/R natural {r['natural_mix']['precision']:.2f}/{r['natural_mix']['recall']:.2f}")
    report["cv_results"] = results

    # ---------------- choose. Criterion = F1 on the NATURAL mix of comments (re-weighted folds),
    # because that is what the detector meets in real issues; the claim-enriched sample flatters
    # the regex (its recall looks high only because we sampled what it fires on).
    # Only models with predict_proba are eligible: the backend needs a probability + threshold.
    # Prefer Naive Bayes (syllabus Bayesian method, fast, explainable) if within noise of the best.
    ml_names = list(candidates())
    eligible = [n for n in ml_names if hasattr(candidates()[n], "predict_proba")]
    key = "natural_fold_f1_mean"
    best = max(eligible, key=lambda n: results[n][key])
    nb_names = [n for n in eligible if n.startswith(("nb_", "cnb_"))]
    best_nb = max(nb_names, key=lambda n: results[n][key])
    noise = results[best]["natural_fold_f1_std"]   # "noise" = how much F1 moves from fold to fold
    gap = results[best][key] - results[best_nb][key]
    chosen = best_nb if gap <= noise else best
    why = (f"criterion = mean natural-mix fold F1. Best = {best} ({results[best][key]:.3f}); best Naive Bayes = "
           f"{best_nb} ({results[best_nb][key]:.3f}); gap {gap:.3f} vs fold-to-fold std {noise:.3f} -> "
           + ("Naive Bayes is within noise, so we keep the simpler, faster, explainable Bayesian model"
              if chosen == best_nb else "the gap is larger than the noise, so we take the best model"))
    print("chosen:", chosen, "|", why)

    # threshold on P(claim), chosen on the out-of-fold probabilities (never on rows the model saw),
    # maximising the natural-mix F1. The sample-optimal threshold is reported for comparison.
    chosen_pipe = candidates()[chosen]
    pred_c, prob_c = oof[chosen]
    threshold, f1_at = best_f1_threshold(y, prob_c, weight)
    threshold_sample, _ = best_f1_threshold(y, prob_c)
    pred_t = (prob_c >= threshold).astype(int)
    cm_model = confusion_matrix(y, pred_t)
    cm_regex = confusion_matrix(y, regex_pred)
    chosen_metrics = {"sample_at_threshold": binary_metrics(y, pred_t, prob_c),
                      "natural_mix_at_threshold": binary_metrics(y, pred_t, prob_c, weight=weight),
                      "sample_optimal_threshold_(not_used)": round(threshold_sample, 4),
                      "confusion_matrix_at_threshold": cm_model.tolist(),
                      "regex_confusion_matrix": cm_regex.tolist()}
    # what the model catches that the regex misses, and vice versa
    missed_by_regex = (y == 1) & (regex_pred == 0)
    regex_false_pos = (y == 0) & (regex_pred == 1)
    chosen_metrics["regex_missed_claims"] = int(missed_by_regex.sum())
    chosen_metrics["of_which_model_catches"] = int((pred_t[missed_by_regex] == 1).sum())
    chosen_metrics["regex_false_positives"] = int(regex_false_pos.sum())
    chosen_metrics["of_which_model_rejects"] = int((pred_t[regex_false_pos] == 0).sum())
    # the numbers above use a threshold tuned on the very predictions they score -> optimistic.
    # The nested estimate below is the fair one to compare with the regex.
    n_pred, n_score, n_cuts = nested_threshold_cv(chosen_pipe, texts, y, folds, weight)
    n_plain, n_natural = fold_f1s(y, n_pred, folds, weight)
    chosen_metrics["nested_threshold_cv"] = {
        "what": "threshold chosen by an inner 5-fold CV on each outer training part only (fair estimate)",
        "thresholds_per_outer_fold": n_cuts,
        "sample": binary_metrics(y, n_pred, n_score),
        "natural_mix": binary_metrics(y, n_pred, n_score, weight=weight),
        "natural_fold_f1_mean": round(float(np.mean(n_natural)), 4),
        "natural_fold_f1_std": round(float(np.std(n_natural)), 4)}
    print("nested threshold CV:", chosen_metrics["nested_threshold_cv"])
    report["chosen"] = {"name": chosen, "why": why, "threshold": round(threshold, 4),
                        "threshold_rule": "max natural-mix F1 on stratified 5-fold out-of-fold probabilities",
                        **chosen_metrics}
    print("chosen at threshold:", report["chosen"]["sample_at_threshold"], report["chosen"]["natural_mix_at_threshold"])

    # ---------------- ablation: group the folds by repository (no repo in both train and test)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gfolds = list(sgkf.split(texts, y, groups=lab["repo"]))
    gpred, gscore = cross_validate(chosen_pipe, texts, y, gfolds)
    gpred_t = (gscore >= threshold).astype(int)
    grouped = {"regex_rule": {"sample_f1": results["regex_rule"]["sample"]["f1"],
                              "natural_mix_f1": results["regex_rule"]["natural_mix"]["f1"]}}
    for name, pipe in candidates().items():       # every candidate at its default cut (predict)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            p_, _ = cross_validate(pipe, texts, y, gfolds)
        grouped[name] = {"sample_f1": round(float(f1_score(y, p_)), 4),
                         "natural_mix_f1": round(float(f1_score(y, p_, sample_weight=weight)), 4)}
    report["ablation_repo_grouped_cv"] = {
        "why": "bots, templates and local habits repeat inside a repo; folds grouped by repository test "
               "comments from repositories the model never saw",
        "n_repos": int(lab["repo"].nunique()),
        "chosen_model_at_threshold_sample": binary_metrics(y, gpred_t, gscore),
        "chosen_model_at_threshold_natural_mix": binary_metrics(y, gpred_t, gscore, weight=weight),
        "all_models_default_cut": grouped}
    print("repo-grouped CV:", json.dumps(grouped))

    # ---------------- 4. weak supervision: Naive Bayes trained on the regex's output
    unlabelled = comments[~comments["comment_id"].isin(set(lab["comment_id"])) & ~comments["text"].isin(set(lab["text"]))]
    weak = Pipeline([("tfidf", word_tfidf()), ("clf", MultinomialNB(alpha=0.1))])
    weak.fit(unlabelled["text"].to_numpy(), unlabelled["regex_label"].to_numpy())
    weak_prob = weak.predict_proba(texts)[:, 1]
    weak_pred = (weak_prob >= 0.5).astype(int)
    report["weak_supervision"] = {
        "trained_on": f"{len(unlabelled)} unlabelled comments, target = regex output ({int(unlabelled.regex_label.sum())} positives)",
        "eval_on_hand_labels_sample": binary_metrics(y, weak_pred, weak_prob),
        "eval_on_hand_labels_natural_mix": binary_metrics(y, weak_pred, weak_prob, weight=weight),
        "agreement_with_regex": round(float((weak_pred == regex_pred).mean()), 4),
        "regex_missed_claims_caught": f"{int((weak_pred[missed_by_regex] == 1).sum())} of {int(missed_by_regex.sum())}",
        "regex_false_positives_rejected": f"{int((weak_pred[regex_false_pos] == 0).sum())} of {int(regex_false_pos.sum())}",
        "best_f1_threshold_on_hand_labels_(optimistic)": round(best_f1_threshold(y, weak_prob)[1], 4)}
    print("weak supervision:", report["weak_supervision"])

    # ---------------- 5. final model: fit on all labelled rows, save the bundle
    final = clone(chosen_pipe).fit(texts, y)
    bundle_metrics = {"name": chosen, "n_train": int(len(y)), "n_train_claims": int(y.sum()),
                      "sample_at_threshold": chosen_metrics["sample_at_threshold"],
                      "natural_mix_at_threshold": chosen_metrics["natural_mix_at_threshold"],
                      "nested_threshold_cv_natural_mix": chosen_metrics["nested_threshold_cv"]["natural_mix"],
                      "regex_sample": results["regex_rule"]["sample"],
                      "regex_natural_mix": results["regex_rule"]["natural_mix"],
                      "input": f"prism.text.clean_text(comment body)[:{TEXT_CHARS}]"}
    joblib.dump({"pipe": final, "threshold": float(threshold), "metrics": bundle_metrics}, MODELS / "claims.joblib")
    print("saved", MODELS / "claims.joblib")

    # the most "claim-like" and "not-claim-like" words, straight from the Naive Bayes log-probabilities
    if chosen.startswith("nb_"):
        features = final.named_steps["tfidf"]
        if isinstance(features, FeatureUnion):     # name every column: "word:assign me", "char: i'l", regex flag
            vocab = []
            for part, tr in features.transformer_list:
                vocab += ["REGEX_RULE_FIRES"] if part == "regex" else [f"{part}:{v}" for v in tr.get_feature_names_out()]
            vocab = np.array(vocab)
        else:
            vocab = np.array(features.get_feature_names_out())
        logp = final.named_steps["clf"].feature_log_prob_
        diff = logp[1] - logp[0]                 # log P(word|claim) - log P(word|not claim)
        order = np.argsort(diff)
        report["chosen"]["top_claim_terms"] = vocab[order[::-1][:25]].tolist()
        report["chosen"]["top_not_claim_terms"] = vocab[order[:25]].tolist()
        if "REGEX_RULE_FIRES" in vocab:
            i = int(np.where(vocab == "REGEX_RULE_FIRES")[0][0])
            report["chosen"]["regex_feature_log_ratio"] = round(float(diff[i]), 3)
            report["chosen"]["regex_feature_rank_of"] = [int(np.where(order[::-1] == i)[0][0]) + 1, int(len(vocab))]

    # ---------------- 6. end-to-end checks (no network)
    all_texts = comments["text"].to_numpy()
    ml_flag = dict(zip(all_texts, final.predict_proba(all_texts)[:, 1] >= threshold))
    rx_flag = dict(zip(all_texts, comments["regex_label"].astype(bool)))
    report["n_comments_flagged"] = {"regex": int(sum(rx_flag.values())), "model": int(sum(ml_flag.values()))}
    # known hard case: SHORT comments that only ask "is anyone working on this?" (asking, not claiming)
    asking = comments[comments["text"].str.contains(ASKING_RX) & (comments["text"].str.len() <= 80)
                      & ~comments["text"].str.contains(OFFER_RX)]
    report["asking_questions_check"] = {
        "what": "short comments (<= 80 chars) that ask whether someone is working on / assigned to the issue and "
                "contain no offer words; these should NOT be claims",
        "n": int(len(asking)),
        "flagged_by_regex": int(asking["text"].map(rx_flag).sum()),
        "flagged_by_model": int(asking["text"].map(ml_flag).sum()),
        "examples": asking["text"].head(5).tolist()}
    print("asking-questions check:", report["asking_questions_check"])
    report["behaviour_check"] = behaviour_check(comments, {"regex": rx_flag, "model": ml_flag})
    print("behaviour check:", report["behaviour_check"])
    av = availability_check({"regex": LookupDetector(rx_flag), "model": LookupDetector(ml_flag)})
    report["availability_check"] = {
        "n_pairs": int(len(av)),
        "note": "state as of just before the PR was opened, from the PR author's point of view; open PRs NOT given",
        "regex_full": summarise_states(av, "regex_state"),
        "model_full": summarise_states(av, "model_state"),
        "regex_comments_only": summarise_states(av, "regex_comment_state"),
        "model_comments_only": summarise_states(av, "model_comment_state")}
    print("availability:", json.dumps(report["availability_check"], indent=1))

    # ---------------- figures
    make_figures(results, ml_names, chosen, y, prob_c, threshold, regex_pred, cm_model, cm_regex, weight)

    (REPORTS / f"{NAME}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS / f"{NAME}.md").write_text(write_markdown(report), encoding="utf-8")
    print("wrote", REPORTS / f"{NAME}.json", "and", REPORTS / f"{NAME}.md")


def make_figures(results, ml_names, chosen, y, prob_c, threshold, regex_pred, cm_model, cm_regex, weight):
    blue, orange, grey, light, ink = "#2a78d6", "#eb6834", "#8c8b86", "#9ec5f0", "#52514e"
    # 1) F1 per model: on the claim-enriched sample and re-weighted to the natural mix
    names = ["regex_rule"] + ml_names
    ypos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    for offset, key, std, color, label in [(-0.2, "fold_f1_mean", "fold_f1_std", light, "labelled sample (claim-enriched)"),
                                          (0.2, "natural_fold_f1_mean", "natural_fold_f1_std", blue, "re-weighted to natural mix")]:
        vals = [results[n][key] for n in names]
        errs = [results[n][std] for n in names]
        ax.barh(ypos + offset, vals, xerr=errs, height=0.38, color=color, label=label,
                error_kw={"ecolor": ink, "lw": 0.8})
        for i, v in enumerate(vals):
            ax.text(v + 0.012, i + offset, f"{v:.2f}", va="center", fontsize=7, color=ink)
    ax.set_yticks(ypos, [n + ("  (chosen)" if n == chosen else "") for n in names], fontsize=8)
    ax.get_yticklabels()[0].set_color(orange)
    ax.set_xlim(0, 1.08)
    ax.invert_yaxis()
    ax.set_xlabel("F1 of class 'claim' (stratified 5-fold CV, mean ± std over folds)")
    ax.set_title("Claim detectors vs the regex rule (top row)", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{NAME}_f1.png", dpi=130)
    plt.close(fig)

    # 2) precision-recall curves of the chosen model (sample and natural mix), regex as points
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for w, style, label in [(None, "--", "sample"), (weight, "-", "natural mix")]:
        precision, recall, _ = precision_recall_curve(y, prob_c, sample_weight=w)
        ax.plot(recall, precision, style, color=blue, lw=1.8, label=f"{chosen}, {label}")
        pred = (prob_c >= threshold).astype(int)
        ax.scatter([recall_score(y, pred, sample_weight=w)], [precision_score(y, pred, sample_weight=w)],
                   color=blue, s=45, zorder=3)
        ax.scatter([recall_score(y, regex_pred, sample_weight=w)], [precision_score(y, regex_pred, sample_weight=w)],
                   color=orange, s=55, marker="s" if w is None else "D", zorder=3, label=f"regex rule, {label}")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"Precision-recall (out-of-fold); dots = chosen threshold {threshold:.2f}", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{NAME}_pr_curve.png", dpi=130)
    plt.close(fig)

    # 3) confusion matrices side by side (counts on the labelled sample)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, cm, title in [(axes[0], cm_regex, "regex rule"), (axes[1], cm_model, f"{chosen} @ {threshold:.2f}")]:
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
        ax.set_xticks([0, 1], ["pred: not", "pred: claim"])
        ax.set_yticks([0, 1], ["true: not", "true: claim"])
        ax.set_title(title, fontsize=10)
    fig.suptitle("Confusion matrices on the hand-labelled sample (out-of-fold)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{NAME}_confusion.png", dpi=130)
    plt.close(fig)


# ============================================================ markdown report
def pct(x):
    return f"{100 * x:.0f}%"


def write_markdown(r):
    """Plain-language summary built from the SAME numbers that go into the json (so they match)."""
    cv, ch, ws = r["cv_results"], r["chosen"], r["weak_supervision"]
    grouped = r["ablation_repo_grouped_cv"]["all_models_default_cut"]
    rx_n, ch_n = cv["regex_rule"]["natural_mix"], ch["natural_mix_at_threshold"]
    rx_s, ch_s = cv["regex_rule"]["sample"], ch["sample_at_threshold"]
    g_ch = r["ablation_repo_grouped_cv"]["chosen_model_at_threshold_natural_mix"]
    best_grouped = max((n for n in grouped if n != "regex_rule"), key=lambda n: grouped[n]["natural_mix_f1"])
    bc, av = r["behaviour_check"], r["availability_check"]
    sp, sl = r["strata_population"], r["strata_labelled"]
    L = []
    add = L.append
    add("# s11 - Claim detector (is an issue comment a claim?)\n")
    add("Generated by `pipeline/s11_claims.py`; every number below comes from `reports/s11_claims.json`.\n")

    add("## What and why\n")
    add("The availability part of PRISM (free / claimed / claimed-but-gone-quiet, `prism.labels.availability`) "
        "needs to know whether a comment is a **claim**: the writer says they will work on the issue, are working "
        "on it, or asks to be assigned (\"I'd like to take this\", \"can you assign me?\", \"/assign\", "
        "\"working on it, PR soon\"). PRISM started with a hand-written regular expression (`prism.labels.CLAIM_RX`). "
        "This step builds a small machine-learning text classifier and compares it with that rule.\n")

    add("## Data\n")
    add(f"- {r['n_comments_collected']:,} unique, non-empty issue comments from the linked-PR files "
        f"(deduplicated on repo + issue + time + author, cleaned with `prism.text.clean_text`). "
        f"The regex fires on {r['n_comments_regex_positive']:,} of them "
        f"({pct(r['n_comments_regex_positive'] / r['n_comments_collected'])}).")
    add(f"- Hand-labelled sample: {r['n_labelled']} comments, {r['n_labelled_claims']} claims. Claims are rare, so the "
        f"sample is **stratified**: {sl.get('regex_pos', 0)} comments the regex calls claims "
        f"(of {sp.get('regex_pos', 0):,}), {sl.get('hard_neg', 0)} regex-negative comments that contain a trigger word "
        f"(work / assign / take / PR / fix / try; of {sp.get('hard_neg', 0):,}) and {sl.get('other_neg', 0)} other "
        f"regex-negative comments (of {sp.get('other_neg', 0):,}). Fixed seed (42), so the sample is reproducible; the "
        "labels live in `labels/claims_labeled.csv` and the script never relabels. (The sample was drawn when fewer "
        "comments had been downloaded; the population counts above are from the current, larger pool.)")
    ct = r["labelled_crosstab_regex_vs_hand"]
    add(f"- Regex vs hand label in the sample: regex yes & claim {ct['regex1_hand1']}, regex yes & not a claim "
        f"{ct['regex1_hand0']}, regex no & claim {ct['regex0_hand1']}, regex no & not a claim {ct['regex0_hand0']}.")
    cps = r["labelled_claims_per_stratum"]
    add(f"- Re-weighting the strata, about {pct(r['estimated_claim_share_natural_mix'])} of all comments are claims "
        "(a rough estimate from a small sample). Most of the estimated claims sit in the two regex-negative strata, "
        f"but that rests on only {cps.get('hard_neg', 0)} + {cps.get('other_neg', 0)} labelled claims there (each "
        "standing for well over 100 comments) and on the broad guideline below (ongoing or submitted work counts), "
        "so every natural-mix recall number is very noisy. The weights also assume the earlier pool the sample was "
        "drawn from looks like the current one.\n")

    add("**Labelling guideline** (label = 1 for a claim):\n")
    add("1. The writer says that **they themselves** will work / are working on the issue, want to, or ask to be "
        "assigned (\"can I take this?\", \"please assign me\", \"/attempt\", \"/claim\", \"I'm on it\", "
        "\"I'll fix this in #12\").")
    add("2. Clear offers count (\"happy to open a PR if you want\", \"if nobody is on it I'd like to try\"); so do "
        "statements of ongoing or submitted work (\"I've opened a PR for this\", \"I'm still debugging this\", "
        "\"I'll look into it\").")
    add("3. Not claims: bug reports, \"+1\" / \"same here\", thanks, questions such as \"is anyone working on this?\" "
        "without an offer, maintainers assigning or unassigning someone, \"fixed in #12\" / \"released in v2\", "
        "bot messages (even \"Claimed by @x\": the writer is not the claimer), people releasing an issue "
        "(\"I no longer have time\"), offers to test or review rather than fix, and claims that appear only inside a "
        "quoted reply (\"> I'll take it\").")
    add("4. The label is decided from the text only (the model sees only text). A maintainer writing \"I'll fix this\" "
        "is labelled 1; `availability()` ignores maintainers separately through its `maintainers` argument.\n")
    add("**Honesty note.** The labels were assigned by hand during development with AI assistance, by reading every "
        "comment in batches and applying the guideline above. Some cases are judgement calls (vague offers, "
        "\"I'll look into it\" from a maintainer, conditional offers). The student should spot-check about 50 rows of "
        "`labels/claims_labeled.csv` (for example the first 50), fix any label they disagree with, and re-run the "
        "script.\n")

    add("## How it was evaluated, and why not the time split\n")
    add("- **Stratified 5-fold cross-validation** on the labelled comments (`StratifiedKFold`, shuffled, seed 42). "
        "Elsewhere PRISM splits by time because repositories and outcomes change and we must not use the future. "
        "Here the task is about language (\"can I take this?\" means the same in 2023 and 2026), the label does not "
        "depend on the future, and 600 rows are too few to set aside a time-based test set of useful size; "
        "cross-validation tests every row exactly once with a model that never saw it.")
    add("- Because the sample is claim-enriched **on purpose**, numbers on the sample flatter any method that fires on "
        "the over-sampled rows - especially the regex, whose recall looks high only because half the sample was chosen "
        "*by* the regex. So every method is also scored on the **natural mix**: each labelled row is weighted by how "
        "many comments of its stratum it stands for (`sample_weight` in scikit-learn's metric functions). Model choice "
        "and the threshold use the natural-mix F1. These estimates are noisy (each trigger-word row stands for about "
        f"{sp.get('hard_neg', 0) / max(sl.get('hard_neg', 1), 1):.0f} comments), so the fold-to-fold standard "
        "deviation is shown.")
    add("- Extra ablation: folds **grouped by repository** (`StratifiedGroupKFold`), so the test comments come from "
        "repositories the model never saw.\n")

    add("## Results (out-of-fold, stratified 5-fold CV)\n")
    add("P / R / F1 are for the class *claim*. \"Sample\" = on the labelled rows as they are; \"natural\" = re-weighted "
        "to the real mix of comments. Fold F1 = mean ± std over the 5 test folds. AUC = ROC AUC of the score on the "
        "sample. Grouped = natural-mix F1 with folds grouped by repository.\n")
    add("| method | sample P / R / F1 | sample fold F1 | natural P / R / F1 | natural fold F1 | AUC | grouped natural F1 |")
    add("|---|---|---|---|---|---|---|")
    for name, m in cv.items():
        auc = m["sample"].get("roc_auc")
        star = " **(chosen)**" if name == ch["name"] else ""
        add(f"| {name}{star} | {m['sample']['precision']:.2f} / {m['sample']['recall']:.2f} / {m['sample']['f1']:.2f} | "
            f"{m['fold_f1_mean']:.2f} ± {m['fold_f1_std']:.2f} | "
            f"{m['natural_mix']['precision']:.2f} / {m['natural_mix']['recall']:.2f} / {m['natural_mix']['f1']:.2f} | "
            f"{m['natural_fold_f1_mean']:.2f} ± {m['natural_fold_f1_std']:.2f} | "
            f"{'-' if auc is None else f'{auc:.2f}'} | {grouped[name]['natural_mix_f1']:.2f} |")
    add("\nAll ML rows use each model's default cut (`predict`). Names: `nb_word_aX` = MultinomialNB(alpha=X) on word "
        "1-2-gram TF-IDF; `cnb_char` = ComplementNB on character 2-5-grams; `*_word_char` = word + character TF-IDF "
        "side by side (`FeatureUnion`); `*_regex` = plus one 0/1 column \"the regex fires\"; `logreg` = "
        "LogisticRegression(C=10); `linear_svm` = LinearSVC (hinge loss); `knn_word_k15` = 15 nearest neighbours with "
        "cosine distance. Hyper-parameters are fixed common values, except the small Naive Bayes alpha comparison shown "
        "(choosing among 11 rows on the same folds is slightly optimistic for the winner).\n")
    add("![F1 per method](figures/s11_claims_f1.png)\n")

    add("## The chosen detector\n")
    add(f"- **{ch['name']}**. Rule: best mean natural-mix fold F1, but keep Naive Bayes if it is within one "
        "fold-to-fold standard deviation of the best (it is the syllabus Bayesian method, trains in milliseconds and is "
        f"easy to explain). This run: {ch['why']}.")
    add(f"- Threshold on P(claim) = **{ch['threshold']:.2f}**, chosen to maximise natural-mix F1 on the out-of-fold "
        "probabilities (the threshold that maximises F1 on the claim-enriched sample would be "
        f"{ch['sample_optimal_threshold_(not_used)']:.2f}; claims are rarer in reality, so a stricter cut pays off).")
    add(f"- At that threshold: sample P / R / F1 = {ch_s['precision']:.2f} / {ch_s['recall']:.2f} / {ch_s['f1']:.2f} "
        f"(regex {rx_s['precision']:.2f} / {rx_s['recall']:.2f} / {rx_s['f1']:.2f}); natural mix "
        f"{ch_n['precision']:.2f} / {ch_n['recall']:.2f} / {ch_n['f1']:.2f} "
        f"(regex {rx_n['precision']:.2f} / {rx_n['recall']:.2f} / {rx_n['f1']:.2f}). These are **optimistic**: the "
        "threshold was tuned on the same out-of-fold probabilities that are scored.")
    nt, nt_n = ch["nested_threshold_cv"], ch["nested_threshold_cv"]["natural_mix"]
    add(f"- Fair estimate (nested CV: the threshold is picked by an inner 5-fold CV on each outer training part, then "
        f"applied to the outer test fold; per-fold thresholds {', '.join(f'{c:.2f}' for c in nt['thresholds_per_outer_fold'])}): "
        f"natural mix P / R / F1 = {nt_n['precision']:.2f} / {nt_n['recall']:.2f} / {nt_n['f1']:.2f} "
        f"(fold F1 {nt['natural_fold_f1_mean']:.2f} ± {nt['natural_fold_f1_std']:.2f}); sample "
        f"{nt['sample']['precision']:.2f} / {nt['sample']['recall']:.2f} / {nt['sample']['f1']:.2f}.")
    add(f"- Of the {ch['regex_missed_claims']} labelled claims the regex misses, the model catches "
        f"{ch['of_which_model_catches']}; of the {ch['regex_false_positives']} regex false alarms it rejects "
        f"{ch['of_which_model_rejects']}.")
    cm, cr = ch["confusion_matrix_at_threshold"], ch["regex_confusion_matrix"]
    add("- Confusion matrices on the labelled sample (rows = truth not / claim, columns = predicted not / claim): "
        f"model [[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]], "
        f"regex [[{cr[0][0]}, {cr[0][1]}], [{cr[1][0]}, {cr[1][1]}]].")
    if "top_claim_terms" in ch:
        add("- Features Naive Bayes finds most claim-like (largest log P(feature|claim) - log P(feature|not)): "
            + ", ".join(f"`{t}`" for t in ch["top_claim_terms"][:15]) + ".")
        add("- Most not-claim-like: " + ", ".join(f"`{t}`" for t in ch["top_not_claim_terms"][:15]) + ".")
    if "regex_feature_rank_of" in ch:
        rk, tot = ch["regex_feature_rank_of"]
        add(f"- The regex column is one of {tot:,} columns for Naive Bayes (rank {rk} by claim-likeness), so Naive "
            "Bayes uses the rule as a hint, not as the answer.")
    add("\n![PR curve](figures/s11_claims_pr_curve.png)\n")
    add("![Confusion matrices](figures/s11_claims_confusion.png)\n")

    add("## Weak supervision check\n")
    w_s, w_n = ws["eval_on_hand_labels_sample"], ws["eval_on_hand_labels_natural_mix"]
    add(f"MultinomialNB (word TF-IDF, alpha 0.1) trained on **the regex's output** instead of hand labels "
        f"({ws['trained_on']}) and tested on the hand labels: sample P / R / F1 = {w_s['precision']:.2f} / {w_s['recall']:.2f} / "
        f"{w_s['f1']:.2f}, natural mix {w_n['precision']:.2f} / {w_n['recall']:.2f} / {w_n['f1']:.2f}, AUC "
        f"{w_s['roc_auc']:.2f}. It agrees with the regex on {pct(ws['agreement_with_regex'])} of the labelled rows, "
        f"catches {ws['regex_missed_claims_caught']} claims the regex misses and rejects "
        f"{ws['regex_false_positives_rejected']} regex false alarms. **Conclusion:** "
        + ("trained on the rule's output it learns a narrower, more cautious copy of the rule (precision above recall: "
           "positives are rare in its training data, so its prior pushes it toward \"not a claim\"). "
           if w_s["precision"] > w_s["recall"] else "trained on the rule's output it does not simply become more cautious. ")
        + f"Of the claims the rule misses it finds {ws['regex_missed_claims_caught']}. Weak labels cannot teach "
        "what the labeller never marked; the hand labels are what add new knowledge.\n")

    add("## Checks without hand labels\n")
    add(f"**Are flagged comments followed by a PR from the same person?** Over {bc['n_comments']:,} non-maintainer, "
        f"non-bot comments, {pct(bc['base_rate'])} were followed (later in time) by a PR from the same person that "
        "references the issue.\n")
    for name in ("regex", "model"):
        add(f"- {name}: flags {bc[name]['n_flagged']:,} comments; {pct(bc[name]['pr_after_rate_if_flagged'])} of them "
            f"are followed by a PR from the writer, vs {pct(bc[name]['pr_after_rate_if_not_flagged'])} of the unflagged ones.")
    ratios = [bc[n]["pr_after_rate_if_flagged"] / max(bc[n]["pr_after_rate_if_not_flagged"], 1e-9)
              for n in ("regex", "model")]
    add(f"\nFlagged comments are followed by real work {ratios[0]:.1f}x (regex) and {ratios[1]:.1f}x (model) as often "
        "as unflagged ones. This is only indirect evidence: many genuine claims never turn into a PR (people give up), and the base rate "
        "includes PR authors chatting on their own issues.\n")
    add(f"**Availability just before a historical PR was opened** ({av['n_pairs']:,} (issue, PR) pairs from "
        "`data/pairs.pkl`). For each pair we ran `availability()` with the comments and assignments that existed "
        "before the PR was opened, from the PR author's point of view (their own comments and assignment ignored, bots "
        "ignored, commenters with OWNER / MEMBER / COLLABORATOR role in comments before the PR passed as maintainers) "
        "and *without* telling it "
        "about other PRs (that is the outcome). \"Other PR before\" = another person had already opened a PR "
        "referencing the issue.\n")
    add("| detector | inputs | state | pairs | other PR before | this PR merged |")
    add("|---|---|---|---|---|---|")
    for key, det, inputs in [("regex_full", "regex", "comments + assignees"),
                             ("model_full", "model", "comments + assignees"),
                             ("regex_comments_only", "regex", "comments only"),
                             ("model_comments_only", "model", "comments only")]:
        for state in ("free", "claimed", "stale_claim"):
            v = av[key].get(state)
            if v:
                add(f"| {det} | {inputs} | {state} | {v['n']:,} | {pct(v['other_pr_before_rate'])} | "
                    f"{pct(v['merge_rate'])} |")
    mf = av["model_full"]
    right_way = all(mf[st]["other_pr_before_rate"] > mf["free"]["other_pr_before_rate"]
                    for st in ("claimed", "stale_claim") if st in mf) and "free" in mf
    add("\nIssues that `availability()` (with the model) calls claimed or stale-claimed "
        + ("already had someone else's PR more often than free ones, so the signal points the right way. "
           if right_way else "did NOT have someone else's PR more often than free ones, so the signal is weak here. ")
        + "Compare the regex and model rows to see how much the detector changes the picture. Caveats: every issue here eventually got a "
        "PR (selection bias), the collector keeps at most 30 comments and 60 timeline events per issue, and "
        "\"other PR before\" is itself an imperfect sign of a claim.\n")

    add("## What this means (honest summary)\n")
    fair_n = ch["nested_threshold_cv"]["natural_mix"]      # fair numbers, not the tuned-on-itself ones
    beats_nat = fair_n["f1"] > rx_n["f1"]
    regex_wins_sample = rx_s["f1"] >= ch_s["f1"]
    add(f"- On the claim-enriched sample the regex {'scores higher' if regex_wins_sample else 'scores lower'} than the "
        f"chosen model (F1 {rx_s['f1']:.2f} vs {ch_s['f1']:.2f}), but that comparison is tilted toward the regex "
        "because half of the sample was picked by the regex.")
    add(f"- On the natural mix, with the fair nested-CV threshold, the chosen model is "
        f"{'better' if beats_nat else 'NOT better'} than the regex "
        f"(F1 {fair_n['f1']:.2f} vs {rx_n['f1']:.2f}): recall {fair_n['recall']:.2f} vs {rx_n['recall']:.2f}, precision "
        f"{fair_n['precision']:.2f} vs {rx_n['precision']:.2f}. These estimates are uncertain "
        f"(fold std about {ch['nested_threshold_cv']['natural_fold_f1_std']:.2f}).")
    add(f"- On repositories the model never saw (grouped folds) the chosen model at its threshold reaches natural F1 "
        f"{g_ch['f1']:.2f} vs the regex {rx_n['f1']:.2f}: "
        + ("the advantage mostly disappears, so part of the gain comes from learning repository-specific phrasing and "
           "templates. " if g_ch["f1"] - rx_n["f1"] < 0.05 else "the advantage largely holds. ")
        + f"With repository-grouped folds the best model at its default cut is {best_grouped} (natural F1 "
        f"{grouped[best_grouped]['natural_mix_f1']:.2f}) and the chosen model at its default cut reaches "
        f"{grouped[ch['name']]['natural_mix_f1']:.2f}"
        + (f", so on unseen repositories the tuned threshold ({ch['threshold']:.2f}) hurts rather than helps"
           if grouped[ch["name"]]["natural_mix_f1"] > g_ch["f1"] else "")
        + (f". Shipping Naive Bayes instead of {best_grouped} is a simplicity trade-off (it was within noise on the "
           "ordinary folds), and it costs some F1 on repositories the model has not seen."
           if best_grouped != ch["name"] else ". That is the shipped model."))
    add("- Recall stays modest for every method: many claims are phrased indirectly (\"PR incoming\", \"preparing work "
        "in CLI\", a bounty \"/attempt\"), and a few hundred labelled claims are not many.")
    aq = r["asking_questions_check"]
    add(f"- Known shared failure: pure questions such as \"is anyone working on this?\" are usually flagged as claims "
        f"(of {aq['n']} short questions of this kind in the pool, the regex flags {aq['flagged_by_regex']} and the model "
        f"{aq['flagged_by_model']}). They are rare, and the labelled set holds few of them; labelling more such "
        "questions is the obvious next step.")
    add("- The detector only feeds the availability factor. A missed claim makes an issue look free (the user may find "
        "it taken); a false claim hides a free issue. "
        + (f"The threshold ({ch['threshold']:.2f}, above 0.5) leans toward not hiding issues.\n" if ch["threshold"] > 0.5
           else f"The threshold ({ch['threshold']:.2f}, not above 0.5) does not lean toward precision.\n"))

    add("## Syllabus topics covered\n")
    add("| topic | where (pipeline/s11_claims.py unless noted) |")
    add("|---|---|")
    add("| Data cleaning | `collect_comments` (clean_text, dedupe, drop empty); `prism.claims.normalise_comment` (@user, #num) |")
    add("| Feature engineering / encoding (TF-IDF) | `word_tfidf`, `char_tfidf`, `word_and_char`, `word_char_regex` (regex as a 0/1 feature via `prism.claims.regex_flag_feature`) |")
    add("| Handling imbalanced data | stratified over-sampling of rare claims in `draw_label_sample`; re-weighting back to the natural mix (`weight` in `main`) |")
    add("| Train/test splitting and cross-validation | `StratifiedKFold` + `cross_validate`; `StratifiedGroupKFold` ablation |")
    add("| Bayesian algorithms (Naive Bayes) | `MultinomialNB`, `ComplementNB` in `candidates`; weak-supervision NB; top features from `feature_log_prob_` |")
    add("| Logistic regression (log loss) | `LogisticRegression` in `candidates` |")
    add("| Support vector machines (hinge loss) | `LinearSVC` in `candidates` |")
    add("| k-nearest neighbours, distance measures | `KNeighborsClassifier(metric='cosine')` in `candidates` |")
    add("| Evaluation: confusion matrix, ROC AUC, precision / recall / F1 | `binary_metrics`, `confusion_matrix`, `best_f1_threshold`, `make_figures` |")
    add("| Overfitting and how to detect it | repo-grouped CV ablation; model and threshold chosen only on out-of-fold predictions |")

    add("\n## How the backend uses it\n")
    add("`prism.claims.load_claim_detector()` loads `models/claims.joblib` = `{\"pipe\", \"threshold\", \"metrics\"}` "
        "and returns a function `text -> bool` (cleans the text with `clean_text`, then "
        "`pipe.predict_proba([text])[0, 1] >= threshold`). If the file is missing it falls back to the regex "
        "`prism.labels.is_claim_rule`. Pass it as `availability(issue, claim_detector=detector, maintainers=...)`.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
