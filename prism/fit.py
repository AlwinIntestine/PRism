"""How well a developer fits an issue: the formulas shared by the app and the matching test.

    fit      = similarity x size_match, where similarity is coverage or (weighted) cosine.
               The app uses the one chosen on validation (pipeline/s13_matching.py): weighted cosine.

    One candidate similarity, as first designed:
    coverage = sum_j w_j * r_j * s_j  /  sum_j w_j * r_j
        r_j  = predicted probability that the fix needs tag j       (requirements model)
        s_j  = the developer's evidence for tag j, in [0, 1)         (profile strength)
        w_j  = weight of the tag type (libraries and languages count fully, generic areas half)
      -> "what share of what this issue probably needs have you already done?"  (0..1)
    size_match = 1 - 0.15 * max(0, expected_effort_level - developer_size_level)
        expected_effort_level = 0*P(small) + 1*P(medium) + 2*P(large)
      -> a mild penalty when the fix looks bigger than the PRs this person usually makes.

Final ranking score (see prism/scoring.py) = fit x P(merge) x availability factor.

The alternatives (cosine similarity, Jaccard overlap of top tags, Euclidean distance) and triplet-loss
learned tag weights are compared in pipeline/s13_matching.py on validation. RESULT: weighted cosine with
the triplet-learned weights ranked the right issues best on validation, so the app uses that
(models/match_weights.joblib: measure='cosine'); coverage stays available and is reported.
"""
import numpy as np

TAG_TYPE_WEIGHT = {"lib": 1.0, "lang": 1.0, "area": 0.5}
SIZE_PENALTY = 0.15


def tag_weights(vocab, type_weight=None):
    tw = type_weight or TAG_TYPE_WEIGHT
    return np.array([tw.get(t.split(":", 1)[0], 1.0) for t in vocab], dtype=float)


def coverage(req, strength, w):
    """Weighted share of the predicted requirements that the developer has evidence for."""
    den = float((w * req).sum())
    return float((w * req * strength).sum() / den) if den > 0 else 0.0


def cosine(req, strength, w=None):
    a = req if w is None else req * w
    b = strength if w is None else strength * w
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def jaccard_top(req, strength, k=5):
    """Overlap of the k most likely requirements with the developer's k strongest tags."""
    top_r = set(np.argsort(-req)[:k])
    top_s = set(np.argsort(-strength)[:k][strength[np.argsort(-strength)[:k]] > 0])
    return len(top_r & top_s) / len(top_r | top_s) if top_r | top_s else 0.0


def neg_euclidean(req, strength):
    return -float(np.linalg.norm(req - strength))


def size_match(effort_probs, dev_size_level):
    """effort_probs: P(small), P(medium), P(large)."""
    expected = float(np.dot(effort_probs, [0, 1, 2]))
    return 1.0 - SIZE_PENALTY * max(0.0, expected - dev_size_level)


def fit_score(req, strength, w, effort_probs=None, dev_size_level=0, measure="coverage"):
    """measure: 'coverage' or 'cosine' -- pipeline/s13_matching.py picks one on validation and saves the
    choice (and the tag weights w) in models/match_weights.joblib, which the app reads."""
    cov = coverage(req, strength, w) if measure == "coverage" else cosine(req, strength, w)
    sm = size_match(effort_probs, dev_size_level) if effort_probs is not None else 1.0
    return cov * sm, cov, sm
