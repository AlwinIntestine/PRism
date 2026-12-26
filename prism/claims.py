"""Claim detector used by the availability estimate.

A "claim" is an issue comment where the writer says they will / want to work on the issue, are
working on it, or asks to be assigned ("I'd like to take this", "can you assign me?", "/assign").
pipeline/s11_claims.py trains a small text classifier for this and saves it to models/claims.joblib.
This module only LOADS that model and turns it into a plain function text -> True/False, so the
backend can pass it to prism.labels.availability(issue, claim_detector=...).
"""
import re

import joblib
import numpy as np
from scipy import sparse

from prism.config import MODELS
from prism.labels import is_claim_rule
from prism.text import clean_text


# s11 trains on clean_text(body)[:TEXT_CHARS]; inference must cut the text the same way, otherwise a
# long comment gets different TF-IDF values (and the regex column can fire on text the model never saw).
TEXT_CHARS = 1500

MENTION = re.compile(r"@[A-Za-z0-9][A-Za-z0-9-]*")
ISSUE_REF = re.compile(r"#\d+")
CURLY = str.maketrans({"’": "'", "‘": "'"})


def normalise_comment(text):
    """Preprocessor for the TF-IDF vectorizers in s11 (runs before tokenising).
    - lower-case (the vectorizer skips its own lower-casing when a preprocessor is given)
    - "@someuser" -> "@user": otherwise the model learns maintainers' names, which says nothing
      about whether a comment is a claim and does not carry over to other repositories
    - "#1234" -> "#num": the number itself is meaningless
    - curly apostrophes -> straight, so "I’ll" and "I'll" are the same word"""
    text = (text or "").translate(CURLY).lower()
    text = MENTION.sub("@user", text)
    return ISSUE_REF.sub("#num", text)


def regex_flag_feature(texts):
    """One extra input column for the "hybrid" models in s11: 1 if the hand-written regex
    (prism.labels.CLAIM_RX) fires on the text, else 0. Lives here (not in the pipeline script) so a
    saved model that uses it can be loaded by the backend (pickle stores the function's module)."""
    flags = np.array([[1.0 if is_claim_rule(t) else 0.0] for t in texts])
    return sparse.csr_matrix(flags)


class ClaimDetector:
    """Callable wrapper: detector(text) -> bool.

    A small class instead of a nested function so it is easy to read and could be pickled.
    The text is cleaned exactly like in training (prism.text.clean_text), then the pipeline gives
    P(claim); we answer True when that probability reaches the threshold chosen in s11.
    """

    def __init__(self, pipe, threshold):
        self.pipe = pipe
        self.threshold = float(threshold)

    def probability(self, text):
        text = clean_text(text or "")[:TEXT_CHARS]     # same input as in training
        if not text:
            return 0.0
        return float(self.pipe.predict_proba([text])[0, 1])

    def __call__(self, text):
        return self.probability(text) >= self.threshold


def load_claim_detector(path=MODELS / "claims.joblib"):
    """Return a function text -> bool.

    Falls back to the regex rule (prism.labels.is_claim_rule) when the model file is missing,
    so the backend still works before s11 has been run.
    """
    try:
        bundle = joblib.load(path)
    except FileNotFoundError:
        return is_claim_rule
    return ClaimDetector(bundle["pipe"], bundle["threshold"])
