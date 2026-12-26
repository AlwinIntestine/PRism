"""Cleaning issue text before it becomes numbers (TF-IDF)."""
import re

HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)          # issue templates hide instructions in comments
MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
URL = re.compile(r"https?://\S+")
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
WS = re.compile(r"\s+")

GFI_RX = re.compile(r"good.?first|first.?timer|first.?time|beginner|easy|starter|newcomer|low.?hanging|junior", re.I)
HELP_RX = re.compile(r"help.?wanted|contributions?.?welcome|up.?for.?grabs|pr.?welcome|hacktoberfest", re.I)
BUG_RX = re.compile(r"bug|defect|regression|crash|error", re.I)
FEATURE_RX = re.compile(r"feature|enhancement|improvement|proposal|request", re.I)
DOCS_RX = re.compile(r"doc|typo|readme", re.I)


def clean_text(s, max_chars=4000):
    """Remove template comments, images, URLs and HTML; keep code blocks (they often name libraries)."""
    if not s:
        return ""
    s = HTML_COMMENT.sub(" ", s)
    s = MD_IMAGE.sub(" ", s)
    s = URL.sub(" url ", s)
    s = HTML_TAG.sub(" ", s)
    s = WS.sub(" ", s).strip()
    return s[:max_chars]


def label_flags(labels):
    """Turn a list of issue label names into a few simple yes/no features."""
    joined = " | ".join(labels).lower()
    return {
        "label_gfi": int(bool(GFI_RX.search(joined))),
        "label_help_wanted": int(bool(HELP_RX.search(joined))),
        "label_bug": int(bool(BUG_RX.search(joined))),
        "label_feature": int(bool(FEATURE_RX.search(joined))),
        "label_docs": int(bool(DOCS_RX.search(joined))),
        "n_labels": len(labels),
    }
