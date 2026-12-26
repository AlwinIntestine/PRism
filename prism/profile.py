"""Developer profile: what a person has actually worked on, built from their merged PRs.

A profile is built with the SAME fix_signature() used to label training data, so a developer's
tags ('lang:python', 'lib:django', 'area:tests', ...) live in the same space as an issue's
predicted requirements. That is what makes the fit score meaningful.

Profile fields
  n_prs          number of merged PRs used
  tag_counts     tag -> in how many of their PRs it appeared
  strength       tag -> 1 - exp(-count / 2): a saturating "how much evidence" score in [0, 1)
                 (1 PR = 0.39, 2 PRs = 0.63, 3 = 0.78, 5 = 0.92); one PR is some evidence,
                 several are strong evidence, and twenty are not 10x better than two.
  median_lines   typical size of their merged PRs (lines changed, ignoring generated files)
  size_level     0 / 1 / 2 = their typical PRs are small / medium / large (75th percentile)
  source         'prs', 'prs+repos', 'manual' or 'manual+knn'
"""
import math
from collections import Counter

import numpy as np

from .extract import fix_signature
from .labels import MEDIUM_MAX_LINES, SMALL_MAX_LINES

MIN_PRS_FOR_PROFILE = 3   # below this the UI asks for a few skills (cold start)

# What a manual skill word means as tags. Anything not listed becomes 'lib:<word>'.
SKILL_ALIASES = {
    "python": ["lang:python"], "javascript": ["lang:javascript"], "js": ["lang:javascript"],
    "typescript": ["lang:typescript"], "ts": ["lang:typescript"], "node": ["lib:node", "lang:javascript"],
    "nodejs": ["lib:node", "lang:javascript"], "react": ["lib:react", "lang:javascript", "area:frontend"],
    "vue": ["lib:vue", "lang:vue", "area:frontend"], "css": ["lang:css", "area:frontend"],
    "html": ["lang:html", "area:frontend"], "frontend": ["area:frontend"], "docs": ["area:docs", "lang:markdown"],
    "documentation": ["area:docs", "lang:markdown"], "testing": ["area:tests"], "tests": ["area:tests"],
    "ci": ["area:ci", "lang:yaml"], "devops": ["area:ci", "lang:yaml", "lang:docker"], "docker": ["lang:docker", "area:ci"],
    "pytest": ["lib:pytest", "area:tests"], "jest": ["lib:jest", "area:tests"], "async": ["lib:asyncio"],
    "asyncio": ["lib:asyncio"], "sklearn": ["lib:scikit-learn"], "scikit-learn": ["lib:scikit-learn"],
    "ml": ["lib:numpy", "lib:scikit-learn", "lib:torch"], "pytorch": ["lib:torch"], "torch": ["lib:torch"],
    "nextjs": ["lib:next"], "next.js": ["lib:next"], "rust": ["lang:rust"], "go": ["lang:go"], "golang": ["lang:go"],
}


def strength(count):
    return 1.0 - math.exp(-count / 2.0)


def size_level(lines):
    if lines <= SMALL_MAX_LINES:
        return 0
    if lines <= MEDIUM_MAX_LINES:
        return 1
    return 2


def profile_from_prs(prs):
    """prs: list of dicts {repo, files: [{path, additions, deletions, changeType}], file_imports: {path: set}}"""
    counts = Counter()
    sizes = []
    repos = Counter()
    for pr in prs:
        sig = fix_signature(pr["files"], pr.get("file_imports") or {}, pr.get("repo"))
        counts.update(sig["tags"])
        sizes.append(sig["lines_changed"])
        repos[pr.get("repo")] += 1
    n = len(prs)
    prof = {
        "n_prs": n,
        "tag_counts": dict(counts),
        "strength": {t: strength(c) for t, c in counts.items()},
        "median_lines": float(np.median(sizes)) if sizes else None,
        "size_level": size_level(float(np.percentile(sizes, 75))) if sizes else 0,
        "repos": dict(repos),
        "source": "prs",
    }
    return prof


def profile_from_skills(skills):
    """Cold start: the user typed a few skills. Each skill counts like evidence from 2 PRs."""
    counts = Counter()
    for s in skills:
        s = s.strip().lower()
        if not s:
            continue
        for tag in SKILL_ALIASES.get(s, ["lib:" + s]):
            counts[tag] += 2
    return {"n_prs": 0, "tag_counts": dict(counts), "strength": {t: strength(c) for t, c in counts.items()},
            "median_lines": None, "size_level": 0, "repos": {}, "source": "manual"}


def merge_profiles(a, b, weight_b=1.0):
    """Combine two profiles (e.g. PR evidence + manual skills) by adding tag counts."""
    counts = Counter(a.get("tag_counts", {}))
    for t, c in b.get("tag_counts", {}).items():
        counts[t] += c * weight_b
    out = dict(a)
    out["tag_counts"] = dict(counts)
    out["strength"] = {t: strength(c) for t, c in counts.items()}
    out["source"] = a.get("source", "prs") + "+" + b.get("source", "manual")
    return out


def profile_vector(profile, vocab):
    """Profile as a vector over the requirement vocabulary (strength per tag)."""
    s = profile.get("strength", {})
    return np.array([s.get(t, 0.0) for t in vocab])


def knn_expand(profile, neighbour_profiles, vocab, k=10, weight=0.5):
    """Cold-start helper (k-nearest neighbours): find the k developer profiles most similar to a
    manual profile (cosine similarity over tag strengths) and add their average tag strengths,
    scaled by `weight`. Someone who types 'django' then also gets e.g. 'lib:pytest', 'lang:html'
    that django developers typically touch."""
    if not neighbour_profiles:
        return profile
    q = profile_vector(profile, vocab)
    if not q.any():
        return profile
    mat = np.array([profile_vector(p, vocab) for p in neighbour_profiles])
    sims = mat @ q / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q) + 1e-9)
    top = np.argsort(-sims)[:k]
    mean_strength = mat[top].mean(axis=0)
    out = dict(profile)
    st = dict(profile.get("strength", {}))
    for j, tag in enumerate(vocab):
        if mean_strength[j] > 0.05:
            st[tag] = min(0.99, st.get(tag, 0.0) + weight * mean_strength[j] * (1 - st.get(tag, 0.0)))
    out["strength"] = st
    out["source"] = profile.get("source", "manual") + "+knn"
    return out
