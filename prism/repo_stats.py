"""Repository-level context: how a repo treats pull requests, computed "as of" a moment t.

Only information that was already known at time t is used:
  - a PR counts towards the merge rate only if it was closed (merged or not) before t
  - a response counts only if it happened before t
This is what makes the features safe to use for predicting PRs opened at time t.
The same function is used for training (t = the moment just before the PR was opened) and
live in the backend (t = now).
"""
import json

import numpy as np
import pandas as pd

from .config import RAW, REPO_STATS_LOOKBACK_DAYS

INSIDER = {"OWNER", "MEMBER", "COLLABORATOR"}
BOT_HINTS = ("[bot]", "-bot", "bot-", "dependabot", "renovate", "github-actions", "pre-commit-ci", "allcontributors")

STAT_COLUMNS = ["repo_n_prs_year", "repo_outsider_merge_rate", "repo_merge_rate", "repo_median_days_to_merge",
                "repo_median_hours_first_response", "repo_no_response_rate", "repo_stale_open_rate",
                "repo_outsider_share", "repo_n_outsider_decided", "repo_median_pr_lines", "repo_history_missing"]


def is_bot(login, typename=None):
    if typename == "Bot":
        return True
    login = (login or "").lower()
    return any(h in login for h in BOT_HINTS)


def _ts(x):
    return pd.to_datetime(x, utc=True) if x else pd.NaT


def first_response_time(pr):
    """Earliest review or comment by someone who is not the PR author and not a bot."""
    author = ((pr.get("author") or {}).get("login") or "").lower()
    times = []
    for node in (pr.get("reviews") or {}).get("nodes", []) + (pr.get("comments") or {}).get("nodes", []):
        who = (node.get("author") or {})
        login = (who.get("login") or "").lower()
        if login and login != author and not is_bot(login, who.get("__typename")):
            times.append(node["createdAt"])
    return min(times) if times else None


def history_frame(nodes):
    """Raw PR listing nodes -> tidy DataFrame (one row per human-authored PR)."""
    rows = []
    for n in nodes:
        a = n.get("author") or {}
        if is_bot(a.get("login"), a.get("__typename")):
            continue  # bots (dependabot etc.) would swamp the statistics
        rows.append({
            "number": n["number"],
            "author": (a.get("login") or "ghost").lower(),
            "insider": n.get("authorAssociation") in INSIDER,
            "created": n["createdAt"], "merged": n.get("mergedAt"), "closed": n.get("closedAt"),
            "lines": (n.get("additions") or 0) + (n.get("deletions") or 0),
            "first_response": first_response_time(n),
            # the light listing (step 3) has no reviews/comments, so it cannot say anything about responses
            "has_resp": ("reviews" in n) or ("comments" in n),
            # 1 for a fully listed PR; for a sampled older quarter (step 3b) = PRs in quarter / sample size
            "weight": float(n.get("_weight", 1.0)),
        })
    df = pd.DataFrame(rows, columns=["number", "author", "insider", "created", "merged", "closed", "lines",
                                     "first_response", "has_resp", "weight"])
    for c in ("created", "merged", "closed", "first_response"):
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    return df.sort_values("created").reset_index(drop=True)


def load_history(repo):
    path = RAW / "repo_prs" / (repo.replace("/", "__") + ".jsonl")
    if not path.exists():
        return history_frame([]), {"complete": False, "oldest": None}
    nodes, meta = [], {}
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d.get("_meta"):
            meta = d
        else:
            nodes.append(d)
    # busy repos: older quarters come from a per-quarter sample (pipeline/s3b_fill_history.py)
    sampled = RAW / "repo_prs_sampled" / path.name
    if sampled.exists():
        nodes += [json.loads(line) for line in open(sampled, encoding="utf-8")]
        meta = dict(meta, sampled_before=meta.get("oldest"))
    return history_frame(nodes), meta


def load_responses(repo):
    """(created, first_response, merged, lines) of the repo's linked PRs from step 2, which were downloaded
    with their reviews, comments and sizes. Used for the response-time statistics and the typical PR size
    (see pipeline/s3 for why)."""
    path = RAW / "linked_prs" / (repo.replace("/", "__") + ".jsonl")
    rows = []
    if path.exists():
        for line in open(path, encoding="utf-8"):
            pr = json.loads(line)
            a = pr.get("author") or {}
            if is_bot(a.get("login"), a.get("__typename")):
                continue
            rows.append({"created": pr["createdAt"], "first_response": first_response_time(pr),
                         "merged": pr.get("mergedAt"), "lines": (pr.get("additions") or 0) + (pr.get("deletions") or 0)})
    df = pd.DataFrame(rows, columns=["created", "first_response", "merged", "lines"])
    for c in ("created", "first_response", "merged"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df.sort_values("created").reset_index(drop=True)


def _median(s):
    s = s.dropna()
    return float(np.median(s)) if len(s) else np.nan


def stats_asof(hist, t, lookback_days=REPO_STATS_LOOKBACK_DAYS, resp=None):
    """All repo statistics as of time t, from PRs created in the `lookback_days` before t.

    hist: all PRs of the repo (history_frame). resp: optional frame of (created, first_response)
    used for the two response-time statistics; if None they are computed from hist itself
    (live listings include reviews/comments, the stored full listing does not)."""
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    start = t - pd.Timedelta(days=lookback_days)
    w = hist[(hist.created >= start) & (hist.created < t)]
    out = dict.fromkeys(STAT_COLUMNS, np.nan)
    # PR volume: sampled rows count for the whole quarter they stand for (weight); rates below use the sample
    out["repo_n_prs_year"] = float(w.weight.sum()) if "weight" in w else len(w)
    out["repo_history_missing"] = 1.0 if len(w) < 5 else 0.0
    if len(w) == 0:
        out["repo_n_outsider_decided"] = 0
        return out
    decided = w[w.closed.notna() & (w.closed < t)]
    merged_by_t = decided.merged.notna() & (decided.merged < t)
    outs = decided[~decided.insider]
    outs_merged = outs.merged.notna() & (outs.merged < t)
    # Laplace-smoothed rates: (successes + 1) / (trials + 2) keeps small repos from getting 0% or 100%
    out["repo_merge_rate"] = (merged_by_t.sum() + 1) / (len(decided) + 2)
    out["repo_outsider_merge_rate"] = (outs_merged.sum() + 1) / (len(outs) + 2)
    # a count, so sampled rows (weight > 1) count for the PRs they stand for, like repo_n_prs_year
    out["repo_n_outsider_decided"] = float(outs.weight.sum()) if "weight" in outs else len(outs)
    m = decided[merged_by_t]
    out["repo_median_days_to_merge"] = _median((m.merged - m.created).dt.total_seconds() / 86400)
    if resp is None:
        out["repo_median_pr_lines"] = _median(m.lines.astype(float))   # typical size of a merged PR here
    else:   # from the linked PRs (the REST listing has no line counts), merged before t
        mr = resp[resp.merged.notna() & (resp.merged < t) & (resp.created >= start)]
        out["repo_median_pr_lines"] = _median(mr.lines.astype(float))
    # response times: from `resp` if given, otherwise only from listing rows that carry response data
    rw = w[w.has_resp.astype(bool)] if resp is None else resp[(resp.created >= start) & (resp.created < t)]
    answered_by_t = rw[rw.first_response.notna() & (rw.first_response < t)]
    out["repo_median_hours_first_response"] = _median(
        (answered_by_t.first_response - answered_by_t.created).dt.total_seconds() / 3600)
    # PRs that have had at least 14 days to get an answer: share that got none within 14 days
    old14 = rw[rw.created < t - pd.Timedelta(days=14)]
    if len(old14) >= 3:   # with fewer than 3 PRs the rate is mostly noise -> leave it missing
        answered = old14.first_response.notna() & (old14.first_response < old14.created + pd.Timedelta(days=14))
        out["repo_no_response_rate"] = 1 - answered.mean()
    # PRs at least 30 days old at t that were still open at t
    old30 = w[w.created < t - pd.Timedelta(days=30)]
    if len(old30):
        still_open = old30.closed.isna() | (old30.closed >= t)
        out["repo_stale_open_rate"] = still_open.mean()
    out["repo_outsider_share"] = (~w.insider).mean()
    return out


def author_history_asof(hist, author, t):
    """How many PRs / merged PRs this author had in this repo before t (returning contributor signal)."""
    author = (author or "").lower()
    t = pd.Timestamp(t)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    a = hist[(hist.author == author) & (hist.created < t)]
    merged = a.merged.notna() & (a.merged < t)
    return {"author_prior_prs_in_repo": len(a), "author_prior_merged_in_repo": int(merged.sum())}
