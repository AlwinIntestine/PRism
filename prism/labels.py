"""Labels we derive ourselves, with simple written rules (documented in DECISIONS.md / STUDY_GUIDE.md)."""
import re

import pandas as pd

# ---------------------------------------------------------------- effort
# Size of the real fix = lines added + deleted, ignoring lock files and generated files.
# Thresholds chosen on the first slice of data so the classes are roughly 40 / 40 / 20 and are
# easy to say out loud: "small = up to 30 lines, large = more than 200".
SMALL_MAX_LINES = 30
MEDIUM_MAX_LINES = 200
EFFORT_CLASSES = ["small", "medium", "large"]


def effort_bucket(lines_changed, n_files=None):
    if lines_changed is None:
        return None
    if lines_changed <= SMALL_MAX_LINES:
        return "small"
    if lines_changed <= MEDIUM_MAX_LINES:
        return "medium"
    return "large"


# ---------------------------------------------------------------- availability
# A "claim" is a comment where someone says they will work on the issue or asks to be assigned.
CLAIM_RX = re.compile(
    r"(\b(i'?m|i am|i'?ll|i will|i would like|i'?d like|i'?d love|i want|can i|could i|may i|let me|i can|i'?m going)\b"
    r"[^.?!\n]{0,40}\b(work|take|pick|handle|fix|tackle|look into|try|give it a (try|shot|go)|grab|implement|"
    r"contribute|submit|open a pr|raise a pr|send a pr|make a pr|assign|working)\b)"
    r"|\bassign (this|it|the issue)?\s*(to )?me\b|\bplease assign\b|\bworking on (this|it)\b|^/(assign|take|claim)\b",
    re.I | re.M)

STALE_DAYS = 30           # a claim with no activity for 30 days is treated as abandoned
AVAILABILITY_FACTOR = {"free": 1.0, "stale_claim": 0.6, "claimed": 0.15}


def is_claim_rule(text):
    return bool(CLAIM_RX.search(text or ""))


def availability(issue, now=None, claim_detector=None, maintainers=()):
    """Decide whether an open issue is free, claimed, or claimed-but-gone-quiet.

    issue: dict with keys
       assignees: [login], comments: [{author, createdAt, body}],
       open_prs: [{number, author, createdAt, updatedAt}]  (open PRs that reference the issue)
       assigned_at: {login: time of the last assignment}  (optional)
    claim_detector: function(text) -> bool; defaults to the regex rule. The backend passes the
       trained Naive Bayes claim detector here.
    Returns (state, reason, details)
    """
    now = pd.Timestamp(now or pd.Timestamp.utcnow())
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    detect = claim_detector or is_claim_rule
    maintainers = {m.lower() for m in maintainers}
    comments = sorted(issue.get("comments", []), key=lambda c: c["createdAt"])

    def last_activity(login):
        times = [pd.Timestamp(c["createdAt"]) for c in comments if (c.get("author") or "").lower() == login]
        times += [pd.Timestamp(p.get("updatedAt") or p["createdAt"]) for p in issue.get("open_prs", [])
                  if (p.get("author") or "").lower() == login]
        if issue.get("assigned_at", {}).get(login):
            times.append(pd.Timestamp(issue["assigned_at"][login]))
        return max(times) if times else None

    # 1) an open PR already exists -> claimed (unless it has been silent for a long time)
    for p in issue.get("open_prs", []):
        last = pd.Timestamp(p.get("updatedAt") or p["createdAt"])
        days = (now - last).days
        if days <= STALE_DAYS:
            return "claimed", f"open PR #{p['number']}", {"by": p.get("author")}
        return "stale_claim", f"open PR #{p['number']} quiet {days}d", {"by": p.get("author")}

    # 2) assigned to someone
    claimers = {}
    for login in issue.get("assignees", []):
        claimers[login.lower()] = "assigned"
    # 3) someone (not a maintainer) said they would work on it
    for c in comments:
        who = (c.get("author") or "").lower()
        if who and who not in maintainers and detect(c.get("body") or ""):
            claimers.setdefault(who, "comment")
    if not claimers:
        return "free", "unclaimed", {}
    # the most recently active claimer decides
    best = None
    for login, how in claimers.items():
        last = last_activity(login)
        if best is None or (last is not None and (best[2] is None or last > best[2])):
            best = (login, how, last)
    login, how, last = best
    days = (now - last).days if last is not None else 999
    if days <= STALE_DAYS:
        return "claimed", f"{how} by @{login}", {"by": login, "days_quiet": days}
    return "stale_claim", f"{how} by @{login}, quiet {days}d", {"by": login, "days_quiet": days}
