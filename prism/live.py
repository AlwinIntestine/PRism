"""GitHub fetchers shared by the backend (live) and the offline matching test.

Keeping them in one module guarantees that a developer profile built for the matching test (with
`before=` a historical date) is built exactly like the one the web page shows (no `before`).
"""
import json
from collections import defaultdict

import pandas as pd

from .extract import choose_code_files, file_language, imports_from_code
from .repo_stats import INSIDER, author_history_asof, history_frame, stats_asof
from .text import clean_text, label_flags

USER_PRS_Q = """query($q: String!, $n: Int!) {
  search(query: $q, type: ISSUE, first: $n) {
    issueCount
    nodes { ... on PullRequest {
      number createdAt mergedAt additions deletions authorAssociation
      repository { nameWithOwner primaryLanguage { name } }
      mergeCommit { oid } headRefOid
      files(first: 50) { nodes { path additions deletions changeType } }
    } }
  }
}"""

USER_REPOS_Q = """query($login: String!) {
  user(login: $login) {
    login name createdAt
    repositories(first: 20, ownerAffiliations: OWNER, isFork: false, orderBy: {field: PUSHED_AT, direction: DESC}) {
      nodes { nameWithOwner pushedAt primaryLanguage { name } languages(first: 6) { edges { size node { name } } } }
    }
  }
}"""

ISSUE_FIELDS = """
  number title body createdAt updatedAt url state
  author { login } authorAssociation
  labels(first: 20) { nodes { name } }
  assignees(first: 5) { nodes { login } }
  comments(last: 20) { totalCount nodes { createdAt body author { login } authorAssociation } }
  timelineItems(last: 40, itemTypes: [CROSS_REFERENCED_EVENT, ASSIGNED_EVENT, CONNECTED_EVENT]) { nodes { __typename
    ... on AssignedEvent { createdAt assignee { ... on User { login } } }
    ... on CrossReferencedEvent { createdAt source { ... on PullRequest { number state createdAt updatedAt author { login } repository { nameWithOwner } } } }
    ... on ConnectedEvent { createdAt subject { ... on PullRequest { number state createdAt updatedAt author { login } repository { nameWithOwner } } } }
  } }
"""

REPO_HISTORY_Q = """query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    primaryLanguage { name }
    pullRequests(first: 50, after: $after, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes { number createdAt mergedAt closedAt state author { login __typename } authorAssociation additions deletions
              reviews(first: 5) { nodes { createdAt author { login } } }
              comments(first: 5) { nodes { createdAt author { login __typename } } } }
    }
  }
}"""


def _q(s):
    return json.dumps(s)


# ---------------------------------------------------------------- developer side
def fetch_file_imports(gh, wanted, use_cache=True):
    """wanted: list of (repo, oid, path). Returns {(repo, oid, path): set(imports)}.
    Batches up to 30 files per GraphQL request (aliases), grouped by repository."""
    out = {}
    wanted = list(dict.fromkeys(wanted))
    for i in range(0, len(wanted), 30):
        chunk = wanted[i:i + 30]
        by_repo = defaultdict(list)
        for j, (repo, oid, path) in enumerate(chunk):
            by_repo[repo].append((j, oid, path))
        parts = []
        for r_i, (repo, items) in enumerate(by_repo.items()):
            owner, name = repo.split("/")
            objs = " ".join(f"f{j}: object(expression: {_q(oid + ':' + path)}) {{ ... on Blob {{ isBinary text }} }}"
                            for j, oid, path in items)
            parts.append(f"r{r_i}: repository(owner: {_q(owner)}, name: {_q(name)}) {{ {objs} }}")
        try:
            data = gh.graphql("query { " + " ".join(parts) + " }", use_cache=use_cache)
        except Exception:
            continue
        for r_i, (repo, items) in enumerate(by_repo.items()):
            robj = data.get(f"r{r_i}") or {}
            for j, oid, path in items:
                blob = robj.get(f"f{j}")
                if blob and not blob.get("isBinary") and blob.get("text") is not None:
                    out[(repo, oid, path)] = imports_from_code(blob["text"], file_language(path))
    return out


def fetch_user_prs(gh, login, before=None, n=30, read_code_for=10, files_per_pr=2, use_cache=True):
    """A developer's most recent merged PRs (optionally only those MERGED before `before`),
    with the imports of the code files they touched. Returns a list of PR dicts for profile_from_prs.

    With `before` (offline matching test) a PR counts only if it was already merged at that moment:
    a PR that was still open at `before` and merged later would leak the outcome (and code written
    after `before`) into the profile. The search asks for PRs created before `before`; the ones merged
    later are dropped here, so such profiles can hold fewer than n PRs.

    Code is read for the `read_code_for` most recent PRs, `files_per_pr` files each (biggest change
    first): 20 files fit in one GraphQL request, which keeps a profile at ~2 API points. The SAME
    defaults are used live and in the offline matching test, so both see identical profiles."""
    q = f"author:{login} is:pr is:merged sort:created-desc"
    if before is not None:
        q += f" created:<{pd.Timestamp(before).strftime('%Y-%m-%dT%H:%M:%SZ')}"
    data = gh.graphql(USER_PRS_Q, {"q": q, "n": n}, use_cache=use_cache)
    prs = []
    for node in (data.get("search") or {}).get("nodes", []):
        if not node or not node.get("repository"):
            continue
        if before is not None and (not node.get("mergedAt") or pd.Timestamp(node["mergedAt"]) >= pd.Timestamp(before)):
            continue   # not yet merged at `before`
        prs.append({"repo": node["repository"]["nameWithOwner"], "number": node["number"],
                    "createdAt": node["createdAt"], "mergedAt": node.get("mergedAt"),
                    "authorAssociation": node.get("authorAssociation"),
                    "oid": (node.get("mergeCommit") or {}).get("oid") or node.get("headRefOid"),
                    "files": node["files"]["nodes"] if node.get("files") else [],
                    "primaryLanguage": ((node["repository"].get("primaryLanguage") or {}).get("name"))})
    wanted = []
    for pr in prs[:read_code_for]:
        if pr["oid"]:
            for path in choose_code_files(pr["files"], max_files=files_per_pr):
                wanted.append((pr["repo"], pr["oid"], path))
    imports = fetch_file_imports(gh, wanted, use_cache=use_cache)
    for pr in prs:
        pr["file_imports"] = {path: imps for (repo, oid, path), imps in imports.items()
                              if repo == pr["repo"] and oid == pr["oid"]}
    return prs


def fetch_user_repos(gh, login, use_cache=False):
    """Languages of a user's own (non-fork) repositories: a supplement for people with few PRs."""
    data = gh.graphql(USER_REPOS_Q, {"login": login}, use_cache=use_cache)
    user = data.get("user")
    if not user:
        return None
    langs = defaultdict(int)
    for r in user["repositories"]["nodes"]:
        for e in r["languages"]["edges"]:
            langs[e["node"]["name"]] += e["size"]
    return {"login": user["login"], "languages": dict(langs), "n_repos": len(user["repositories"]["nodes"])}


# ---------------------------------------------------------------- issue side
def fetch_open_issues(gh, repos, per_repo=25, use_cache=False):
    """Most recently updated open issues of several repos (4 repos per request)."""
    out = []
    for i in range(0, len(repos), 4):
        chunk = repos[i:i + 4]
        parts = []
        for j, repo in enumerate(chunk):
            owner, name = repo.split("/")
            parts.append(f"r{j}: repository(owner: {_q(owner)}, name: {_q(name)}) {{ "
                         f"issues(states: OPEN, first: {per_repo}, orderBy: {{field: UPDATED_AT, direction: DESC}}) "
                         f"{{ nodes {{ {ISSUE_FIELDS} }} }} }}")
        try:
            data = gh.graphql("query { " + " ".join(parts) + " }", use_cache=use_cache)
        except Exception as e:
            print("open issue fetch failed", chunk, e)
            continue
        for j, repo in enumerate(chunk):
            r = data.get(f"r{j}")
            if not r:
                continue
            for node in r["issues"]["nodes"]:
                node["repo"] = repo
                out.append(node)
    return out


def fetch_issue(gh, repo, number, use_cache=False):
    owner, name = repo.split("/")
    q = (f"query {{ repository(owner: {_q(owner)}, name: {_q(name)}) {{ primaryLanguage {{ name }} "
         f"issue(number: {int(number)}) {{ {ISSUE_FIELDS} }} }} }}")
    data = gh.graphql(q, use_cache=use_cache)
    r = data.get("repository") or {}
    issue = r.get("issue")
    if issue:
        issue["repo"] = repo
        issue["_repo_language"] = (r.get("primaryLanguage") or {}).get("name")
    return issue


def fetch_repo_history(gh, repo, pages=8, use_cache=False):
    """Recent PRs of a repo (for live repo statistics of repos that are not in our dataset).

    Pages back until the oldest PR is more than 365 days old (the statistics' lookback) or `pages`
    pages of 50 are read. If the cap is hit first, every row gets weight = 365 / days covered, so the
    volume statistics are on the same yearly scale as in training (like the sampled history of D12b).
    """
    owner, name = repo.split("/")
    nodes, after, lang = [], None, None
    year_ago = pd.Timestamp.utcnow() - pd.Timedelta(days=365)
    truncated = False
    for _ in range(pages):
        data = gh.graphql(REPO_HISTORY_Q, {"owner": owner, "name": name, "after": after}, use_cache=use_cache)
        r = data.get("repository")
        if not r:
            break
        lang = (r.get("primaryLanguage") or {}).get("name")
        conn = r["pullRequests"]
        nodes += conn["nodes"]
        if not conn["pageInfo"]["hasNextPage"] or (nodes and pd.Timestamp(nodes[-1]["createdAt"]) < year_ago):
            break
        after = conn["pageInfo"]["endCursor"]
    else:
        truncated = True
    if truncated and nodes:
        span = max(1.0, (pd.Timestamp.utcnow() - pd.Timestamp(nodes[-1]["createdAt"])).total_seconds() / 86400)
        for n in nodes:
            n["_weight"] = max(1.0, 365.0 / span)
    return history_frame(nodes), lang


def linked_prs_of(issue):
    """PRs (in the same repo) that reference the issue, from its timeline."""
    prs = {}
    for e in (issue.get("timelineItems") or {}).get("nodes", []):
        if not e:
            continue
        src = e.get("source") or e.get("subject") or {}
        if src.get("number") and (src.get("repository") or {}).get("nameWithOwner", "").lower() == issue["repo"].lower():
            prs[src["number"]] = {"number": src["number"], "state": src.get("state"), "createdAt": src.get("createdAt"),
                                  "updatedAt": src.get("updatedAt"), "author": (src.get("author") or {}).get("login")}
    return list(prs.values())


def availability_input(issue):
    """Shape a raw issue into the dict prism.labels.availability() expects."""
    assigned_at = {}
    for e in (issue.get("timelineItems") or {}).get("nodes", []):
        if e and e.get("__typename") == "AssignedEvent" and e.get("assignee"):
            assigned_at[e["assignee"]["login"].lower()] = e["createdAt"]
    return {
        "assignees": [a["login"] for a in issue["assignees"]["nodes"]],
        "comments": [{"author": (c.get("author") or {}).get("login"), "createdAt": c["createdAt"],
                      "body": c.get("body") or "", "assoc": c.get("authorAssociation")}
                     for c in issue["comments"]["nodes"]],
        "open_prs": [p for p in linked_prs_of(issue) if p["state"] == "OPEN"],
        "assigned_at": assigned_at,
    }


def issue_to_row(issue, repo_language, hist, username=None, now=None, resp=None, stats_t=None):
    """Build one feature row for a live open issue, mirroring pipeline/s5_build_dataset.py.

    At prediction time 'now' plays the role of t: labels are the current labels, comments are all
    comments so far, repo statistics are as of now, the author history is the user's own record.
    stats_t: time for the repo statistics (defaults to now). For dataset repos the stored history ends at
    collection time, so the backend passes min(now, end of the stored history).
    """
    now = pd.Timestamp(now or pd.Timestamp.utcnow())
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    labels = [lab["name"] for lab in issue["labels"]["nodes"]]
    created = pd.Timestamp(issue["createdAt"])
    others = [p for p in linked_prs_of(issue)]
    row = {
        "repo": issue["repo"], "issue_number": issue["number"], "repo_language": repo_language,
        "issue_title": clean_text(issue.get("title"), 300), "issue_body": clean_text(issue.get("body")),
        "labels": labels, "issue_age_days": (now - created).total_seconds() / 86400,
        "issue_comments_before": issue["comments"]["totalCount"],
        # assigned to someone OTHER than the user (training uses "other than the PR author")
        "issue_assigned_before": int(any((a["login"] or "").lower() != (username or "").lower()
                                         for a in issue["assignees"]["nodes"])),
        "issue_other_prs_before": len(others),
        "self_issue": int(username is not None and ((issue.get("author") or {}).get("login") or "").lower() == username.lower()),
        "issue_author_insider": int(issue.get("authorAssociation") in INSIDER),
        "url": issue.get("url"), "issue_created": created, "issue_updated": issue.get("updatedAt"),
    }
    row.update(label_flags(labels))
    row.update(stats_asof(hist, stats_t or now, resp=resp))   # resp: same response-time source as in training
    row["repo_history_partial"] = 0
    if username:
        row.update(author_history_asof(hist, username, stats_t or now))
        row["author_insider"] = 0
    else:
        row.update({"author_prior_prs_in_repo": 0, "author_prior_merged_in_repo": 0, "author_insider": 0})
    return row
