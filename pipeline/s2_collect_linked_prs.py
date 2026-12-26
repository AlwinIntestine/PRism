"""Step 2: download closed PRs that are linked to an issue, together with the issue.

"Linked" means GitHub's own closing reference (the PR says "Fixes #12", or a maintainer linked
it in the Development sidebar). That is the unambiguous link the brief asks for. We fetch both
merged PRs (positives, and the answer key for requirements/effort) and PRs closed without
merge (negatives for the merge model).

Volume control: per repo we take at most MERGED_CAP merged and UNMERGED_CAP unmerged PRs.
If a repo has more than that, we spread the sample over 8 half-year windows so no single
period dominates (important because we later split train/test by time).

Output: data/raw/linked_prs/<owner>__<repo>.jsonl   (one PR per line, issue nested inside)
Re-running skips repos that are already done (and the HTTP cache makes reruns free).
"""
import json
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, PR_WINDOW_END, PR_WINDOW_START, RAW  # noqa: E402
from prism.github import GitHub, GitHubError  # noqa: E402

OUT = RAW / "linked_prs"
OUT.mkdir(parents=True, exist_ok=True)
MERGED_CAP = 50     # ~14k merged PRs over 300 repos: enough, and diffs for all of them fit in the REST budget
UNMERGED_CAP = 50   # negatives are rarer, so we keep the same cap to collect as many as we can
PAGE = 20
HALF_YEARS = [("2023-01-01", "2023-06-30"), ("2023-07-01", "2023-12-31"), ("2024-01-01", "2024-06-30"),
              ("2024-07-01", "2024-12-31"), ("2025-01-01", "2025-06-30"), ("2025-07-01", "2025-12-31"),
              ("2026-01-01", "2026-06-30"), ("2026-07-01", PR_WINDOW_END)]

PR_FIELDS = """
  id number title state merged createdAt mergedAt closedAt
  author { login __typename } authorAssociation
  additions deletions changedFiles baseRefOid headRefOid mergeCommit { oid } mergedBy { login }
  commits { totalCount }
  files(first: 100) { totalCount nodes { path additions deletions changeType } }
  reviews(first: 30) { totalCount nodes { state createdAt author { login } } }
  comments(first: 20) { totalCount nodes { createdAt author { login __typename } } }
  closingIssuesReferences(first: 2) { totalCount nodes {
    id number title body createdAt closedAt state url
    repository { nameWithOwner }
    author { login __typename } authorAssociation
    labels(first: 20) { nodes { name } }
    comments(first: 30) { totalCount nodes { createdAt body author { login __typename } authorAssociation } }
    timelineItems(first: 60, itemTypes: [LABELED_EVENT, UNLABELED_EVENT, ASSIGNED_EVENT, UNASSIGNED_EVENT, CROSS_REFERENCED_EVENT]) {
      nodes { __typename
        ... on LabeledEvent { createdAt label { name } }
        ... on UnlabeledEvent { createdAt label { name } }
        ... on AssignedEvent { createdAt assignee { ... on User { login } } }
        ... on UnassignedEvent { createdAt assignee { ... on User { login } } }
        ... on CrossReferencedEvent { createdAt source { ... on PullRequest { number state createdAt repository { nameWithOwner } author { login } } } }
      } }
  } }
"""

SEARCH_Q = """query($q: String!, $n: Int!, $after: String) {
  search(query: $q, type: ISSUE, first: $n, after: $after) {
    issueCount pageInfo { hasNextPage endCursor }
    nodes { ... on PullRequest { %s } }
  }
}""" % PR_FIELDS

_local = threading.local()


def client():
    # one client per thread: the client serialises its own requests, so 3 threads = 3 in flight
    if not hasattr(_local, "gh"):
        _local.gh = GitHub(verbose=True)
    return _local.gh


def search_prs(repo, state_q, start, end, limit):
    """Return up to `limit` PR nodes for one query window, newest first."""
    q = f"repo:{repo} is:pr linked:issue {state_q} created:{start}..{end} sort:created-desc"
    nodes, after, total = [], None, None
    while len(nodes) < limit:
        n = min(PAGE, limit - len(nodes))
        try:
            data = client().graphql(SEARCH_Q, {"q": q, "n": n, "after": after})
        except GitHubError:   # heavy pages can time out on GitHub's side: retry with a smaller page
            n = min(5, n)
            data = client().graphql(SEARCH_Q, {"q": q, "n": n, "after": after})
        s = data["search"]
        total = s["issueCount"]
        nodes += [x for x in s["nodes"] if x]
        if not s["pageInfo"]["hasNextPage"]:
            break
        after = s["pageInfo"]["endCursor"]
    return nodes, total


def collect_repo(repo):
    out_file = OUT / (repo.replace("/", "__") + ".jsonl")
    if out_file.exists():
        return repo, "skip"
    rows = []
    try:
        for state_q, cap in (("is:merged", MERGED_CAP), ("is:closed is:unmerged", UNMERGED_CAP)):
            # First, one page over the whole window tells us how many there are.
            first, total = search_prs(repo, state_q, PR_WINDOW_START, PR_WINDOW_END, min(PAGE, cap))
            if total <= cap:
                if total > len(first):
                    first, _ = search_prs(repo, state_q, PR_WINDOW_START, PR_WINDOW_END, total)
                rows += first
            else:
                per_window = math.ceil(cap / len(HALF_YEARS))
                for start, end in HALF_YEARS:
                    got, _ = search_prs(repo, state_q, start, end, per_window)
                    rows += got
    except GitHubError as e:
        print(f"  !! {repo}: {e}", flush=True)
        return repo, f"error {e}"
    seen = set()
    tmp = out_file.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            r["repo"] = repo
            f.write(json.dumps(r) + "\n")
    tmp.replace(out_file)
    return repo, len(seen)


def main():
    # shuffled (seeded) so that a partial run is already a representative slice of all repos
    repos = pd.read_csv(DATA / "repos.csv")["repo"].sample(frac=1, random_state=0).tolist()
    if len(sys.argv) > 1:          # optional: limit to the first N repos (small slice first)
        repos = repos[: int(sys.argv[1])]
    print("collecting linked PRs for", len(repos), "repos", flush=True)
    done = 0
    # 6 parallel workers: the bottleneck is request latency, not the points budget (~20 points/min
    # with 1 worker); GitHub allows far more concurrency than this.
    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(collect_repo, r) for r in repos]):
            repo, status = fut.result()
            done += 1
            print(f"[{done}/{len(repos)}] {repo}: {status}", flush=True)


if __name__ == "__main__":
    main()
