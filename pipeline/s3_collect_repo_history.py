"""Step 3: download a light-weight history of *all* PRs of each repo (not only linked ones).

This is what repo-level context is computed from: how often outside contributors get merged,
how long merges take, how many PRs are left hanging, how big a typical merged PR is.
(How fast maintainers first respond is computed from the linked PRs of step 2 -- see LIST_Q.)
Because each PR row has its timestamps, the statistics can later be computed "as of" any
moment, using only PRs that were already decided before that moment (no future leakage).

We page backwards in time (newest first) until LISTING_START, capped at MAX_PAGES pages of
100 PRs. For very busy repos the cap means older periods are thinner; the stats code then
falls back to "missing" + an indicator, which is documented in DECISIONS.md.

Output: data/raw/repo_prs/<owner>__<repo>.jsonl
"""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, LISTING_START, RAW  # noqa: E402
from prism.github import GitHub, GitHubError  # noqa: E402

OUT = RAW / "repo_prs"
OUT.mkdir(parents=True, exist_ok=True)
MAX_PAGES = 20   # 20 pages x 100 PRs = 2,000 PRs at most per repo

LIST_Q = """query($owner: String!, $name: String!, $after: String, $n: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: $n, after: $after, orderBy: {field: CREATED_AT, direction: DESC}) {
      totalCount pageInfo { hasNextPage endCursor }
      nodes { number createdAt mergedAt closedAt state author { login __typename } authorAssociation additions deletions }
    }
  }
}"""
# Why no reviews/comments here: nesting them made each page ~6x slower (4.4 s per 50 PRs vs 1.4 s per
# 100), which would have taken 6+ hours for 300 repos. Response-time statistics are instead computed
# from the linked PRs (step 2), which are downloaded with their reviews and comments anyway.

_local = threading.local()


def client():
    if not hasattr(_local, "gh"):
        _local.gh = GitHub()
    return _local.gh


def collect_repo(repo):
    out_file = OUT / (repo.replace("/", "__") + ".jsonl")
    if out_file.exists():
        return repo, "skip"
    owner, name = repo.split("/")
    rows, after, reached_start = [], None, False
    try:
        for _ in range(MAX_PAGES):
            # pages of 100 with nested reviews/comments time out (HTTP 502) on busy repos, so we use
            # 50 and fall back to 25 if GitHub still fails
            try:
                data = client().graphql(LIST_Q, {"owner": owner, "name": name, "after": after, "n": 100})
            except GitHubError:
                data = client().graphql(LIST_Q, {"owner": owner, "name": name, "after": after, "n": 50})
            conn = data["repository"]["pullRequests"]
            for n in conn["nodes"]:
                if n["createdAt"] < LISTING_START:
                    reached_start = True
                    break
                rows.append(n)
            if reached_start or not conn["pageInfo"]["hasNextPage"]:
                reached_start = True
                break
            after = conn["pageInfo"]["endCursor"]
    except (GitHubError, TypeError) as e:
        print(f"  !! {repo}: {e}", flush=True)
        return repo, f"error {e}"
    tmp = out_file.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            r["repo"] = repo
            f.write(json.dumps(r) + "\n")
        # last line records whether the history is complete back to LISTING_START
        f.write(json.dumps({"_meta": True, "repo": repo, "complete": reached_start,
                            "oldest": rows[-1]["createdAt"] if rows else None}) + "\n")
    tmp.replace(out_file)
    return repo, f"{len(rows)} PRs, complete={reached_start}"


def collect_repo_rest(repo):
    """Same output as collect_repo(), from the REST list endpoint (1 call per 100 PRs).

    Why both: GraphQL and REST have separate rate limits. Part-way through collection the GraphQL budget
    became the bottleneck (code imports and developer histories also need it), so the remaining repos
    were listed through REST. REST's list endpoint has no line counts; the typical PR size is therefore
    taken from the linked PRs for every repo (prism/repo_stats.py), so both sources give identical stats.
    """
    out_file = OUT / (repo.replace("/", "__") + ".jsonl")
    if out_file.exists():
        return repo, "skip"
    rows, reached_start = [], False
    try:
        for page in range(1, MAX_PAGES + 1):
            items = client().rest(f"/repos/{repo}/pulls", params={"state": "all", "sort": "created",
                                                                 "direction": "desc", "per_page": 100, "page": page})
            if not items:
                reached_start = True
                break
            for it in items:
                if it["created_at"] < LISTING_START:
                    reached_start = True
                    break
                user = it.get("user") or {}
                rows.append({"number": it["number"], "createdAt": it["created_at"], "mergedAt": it.get("merged_at"),
                             "closedAt": it.get("closed_at"), "state": it["state"].upper(),
                             "author": {"login": user.get("login"), "__typename": "Bot" if user.get("type") == "Bot" else "User"},
                             "authorAssociation": it.get("author_association")})
            if reached_start or len(items) < 100:
                reached_start = True
                break
    except GitHubError as e:
        print(f"  !! {repo}: {e}", flush=True)
        return repo, f"error {e}"
    tmp = out_file.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            r["repo"] = repo
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps({"_meta": True, "repo": repo, "complete": reached_start, "source": "rest",
                            "oldest": rows[-1]["createdAt"] if rows else None}) + "\n")
    tmp.replace(out_file)
    return repo, f"{len(rows)} PRs (rest), complete={reached_start}"


def main():
    # shuffled (seeded) so that a partial run is already a representative slice of all repos
    repos = pd.read_csv(DATA / "repos.csv")["repo"].sample(frac=1, random_state=0).tolist()
    fn = collect_repo_rest if "--rest" in sys.argv else collect_repo
    if "--reverse" in sys.argv:   # lets a GraphQL run and a REST run work from opposite ends at once
        repos = repos[::-1]
    repos = repos if not sys.argv[1:] or sys.argv[1].startswith("--") else repos[: int(sys.argv[1])]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(fn, r) for r in repos]
        for i, fut in enumerate(as_completed(futs), 1):
            repo, status = fut.result()
            print(f"[{i}/{len(repos)}] {repo}: {status}", flush=True)


if __name__ == "__main__":
    main()
