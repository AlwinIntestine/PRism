"""Step 3b: fill the older history of busy repos with a per-quarter SAMPLE.

Step 3 lists at most 2,000 PRs per repo (newest first). For 152 busy repos that only reaches back a
few months, so rows from 2023-24 had no repo statistics at all. For each such repo and each calendar
quarter between 2022-01-01 and the oldest listed PR, we fetch up to 100 PRs created in that quarter
(GraphQL search) together with GitHub's exact count of PRs in that quarter (issueCount).

The rates (merge rate, outsider merge rate, stale share...) are computed from the sample; each sampled
row carries weight = issueCount / sample size, so the PR-volume statistic (PRs in the last year) is
re-scaled to the true count. Cost: about 1 GraphQL point per quarter.

Output: data/raw/repo_prs_sampled/<owner>__<repo>.jsonl  (rows have an extra "_weight" field)
"""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, LISTING_START, RAW  # noqa: E402
from prism.github import GitHub, GitHubError  # noqa: E402

OUT = RAW / "repo_prs_sampled"
OUT.mkdir(parents=True, exist_ok=True)
Q = """query($q: String!) {
  search(query: $q, type: ISSUE, first: 100) {
    issueCount
    nodes { ... on PullRequest { number createdAt mergedAt closedAt state author { login __typename } authorAssociation } }
  }
}"""
_local = threading.local()


def client():
    if not hasattr(_local, "gh"):
        _local.gh = GitHub(verbose=False)
    return _local.gh


def fill_repo(repo):
    path = RAW / "repo_prs" / (repo.replace("/", "__") + ".jsonl")
    out = OUT / path.name
    if out.exists() or not path.exists():
        return repo, "skip"
    meta = json.loads(path.read_text(encoding="utf-8").strip().splitlines()[-1])
    if meta.get("complete") or not meta.get("oldest"):
        return repo, "complete, nothing to fill"
    oldest = pd.Timestamp(meta["oldest"])
    rows = []
    for qs in pd.date_range(pd.Timestamp(LISTING_START, tz="UTC"), oldest, freq="QS"):
        qe = min(qs + pd.offsets.QuarterEnd(0) + pd.Timedelta(hours=23, minutes=59), oldest - pd.Timedelta(seconds=1))
        if qe <= qs:
            continue
        q = (f"repo:{repo} is:pr created:{qs.strftime('%Y-%m-%dT%H:%M:%SZ')}..{qe.strftime('%Y-%m-%dT%H:%M:%SZ')} "
             f"sort:created-asc")
        try:
            data = client().graphql(Q, {"q": q})
        except GitHubError as e:
            return repo, f"error {e}"
        nodes = [n for n in data["search"]["nodes"] if n]
        total = data["search"]["issueCount"]
        for n in nodes:
            n["repo"] = repo
            n["_weight"] = total / len(nodes)
            rows.append(n)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out)
    return repo, f"{len(rows)} sampled PRs"


def main():
    repos = pd.read_csv(DATA / "repos.csv")["repo"].tolist()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(fill_repo, r) for r in repos]
        for i, f in enumerate(as_completed(futs), 1):
            repo, status = f.result()
            if "skip" not in status and "complete" not in status:
                print(f"[{i}/{len(repos)}] {repo}: {status}", flush=True)


if __name__ == "__main__":
    main()
