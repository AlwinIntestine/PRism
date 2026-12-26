"""Step 12: download the EARLIER work of developers who fixed issues, for the matching test.

For a sample of merged (issue, PR) pairs we fetch the fixer's PRs that were already MERGED before
that PR was opened (any repository on GitHub), plus the imports of the code they touched. (PRs opened
earlier but merged later are excluded: at that moment nobody knew they would be merged.) A profile built from
these is exactly what PRISM would have seen if that developer had used it on that day.

The same fetcher (prism.live.fetch_user_prs) builds live profiles in the web app, just without
the `before` date, so the test measures the real system.

Sample (deterministic, stable as the dataset grows): per split, authors are ordered by an MD5 hash
of their login and the first N are taken; each author contributes their earliest merged pair in
that split. Output: data/raw/dev_histories/<split>/<login>.json
"""
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, RAW  # noqa: E402
from prism.github import GitHub  # noqa: E402
from prism.live import fetch_user_prs  # noqa: E402

OUT = RAW / "dev_histories"
SAMPLE = {"train": 600, "val": 300, "test": 600}
_local = threading.local()


def client():
    if not hasattr(_local, "gh"):
        _local.gh = GitHub(verbose=False)
    return _local.gh


def sample_pairs(df):
    m = df[df.merged == 1].copy()
    m["h"] = m.pr_author.map(lambda a: hashlib.md5(a.encode()).hexdigest())
    picks = []
    for split, n in SAMPLE.items():
        s = m[m.split == split].sort_values("pr_created").drop_duplicates("pr_author")  # earliest pair per author
        picks.append(s.sort_values("h").head(n))
    return pd.concat(picks)


def fetch_one(row):
    out = OUT / row.split / f"{row.pr_author}.json"
    if out.exists() and "--refresh" not in sys.argv:   # --refresh rebuilds every file (from the HTTP cache)
        return row.pr_author, "skip"
    try:
        prs = fetch_user_prs(client(), row.pr_author, before=row.pr_created, n=30)
    except Exception as e:  # deleted accounts, organisations, transient errors
        return row.pr_author, f"error {e}"
    for pr in prs:
        pr["file_imports"] = {k: sorted(v) for k, v in pr["file_imports"].items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"login": row.pr_author, "pair_id": row.pair_id, "split": row.split,
                               "t": str(row.pr_created), "prs": prs}), encoding="utf-8")
    return row.pr_author, f"{len(prs)} earlier PRs"


def main():
    df = pd.read_pickle(DATA / "pairs.pkl")
    picks = sample_pairs(df)
    print("fixers to fetch:", picks.split.value_counts().to_dict(), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:   # latency-bound, ~2 points per fixer
        futs = [pool.submit(fetch_one, r) for r in picks.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            login, status = f.result()
            if i % 25 == 0 or "error" in status:
                print(f"[{i}/{len(futs)}] {login}: {status}", flush=True)


if __name__ == "__main__":
    main()
