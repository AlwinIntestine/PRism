"""Step 5: turn raw downloads into one clean table of (issue, PR) pairs.

One row = one PR that GitHub links to exactly one issue in the same repo.
  - merged PRs are positives for the merge model and the "answer key" for requirements/effort
  - PRs closed without merge are negatives for the merge model

THE LEAKAGE RULE: the prediction is made at time t = the moment the PR was opened (that is when a
contributor decides to work on the issue). Every feature uses only what was visible before t:
labels as of t (replayed from the issue timeline), comments before t, repo statistics from PRs
already decided before t, the author's earlier PRs in the repo. Outcomes (merged?, size of the fix,
libraries touched, review rounds, time to merge) are only ever used as LABELS.

Output: data/pairs.pkl  (pandas DataFrame), and data/dataset_report.json (counts of what was dropped)
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, RAW  # noqa: E402
from prism.extract import fix_signature, local_names_from_paths  # noqa: E402
from prism.repo_stats import (INSIDER, author_history_asof, is_bot, load_history,  # noqa: E402
                              load_responses, stats_asof)
from prism.splits import assign_split, DATASET_END  # noqa: E402
from prism.text import clean_text, label_flags  # noqa: E402
from prism.labels import effort_bucket  # noqa: E402


def ts(x):
    return pd.Timestamp(x) if x else None


def labels_at(issue, t):
    """Replay labelled/unlabelled events up to time t. Labels with no event at all are assumed to
    have been there from the start (GitHub sometimes drops events for labels set by templates)."""
    events = [e for e in issue["timelineItems"]["nodes"] if e and e["__typename"] in ("LabeledEvent", "UnlabeledEvent")
              and e.get("label")]
    current = [lab["name"] for lab in issue["labels"]["nodes"]]
    has_event = {e["label"]["name"] for e in events}
    state = {name: True for name in current if name not in has_event}
    for e in sorted(events, key=lambda e: e["createdAt"]):
        if ts(e["createdAt"]) < t:
            state[e["label"]["name"]] = e["__typename"] == "LabeledEvent"
    return sorted(name for name, on in state.items() if on)


def assigned_before(issue, t):
    """Was anybody assigned to the issue just before t? (replay assign/unassign events)"""
    who = {}
    for e in sorted([e for e in issue["timelineItems"]["nodes"] if e and e["__typename"] in ("AssignedEvent", "UnassignedEvent")],
                    key=lambda e: e["createdAt"]):
        if ts(e["createdAt"]) < t:
            login = ((e.get("assignee") or {}).get("login") or "?").lower()
            who[login] = e["__typename"] == "AssignedEvent"
    return [k for k, v in who.items() if v]


def other_prs_before(issue, t, pr_number, repo):
    """Number of OTHER PRs that referenced this issue before t (competition / earlier attempts).
    Both the other PR AND the reference event must be older than t: an old PR that mentions the issue
    only later (e.g. after this PR was rejected) was not visible at t."""
    n = 0
    for e in issue["timelineItems"]["nodes"]:
        if e and e["__typename"] == "CrossReferencedEvent":
            src = e.get("source") or {}
            if src.get("number") and src.get("number") != pr_number and (src.get("repository") or {}).get("nameWithOwner") == repo:
                if src.get("createdAt") and ts(src["createdAt"]) < t and e.get("createdAt") and ts(e["createdAt"]) < t:
                    n += 1
    return n


def first_human_response(pr, author):
    times = []
    for node in pr["reviews"]["nodes"] + pr["comments"]["nodes"]:
        a = node.get("author") or {}
        login = (a.get("login") or "").lower()
        if login and login != author and not is_bot(login, a.get("__typename")):
            times.append(node["createdAt"])
    return min(times) if times else None


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def main():
    repos = pd.read_csv(DATA / "repos.csv")
    repo_lang = dict(zip(repos.repo, repos.language))
    repo_band = dict(zip(repos.repo, repos.star_band))
    drop = Counter()
    rows = []
    for repo in repos.repo:
        fname = repo.replace("/", "__") + ".jsonl"
        prs = load_jsonl(RAW / "linked_prs" / fname)
        if not prs:
            drop["repo_not_collected_yet"] += 1
            continue
        hist, hist_meta = load_history(repo)
        resp = load_responses(repo)      # response times come from the detailed linked PRs
        blobs = defaultdict(dict)
        for b in load_jsonl(RAW / "code_blobs" / fname):
            if b.get("ok"):
                blobs[b["pr"]][b["path"]] = set(b["imports"])
        have_blobs = (RAW / "code_blobs" / fname).exists()
        patches = {p["pr"]: p for p in load_jsonl(RAW / "code_patches" / fname)}
        # all file paths seen in this repo's fixes -> names that belong to the repo itself
        local = local_names_from_paths([f["path"] for pr in prs if pr.get("merged") for f in pr["files"]["nodes"]], repo)

        # (issue number, author) pairs that have a merged PR: used to drop superseded attempts
        merged_by = {(pr["closingIssuesReferences"]["nodes"][0]["number"], ((pr.get("author") or {}).get("login") or "").lower())
                     for pr in prs if pr.get("merged") and pr["closingIssuesReferences"]["nodes"]}

        for pr in prs:
            a = pr.get("author") or {}
            author = (a.get("login") or "ghost").lower()
            cir = pr["closingIssuesReferences"]
            if is_bot(author, a.get("__typename")):
                drop["bot_author"] += 1
                continue
            if cir["totalCount"] != 1 or not cir["nodes"]:
                drop["links_more_than_one_issue"] += 1
                continue
            issue = cir["nodes"][0]
            if issue["repository"]["nameWithOwner"].lower() != repo.lower():
                drop["issue_in_other_repo"] += 1
                continue
            t = ts(pr["createdAt"])
            if t > pd.Timestamp(DATASET_END, tz="UTC"):
                drop["pr_after_dataset_end (right-censoring)"] += 1
                continue
            if ts(issue["createdAt"]) > t:
                drop["issue_opened_after_pr"] += 1
                continue
            merged = bool(pr.get("merged"))
            if not merged and (issue["number"], author) in merged_by:
                drop["unmerged_superseded_by_same_authors_merged_pr"] += 1
                continue
            iss_author = ((issue.get("author") or {}).get("login") or "ghost").lower()
            labels = labels_at(issue, t)
            comments_before = [c for c in issue["comments"]["nodes"] if ts(c["createdAt"]) < t]
            row = {
                "pair_id": f"{repo}#{pr['number']}",
                "repo": repo, "repo_language": repo_lang.get(repo), "star_band": repo_band.get(repo),
                "pr_number": pr["number"], "pr_created": t, "pr_closed": ts(pr.get("closedAt")),
                "merged": int(merged), "merged_at": ts(pr.get("mergedAt")), "pr_author": author, "pr_author_assoc": pr.get("authorAssociation"),
                "author_insider": int(pr.get("authorAssociation") in INSIDER),
                "issue_number": issue["number"], "issue_created": ts(issue["createdAt"]),
                "issue_author": iss_author, "self_issue": int(iss_author == author),
                "issue_author_insider": int(issue.get("authorAssociation") in INSIDER),
                "issue_title": clean_text(issue.get("title"), 300),
                "issue_body": clean_text(issue.get("body")),
                "labels": labels,
                "issue_age_days": (t - ts(issue["createdAt"])).total_seconds() / 86400,
                "issue_comments_before": len(comments_before),
                # assigned to someone OTHER than this PR's author. Self-assignment is mostly the author
                # claiming the issue right before the PR; live, the flag means "someone else has it".
                "issue_assigned_before": int(len(set(assigned_before(issue, t)) - {author}) > 0),
                "issue_other_prs_before": other_prs_before(issue, t, pr["number"], repo),
                "issue_comment_text_before": " ".join(clean_text(c.get("body"), 500) for c in comments_before)[:3000],
            }
            row.update(label_flags(labels))
            row.update(stats_asof(hist, t, resp=resp))
            row["repo_history_partial"] = int(not hist_meta.get("complete", False) and not hist_meta.get("sampled_before")
                                              and hist_meta.get("oldest") is not None
                                              and ts(hist_meta["oldest"]) > t - pd.Timedelta(days=365))
            row.update(author_history_asof(hist, author, t))

            # --------- what the fix involved (labels, merged PRs only) ---------
            if merged:
                files = pr["files"]["nodes"]
                sig = fix_signature(files, blobs.get(pr["number"], {}), repo, local)
                others = [rv for rv in pr["reviews"]["nodes"] if ((rv.get("author") or {}).get("login") or "").lower() != author]
                fr = first_human_response(pr, author)
                patch = patches.get(pr["number"])
                row.update({
                    "files": [f["path"] for f in files], "n_files_total": pr["files"]["totalCount"],
                    "files_truncated": int(pr["files"]["totalCount"] > len(files)),
                    "lines_added": pr["additions"], "lines_deleted": pr["deletions"],
                    "lines_changed": sig["lines_changed"] if not pr["files"]["totalCount"] > len(files) else pr["additions"] + pr["deletions"],
                    "n_files": sig["n_files"], "dirs": sorted(sig["dirs"]), "tags": sorted(sig["tags"]),
                    "libs": sorted(sig["libs"]),
                    # code_read = the touched files of this repo were downloaded (a docs-only fix has no
                    # code files, so an empty library set is then a real "no libraries", not missing data)
                    "code_read": int(have_blobs),
                    "libs_added": patch["added_imports"] if patch else None,
                    "n_commits": pr["commits"]["totalCount"],
                    "n_reviews_by_others": len(others),
                    "n_changes_requested": sum(rv["state"] == "CHANGES_REQUESTED" for rv in others),
                    "review_rounds": sum(rv["state"] in ("CHANGES_REQUESTED", "APPROVED") for rv in others) or (1 if others else 0),
                    "days_to_merge": (ts(pr["mergedAt"]) - t).total_seconds() / 86400,
                    "hours_to_first_response": (ts(fr) - t).total_seconds() / 3600 if fr else np.nan,
                })
                row["effort"] = effort_bucket(row["lines_changed"], row["n_files"])
            else:
                row["effort"] = None
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        print("no data yet")
        return
    df = df.sort_values("pr_created").reset_index(drop=True)
    df["split"] = assign_split(df)
    before = len(df)
    df = df[df.split != "drop"].reset_index(drop=True)
    drop["issue_already_seen_in_earlier_split"] += before - len(df)
    tmp = DATA / "pairs.tmp.pkl"            # write then rename, so a reader never sees a half-written file
    df.to_pickle(tmp)
    tmp.replace(DATA / "pairs.pkl")
    report = {
        "pairs": len(df), "repos_with_data": int(df.repo.nunique()), "merged": int(df.merged.sum()),
        "unmerged": int((1 - df.merged).sum()), "dropped": dict(drop),
        "by_split": df.groupby("split").agg(n=("merged", "size"), merged_rate=("merged", "mean")).round(3).to_dict(),
        "effort_counts": df.effort.value_counts().to_dict(),
        "code_read_share_of_merged": float(df[df.merged == 1].code_read.mean()),
    }
    (DATA / "dataset_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
