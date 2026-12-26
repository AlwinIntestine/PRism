"""Step 5b: describe the dataset (no modelling) -> reports/s5_dataset.md, .json and two figures.

Answers the questions an examiner asks first: how many examples, from how many repos, what was
dropped and why, what the fixes look like (size, files, languages, libraries, review rounds, time to
merge), how merge rates differ between repos, and how often a fix adds a new import.
"""
import json
import sys
from collections import Counter

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, FIGURES, REPORTS  # noqa: E402


def q(s, qs=(0.25, 0.5, 0.75, 0.9)):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {f"p{int(x * 100)}": round(float(s.quantile(x)), 2) for x in qs} if len(s) else {}


def main():
    df = pd.read_pickle(DATA / "pairs.pkl")
    build = json.loads((DATA / "dataset_report.json").read_text(encoding="utf-8"))
    m = df[df.merged == 1]
    rep = {
        "pairs": len(df), "repos": int(df.repo.nunique()), "issues": int((df.repo + "#" + df.issue_number.astype(str)).nunique()),
        "merged": int(df.merged.sum()), "unmerged": int((df.merged == 0).sum()),
        "outsider_share": float(1 - df.author_insider.mean()),
        "by_language": df.groupby("repo_language").agg(pairs=("merged", "size"), merge_rate=("merged", "mean")).round(3).to_dict(),
        "by_split": df.groupby("split").agg(pairs=("merged", "size"), merge_rate=("merged", "mean"),
                                            outsider_merge_rate=("merged", lambda s: float(s[df.loc[s.index, "author_insider"] == 0].mean())),
                                            first=("pr_created", "min"), last=("pr_created", "max")).astype(str).to_dict(),
        "dropped": build["dropped"],
        "merged_fix_size": {"lines_changed": q(m.lines_changed), "files": q(m.n_files),
                            "effort_share": m.effort.value_counts(normalize=True).round(3).to_dict()},
        "review": {"review_rounds": q(m.review_rounds), "share_with_changes_requested": float((m.n_changes_requested > 0).mean()),
                   "days_to_merge": q(m.days_to_merge), "hours_to_first_response": q(m.hours_to_first_response)},
        "issue_age_days_at_pr": q(df.issue_age_days),
        "label_gfi_share": float(df.label_gfi.mean()),
        "merge_rate_gfi_vs_not": {"gfi": float(df[df.label_gfi == 1].merged.mean()), "not": float(df[df.label_gfi == 0].merged.mean())},
        "self_issue_share": float(df.self_issue.mean()),
    }
    cr = m[m.code_read == 1]
    tags = Counter(t for ts in cr.tags for t in ts)
    rep["code_read_merged"] = len(cr)
    rep["top_libraries"] = [(t[4:], n) for t, n in tags.most_common() if t.startswith("lib:")][:25]
    rep["top_languages"] = [(t[5:], n) for t, n in tags.most_common() if t.startswith("lang:")][:12]
    rep["area_share"] = {t[5:]: round(n / len(cr), 3) for t, n in tags.most_common() if t.startswith("area:")}
    rep["share_merged_with_any_library"] = float((cr.libs.str.len() > 0).mean())
    la = m.libs_added.dropna()
    rep["added_imports_sample"] = {"merged_prs_with_diff": len(la), "share_adding_any_import": float((la.str.len() > 0).mean())}
    per_repo = df[df.author_insider == 0].groupby("repo").merged.agg(["mean", "size"])
    per_repo = per_repo[per_repo["size"] >= 10]
    rep["outsider_merge_rate_across_repos"] = {"repos_with_10plus_outsider_prs": len(per_repo), **q(per_repo["mean"], (0.1, 0.25, 0.5, 0.75, 0.9))}

    (REPORTS / "s5_dataset.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")

    # figures: merge rate over time, and spread of outsider merge rates across repos
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    qtr = df.assign(q=df.pr_created.dt.tz_localize(None).dt.to_period("Q").astype(str)).groupby("q").merged.agg(["mean", "size"])
    ax[0].plot(qtr.index, qtr["mean"], marker="o")
    ax[0].set_title("Share of linked PRs merged, by quarter opened"); ax[0].tick_params(axis="x", rotation=60, labelsize=8)
    ax[0].set_ylim(0, 1)
    ax[1].hist(per_repo["mean"], bins=20, color="#4c6ef5")
    ax[1].set_title("Outsider merge rate per repo (repos with >= 10 outsider PRs)")
    plt.tight_layout()
    plt.savefig(FIGURES / "s5_dataset.png", dpi=130)
    plt.close()

    lines = [
        "# The dataset (step 5)",
        "",
        f"**{rep['pairs']:,} (issue, PR) pairs** from **{rep['repos']} repositories** ({rep['issues']:,} distinct issues): "
        f"{rep['merged']:,} merged and {rep['unmerged']:,} closed without merge. "
        f"{rep['outsider_share']:.0%} of the PRs are by outside contributors.",
        "",
        "| split | pairs | merge rate | outsider merge rate | first PR | last PR |", "|---|---|---|---|---|---|",
    ]
    for s in ("train", "val", "test"):
        b = rep["by_split"]
        lines.append(f"| {s} | {b['pairs'][s]} | {float(b['merge_rate'][s]):.3f} | {float(b['outsider_merge_rate'][s]):.3f} | "
                     f"{b['first'][s][:10]} | {b['last'][s][:10]} |")
    lines += ["", "**What was dropped and why** (counts of PRs):", ""]
    lines += [f"- {k.replace('_', ' ')}: {v:,}" for k, v in rep["dropped"].items()]
    lines += [
        "", "**What the merged fixes look like**", "",
        f"- lines changed (no lock/generated files): {rep['merged_fix_size']['lines_changed']}; files: {rep['merged_fix_size']['files']}",
        f"- effort classes: {rep['merged_fix_size']['effort_share']}",
        f"- review rounds: {rep['review']['review_rounds']}; share with 'changes requested': {rep['review']['share_with_changes_requested']:.1%}",
        f"- days from PR opened to merge: {rep['review']['days_to_merge']}",
        f"- hours to first human response on the PR: {rep['review']['hours_to_first_response']}",
        f"- issue age when the PR was opened (days): {rep['issue_age_days_at_pr']}",
        f"- top languages touched: {rep['top_languages']}",
        f"- top libraries in the touched code: {rep['top_libraries']}",
        f"- generic areas touched (share of fixes): {rep['area_share']}",
        f"- fixes whose touched code imports at least one external library: {rep['share_merged_with_any_library']:.1%} "
        f"(of {rep['code_read_merged']:,} merged fixes whose code was read)",
        f"- **imports in the added code** (diff sample of {rep['added_imports_sample']['merged_prs_with_diff']:,} merged PRs): only "
        f"{rep['added_imports_sample']['share_adding_any_import']:.1%} add any import, which is why the touched files' imports are the label",
        "",
        "**Labels and repositories**", "",
        f"- `good first issue`-style label on {rep['label_gfi_share']:.1%} of pairs; merge rate with it "
        f"{rep['merge_rate_gfi_vs_not']['gfi']:.3f} vs {rep['merge_rate_gfi_vs_not']['not']:.3f} without",
        f"- the PR author also opened the issue in {rep['self_issue_share']:.1%} of pairs",
        f"- outsider merge rate across repos: {rep['outsider_merge_rate_across_repos']} — from repos that merge almost every outside PR "
        "to repos that merge almost none (the 'welcoming vs unresponsive' spread the brief asks for)",
        "", "![dataset](figures/s5_dataset.png)", "",
        "**Known biases.** Only issues that received a linked PR are in the data (selection bias: the merge model answers "
        "'if a PR is submitted'). Only repos that use GitHub's linking are present. Repos were sampled among projects active in "
        "mid-2026 (survivorship). Inside each half-year window the newest PRs were sampled first. PRs still open at collection "
        "time are missing (right-censoring, mitigated by the 2026-07-31 cut-off).",
    ]
    (REPORTS / "s5_dataset.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
