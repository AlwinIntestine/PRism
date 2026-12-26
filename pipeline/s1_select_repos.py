"""Step 1: choose the repositories to learn from.

How:
  1. Ask the GitHub repository search for active Python / JavaScript / TypeScript repos in four
     star bands (small to huge). Sampling across star bands gives us both welcoming and
     unresponsive projects instead of only famous, well-run ones.
  2. For every candidate, count how many closed PRs in our window are linked to an issue
     ("linked:issue" = GitHub's own closing-reference link, which is unambiguous).
  3. Keep repos with enough linked PRs, balanced across language and star band.

Output: data/repos.csv
"""
import sys
import time

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import DATA, PR_WINDOW_END, PR_WINDOW_START  # noqa: E402
from prism.github import GitHub  # noqa: E402

LANG_QUERY = {"Python": "python", "JavaScript": "javascript", "TypeScript": "typescript"}
STAR_BANDS = ["300..1000", "1000..4000", "4000..15000", "15000..400000"]
# Target number of repos per language (mostly Python and JavaScript-family, as the brief asks).
TARGET_PER_LANG = {"Python": 150, "JavaScript": 75, "TypeScript": 75}
MIN_LINKED = 25      # at least this many linked closed PRs in the window
MIN_MERGED = 10      # ...of which at least this many merged (so effort/requirement labels exist)
CONTENT_NAME = r"\.github\.io$|(?:^|-)docs?(?:$|-)|samples|examples|tutorial|dev-portal|handbook"
SKIP_WORDS = ["awesome", "tutorial", "course", "interview", "leetcode", "roadmap", "cheatsheet",
              "cheat-sheet", "book", "homework", "exercises", "list of", "collection of", "resources"]


def search_candidates(gh):
    rows = []
    for lang, q_lang in LANG_QUERY.items():
        for band in STAR_BANDS:
            q = f"language:{q_lang} stars:{band} pushed:>2026-07-01 archived:false fork:false mirror:false"
            for page in (1, 2):
                res = gh.rest("/search/repositories", params={"q": q, "sort": "updated", "order": "desc",
                                                              "per_page": 100, "page": page})
                time.sleep(2.2)  # repository search allows 30 requests per minute
                for it in (res or {}).get("items", []):
                    text = f"{it['full_name']} {it.get('description') or ''}".lower()
                    if any(w in text for w in SKIP_WORDS):
                        continue
                    rows.append({"repo": it["full_name"], "language": lang, "star_band": band,
                                 "stars": it["stargazers_count"], "created_at": it["created_at"],
                                 "description": (it.get("description") or "")[:200]})
            print(lang, band, "candidates so far:", len(rows), flush=True)
    df = pd.DataFrame(rows).drop_duplicates("repo")
    return df


def count_linked(gh, repos):
    """Count linked closed PRs (merged / unmerged) per repo, 10 repos per GraphQL query via aliases."""
    out = {}
    window = f"created:{PR_WINDOW_START}..{PR_WINDOW_END}"
    for i in range(0, len(repos), 10):
        chunk = repos[i:i + 10]
        parts = []
        for j, r in enumerate(chunk):
            parts.append(f'm{j}: search(query:"repo:{r} is:pr linked:issue is:merged {window}", type:ISSUE, first:0){{issueCount}}')
            parts.append(f'u{j}: search(query:"repo:{r} is:pr linked:issue is:closed is:unmerged {window}", type:ISSUE, first:0){{issueCount}}')
        data = gh.graphql("query{ " + " ".join(parts) + " }")
        for j, r in enumerate(chunk):
            out[r] = (data[f"m{j}"]["issueCount"], data[f"u{j}"]["issueCount"])
        if i % 100 == 0:
            print("counted", i + len(chunk), "/", len(repos), flush=True)
    return out


def main():
    cand_file = DATA / "repo_candidates.csv"
    if cand_file.exists():   # searching + counting is slow (~20 min); reuse the saved result
        cand = pd.read_csv(cand_file)
    else:
        gh = GitHub()
        cand = search_candidates(gh)
        print("unique candidates:", len(cand))
        counts = count_linked(gh, cand["repo"].tolist())
        cand["linked_merged"] = cand["repo"].map(lambda r: counts[r][0])
        cand["linked_unmerged"] = cand["repo"].map(lambda r: counts[r][1])
        cand["linked_total"] = cand["linked_merged"] + cand["linked_unmerged"]
        cand.to_csv(cand_file, index=False)

    ok = cand[(cand.linked_total >= MIN_LINKED) & (cand.linked_merged >= MIN_MERGED)].copy()
    # Content-only repos (docs sites, sample collections, *.github.io pages) are not code projects
    # a contributor would be matched to; drop them by name.
    content = ok.repo.str.split("/").str[1].str.lower().str.contains(CONTENT_NAME)
    print("dropping content-only repos:", ok[content].repo.tolist())
    ok = ok[~content]
    print("candidates passing the linked-PR threshold:", len(ok))
    # Balanced pick: for each language take an equal share from each star band (round-robin).
    # Inside a band we pick at RANDOM (seeded). An earlier version picked the repos with the most
    # linked PRs, which over-represented busy, well-run projects and under-represented the
    # unresponsive ones the brief asks us to include.
    chosen = []
    for lang, target in TARGET_PER_LANG.items():
        sub = ok[ok.language == lang]
        per_band = {b: sub[sub.star_band == b].sample(frac=1, random_state=42)["repo"].tolist()
                    for b in STAR_BANDS}
        picked = []
        while len(picked) < target and any(per_band.values()):
            for b in STAR_BANDS:
                if per_band[b] and len(picked) < target:
                    picked.append(per_band[b].pop(0))
        chosen += picked
    sel = ok[ok.repo.isin(chosen)].sort_values(["language", "star_band", "repo"])
    sel.to_csv(DATA / "repos.csv", index=False)
    print("selected repos:", len(sel))
    print(sel.groupby(["language", "star_band"]).size())
    print("linked PRs in selected repos: merged", sel.linked_merged.sum(), "unmerged", sel.linked_unmerged.sum())


if __name__ == "__main__":
    main()
