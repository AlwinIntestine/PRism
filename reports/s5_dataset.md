# The dataset (step 5)

**11,868 (issue, PR) pairs** from **277 repositories** (11,300 distinct issues): 7,530 merged and 4,338 closed without merge. 64% of the PRs are by outside contributors.

| split | pairs | merge rate | outsider merge rate | first PR | last PR |
|---|---|---|---|---|---|
| train | 6768 | 0.683 | 0.598 | 2023-01-01 | 2025-06-30 |
| val | 1769 | 0.622 | 0.508 | 2025-07-02 | 2025-12-31 |
| test | 3331 | 0.543 | 0.430 | 2026-01-01 | 2026-07-30 |

**What was dropped and why** (counts of PRs):

- issue opened after pr: 294
- bot author: 560
- pr after dataset end (right-censoring): 3,404
- unmerged superseded by same authors merged pr: 148
- links more than one issue: 981
- issue in other repo: 315
- repo not collected yet: 1
- issue already seen in earlier split: 65

**What the merged fixes look like**

- lines changed (no lock/generated files): {'p25': 12.0, 'p50': 48.0, 'p75': 174.0, 'p90': 558.1}; files: {'p25': 1.0, 'p50': 3.0, 'p75': 6.0, 'p90': 13.0}
- effort classes: {'small': 0.41, 'medium': 0.362, 'large': 0.227}
- review rounds: {'p25': 0.0, 'p50': 1.0, 'p75': 1.0, 'p90': 2.0}; share with 'changes requested': 8.3%
- days from PR opened to merge: {'p25': 0.08, 'p50': 1.01, 'p75': 7.02, 'p90': 26.99}
- hours to first human response on the PR: {'p25': 0.26, 'p50': 4.21, 'p75': 39.51, 'p90': 184.35}
- issue age when the PR was opened (days): {'p25': 0.43, 'p50': 5.43, 'p75': 52.1, 'p90': 350.11}
- top languages touched: [('python', 3039), ('typescript', 1715), ('markdown', 1693), ('javascript', 1596), ('json', 1026), ('yaml', 731), ('rst', 354), ('toml', 294), ('vue', 264), ('css', 232), ('html', 219), ('text', 176)]
- top libraries in the touched code: [('pytest', 1078), ('node', 825), ('unittest', 711), ('numpy', 652), ('react', 525), ('urllib', 433), ('subprocess', 419), ('asyncio', 415), ('threading', 404), ('pydantic', 373), ('importlib', 318), ('torch', 297), ('pandas', 282), ('vitest', 254), ('argparse', 244), ('requests', 236), ('lodash', 202), ('pyyaml-or-yaml', 171), ('vue', 164), ('pickle', 156), ('httpx', 142), ('socket', 141), ('fastapi', 140), ('shlex', 138), ('chai', 136)]
- generic areas touched (share of fixes): {'source': 0.761, 'tests': 0.44, 'docs': 0.296, 'frontend': 0.19, 'config': 0.114, 'build': 0.098, 'ci': 0.056}
- fixes whose touched code imports at least one external library: 68.6% (of 7,530 merged fixes whose code was read)
- **imports in the added code** (diff sample of 1,923 merged PRs): only 29.4% add any import, which is why the touched files' imports are the label

**Labels and repositories**

- `good first issue`-style label on 6.9% of pairs; merge rate with it 0.491 vs 0.645 without
- the PR author also opened the issue in 31.4% of pairs
- outsider merge rate across repos: {'repos_with_10plus_outsider_prs': 215, 'p10': 0.3, 'p25': 0.41, 'p50': 0.52, 'p75': 0.68, 'p90': 0.86} — from repos that merge almost every outside PR to repos that merge almost none (the 'welcoming vs unresponsive' spread the brief asks for)

![dataset](figures/s5_dataset.png)

**Known biases.** Only issues that received a linked PR are in the data (selection bias: the merge model answers 'if a PR is submitted'). Only repos that use GitHub's linking are present. Repos were sampled among projects active in mid-2026 (survivorship). Inside each half-year window the newest PRs were sampled first. PRs still open at collection time are missing (right-censoring, mitigated by the 2026-07-31 cut-off).