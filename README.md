# PRISM: GitHub issues that fit *your* code

PRISM ranks open GitHub issues for a developer by

    score = fit × P(merge) × availability

* **fit**: how similar what the issue will *probably* need (languages, libraries, parts of the code base,
  predicted from the pull requests that fixed similar past issues) is to what shows up in the code of your own
  merged PRs (weighted cosine similarity; chosen on validation, see `reports/s13_matching.md`),
* **P(merge)**: if you submit a PR, how likely it is to be merged in that repository,
* **availability**: whether someone has already claimed the issue (or claimed it and went quiet).

It has a web page (enter a GitHub username, get a ranked list with a one-line reason per issue) and a Chrome
extension that shows the same score as a badge on GitHub issue pages and issue lists.

* How it works, every model, every result, likely viva questions: **[STUDY_GUIDE.md](STUDY_GUIDE.md)**
* Every design decision and why: **[DECISIONS.md](DECISIONS.md)**
* Per-step results: `reports/*.md` (numbers in `reports/*.json`, figures in `reports/figures/`)

---

## 1. Setup (once)

Requirements: Python 3.10+ (developed on 3.13, Windows), Google Chrome for the extension.

```bash
cd PRism
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Create a file `.env` in the project root with a GitHub personal access token (no scopes needed, it only reads
public data):

```
GITHUB_TOKEN=ghp_your_token_here
```

## 2. Run the app (uses the trained models in `models/`)

```bash
python -m uvicorn app.server:app --port 8000
```

Open <http://localhost:8000>, type a GitHub username (or a few skills such as `python, pytest, docs`) and press
**Find issues**. The first request for a user takes ~20–60 s (it reads their merged PRs and the open issues of
~8 repositories from the GitHub API); later requests are cached for 30 minutes.

## 3. Install the Chrome extension (after the app is running)

1. Open `chrome://extensions`, switch on **Developer mode** (top right).
2. **Load unpacked** → select the `extension/` folder of this project.
3. Click the PRISM icon in the toolbar (puzzle-piece menu → pin it), enter your GitHub username, keep the backend
   address `http://localhost:8000`, press **Save**, then **Test connection**.
4. Open any GitHub issue (e.g. an issue of a repository in `data/repos.csv`) or an issues list: a coloured
   `PRISM 64` badge appears next to the title; hover it to read the reason.

## 4. Re-build everything from scratch (data → models → evaluation)

Each step reads the previous step's output; all API responses are cached in `data/cache/`, so re-running a step
costs no API calls. Approximate times are for one token on a normal connection.

| step | command | what it does | time |
|---|---|---|---|
| 1 | `python pipeline/s1_select_repos.py` | pick 300 repositories | ~20 min |
| 2 | `python pipeline/s2_collect_linked_prs.py` | closed PRs linked to an issue (+ the issue) | ~1.5 h |
| 3 | `python pipeline/s3_collect_repo_history.py` | all PRs of each repo (for repo statistics) | ~1.5 h |
| 3b | `python pipeline/s3_collect_repo_history.py --rest` then `python pipeline/s3b_fill_history.py` | (alternative REST listing) + per-quarter sample of older history for busy repos | ~30 min |
| 4 | `python pipeline/s4_collect_code.py blobs` and `... patches` | imports of the code each fix touched / added | ~1 h |
| 5 | `python pipeline/s5_build_dataset.py` then `python pipeline/s5b_describe_dataset.py` | one clean table of (issue, PR) pairs → `data/pairs.pkl`, and its description `reports/s5_dataset.md` | ~10 min |
| 6 | `python pipeline/s6_repo_clusters.py` | repository types (clustering) | ~1 min |
| 7 | `python pipeline/s7_requirements.py` | hidden-requirements model | ~20 min |
| 8 | `python pipeline/s8_effort.py` | effort model | ~10 min |
| 9 | `python pipeline/s9_merge.py` | merge-likelihood model | ~10 min |
| 10 | `python pipeline/s10_optimizers.py` | optimizer / loss comparison (PyTorch) | ~5 min |
| 11 | `python pipeline/s11_claims.py` | claim-comment detector for availability | ~1 min |
| 12 | `python pipeline/s12_collect_dev_histories.py` | earlier work of sampled fixers | ~30 min |
| 13 | `python pipeline/s13_matching.py` | the matching tests (profiles vs fixers, ranking) | ~5 min |

Steps 2–4 can run at the same time (they use separate GitHub rate limits or are latency-bound).
Step 6 must run before 9 (the merge model tests repo clusters as a feature); 13 needs 7, 8, 9 and 12 and writes
`models/match_weights.joblib` (the fit formula the app uses), so **re-run 13 whenever 7 is retrained**.
`python pipeline/s12_collect_dev_histories.py --refresh` rebuilds the histories from the HTTP cache.

## Project layout

```
prism/        shared library code (used by the pipeline AND the backend, so features are identical)
pipeline/     numbered steps s1..s13 (data collection, dataset, models, evaluation)
app/          FastAPI backend (server.py) + the web page (static/)
extension/    Chrome extension (Manifest V3, plain JavaScript)
labels/       small hand-labelled data (claim comments)
models/       trained model bundles (*.joblib)
reports/      results of every step (.md summaries, .json numbers, figures/)
data/         downloaded and derived data (not in git)
```
