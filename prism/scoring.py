"""The PRISM engine used by the backend: profile + open issues -> ranked list with reasons.

    score = fit x P(merge) x availability
      fit          prism/fit.py: similarity between the predicted requirements and the developer's profile
                   (weighted cosine with triplet-learned tag weights, chosen on validation in step 13 and
                   read from models/match_weights.joblib), with a mild penalty when the fix looks bigger
                   than their usual PRs
      P(merge)     merge model (models/merge.joblib), trained on outside contributors' PRs
      availability 1.0 free / 0.6 claimed but quiet for 30+ days / 0.15 claimed (prism/labels.py)

Everything an issue needs is computed exactly as in training: add_engineered() for the features,
repo statistics with stats_asof(now), requirement priors with add_prior_columns(t = now).
"""
import json
import re
import time
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from .config import DATA, MODELS, RAW
from .features import add_engineered
from .fit import fit_score, tag_weights
from .github import GitHub
from .labels import AVAILABILITY_FACTOR, availability
from .live import (availability_input, fetch_issue, fetch_open_issues, fetch_repo_history, fetch_user_prs,
                   fetch_user_repos, issue_to_row, ISSUE_FIELDS)
from .profile import (MIN_PRS_FOR_PROFILE, knn_expand, profile_from_prs, profile_from_skills,
                      profile_vector, strength)
from .repo_stats import INSIDER, load_history, load_responses, stats_asof

PROFILE_TTL = 30 * 60
ISSUE_TTL = 10 * 60
REPO_TTL = 6 * 3600
N_CANDIDATE_REPOS = 8
ISSUES_PER_REPO = 25
MAX_PER_REPO = 3
GENERIC_MODULE_NAMES = {"utils", "util", "common", "helpers", "lib", "core", "src", "config", "constants", "types",
                        "models", "app", "main", "base", "tests", "test", "shared", "api"}
SKIP_LABELS = re.compile(r"wontfix|won't fix|duplicate|invalid|not planned|spam", re.I)
GITHUB_LANG_TAG = {"Python": "lang:python", "JavaScript": "lang:javascript", "TypeScript": "lang:typescript",
                   "HTML": "lang:html", "CSS": "lang:css", "SCSS": "lang:css", "Shell": "lang:shell", "Vue": "lang:vue",
                   "Jupyter Notebook": "lang:jupyter", "Go": "lang:go", "Rust": "lang:rust", "Java": "lang:java",
                   "C": "lang:c-cpp", "C++": "lang:c-cpp", "Dockerfile": "lang:docker", "Svelte": "lang:svelte"}
REPO_LANG_FOR_TAG = {"lang:python": ["Python"], "lang:javascript": ["JavaScript", "TypeScript"],
                     "lang:typescript": ["TypeScript", "JavaScript"]}
EFFORT_ORDER = ["small", "medium", "large"]


def _human_hours(h):
    if h is None or not np.isfinite(h):
        return None
    if h < 1:
        return "< 1 h"
    if h < 36:
        return f"~{int(round(h))} h"
    return f"~{int(round(h / 24))} days"


class TTLCache(dict):
    def get_fresh(self, key, ttl):
        hit = self.get(key)
        return hit[1] if hit and time.time() - hit[0] < ttl else None

    def put(self, key, value):
        self[key] = (time.time(), value)
        return value


class Engine:
    def __init__(self):
        self.gh = GitHub(use_cache=False, verbose=False)
        self.cache = TTLCache()
        self.loaded = False
        self.repos = {}
        try:
            self._load()
            self.loaded = True
        except FileNotFoundError as e:
            print("PRISM: models or data missing -> run the pipeline first:", e)

    # ------------------------------------------------------------------ loading
    def _load(self):
        self.req = joblib.load(MODELS / "requirements.joblib")
        self.eff = joblib.load(MODELS / "effort.joblib")
        self.merge = joblib.load(MODELS / "merge.joblib")
        self.clusters = joblib.load(MODELS / "repo_clusters.joblib") if (MODELS / "repo_clusters.joblib").exists() else None
        try:
            from .claims import load_claim_detector
            self.claim_detector = load_claim_detector()
        except Exception:
            self.claim_detector = None
        self.vocab = list(self.req["vocab"])
        self.w = tag_weights(self.vocab)
        # fit formula, tag weights and cold-start setting chosen on validation by pipeline/s13_matching.py
        self.measure, self.use_knn = "coverage", True
        mw_path = MODELS / "match_weights.joblib"
        if mw_path.exists():
            mw = joblib.load(mw_path)
            if list(mw["vocab"]) == self.vocab and "measure" in mw:
                self.w = np.asarray(mw["w"], dtype=float)
                self.measure = mw["measure"]
                self.use_knn = bool(mw.get("use_knn_expansion", True))
            else:
                print("PRISM warning: models/match_weights.joblib is outdated (re-run pipeline/s13_matching.py); "
                      "using hand-set coverage weights")
        pairs = pd.read_pickle(DATA / "pairs.pkl")
        fixes = pairs[pairs.merged == 1].copy()
        self.fixes = add_engineered(fixes)[["repo", "merged_at", "tags", "code_read", "dirs", "text"]]
        repos = pd.read_csv(DATA / "repos.csv")
        self.repos = dict(zip(repos.repo, repos.language))
        # GitHub URLs are case-insensitive: map any spelling to the dataset's own spelling
        self.canonical = {r.lower(): r for r in self.repos}
        # what each repo's past fixes involved: used to pick repos that suit a developer
        tag_index = {t: j for j, t in enumerate(self.vocab)}
        self.repo_tag_share = {}
        for repo, g in self.fixes.groupby("repo"):
            v = np.zeros(len(self.vocab))
            for tags in g.tags:
                for t in tags:
                    if t in tag_index:
                        v[tag_index[t]] += 1
            self.repo_tag_share[repo] = v / max(1, len(g))
        # developer profiles of training-period fixers: neighbours for the k-NN cold start
        self.neighbours = []
        for f in (RAW / "dev_histories" / "train").glob("*.json") if (RAW / "dev_histories" / "train").exists() else []:
            try:
                prs = pd.read_json(f, typ="series")["prs"]
                for pr in prs:
                    pr["file_imports"] = {k: set(v) for k, v in pr.get("file_imports", {}).items()}
                p = profile_from_prs(prs)
                if p["n_prs"] >= MIN_PRS_FOR_PROFILE:
                    self.neighbours.append(p)
            except Exception:
                continue

    # ------------------------------------------------------------------ repo context
    def repo_context(self, repo, now):
        hit = self.cache.get_fresh(("repo", repo), REPO_TTL)
        if hit:
            return hit
        if repo in self.repos:          # in our dataset: history from disk, same sources as training
            hist, _ = load_history(repo)
            resp = load_responses(repo)
            lang = self.repos[repo]
        else:                           # any other repo (extension): its last year of PRs (max 400), live
            hist, lang = fetch_repo_history(self.gh, repo)
            resp = None
        # the stored history ends at collection time: evaluate the statistics there, not at a later "now"
        stats_t = min(now, hist.created.max() + pd.Timedelta(seconds=1)) if repo in self.repos and len(hist) else now
        stats = stats_asof(hist, stats_t, resp=resp)
        name = None
        if self.clusters is not None:
            from .clustering import assign_repo_cluster
            ids, names = assign_repo_cluster(self.clusters, pd.DataFrame([stats]))
            name = names[0] if int(ids[0]) >= 0 else None
        ctx = {"hist": hist, "resp": resp, "lang": lang, "stats": stats, "cluster": name, "stats_t": stats_t}
        return self.cache.put(("repo", repo), ctx)

    # ------------------------------------------------------------------ developer profile
    def profile(self, username, skills=()):
        key = ("profile", (username or "").lower(), tuple(sorted(s.strip().lower() for s in skills)))
        hit = self.cache.get_fresh(key, PROFILE_TTL)
        if hit:
            return hit
        prof, prs = None, []
        if username:
            prs = fetch_user_prs(self.gh, username, n=30, use_cache=False)
            prof = profile_from_prs(prs)
            prof["source"] = "your merged PRs"
            if prof["n_prs"] < MIN_PRS_FOR_PROFILE:
                # little PR history: add the languages of their own repositories as weak evidence
                info = fetch_user_repos(self.gh, username)
                if info:
                    langs = sorted(info["languages"].items(), key=lambda kv: -kv[1])[:4]
                    st = dict(prof["strength"])
                    for name, _ in langs:
                        tag = GITHUB_LANG_TAG.get(name)
                        if tag:
                            st[tag] = max(st.get(tag, 0.0), strength(1))
                    prof["strength"] = st
                    prof["source"] = "your merged PRs + languages of your repositories"
        if skills:
            manual = profile_from_skills(skills)
            if self.neighbours and self.use_knn:
                manual = knn_expand(manual, self.neighbours, self.vocab)   # k-NN cold start (if it helped on validation)
            if prof is None:
                prof = manual
                prof["source"] = "the skills you typed" + (" (expanded with similar developers)" if self.use_knn else "")
            else:   # combine evidence: keep the stronger of the two for every tag
                st = dict(prof["strength"])
                for t, s in manual["strength"].items():
                    st[t] = max(st.get(t, 0.0), s)
                prof["strength"] = st
                prof["source"] += " + the skills you typed"
        if prof is None:
            prof = profile_from_skills([])
        prof["login"] = username
        prof["vector"] = profile_vector(prof, self.vocab)
        return self.cache.put(key, prof)

    # ------------------------------------------------------------------ candidate repositories
    def candidate_repos(self, prof, now, k=N_CANDIDATE_REPOS):
        st = prof["strength"]
        langs = set()
        for tag, repo_langs in REPO_LANG_FOR_TAG.items():
            if st.get(tag, 0) >= 0.3:
                langs.update(repo_langs)
        pool = [r for r, lang in self.repos.items() if (not langs or lang in langs) and r in self.repo_tag_share]
        v = prof["vector"]
        scored = []
        for r in pool:
            share = self.repo_tag_share[r]
            sim = float(share @ (v * self.w)) / (np.linalg.norm(share) * np.linalg.norm(v * self.w) + 1e-9)
            scored.append((sim, r))
        scored.sort(reverse=True)
        top = [r for _, r in scored[: 3 * k]]
        # among the most similar repos prefer the ones that treat outside contributors well right now
        friendly = []
        for r in top:
            s = self.repo_context(r, now)["stats"]
            rate = s.get("repo_outsider_merge_rate")
            rate = 0.5 if rate is None or not np.isfinite(rate) else rate
            active = s.get("repo_n_prs_year", 0) >= 10
            friendly.append(((0.5 + rate) * (1.0 if active else 0.3), r))
        friendly.sort(reverse=True)
        chosen = [r for _, r in friendly[:k]]
        own = [r for r in prof.get("repos", {}) if r in self.repos and r not in chosen]
        return own[:2] + chosen[: k - min(2, len(own))]

    # ------------------------------------------------------------------ scoring
    def _cluster_columns(self, df):
        """Same one-hot repo-cluster columns as pipeline/s9_merge.py (only if the merge model uses them)."""
        from .clustering import assign_repo_cluster
        ids, _ = assign_repo_cluster(self.clusters, df)
        for c in range(len(self.clusters["centers"])):
            df[f"cluster_{c}"] = (ids == c).astype(int)
        df["cluster_unknown"] = (ids == -1).astype(int)
        return df

    def score_raw_issues(self, issues, prof, username, now=None):
        now = pd.Timestamp(now or pd.Timestamp.utcnow())
        if now.tzinfo is None:
            now = now.tz_localize("UTC")
        keep = []
        for iss in issues:
            iss["repo"] = self.canonical.get(iss["repo"].lower(), iss["repo"])
            labels = [lab["name"] for lab in iss["labels"]["nodes"]]
            author = ((iss.get("author") or {}).get("login") or "").lower()
            if any(SKIP_LABELS.search(x) for x in labels) or author.endswith("[bot]") or "renovate" in author:
                continue
            keep.append(iss)
        if not keep:
            return []
        rows, ctxs = [], []
        for iss in keep:
            ctx = self.repo_context(iss["repo"], now)
            row = issue_to_row(iss, ctx["lang"] or iss.get("_repo_language"), ctx["hist"], username or None, now,
                               resp=ctx["resp"], stats_t=ctx["stats_t"])
            row["pr_created"] = now          # the prediction time t is "now"
            rows.append(row)
            ctxs.append(ctx)
        df = add_engineered(pd.DataFrame(rows))
        from .requirements import add_prior_columns
        df = add_prior_columns(df, self.fixes, self.vocab, fallback=self.req.get("global_freq"))
        R = self.req["pipe"].predict_proba(df)
        R = np.asarray(R)
        E_raw = self.eff["pipe"].predict_proba(df)
        order = [list(self.eff["classes"]).index(c) for c in EFFORT_ORDER]
        E = E_raw[:, order]
        if self.merge.get("uses_cluster"):
            df = self._cluster_columns(df)
        P = self.merge["pipe"].predict_proba(df)[:, 1]
        has_profile = bool(username) or prof.get("source", "").startswith("the skills") or bool(prof["strength"])
        out = []
        for i, iss in enumerate(keep):
            av_in = availability_input(iss)
            maint = {c["author"].lower() for c in av_in["comments"] if c.get("author") and c.get("assoc") in INSIDER}
            state, why, details = availability(av_in, now, claim_detector=self.claim_detector, maintainers=maint)
            factor = AVAILABILITY_FACTOR[state]
            if iss.get("state") not in (None, "OPEN"):     # e.g. the extension on a closed issue's page
                state, why, factor = "closed", "issue is closed", 0.0
            elif username and (details.get("by") or "").lower() == username.lower():
                state, why, factor = "yours", "claimed by you", 1.0
            if has_profile:
                fit, cov, sm = fit_score(R[i], prof["vector"], self.w, E[i], prof.get("size_level", 0), self.measure)
            else:
                fit, cov, sm = 1.0, 1.0, 1.0
            score = fit * P[i] * factor
            out.append(self._result(iss, rows[i], ctxs[i], R[i], E[i], P[i], fit, cov, sm, state, why, factor,
                                    score, prof, has_profile))
        out.sort(key=lambda r: -r["score"])
        return out

    def _result(self, iss, row, ctx, r, e, p, fit, cov, sm, state, why, factor, score, prof, has_profile):
        top = np.argsort(-r)
        reqs = [(self.vocab[j], round(float(r[j]), 2), bool(prof["vector"][j] >= 0.3)) for j in top[:8] if r[j] >= 0.1]
        # generic module names (a local 'utils' package in many repos) say nothing to a reader: not shown as "needs"
        libs = [self.vocab[j].split(":", 1)[1] for j in top if self.vocab[j].startswith("lib:") and r[j] >= 0.25
                and self.vocab[j].split(":", 1)[1] not in GENERIC_MODULE_NAMES][:2]
        if not libs:
            libs = [self.vocab[j].split(":", 1)[1] for j in top if self.vocab[j].startswith("lang:")][:1]
        effort = EFFORT_ORDER[int(np.argmax(e))]
        stats = ctx["stats"]
        resp = _human_hours(stats.get("repo_median_hours_first_response"))
        if resp is None and np.isfinite(stats.get("repo_median_days_to_merge") or np.nan):
            resp_text = f"repo merges PRs in {_human_hours(24 * stats['repo_median_days_to_merge'])}"
        else:
            resp_text = f"repo responds to PRs in {resp}" if resp else None
        parts = [f"{round(100 * fit)}% fit" if has_profile else "set your username for a fit score",
                 f"{effort} fix", ("needs " + " + ".join(libs)) if libs else None,
                 f"{round(100 * p)}% merge chance", resp_text,
                 {"free": "unclaimed", "yours": "claimed by you"}.get(state, why)]
        try:
            from .requirements import predict_dirs
            # same text form and k as validated in pipeline/s7_requirements.py
            text = row.get("text") or add_engineered(pd.DataFrame([row]))["text"].iloc[0]
            dirs = predict_dirs(self.req["dir_vectorizer"], iss["repo"], text, self.fixes, row["pr_created"],
                                k=int(self.req.get("dir_k", 3)))[:3] if "dir_vectorizer" in self.req else []
        except Exception:
            dirs = []
        return {
            "repo": iss["repo"], "number": iss["number"], "title": iss.get("title"), "url": iss.get("url"),
            "score": round(float(score), 4), "fit": round(float(fit), 3), "coverage": round(float(cov), 3),
            "size_match": round(float(sm), 3), "p_merge": round(float(p), 3),
            "effort": {"label": effort, "probs": {c: round(float(x), 2) for c, x in zip(EFFORT_ORDER, e)}},
            "availability": {"state": state, "reason": why, "factor": factor},
            "requirements": reqs, "likely_dirs": dirs, "repo_type": ctx.get("cluster"),
            "repo_response": resp_text, "labels": row["labels"], "has_profile": bool(has_profile),
            "reason": " · ".join(x for x in parts if x),
        }

    # ------------------------------------------------------------------ public entry points
    def profile_summary(self, prof):
        top = sorted(prof["strength"].items(), key=lambda kv: -kv[1])
        top = [(t, round(s, 2)) for t, s in top if t in self.vocab or t.startswith("lang:")][:14]
        lines = prof.get("median_lines")
        size = ["small", "medium", "large"][prof.get("size_level", 0)]
        return {"login": prof.get("login"), "n_prs": prof.get("n_prs", 0), "top_tags": top,
                "source_text": f"from {prof.get('source')} ({prof.get('n_prs', 0)} merged PRs read)",
                "size_text": (f"Typical merged PR: {int(lines)} lines changed (your comfort zone: {size} fixes)"
                              if lines is not None else "")}

    def recommend(self, username, skills, limit=20):
        if not self.loaded:
            raise RuntimeError("models are not loaded; run the pipeline first")
        now = pd.Timestamp.utcnow()
        prof = self.profile(username, skills)
        repos = self.candidate_repos(prof, now)
        # open issues of the candidate repos (cached for 10 minutes per repo)
        missing = [r for r in repos if self.cache.get_fresh(("open", r), ISSUE_TTL) is None]
        if missing:
            by_repo = {r: [] for r in missing}
            for iss in fetch_open_issues(self.gh, missing, per_repo=ISSUES_PER_REPO):
                by_repo.setdefault(iss["repo"], []).append(iss)
            for r, lst in by_repo.items():
                self.cache.put(("open", r), lst)
        issues = [iss for r in repos for iss in (self.cache.get_fresh(("open", r), ISSUE_TTL) or [])]
        results = self.score_raw_issues(issues, prof, username, now)
        n_scored = len(results)
        # simple diversity rule for the page: at most 3 issues per repo in the list (order kept)
        per_repo, shown = Counter(), []
        for r in results:
            if per_repo[r["repo"]] < MAX_PER_REPO:
                shown.append(r)
                per_repo[r["repo"]] += 1
        results = shown
        return {"profile": self.profile_summary(prof),
                "needs_skills": bool(username) and prof.get("n_prs", 0) < MIN_PRS_FOR_PROFILE and not skills,
                "repos_considered": repos, "n_scored": n_scored, "results": results[:limit]}

    def score_one(self, repo, number, username):
        key = ("issue", repo.lower(), int(number))
        iss = self.cache.get_fresh(key, ISSUE_TTL) or self.cache.put(key, fetch_issue(self.gh, repo, number))
        if not iss:
            raise LookupError(f"issue {repo}#{number} not found")
        prof = self.profile(username, ()) if username else profile_from_skills([]) | {"vector": np.zeros(len(self.vocab))}
        res = self.score_raw_issues([iss], prof, username)
        if not res:
            raise LookupError("issue skipped (bot issue or closed as duplicate/invalid)")
        return res[0]

    def score_many(self, issues, username):
        prof = self.profile(username, ()) if username else profile_from_skills([]) | {"vector": np.zeros(len(self.vocab))}
        raw = []
        todo = []
        for repo, number in issues:
            hit = self.cache.get_fresh(("issue", repo.lower(), int(number)), ISSUE_TTL)
            (raw.append(hit) if hit else todo.append((repo, number)))
        # fetch the missing ones 10 per request with aliases
        for i in range(0, len(todo), 10):
            chunk = todo[i:i + 10]
            parts = []
            for j, (repo, number) in enumerate(chunk):
                owner, name = repo.split("/")
                parts.append(f'i{j}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{ primaryLanguage {{ name }} '
                             f'issue(number: {int(number)}) {{ {ISSUE_FIELDS} }} }}')
            try:
                data = self.gh.graphql("query { " + " ".join(parts) + " }", use_cache=False)
            except Exception:
                continue
            for j, (repo, number) in enumerate(chunk):
                r = data.get(f"i{j}") or {}
                iss = r.get("issue")
                if iss:
                    iss["repo"] = repo
                    iss["_repo_language"] = (r.get("primaryLanguage") or {}).get("name")
                    raw.append(self.cache.put(("issue", repo.lower(), int(number)), iss))
        return self.score_raw_issues([x for x in raw if x], prof, username)
