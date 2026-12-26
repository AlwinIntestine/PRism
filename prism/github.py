"""Small GitHub API client used by every collection script and by the backend.

Why a hand-written client instead of a library (PyGithub etc.)?
  - we only need two calls: GraphQL POST and REST GET
  - we want a disk cache so collection can be stopped and resumed for free
  - we want to wait (not crash) when a rate limit is hit
"""
import hashlib
import json
import os
import pathlib
import threading
import time

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache"
GRAPHQL_URL = "https://api.github.com/graphql"
REST_URL = "https://api.github.com"


def load_token():
    """Read GITHUB_TOKEN from the environment, or from the .env file in the project root."""
    token = os.environ.get("GITHUB_TOKEN")
    env_file = ROOT / ".env"
    if not token and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GITHUB_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
    return token


class GitHubError(Exception):
    pass


class GitHub:
    def __init__(self, token=None, use_cache=True, verbose=True):
        self.token = token or load_token()
        self.use_cache = use_cache
        self.verbose = verbose
        self.session = requests.Session()
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "prism-student-project"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self.session.headers.update(headers)
        self.lock = threading.Lock()  # one request at a time keeps us far from abuse limits
        self.points_used = 0

    # ---------------- cache helpers ----------------
    def _cache_path(self, kind, key_text):
        h = hashlib.sha1(key_text.encode("utf-8")).hexdigest()
        return CACHE_DIR / kind / h[:2] / f"{h}.json"

    def _cache_get(self, kind, key_text):
        p = self._cache_path(kind, key_text)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def _cache_put(self, kind, key_text, value):
        p = self._cache_path(kind, key_text)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(value), encoding="utf-8")
        tmp.replace(p)

    def _log(self, msg):
        if self.verbose:
            print(f"[github] {msg}", flush=True)

    # ---------------- low level request with waiting/retries ----------------
    def _request(self, method, url, **kw):
        delay = 5
        for attempt in range(8):
            try:
                with self.lock:
                    r = self.session.request(method, url, timeout=90, **kw)
            except requests.RequestException as e:
                self._log(f"network error {e!r}; retry in {delay}s")
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            # primary rate limit: wait for the reset time
            remaining = r.headers.get("x-ratelimit-remaining")
            if r.status_code in (403, 429) or (remaining is not None and remaining == "0" and r.status_code != 200):
                retry_after = r.headers.get("retry-after")
                reset = r.headers.get("x-ratelimit-reset")
                if retry_after:
                    wait = int(retry_after) + 1
                elif remaining == "0" and reset:
                    wait = max(5, int(reset) - int(time.time()) + 5)
                else:
                    wait = 60  # secondary rate limit without a hint
                if r.status_code == 403 and "rate limit" not in r.text.lower() and not retry_after and remaining != "0":
                    return r  # a genuine permission error, let the caller see it
                self._log(f"rate limited ({r.status_code}); sleeping {wait}s")
                time.sleep(min(wait, 3700))
                continue
            if r.status_code in (500, 502, 503, 504):
                if attempt >= 3:
                    raise GitHubError(f"server error {r.status_code} repeated for {url}")
                self._log(f"server error {r.status_code}; retry in {delay}s")
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            # be gentle: if we are close to the limit, pause until it resets
            # (search has a limit of only 30/minute, so the threshold scales with the limit)
            limit = int(r.headers.get("x-ratelimit-limit", 5000))
            low = 30 if limit >= 1000 else 1
            if remaining is not None and int(remaining) < low:
                reset = int(r.headers.get("x-ratelimit-reset", time.time() + 60))
                wait = max(5, reset - int(time.time()) + 5)
                self._log(f"only {remaining} requests left; sleeping {wait}s until reset")
                time.sleep(min(wait, 3700))
            return r
        raise GitHubError(f"giving up on {url} after retries")

    # ---------------- public API ----------------
    def graphql(self, query, variables=None, use_cache=None):
        """Run a GraphQL query and return its `data` dict.

        Partial errors (e.g. one missing object among many) are returned in data['_errors']
        instead of raising, because collection should keep going on messy data.
        """
        variables = variables or {}
        use_cache = self.use_cache if use_cache is None else use_cache
        key = query + json.dumps(variables, sort_keys=True)
        if use_cache:
            hit = self._cache_get("gql", key)
            if hit is not None:
                return hit
        for attempt in range(4):
            r = self._request("POST", GRAPHQL_URL, json={"query": query, "variables": variables})
            try:
                payload = r.json()
            except ValueError:
                raise GitHubError(f"GraphQL non-JSON response {r.status_code}: {r.text[:200]}")
            if r.status_code != 200:
                raise GitHubError(f"GraphQL HTTP {r.status_code}: {str(payload)[:300]}")
            errors = payload.get("errors")
            data = payload.get("data")
            if errors:
                types = {e.get("type") for e in errors}
                msgs = " | ".join(e.get("message", "") for e in errors)[:300]
                if "RATE_LIMITED" in types:
                    self._log("GraphQL RATE_LIMITED; sleeping 60s")
                    time.sleep(60)
                    continue
                if data is None or "timeout" in msgs.lower() or "something went wrong" in msgs.lower():
                    if attempt < 3 and ("timeout" in msgs.lower() or "something went wrong" in msgs.lower()):
                        time.sleep(5 * (attempt + 1))
                        continue
                    raise GitHubError(f"GraphQL error: {msgs}")
                data = dict(data)
                data["_errors"] = errors
            self.points_used += 1
            if use_cache:
                self._cache_put("gql", key, data)
            return data
        raise GitHubError("GraphQL: too many retries")

    def rest(self, path, params=None, use_cache=None, accept=None):
        """GET a REST endpoint (path like '/repos/o/r/pulls'). Returns parsed JSON (or text for diffs)."""
        use_cache = self.use_cache if use_cache is None else use_cache
        url = path if path.startswith("http") else REST_URL + path
        key = url + json.dumps(params or {}, sort_keys=True) + str(accept)
        if use_cache:
            hit = self._cache_get("rest", key)
            if hit is not None:
                return hit
        headers = {"Accept": accept} if accept else {}
        r = self._request("GET", url, params=params, headers=headers)
        if r.status_code == 404:
            value = None
        elif r.status_code >= 400:
            raise GitHubError(f"REST {r.status_code} for {url}: {r.text[:200]}")
        else:
            value = r.json() if "json" in r.headers.get("content-type", "") else r.text
        if use_cache:
            self._cache_put("rest", key, value)
        return value

    def rate_limits(self):
        return self.rest("/rate_limit", use_cache=False)["resources"]
