"""Step 4: read the code that merged fixes touched, to find which libraries were involved.

Two sources, run as two separate processes because they use separate rate-limit budgets:

  python pipeline/s4_collect_code.py blobs     # GraphQL: full text of touched code files at the merge
                                               # commit -> imports of those files ("libraries involved")
  python pipeline/s4_collect_code.py patches   # REST: the diff of each PR -> imports on added lines
                                               # ("libraries imported in the added code")

We store only the extracted import names (not the code), so the output stays small.
Raw responses are in the HTTP cache, so changing the parsing rules later costs no API calls.

Output: data/raw/code_blobs/<repo>.jsonl and data/raw/code_patches/<repo>.jsonl
"""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from prism.config import RAW  # noqa: E402
from prism.extract import added_imports_from_patch, choose_code_files, file_language, imports_from_code  # noqa: E402
from prism.github import GitHub, GitHubError  # noqa: E402

LINKED = RAW / "linked_prs"
_local = threading.local()


def client():
    if not hasattr(_local, "gh"):
        _local.gh = GitHub(verbose=True)
    return _local.gh


def merged_prs(repo_file):
    prs = []
    for line in open(repo_file, encoding="utf-8"):
        pr = json.loads(line)
        if pr.get("merged"):
            prs.append(pr)
    return prs


def gql_str(s):
    return json.dumps(s)  # JSON string escaping is valid GraphQL string escaping


def blobs_for_repo(repo_file):
    repo = repo_file.stem.replace("__", "/", 1)
    out = RAW / "code_blobs" / repo_file.name
    if out.exists():
        return repo, "skip"
    owner, name = repo.split("/")
    wanted = []  # (pr_number, path, expression)
    for pr in merged_prs(repo_file):
        oid = (pr.get("mergeCommit") or {}).get("oid") or pr.get("headRefOid")
        if not oid:
            continue
        for path in choose_code_files(pr["files"]["nodes"]):
            wanted.append((pr["number"], path, f"{oid}:{path}"))
    rows = []
    for i in range(0, len(wanted), 25):
        chunk = wanted[i:i + 25]
        fields = " ".join(f"f{j}: object(expression: {gql_str(e)}) {{ ... on Blob {{ byteSize isBinary text }} }}"
                          for j, (_, _, e) in enumerate(chunk))
        q = f"query {{ repository(owner: {gql_str(owner)}, name: {gql_str(name)}) {{ {fields} }} }}"
        try:
            data = client().graphql(q)
        except GitHubError as e:
            print(f"  !! {repo} blob chunk {i}: {e}", flush=True)
            continue
        repo_obj = data.get("repository") or {}
        for j, (num, path, _) in enumerate(chunk):
            blob = repo_obj.get(f"f{j}")
            if not blob or blob.get("isBinary") or blob.get("text") is None:
                rows.append({"pr": num, "path": path, "ok": False})
                continue
            imps = sorted(imports_from_code(blob["text"], file_language(path)))
            rows.append({"pr": num, "path": path, "ok": True, "bytes": blob.get("byteSize"), "imports": imps})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out)
    return repo, f"{len(rows)} files"


def patches_for_repo(repo_file):
    repo = repo_file.stem.replace("__", "/", 1)
    out = RAW / "code_patches" / repo_file.name
    if out.exists():
        return repo, "skip"
    rows = []
    for pr in merged_prs(repo_file):
        try:
            files = client().rest(f"/repos/{repo}/pulls/{pr['number']}/files", params={"per_page": 100})
        except GitHubError as e:
            print(f"  !! {repo}#{pr['number']}: {e}", flush=True)
            continue
        if not isinstance(files, list):
            continue
        added = set()
        n_patch = 0
        for f in files:
            if f.get("patch"):
                n_patch += 1
                added |= added_imports_from_patch(f["patch"], f["filename"])
        rows.append({"pr": pr["number"], "n_files": len(files), "n_with_patch": n_patch,
                     "added_imports": sorted(added)})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out)
    return repo, f"{len(rows)} PRs"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "blobs"
    fn = blobs_for_repo if mode == "blobs" else patches_for_repo
    files = sorted(LINKED.glob("*.jsonl"))
    if len(sys.argv) > 2:
        files = files[: int(sys.argv[2])]
    workers = 4 if mode == "blobs" else 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn, f) for f in files]
        for i, fut in enumerate(as_completed(futs), 1):
            repo, status = fut.result()
            print(f"[{mode} {i}/{len(files)}] {repo}: {status}", flush=True)


if __name__ == "__main__":
    main()
