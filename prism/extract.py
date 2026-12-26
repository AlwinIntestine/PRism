"""Turn a PR (its file list + the code of touched files) into a "fix signature".

The SAME functions are used for three things, which keeps everything consistent:
  1. labels for training (what did the real fix involve?)
  2. developer profiles (what has this person actually worked with?)
  3. the offline matching test

A signature is a set of tags:
  lang:<language>   from file extensions         e.g. lang:python
  area:<area>       generic part of a codebase   e.g. area:tests, area:docs
  lib:<library>     imported by touched code     e.g. lib:django, lib:react
plus a size (lines changed, ignoring lock files and generated files).
"""
import posixpath
import re

# ---------------------------------------------------------------- languages
EXT_LANG = {
    ".py": "python", ".pyi": "python", ".pyx": "python", ".ipynb": "jupyter",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".vue": "vue", ".svelte": "svelte", ".astro": "astro",
    ".html": "html", ".htm": "html", ".jinja": "html", ".jinja2": "html", ".j2": "html",
    ".css": "css", ".scss": "css", ".sass": "css", ".less": "css",
    ".md": "markdown", ".mdx": "markdown", ".rst": "rst", ".txt": "text",
    ".yml": "yaml", ".yaml": "yaml", ".json": "json", ".toml": "toml", ".ini": "config", ".cfg": "config",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell", ".ps1": "shell", ".bat": "shell",
    ".rs": "rust", ".go": "go", ".java": "java", ".kt": "kotlin", ".scala": "scala", ".swift": "swift",
    ".c": "c-cpp", ".h": "c-cpp", ".cc": "c-cpp", ".cpp": "c-cpp", ".hpp": "c-cpp", ".cu": "c-cpp",
    ".rb": "ruby", ".php": "php", ".cs": "csharp", ".sql": "sql", ".r": "r", ".lua": "lua", ".dart": "dart",
    ".graphql": "graphql", ".proto": "protobuf",
}
CODE_LANGS = {"python", "javascript", "typescript", "vue", "svelte", "astro"}  # files we parse for imports
NAME_LANG = {"dockerfile": "docker", "makefile": "make"}

# Lock files / generated files: they inflate line counts without saying anything about effort.
GENERATED_NAMES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "pipfile.lock",
                   "uv.lock", "cargo.lock", "composer.lock", "gemfile.lock", "npm-shrinkwrap.json", "bun.lockb"}
GENERATED_PARTS = ("node_modules/", "/dist/", "dist/", "/vendor/", "vendor/", "__snapshots__/",
                   "/build/", "site-packages/", ".min.js", ".min.css", ".map", ".snap", ".lock")


def file_language(path):
    name = posixpath.basename(path).lower()
    if name in NAME_LANG:
        return NAME_LANG[name]
    ext = posixpath.splitext(name)[1]
    return EXT_LANG.get(ext)


def is_generated(path):
    p = path.lower()
    if posixpath.basename(p) in GENERATED_NAMES:
        return True
    return any(part in p if part.startswith("/") or part.endswith("/") else p.endswith(part)
               for part in GENERATED_PARTS) or p.startswith(("dist/", "build/", "vendor/"))


# ---------------------------------------------------------------- areas
def file_area(path):
    """Map a path to a generic area. Rules are simple on purpose (explainable)."""
    p = path.lower()
    name = posixpath.basename(p)
    parts = p.split("/")
    if (any(x in ("test", "tests", "__tests__", "spec", "specs", "testing", "e2e") for x in parts[:-1])
            or name.startswith("test_") or re.search(r"(_test|\.test|\.spec|_spec)\.\w+$", name) or name == "conftest.py"):
        return "tests"
    if (parts[0] in ("docs", "doc", "documentation", "website", "examples", "example") or
            posixpath.splitext(name)[1] in (".md", ".mdx", ".rst", ".txt")):
        return "docs"
    if parts[0] in (".github", ".circleci", ".gitlab", "ci", ".husky") or name in (
            ".travis.yml", "azure-pipelines.yml", "tox.ini", "noxfile.py", ".pre-commit-config.yaml", "dockerfile"):
        return "ci"
    if name in ("setup.py", "setup.cfg", "pyproject.toml", "package.json", "requirements.txt", "tsconfig.json",
                "webpack.config.js", "vite.config.ts", "vite.config.js", "rollup.config.js", "babel.config.js",
                "makefile", "manifest.in", ".eslintrc.js", ".eslintrc.json", "eslint.config.js", "jest.config.js",
                ".gitignore", "environment.yml") or name.startswith("requirements") or name in GENERATED_NAMES:
        return "build"
    lang = file_language(p)
    if lang in ("css", "html", "vue", "svelte", "astro") or posixpath.splitext(name)[1] in (".jsx", ".tsx") or any(
            x in ("components", "ui", "frontend", "pages", "views", "styles", "static", "templates") for x in parts[:-1]):
        return "frontend"
    if lang in ("yaml", "json", "toml", "config"):
        return "config"
    return "source"


# ---------------------------------------------------------------- imports
PY_IMPORT = re.compile(r"^\s*import\s+([A-Za-z_][\w\.]*(?:\s*,\s*[A-Za-z_][\w\.]*)*)", re.M)
PY_FROM = re.compile(r"^\s*from\s+([A-Za-z_][\w\.]*)\s+import\s", re.M)
JS_FROM = re.compile(r"""(?:import|export)\s[^'";]*?\sfrom\s*['"]([^'"]+)['"]""")
JS_BARE = re.compile(r"""import\s*['"]([^'"]+)['"]""")
JS_REQ = re.compile(r"""(?:require|import)\s*\(\s*['"]([^'"]+)['"]\s*\)""")

# Modules so common that "needs typing" or "needs os" tells a developer nothing.
PY_STOP = {"os", "sys", "typing", "__future__", "collections", "functools", "itertools", "dataclasses", "pathlib",
           "json", "logging", "warnings", "abc", "copy", "enum", "math", "time", "inspect", "types", "contextlib",
           "io", "re", "datetime", "textwrap", "string", "operator", "numbers", "weakref", "shutil", "tempfile",
           "uuid", "traceback", "platform", "glob", "random", "struct", "hashlib", "base64", "typing_extensions",
           "builtins", "pprint", "fnmatch", "errno", "stat", "codecs", "locale", "gc", "atexit", "keyword"}
NODE_BUILTINS = {"fs", "path", "os", "util", "child_process", "http", "https", "stream", "events", "crypto", "url",
                 "net", "zlib", "assert", "buffer", "process", "readline", "worker_threads", "cluster", "dns", "tls",
                 "vm", "module", "perf_hooks", "querystring", "string_decoder", "timers", "http2", "v8", "async_hooks",
                 "inspector", "dgram", "tty", "punycode", "test"}
LIB_ALIASES = {"@jest/globals": "jest", "react-dom": "react", "react/jsx-runtime": "react",
               "yaml": "pyyaml-or-yaml", "PIL": "pillow", "cv2": "opencv", "sklearn": "scikit-learn",
               "bs4": "beautifulsoup", "skimage": "scikit-image", "attr": "attrs", "dateutil": "python-dateutil"}


def _norm_js(spec):
    """'lodash/get' -> 'lodash', '@mui/material/Button' -> '@mui/material', 'node:fs' -> 'node'."""
    if not spec or spec.startswith((".", "/", "~", "#", "@/", "src/", "$", "virtual:", "http", "data:")):
        return None
    if spec.startswith("node:"):
        return "node"
    if spec.startswith("@"):
        parts = spec.split("/")
        if len(parts) < 2:
            return None
        name = "/".join(parts[:2])
    else:
        name = spec.split("/")[0]
    if name in NODE_BUILTINS:
        return "node"
    if not re.match(r"^[@a-z0-9][\w\.\-/@]*$", name, re.I):
        return None
    return LIB_ALIASES.get(name, name.lower())


def imports_from_code(text, lang):
    """Return the set of top-level external module names imported by a piece of code."""
    found = set()
    if not text:
        return found
    if lang == "python":
        for m in PY_IMPORT.finditer(text):
            for mod in m.group(1).split(","):
                found.add(mod.strip().split(".")[0])
        for m in PY_FROM.finditer(text):
            found.add(m.group(1).split(".")[0])
        found = {LIB_ALIASES.get(x, x.lower()) for x in found if x and x not in PY_STOP}
    elif lang in ("javascript", "typescript", "vue", "svelte", "astro"):
        for rx in (JS_FROM, JS_BARE, JS_REQ):
            for m in rx.finditer(text):
                n = _norm_js(m.group(1))
                if n:
                    found.add(n)
    return found


def local_names_from_paths(paths, repo=None):
    """Names that belong to the repository itself (its own packages), so they are not 'libraries'.

    Rule: the first folder of every path (and the second one under src/lib/packages), plus file
    stems at the top of those folders, plus the repo's own name.
    """
    names = set()
    for p in paths:
        parts = p.split("/")
        if len(parts) > 1:
            names.add(parts[0].lower())
            if parts[0] in ("src", "lib", "packages", "libs", "apps", "plugins") and len(parts) > 2:
                names.add(parts[1].lower())
                names.add("@" + parts[1].lower())
        stem = posixpath.splitext(parts[-1])[0].lower()
        names.add(stem)
        if len(parts) > 1:
            names.add(posixpath.splitext(parts[1])[0].lower())
    if repo:
        owner, name = repo.lower().split("/")
        names |= {name, name.replace("-", "_"), name.replace("-", ""), owner}
    return names


def is_local(lib, local_names, repo=None):
    if lib in local_names or lib.replace("-", "_") in local_names:
        return True
    if lib.startswith("@") and repo:
        scope = lib.split("/")[0][1:]
        owner, name = repo.lower().split("/")
        if scope in (owner, name, name.replace("-", ""), name.split("-")[0]) or scope in local_names:
            return True
    return False


# ---------------------------------------------------------------- the signature
def fix_signature(files, file_imports, repo=None, local_names=None):
    """Compute the fix signature of a PR.

    files: list of dicts {path, additions, deletions, changeType}
    file_imports: dict path -> set of module names imported by that file after the change
                  (use imports_from_code() on the file text; may be missing for some files)
    Returns dict with tags (set), lines_changed, n_files, dirs (top-level folders), libs.
    """
    tags = set()
    lines = 0
    n_files = 0
    dirs = set()
    paths = [f["path"] for f in files]
    local = local_names if local_names is not None else local_names_from_paths(paths, repo)
    libs = set()
    for f in files:
        path = f["path"]
        gen = is_generated(path)
        if not gen:
            lines += (f.get("additions") or 0) + (f.get("deletions") or 0)
            n_files += 1
        lang = file_language(path)
        if lang and not gen:
            tags.add("lang:" + lang)
        if not gen:
            tags.add("area:" + file_area(path))
            dirs.add(path.split("/")[0] if "/" in path else "(root)")
        imps = file_imports.get(path) if file_imports else None
        if imps and lang in CODE_LANGS:
            libs |= {x for x in imps if not is_local(x, local, repo)}
    tags |= {"lib:" + x for x in libs}
    return {"tags": tags, "lines_changed": lines, "n_files": n_files, "dirs": dirs, "libs": libs}


def choose_code_files(files, max_files=6):
    """Which touched files are worth downloading to read imports: code files, biggest change first."""
    cands = [f for f in files if file_language(f["path"]) in CODE_LANGS and not is_generated(f["path"])
             and f.get("changeType") != "DELETED"]
    cands.sort(key=lambda f: -((f.get("additions") or 0) + (f.get("deletions") or 0)))
    return [f["path"] for f in cands[:max_files]]


def added_imports_from_patch(patch, path):
    """Imports that appear on '+' lines of a unified diff patch (the 'added code')."""
    lang = file_language(path)
    if not patch or lang not in CODE_LANGS:
        return set()
    added = "\n".join(line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++"))
    return imports_from_code(added, lang)
