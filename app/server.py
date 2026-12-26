"""PRISM backend (FastAPI).

Run:  python -m uvicorn app.server:app --port 8000      (from the project root)
Then open http://localhost:8000

Endpoints
  GET  /                    the web page
  GET  /api/health          are the models loaded?
  POST /api/recommend       {username, skills} -> profile + ranked open issues with reasons
  GET  /api/score           ?repo=owner/name&number=123&username=me -> score + reason for one issue
  POST /api/score_batch     {username, issues: [{repo, number}]} -> scores for an issue list (extension)
  POST /api/feedback        {username, repo, number, vote, score, reason} -> stored in data/feedback.db
"""
import re
import sqlite3
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prism.scoring import Engine  # noqa: E402

app = FastAPI(title="PRISM")
# The server holds your GitHub token, so only the web page itself (same origin, no CORS needed) and the
# Chrome extension may call it; other websites open in the browser cannot read its answers.
app.add_middleware(CORSMiddleware, allow_origin_regex=r"chrome-extension://.*", allow_methods=["GET", "POST"],
                   allow_headers=["*"])
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")

engine = Engine()      # loads the trained models once at start-up

FEEDBACK_DB = ROOT / "data" / "feedback.db"


def db():
    con = sqlite3.connect(FEEDBACK_DB)
    con.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, time TEXT, username TEXT, repo TEXT, number INTEGER,
        vote INTEGER, score REAL, reason TEXT)""")
    return con


class RecommendIn(BaseModel):
    username: str = ""
    skills: str = ""
    limit: int = 20


REPO_PATTERN = r"^[\w.-]+/[\w.-]+$"


class Issue(BaseModel):
    repo: str = Field(pattern=REPO_PATTERN)
    number: int


class BatchIn(BaseModel):
    username: str = ""
    issues: list[Issue]


class FeedbackIn(BaseModel):
    username: str = ""
    repo: str = Field(pattern=REPO_PATTERN)
    number: int
    vote: int
    score: float | None = None
    reason: str | None = None


def require_models():
    if not engine.loaded:
        raise HTTPException(503, "models are not loaded: run the pipeline first (see README)")


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "models_loaded": engine.loaded, "repos": len(engine.repos)}


@app.post("/api/recommend")
def recommend(req: RecommendIn):
    if not req.username.strip() and not req.skills.strip():
        raise HTTPException(400, "give a username or a few skills")
    require_models()
    t0 = time.time()
    try:
        out = engine.recommend(req.username.strip(), [s for s in req.skills.split(",") if s.strip()],
                               limit=max(1, min(req.limit, 50)))
    except Exception as e:   # GitHub down, bad token, rate limit...: a readable error instead of a bare 500
        raise HTTPException(503, f"{type(e).__name__}: {e}")
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


@app.get("/api/score")
def score(repo: str, number: int, username: str = ""):
    require_models()
    if not re.match(REPO_PATTERN, repo):
        raise HTTPException(400, "repo must look like owner/name")
    try:
        return engine.score_one(repo, number, username.strip())
    except LookupError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(503, f"{type(e).__name__}: {e}")


@app.post("/api/score_batch")
def score_batch(req: BatchIn):
    require_models()
    issues = [(i.repo, i.number) for i in req.issues][:30]
    try:
        return {"results": engine.score_many(issues, req.username.strip())}
    except Exception as e:
        raise HTTPException(503, f"{type(e).__name__}: {e}")


@app.post("/api/feedback")
def feedback(fb: FeedbackIn):
    con = db()
    con.execute("INSERT INTO feedback (time, username, repo, number, vote, score, reason) VALUES (datetime('now'),?,?,?,?,?,?)",
                (fb.username, fb.repo, fb.number, 1 if fb.vote > 0 else -1, fb.score, fb.reason))
    con.commit()
    con.close()
    return {"ok": True}
