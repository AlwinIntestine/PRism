// Background service worker: the only place that talks to the PRISM backend.
// Content scripts on github.com send messages here; doing the fetch from the extension (which has
// host permission for the backend) avoids CORS problems on github.com pages.

const DEFAULTS = { username: "", backend: "http://localhost:8000" };
const cache = new Map();             // key -> {time, value}; results are reused for 10 minutes
const TTL_MS = 10 * 60 * 1000;

async function settings() {
  const s = await chrome.storage.sync.get(DEFAULTS);
  s.backend = (s.backend || DEFAULTS.backend).replace(/\/+$/, "");
  return s;
}

function cached(key) {
  const hit = cache.get(key);
  return hit && Date.now() - hit.time < TTL_MS ? hit.value : null;
}

async function scoreOne(repo, number) {
  const s = await settings();
  const key = `${s.backend}|${s.username}|${repo}#${number}`;
  const hit = cached(key);
  if (hit) return hit;
  const url = `${s.backend}/api/score?repo=${encodeURIComponent(repo)}&number=${number}` +
              `&username=${encodeURIComponent(s.username)}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`backend ${res.status}`);
  const value = await res.json();
  cache.set(key, { time: Date.now(), value });
  return value;
}

async function scoreBatch(issues) {
  const s = await settings();
  const out = {};
  const missing = [];
  for (const it of issues) {
    const key = `${s.backend}|${s.username}|${it.repo}#${it.number}`;
    const hit = cached(key);
    if (hit) out[`${it.repo}#${it.number}`] = hit; else missing.push(it);
  }
  if (missing.length) {
    const res = await fetch(`${s.backend}/api/score_batch`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: s.username, issues: missing }),
    });
    if (!res.ok) throw new Error(`backend ${res.status}`);
    const data = await res.json();
    for (const r of data.results) {
      const k = `${r.repo}#${r.number}`;
      out[k] = r;
      cache.set(`${s.backend}|${s.username}|${k}`, { time: Date.now(), value: r });
    }
  }
  return out;
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  const work = msg.type === "score" ? scoreOne(msg.repo, msg.number)
             : msg.type === "batch" ? scoreBatch(msg.issues)
             : Promise.reject(new Error("unknown message"));
  work.then((value) => sendResponse({ ok: true, value }))
      .catch((err) => sendResponse({ ok: false, error: String(err.message || err) }));
  return true; // keep the channel open for the async answer
});
