// Content script on github.com: adds a PRISM badge next to issue titles.
//  - issue page  (/owner/repo/issues/123): one badge next to the title + the one-line reason
//  - issue lists (/owner/repo/issues, /issues, search results): a small badge after each issue link
// GitHub is a single-page app and its markup changes often, so we (1) look for several known title
// selectors and fall back to a floating badge, and (2) re-check the page whenever it changes.

const ISSUE_PATH = /^\/([^/]+)\/([^/]+)\/issues\/(\d+)\/?$/;
const BADGE_CLASS = "prism-badge";

function ask(message) {
  return new Promise((resolve) => {
    try {
      chrome.runtime.sendMessage(message, (resp) => resolve(resp || { ok: false, error: "no response" }));
    } catch (e) {
      resolve({ ok: false, error: String(e) }); // extension was reloaded: page needs a refresh
    }
  });
}

function makeBadge(result) {
  const b = document.createElement("span");
  b.className = BADGE_CLASS;
  if (!result) { b.textContent = "PRISM …"; b.classList.add("prism-wait"); return b; }
  if (result.has_profile === false) {
    // no username set: this is only P(merge) x availability, so show it differently (grey, labelled)
    b.textContent = `PRISM merge ${Math.round(100 * result.p_merge)}%`;
    b.title = "Set your GitHub username in the PRISM extension settings to get a fit score. " + result.reason;
    return b;
  }
  const score = Math.round(100 * result.score);
  b.textContent = `PRISM ${score}`;
  b.classList.add(result.score >= 0.35 ? "prism-hi" : result.score >= 0.15 ? "prism-md" : "prism-lo");
  b.title = result.reason;   // hover shows "82% fit · small fix · needs ... · unclaimed"
  return b;
}

function errorBadge(msg) {
  const b = document.createElement("span");
  b.className = `${BADGE_CLASS} prism-err`;
  b.textContent = "PRISM ?";
  b.title = "PRISM: " + msg + " (is the backend running? check the extension settings)";
  return b;
}

// ---------------------------------------------------------------- single issue page
function findTitleElement() {
  const selectors = [
    '[data-testid="issue-title"]',       // new React issue view
    "bdi.js-issue-title",                // classic view
    "h1.gh-header-title",
    'h1[class*="Title"]',
    "main h1",
  ];
  for (const s of selectors) {
    const el = document.querySelector(s);
    if (el) return el;
  }
  return null;
}

async function decorateIssuePage(owner, repo, number) {
  const key = `${owner}/${repo}#${number}`;
  if (document.querySelector(`.prism-issue[data-key="${key}"]`)) return;
  document.querySelectorAll(".prism-issue").forEach((el) => el.remove()); // left over from previous page
  const holder = document.createElement("span");
  holder.className = "prism-issue";
  holder.dataset.key = key;
  holder.appendChild(makeBadge(null));
  const title = findTitleElement();
  if (title) {
    title.appendChild(holder);
  } else {
    holder.classList.add("prism-floating");
    document.body.appendChild(holder);
  }
  let resp = await ask({ type: "score", repo: `${owner}/${repo}`, number: Number(number) });
  if (!resp.ok && !/404/.test(resp.error)) {
    // a cold backend may need 20-60 s to build the profile: try once more a little later
    await new Promise((r) => setTimeout(r, 5000));
    resp = await ask({ type: "score", repo: `${owner}/${repo}`, number: Number(number) });
  }
  holder.innerHTML = "";
  if (!resp.ok) { holder.appendChild(errorBadge(resp.error)); return; }
  holder.appendChild(makeBadge(resp.value));
  const reason = document.createElement("span");
  reason.className = "prism-reason";
  reason.textContent = resp.value.reason;
  holder.appendChild(reason);
}

// ---------------------------------------------------------------- issue lists
function issueLinks() {
  const links = [];
  const seen = new Set();
  document.querySelectorAll("a[href]").forEach((a) => {
    if (a.dataset.prismDone) return;
    let url;
    try { url = new URL(a.href, location.origin); } catch { return; }
    if (url.origin !== location.origin) return;
    const m = url.pathname.match(ISSUE_PATH);
    if (!m || url.hash) return;
    const text = (a.textContent || "").trim();
    if (text.length < 3 || /^#\d+$/.test(text)) return;          // skip "#123" references, keep title links
    if (a.closest(".prism-issue, .js-comment-body, .markdown-body")) return; // not links inside comments
    const key = `${m[1]}/${m[2]}#${m[3]}`;
    if (seen.has(key)) return;
    seen.add(key);
    links.push({ a, repo: `${m[1]}/${m[2]}`, number: Number(m[3]), key });
  });
  return links.slice(0, 30); // keep the backend load (and GitHub API use) reasonable
}

async function decorateList() {
  const links = issueLinks();
  if (!links.length) return;
  links.forEach((l) => { l.a.dataset.prismDone = "1"; l.badge = makeBadge(null); l.a.after(l.badge); });
  let resp = await ask({ type: "batch", issues: links.map((l) => ({ repo: l.repo, number: l.number })) });
  if (!resp.ok) {                     // cold backend: one retry after 5 s
    await new Promise((r) => setTimeout(r, 5000));
    resp = await ask({ type: "batch", issues: links.map((l) => ({ repo: l.repo, number: l.number })) });
  }
  links.forEach((l) => {
    const fresh = resp.ok ? (resp.value[l.key] ? makeBadge(resp.value[l.key]) : null) : errorBadge(resp.error);
    if (fresh) l.badge.replaceWith(fresh); else l.badge.remove();
  });
}

// ---------------------------------------------------------------- run on every page change
let lastHref = "";
let timer = null;
function run() {
  const m = location.pathname.match(ISSUE_PATH);
  if (m) decorateIssuePage(m[1], m[2], m[3]);
  else decorateList();
}
function schedule() {
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (location.href !== lastHref) {
      lastHref = location.href;
      document.querySelectorAll(".prism-issue").forEach((el) => el.remove());
    }
    run();
  }, 600);
}
new MutationObserver(schedule).observe(document.body, { childList: true, subtree: true });
window.addEventListener("popstate", schedule);
document.addEventListener("turbo:load", schedule);
schedule();
