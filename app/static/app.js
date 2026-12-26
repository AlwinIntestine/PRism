// PRISM web page: send the username (and optional skills) to the backend, show the ranked issues.
// Plain JavaScript on purpose: no build step, nothing to install.

const $ = (sel) => document.querySelector(sel);

function setStatus(text, isError = false) {
  const el = $("#status");
  el.hidden = !text;
  el.textContent = text || "";
  el.classList.toggle("error", isError);
}

function chip(text, cls = "") {
  const s = document.createElement("span");
  s.className = "chip " + cls;
  s.textContent = text;
  return s;
}

function pct(x) { return Math.round(100 * x) + "%"; }

// everything that comes from GitHub (folder names, tags...) is escaped before it goes into innerHTML
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderProfile(p) {
  $("#profile").hidden = false;
  $("#profile-source").textContent = p.source_text || "";
  const box = $("#profile-tags");
  box.innerHTML = "";
  (p.top_tags || []).forEach(([tag]) => box.appendChild(chip(tag)));
  $("#profile-size").textContent = p.size_text || "";
}

function detailHtml(r) {
  const reqs = (r.requirements || []).map(([tag, prob, have]) =>
    `<span class="chip ${have ? "have" : "miss"}">${esc(tag)} ${pct(prob)}</span>`).join(" ");
  const eff = Object.entries(r.effort.probs || {}).map(([k, v]) => `${k} ${pct(v)}`).join(" · ");
  const dirs = (r.likely_dirs || []).map(([d, s]) => `<code>${esc(d)}/</code>`).join(", ");
  return `
    <table>
      <tr><td>fit</td><td>${pct(r.fit)} (similarity to your profile ${pct(r.coverage)}, size match ×${r.size_match.toFixed(2)})</td></tr>
      <tr><td>P(merge)</td><td>${pct(r.p_merge)}</td></tr>
      <tr><td>availability</td><td>${esc(r.availability.state)} — ${esc(r.availability.reason)} (×${r.availability.factor})</td></tr>
      <tr><td>effort</td><td>${eff}</td></tr>
      <tr><td>repo</td><td>${esc(r.repo_type || "?")}${r.repo_response ? " · " + esc(r.repo_response) : ""}</td></tr>
      ${dirs ? `<tr><td>likely folders</td><td>${dirs}</td></tr>` : ""}
    </table>
    <div>predicted requirements (green = in your profile):</div>
    <div class="chips">${reqs}</div>`;
}

async function sendFeedback(r, vote, card) {
  card.querySelectorAll(".vote button").forEach((b) => b.classList.remove("chosen"));
  card.querySelector(vote > 0 ? ".up" : ".down").classList.add("chosen");
  try {
    await fetch("/api/feedback", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: $("#username").value.trim(), repo: r.repo, number: r.number,
        vote, score: r.score, reason: r.reason }),
    });
  } catch (e) { console.warn("feedback failed", e); }
}

function renderResults(data) {
  const list = $("#results");
  list.innerHTML = "";
  $("#results-section").hidden = false;
  $("#results-meta").textContent =
    `${data.results.length} shown · ${data.n_scored} open issues scored in ${data.repos_considered.length} repos · ${data.elapsed_s}s`;
  const tpl = $("#card");
  data.results.forEach((r) => {
    const node = tpl.content.cloneNode(true);
    const card = node.querySelector(".card");
    const sc = node.querySelector(".score");
    sc.querySelector(".num").textContent = Math.round(100 * r.score);
    sc.classList.add(r.score >= 0.35 ? "hi" : r.score >= 0.15 ? "md" : "lo");
    const a = node.querySelector(".title");
    a.href = r.url; a.textContent = r.title;
    node.querySelector(".repo").textContent = `${r.repo} #${r.number}`;
    node.querySelector(".reason").textContent = r.reason;
    node.querySelector(".detail").innerHTML = detailHtml(r);
    node.querySelector(".up").onclick = () => sendFeedback(r, 1, card);
    node.querySelector(".down").onclick = () => sendFeedback(r, -1, card);
    list.appendChild(node);
  });
}

$("#search").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const username = $("#username").value.trim();
  const skills = $("#skills").value.trim();
  if (!username && !skills) { setStatus("Enter a GitHub username or a few skills.", true); return; }
  $("#go").disabled = true;
  setStatus("Reading your merged PRs, finding open issues and scoring them… (about 20–60 s the first time)");
  try {
    const res = await fetch("/api/recommend", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, skills }),
    });
    const body = await res.text();
    let data;
    try { data = JSON.parse(body); } catch { throw new Error(`${res.status} ${res.statusText}`); }
    if (!res.ok) throw new Error(data.detail || res.statusText);
    renderProfile(data.profile);
    if (data.needs_skills) {
      setStatus(`Only ${data.profile.n_prs} merged PRs found for ${username || "you"}. ` +
        "Add a few skills above (e.g. python, react, docs) to improve the matches.");
    } else {
      setStatus("");
    }
    renderResults(data);
  } catch (e) {
    setStatus("Something went wrong: " + e.message, true);
  } finally {
    $("#go").disabled = false;
  }
});

// allow ?u=username links
const params = new URLSearchParams(location.search);
if (params.get("u")) { $("#username").value = params.get("u"); }
