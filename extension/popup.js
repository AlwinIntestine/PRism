// Settings popup: username + backend address, stored in chrome.storage.sync.
const DEFAULTS = { username: "", backend: "http://localhost:8000" };
const $ = (id) => document.getElementById(id);

function say(text, ok) {
  const m = $("msg");
  m.textContent = text;
  m.className = ok ? "ok" : "bad";
}

chrome.storage.sync.get(DEFAULTS).then((s) => {
  $("username").value = s.username;
  $("backend").value = s.backend;
});

$("save").addEventListener("click", async () => {
  const username = $("username").value.trim();
  const backend = ($("backend").value.trim() || DEFAULTS.backend).replace(/\/+$/, "");
  // localhost:8000 is allowed by the manifest; any other address needs the user's permission once
  if (!/^http:\/\/(localhost|127\.0\.0\.1):8000$/.test(backend)) {
    const granted = await chrome.permissions.request({ origins: [backend + "/*"] });
    if (!granted) { say("Permission for that address was refused.", false); return; }
  }
  await chrome.storage.sync.set({ username, backend });
  say("Saved. Building your profile (can take up to a minute the first time)…", true);
  // warm the backend: an empty batch makes it read your merged PRs now, so badges load fast later
  try {
    await fetch(backend + "/api/score_batch", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, issues: [] }) });
    say("Saved and profile ready. Reload the GitHub tab to see updated badges.", true);
  } catch (e) {
    say("Saved, but the backend did not answer (" + e.message + "). Is it running?", false);
  }
});

$("test").addEventListener("click", async () => {
  const backend = ($("backend").value.trim() || DEFAULTS.backend).replace(/\/+$/, "");
  try {
    const res = await fetch(backend + "/api/health");
    const data = await res.json();
    say(`Connected: models loaded = ${data.models_loaded}`, true);
  } catch (e) {
    say("Could not reach " + backend + " (" + e.message + ")", false);
  }
});
