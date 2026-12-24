// The web page's `host` (viz/app.html): asks the compiler in worker.mjs what
// the local page asks `weave serve`.
"use strict";
{
  const waiting = new Map();
  let asked = 0, job = null, failed = null;
  const worker = new Worker(new URL("worker.mjs", document.currentScript.src), { type: "module" });
  const ask = (what, args) => new Promise((ok, no) => {
    waiting.set(++asked, { ok, no });
    worker.postMessage({ id: asked, what, args: JSON.stringify(args) });
  });
  const note = (title, text) => `<!DOCTYPE html><body style="margin:0;height:100vh;display:grid;place-content:center;text-align:center;font:14px/1.5 Inter,system-ui,sans-serif;color:#636975">
    <p style="margin:0 24px;max-width:46ch"><b style="color:#1b1d22">${title}</b><br>${text}</p>`;
  const page = new Promise((ok) => document.addEventListener("DOMContentLoaded", ok));
  const broken = (why) => page.then(() => {
    status(`Could not start: ${why}`, true);
    document.getElementById("viewer").srcdoc = note("The compiler could not start", "Reload the page to try again. It needs a recent version of Chrome, Edge, Firefox or Safari.");
  });

  worker.onmessage = ({ data: m }) => {
    if (m.job) job = JSON.parse(m.job);
    else if (m.ready) page.then(() => { document.getElementById("compile").disabled = false; status("Ready"); });
    else if (m.failed) broken(m.failed);
    else {
      const { ok, no } = waiting.get(m.id);
      waiting.delete(m.id);
      m.error === undefined ? ok(JSON.parse(m.out)) : no(new Error(m.error));
    }
  };
  worker.onerror = (e) => broken(e.message || "the worker did not load");

  async function api(what, args) {
    if (what === "start") {
      // The answer comes when the compile is over; `progress` follows it.
      job = failed = null;
      ask(what, args).then((r) => { if (r.error) failed = r.error; }, (e) => { failed = e.message; });
      return { job: 0 };
    }
    if (what === "progress") {
      while (!job && !failed) await new Promise((r) => setTimeout(r, 30));
      if (failed) throw new Error(failed);
      return job;
    }
    const r = await ask(what, args);
    if (r.error) throw new Error(r.error);
    return r;
  }
  let shown = 0;
  async function show(frame, runs) {
    const mine = ++shown, html = await ask("view", { runs });
    if (mine === shown) frame.srcdoc = html;
  }
  window.weaveHost = { api, show: (frame, runs) => show(frame, runs).catch((e) => status(e.message, true)), paths: false };

  page.then(() => {
    document.getElementById("compile").disabled = true;
    status("Loading the compiler…", false, true);
    document.getElementById("viewer").srcdoc = note("Loading the compiler", "It runs in your browser, so the first visit downloads about 13 MB. Your circuits stay on this computer.");
    document.querySelector(".list").insertAdjacentHTML("beforeend", `<p style="margin:0;padding:14px;color:var(--ink-2)">Runs in your browser: your circuits stay on this computer, and schedules are gone when you close the page unless you save them. <a href="https://github.com/RorySchepp/lattice" style="color:var(--accent)">Source and local version</a></p>`);
  });
  // Save, Text, ZX and Page, which the local page downloads from its server.
  document.addEventListener("click", async (e) => {
    const a = e.target.closest('a[href^="/download/"]');
    if (!a) return;
    e.preventDefault();
    try {
      const [name, text, type] = await ask("download", { what: a.getAttribute("href").slice("/download/".length) });
      const url = URL.createObjectURL(new Blob([text], { type }));
      Object.assign(document.createElement("a"), { href: url, download: name }).click();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
    } catch (err) { status(err.message, true); }
  });
}
