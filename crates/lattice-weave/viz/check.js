// Headless check of layer viewer pages written by `weave viz --layers`.
//
//   node check.js PAGE.html... [--shot DIR]
//
// For each page: no script errors while it replays every step in every view;
// clicks on each view work; selecting a spider highlights it in every view
// (checked through the page's state and redraw); a page with audit findings
// opens at the first finding's step with it selected. Exits 1 on failure.

const { chromium } = require("playwright");
const path = require("path");

(async () => {
  const args = process.argv.slice(2);
  const shotAt = args.indexOf("--shot");
  const shotDir = shotAt >= 0 ? args.splice(shotAt, 2)[1] : null;
  const browser = await chromium.launch();
  let failed = 0;
  for (const file of args) {
    const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push("page error: " + e.message));
    page.on("console", (m) => { if (m.type() === "error") errors.push("console: " + m.text()); });
    await page.goto("file://" + path.resolve(file));
    await page.waitForFunction(() => window.__lattice && window.__lattice.S.runs.length > 0);
    const info = await page.evaluate(() => {
      const { S } = window.__lattice;
      const r = S.runs.find((r) => r.findings && r.findings.length);
      return { max: S.maxStep, runs: S.runs.length, step: S.step, fault: S.fault, first: r ? r.findings[0] : null };
    });
    const problems = [...errors];
    if (!info.first && info.step !== 0) problems.push(`opened at step ${info.step}, not at the start (step 0)`);
    if (info.first) {
      if (!info.fault) problems.push("has findings but did not open at one");
      else if (info.first.at.step != null && info.step !== info.first.at.step) problems.push(`opened at step ${info.step}, fault is in step ${info.first.at.step}`);
      const banner = await page.locator(".fault-banner").count();
      if (!banner) problems.push("no fault banner");
    }
    // The input circuit is drawn when the diagram file carries it.
    const circ = await page.evaluate(() => window.__lattice.S.runs.map((r) => {
      const cv = document.querySelectorAll('canvas[data-k="circuit"]')[window.__lattice.S.runs.indexOf(r)];
      return { has: !!r.circuit, gates: r.circuit ? r.circuit.gates.length : 0, shown: cv && cv.style.display !== "none" && cv.width > 0 };
    }));
    for (const c of circ) if (c.has && (!c.shown || !c.gates)) problems.push("circuit not drawn");
    // Schedule files: each step's instructions are listed.
    const instr = await page.evaluate(() => {
      const { S, render } = window.__lattice;
      const out = [];
      S.runs.forEach((r, ri) => {
        if (!Array.isArray(r.sch.instructions)) return;
        S.step = 1; render();
        out.push({ ri, ops: r.instr.get(1)?.length || 0 });
      });
      return out;
    });
    await page.waitForTimeout(50);
    for (const x of instr) {
      const shown = await page.evaluate((ri) => document.querySelectorAll('[data-k="instr"]')[ri].textContent.length, x.ri);
      if (!x.ops || shown < 20) problems.push(`schedule run ${x.ri}: step 1's instructions not shown`);
    }
    // Replay every step, every view.
    const t0 = Date.now();
    await page.evaluate(() => {
      const { S, render } = window.__lattice;
      for (let s = 0; s <= S.maxStep; s++) { S.step = s; render(); }
    });
    const msPerStep = (Date.now() - t0) / info.max;
    // Keyboard and clicks on every view.
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowRight");
    const step1 = await page.evaluate(() => window.__lattice.S.step);
    if (step1 !== 1) problems.push(`Home then arrow key went to step ${step1}`);
    for (const k of ["board", "diagram", "st", "v3", "tl", "slots"]) {
      const c = page.locator(`canvas[data-k="${k}"]`).first();
      await c.evaluate((el) => el.scrollIntoView({ block: "center" }));
      const b = await c.boundingBox();
      if (!b || b.width < 10 || b.height < 10) { problems.push(`view ${k} is not drawn`); continue; }
      await page.mouse.move(b.x + b.width / 2, b.y + Math.min(b.height / 2, 40));
      await page.mouse.click(b.x + b.width / 2, b.y + Math.min(b.height / 2, 40));
    }
    // Spider selection follows into every view: pick the owner of a merge.
    const sel = await page.evaluate(() => {
      const { S, render } = window.__lattice;
      const r = S.runs[0];
      const m = r.sch.merges.find((m) => m.contacts.some((c) => r.patches[c.patch].kind === "holder"));
      if (!m) return null;
      const h = m.contacts.find((c) => r.patches[c.patch].kind === "holder");
      S.step = m.step; S.spider = m.owner; S.patch = { run: 0, id: h.patch };
      render();
      const txt = document.querySelector('[data-k="selection"]').textContent;
      return { spider: m.owner, patch: h.patch, txt };
    });
    if (sel && !(sel.txt.includes(`Slot cells ${sel.patch}`) && sel.txt.includes(`Spider ${sel.spider}`))) problems.push("selection panel does not follow the selection");
    // Click a spider in the diagram: the one with most room around it.
    await page.locator('canvas[data-k="diagram"]').first().evaluate((el) => el.scrollIntoView({ block: "center" }));
    const target = await page.evaluate(() => {
      const { S, views } = window.__lattice, r = S.runs[0], P = views[0].diagPos;
      const cv = document.querySelector('canvas[data-k="diagram"]'), rect = cv.getBoundingClientRect();
      const X = (v) => rect.left + P.X(v), Y = (v) => rect.top + P.Y(v);
      let best = 0, room = -1;
      for (let v = 0; v < r.n; v++) {
        let near = Infinity;
        for (let u = 0; u < r.n; u++) if (u !== v) near = Math.min(near, Math.hypot(X(u) - X(v), Y(u) - Y(v)));
        if (near > room) { room = near; best = v; }
      }
      return { v: best, x: X(best), y: Y(best) };
    });
    await page.mouse.click(target.x, target.y);
    const picked = await page.evaluate(() => window.__lattice.S.spider);
    if (picked !== target.v) problems.push(`clicking spider ${target.v} in the diagram selected ${picked}`);
    // 3D view: the selected spider is drawn, and clicking a block selects its spider.
    const v3 = await page.evaluate(() => {
      const { S, views, render } = window.__lattice;
      render();
      const drawn = views[0].v3geo.shown.filter((b) => b.v.spider === S.spider || (b.v.touch && b.v.touch.has(S.spider))).length;
      S.spider = null; S.patch = null; render();
      const shown = views[0].v3geo.shown, b = shown[shown.length - 1];
      const cv = document.querySelector('canvas[data-k="v3"]');
      cv.scrollIntoView({ block: "center" });
      const rect = cv.getBoundingClientRect();
      return { drawn, n: shown.length, spider: b && b.v.spider, x: b && rect.left + b.hull.reduce((s, p) => s + p[0], 0) / b.hull.length, y: b && rect.top + b.hull.reduce((s, p) => s + p[1], 0) / b.hull.length };
    });
    if (!v3.drawn) problems.push("3D view does not show the selected spider");
    if (!v3.n) problems.push("3D view draws no blocks");
    else {
      await page.mouse.click(v3.x, v3.y);
      const p3 = await page.evaluate(() => window.__lattice.S.spider);
      if (p3 !== v3.spider) problems.push(`clicking a block of spider ${v3.spider} in the 3D view selected ${p3}`);
    }
    errors.length && problems.push(...errors.filter((e) => !problems.includes(e)));
    if (shotDir) await page.screenshot({ path: path.join(shotDir, path.basename(file, ".html") + ".png"), fullPage: true });
    const status = problems.length ? "FAIL" : "ok";
    console.log(`${status} ${file}: ${info.runs} run(s), ${info.max} steps, ${msPerStep.toFixed(1)} ms per step${info.first ? `, opened at ${info.first.rule} in step ${info.step}` : ""}`);
    for (const p of problems) console.log("  " + p);
    if (problems.length) failed++;
    await page.close();
  }
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
