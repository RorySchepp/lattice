// Headless check of viewer pages written by `weave viz`: layer viewer pages
// (`--layers`) and 3D viewer pages, told apart by their content.
//
//   node check.js PAGE.html... [--shot DIR]
//
// Layer viewer: no script errors while it replays every step in every view;
// clicks on each view work; selecting a spider shows in the selection panel;
// clicking a spider in the diagram selects it; a page with checker findings
// opens at the first one. 3D viewer: blocks are drawn, a spider is selected
// by number and by clicking its block, build-up by step works. Exits 1 on
// failure.

const { chromium } = require("playwright");
const path = require("path");

async function checkLayers(page, problems) {
  const info = await page.evaluate(() => {
    const { S } = window.__lattice;
    const r = S.runs.find((r) => r.findings && r.findings.length);
    return { max: S.maxStep, runs: S.runs.length, step: S.step, fault: S.fault, first: r ? r.findings[0] : null };
  });
  if (!info.first && info.step !== 0) problems.push(`opened at step ${info.step}, not at the start (step 0)`);
  if (info.first) {
    if (!info.fault) problems.push("has findings but did not open at one");
    if (!(await page.locator(".fault-banner").count())) problems.push("no fault banner");
  }
  const circ = await page.evaluate(() => window.__lattice.S.runs.map((r, i) => {
    const cv = document.querySelectorAll('canvas[data-k="circuit"]')[i];
    return { has: !!r.circuit, gates: r.circuit ? r.circuit.gates.length : 0, shown: cv && cv.style.display !== "none" && cv.width > 0 };
  }));
  for (const c of circ) if (c.has && (!c.shown || !c.gates)) problems.push("circuit not drawn");
  // Each run's step-1 instructions are listed.
  const ops = await page.evaluate(() => { const { S, render } = window.__lattice; S.step = 1; render(); return S.runs.map((r) => r.instr.get(1)?.length || 0); });
  await page.waitForTimeout(50);
  for (let ri = 0; ri < ops.length; ri++) {
    const shown = await page.evaluate((ri) => document.querySelectorAll('[data-k="instr"]')[ri].textContent.length, ri);
    if (!ops[ri] || shown < 20) problems.push(`run ${ri}: step 1's instructions not shown`);
  }
  // Replay every step, every view.
  const t0 = Date.now();
  await page.evaluate(() => { const { S, render } = window.__lattice; for (let s = 0; s <= S.maxStep; s++) { S.step = s; render(); } });
  const msPerStep = (Date.now() - t0) / Math.max(1, info.max);
  // The last slide is the end state: outputs only.
  const end = await page.evaluate(() => { const { S, render } = window.__lattice; S.step = S.maxStep; render(); return document.body.innerText.includes("End state"); });
  if (!end) problems.push("the last slide is not the end state");
  await page.keyboard.press("Home");
  await page.keyboard.press("ArrowRight");
  const step1 = await page.evaluate(() => window.__lattice.S.step);
  if (step1 !== 1) problems.push(`Home then arrow key went to step ${step1}`);
  for (const k of ["board", "diagram", "st"]) {
    const c = page.locator(`canvas[data-k="${k}"]`).first();
    await c.evaluate((el) => el.scrollIntoView({ block: "center" }));
    const b = await c.boundingBox();
    if (!b || b.width < 10 || b.height < 10) { problems.push(`view ${k} is not drawn`); continue; }
    await page.mouse.move(b.x + b.width / 2, b.y + Math.min(b.height / 2, 40));
    await page.mouse.click(b.x + b.width / 2, b.y + Math.min(b.height / 2, 40));
  }
  // Selecting a cell's spider shows it in the selection panel.
  const sel = await page.evaluate(() => {
    const { S, render } = window.__lattice, r = S.runs[0];
    const s = r.layers.findIndex((L) => L.size > 0);
    if (s < 0) return null;
    const [t, c] = r.layers[s].entries().next().value;
    S.step = s; S.spider = c.v; S.tile = { run: 0, t }; render();
    return { spider: c.v, x: t % r.W, y: Math.floor(t / r.W), txt: document.querySelector('[data-k="selection"]').textContent };
  });
  if (sel && !(sel.txt.includes(`Spider ${sel.spider}`) && sel.txt.includes(`Tile (${sel.x}, ${sel.y})`))) problems.push("selection panel does not follow the selection");
  // Click the spider in the diagram with most room around it.
  await page.locator('canvas[data-k="diagram"]').first().evaluate((el) => el.scrollIntoView({ block: "center" }));
  const target = await page.evaluate(() => {
    const { S, views } = window.__lattice, r = S.runs[0], P = views[0].diagPos;
    const rect = document.querySelector('canvas[data-k="diagram"]').getBoundingClientRect();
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
  return `${info.runs} run(s), ${info.max} steps, ${msPerStep.toFixed(1)} ms per step${info.first ? `, opened at ${info.first.rule}` : ""}`;
}

async function check3d(page, problems) {
  const blocks = await page.evaluate(() => (S.geo || []).length);
  if (!blocks) problems.push("no blocks drawn");
  await page.fill("#pick", "0");
  await page.dispatchEvent("#pick", "change");
  const sel = await page.evaluate(() => ({ n: S.geo.filter((b) => b.v.spider === 0).length, info: document.getElementById("spider").textContent }));
  if (!sel.n || !sel.info.includes("phase")) problems.push("selecting spider 0 shows nothing");
  await page.click("#clear");
  for (const colour of ["role", "spider"]) {
    await page.selectOption("#colour", colour);
    const target = await page.evaluate(() => {
      const b = S.geo[S.geo.length - 1], r = document.getElementById("v3").getBoundingClientRect();
      const cx = b.hull.reduce((s, p) => s + p[0], 0) / b.hull.length, cy = b.hull.reduce((s, p) => s + p[1], 0) / b.hull.length;
      return { x: r.left + cx, y: r.top + cy, v: b.v.spider };
    });
    await page.mouse.click(target.x, target.y);
    const got = await page.evaluate(() => S.sel);
    if (got !== target.v) problems.push(`clicking a block of spider ${target.v} selected ${got}`);
    await page.click("#clear");
  }
  await page.evaluate(() => { const c = document.getElementById("cut"); c.value = 1; c.dispatchEvent(new Event("input")); });
  if (!(await page.evaluate(() => S.geo.every((b) => b.z0 <= 1)))) problems.push("build-up to step 1 still shows later blocks");
  const box = await page.locator("#v3").boundingBox();
  await page.mouse.move(box.x + 200, box.y + 200); await page.mouse.down(); await page.mouse.move(box.x + 260, box.y + 230); await page.mouse.up();
  await page.mouse.wheel(0, -300);
  await page.waitForTimeout(100);
  return `3D, ${blocks} blocks`;
}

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
    const layers = await page.evaluate(() => !!document.querySelector("#step-slider"));
    if (layers) await page.waitForFunction(() => window.__lattice && window.__lattice.S.runs.length > 0);
    else await page.waitForTimeout(200);
    const problems = [];
    let what = "";
    try { what = layers ? await checkLayers(page, problems) : await check3d(page, problems); }
    catch (e) { problems.push("check failed: " + e.message); }
    problems.push(...errors);
    if (shotDir) await page.screenshot({ path: path.join(shotDir, path.basename(file, ".html") + ".png"), fullPage: true });
    console.log(`${problems.length ? "FAIL" : "ok"} ${file}: ${what}`);
    for (const p of problems) console.log("  " + p);
    if (problems.length) failed++;
    await page.close();
  }
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
