// Headless check of viewer pages written by `weave viz`.
//
//   node check.js PAGE.html... [--shot DIR]
//
// Viewer: no script errors while it replays every step in every view;
// clicks on each view work; selecting a spider shows in the selection panel;
// clicking a spider in the diagram selects it; a page with checker findings
// opens at the first one; the 3D card draws blocks, builds up by step and
// selects a spider by clicking its block. Exits 1 on failure.

const { chromium } = require("playwright");
const path = require("path");

// Open a tab as a person does, and wait until it is drawn.
async function openTab(page, tab) {
  await page.click(`#tabs [data-tab="${tab}"]`);
  await drawn(page);
}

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
  await openTab(page, "circuit");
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
  // A step with a correction beyond its spider lists it, picks it on a
  // click, and draws it on the board and in the diagram.
  const fixStep = await page.evaluate(() => { const { S, render } = window.__lattice, r = S.runs[0]; const s = [...r.hard.keys()].find((s) => r.hard.get(s).some((x) => !x.fix && x.paulis.some((p) => p.spider !== x.spider))); if (s != null) { S.step = s; render(); } return s ?? null; });
  if (fixStep != null) {
    await drawn(page);
    const want = await page.evaluate(() => { const { S } = window.__lattice; return S.runs[0].hard.get(S.step).length; });
    const rows = page.locator('[data-k="corr"]').first().locator("li");
    if (await rows.count() !== want) problems.push(`step ${fixStep} lists ${await rows.count()} corrections, not ${want}`);
    for (const tab of ["board", "diagram"]) {
      await openTab(page, tab);
      const ink = () => page.evaluate((k) => {
        const cv = document.querySelector(`canvas[data-k="${k}"]`), d = cv.getContext("2d").getImageData(0, 0, cv.width, cv.height).data;
        let n = 0;
        for (let i = 0; i < d.length; i += 4) if ((d[i] === 0xb0 && d[i + 1] === 0x20 && d[i + 2] === 0x7a) || (d[i] === 0xe0 && d[i + 1] === 0x7b && d[i + 2] === 0)) n++;
        return n;
      }, tab);
      if (!await ink()) problems.push(`step ${fixStep}'s corrections are not drawn on the ${tab}`);
    }
    await page.evaluate(() => document.querySelector('[data-k="corr"] li').click());
    await drawn(page);
    if (await page.locator('[data-k="corr"] li.current').count() !== 1) problems.push("clicking a correction does not pick it");
    await page.evaluate(() => { window.__lattice.S.fix = null; });
  }
  // The ZX tab: an arrowhead on every wire that has an order, which goes
  // round no cycle; each option adds and removes what it names; a selected
  // spider shows only its own results.
  await openTab(page, "diagram");
  const zxTab = await page.evaluate(async () => {
    const { S, render, views } = window.__lattice, r = S.runs[0], v = views[0], bad = [];
    const frame = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    const set = async (k, x) => { v[k][typeof x === "boolean" ? "checked" : "value"] = x; v[k].dispatchEvent(new Event("change")); await frame(); return { ...v.diagCount }; };
    const next = r.stepsOf.map(() => []), into = r.stepsOf.map(() => 0);
    r.wires.forEach(([a, b], i) => { const d = r.wireDir[i]; if (d) { next[d > 0 ? a : b].push(d > 0 ? b : a); into[d > 0 ? b : a]++; } });
    const todo = into.flatMap((n, u) => (n ? [] : [u])); let seen = 0;
    while (todo.length) { const u = todo.pop(); seen++; for (const w of next[u]) if (!--into[w]) todo.push(w); }
    if (seen !== r.n) bad.push("the wires' order goes round in a cycle");
    const s = r.flows.filter((f) => f.kind === "s").length, pauli = r.flows.length - s;
    const heads = r.wireDir.filter(Boolean).length + r.sch.diagram.inputs.length + r.sch.diagram.outputs.length;
    const want = (got, w, what) => { if (JSON.stringify(got) !== JSON.stringify(w)) bad.push(`ZX tab, ${what}: drew ${JSON.stringify(got)}, not ${JSON.stringify(w)}`); };
    want(await set("zxwhen", "all"), { order: heads, s, pauli }, "all steps");
    want(await set("zxorder", false), { order: 0, s, pauli }, "no order");
    want(await set("zxts", false), { order: 0, s: 0, pauli }, "no T and S");
    want(await set("zxpauli", false), { order: 0, s: 0, pauli: 0 }, "no Paulis");
    await set("zxorder", true); await set("zxts", true); await set("zxpauli", true);
    // gflow's order holds: none of its pairs is corrected or finished backwards.
    const outs = new Set(r.sch.diagram.outputs.map((x) => x.spider));
    r.sch.diagram.corr.forEach((c, a) => { for (const b of [...c, ...r.sch.diagram.odd_corr[a]]) if (a !== b && !outs.has(b) && r.lastStep[a] > r.lastStep[b]) bad.push(`gflow has spider ${a} before ${b}, but it finishes later`); });
    r.wires.forEach(([a, b], i) => { const d = r.wireDir[i]; if (d && r.isGflow(...(d > 0 ? [b, a] : [a, b]))) bad.push(`wire ${i} points against gflow`); });
    // Left to right is time: later finishing is never further left, every
    // wire's arrow points right, and no two spiders are in one place.
    const { x, y } = r.layout, order = [...x.keys()].filter((u) => !outs.has(u)).sort((a, b) => x[a] - x[b]);
    if (order.some((u, i) => i && r.lastStep[order[i - 1]] > r.lastStep[u])) bad.push("ZX tab: spiders are not in the order they finish");
    r.wires.forEach(([a, b], i) => { const d = r.wireDir[i]; if (d && !(d * (x[b] - x[a]) > 0)) bad.push(`ZX tab: the arrow of wire ${i} does not point right`); });
    if (new Set(x.map((p, u) => p + "," + y[u])).size !== r.n || y.some((p) => !(p > 0 && p < 1))) bad.push("ZX tab: spiders overlap");
    await set("zxwhen", "all");
    if (v.diagWires.some((w) => !/ @ step \d+/.test(w.text))) bad.push("ZX tab: a result's wire does not name its step");
    if (r.flows.some((f) => f.from !== f.to) && !v.diagWires.length) bad.push("ZX tab: no result's wire can be pointed at");
    if (r.flows.length) {
      const u = S.spider = r.flows[0].to; render(); await frame();
      const own = r.flows.filter((f) => f.from === u || f.to === u);
      want({ ...v.diagCount }, { order: heads, s: own.filter((f) => f.kind === "s").length, pauli: own.filter((f) => f.kind === "pauli").length }, `spider ${u} selected`);
      S.spider = null;
    }
    await set("zxwhen", "step");
    return bad;
  });
  problems.push(...zxTab);
  // The Steps tab: every node that does something, result, state and correction is drawn, no two
  // nodes or corrections are in one place, a picked result shows only what it
  // reaches, and a click on a spider selects it.
  await openTab(page, "steps");
  const stepsTab = await page.evaluate(async () => {
    const { S, render, views } = window.__lattice, r = S.runs[0], v = views[0], bad = [];
    const frame = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    if (r.steps.error) return ["Steps tab: " + r.steps.error];
    const { D, L } = r.steps, all = (q) => v.steps.querySelectorAll(q);
    const pills = D.vars.reduce((n, x) => n + x.pills.length, 0) + D.states.length + [...L.cols.values()].reduce((n, c) => n + [...c.to.values()].reduce((m, q) => m + q.x + q.z, 0), 0);
    if (all("circle.z").length !== L.idle.filter((x) => !x).length || all("rect.z, rect.x").length !== pills) bad.push(`Steps tab: drew ${all("circle.z").length} nodes and ${all("rect.z, rect.x").length} spiders on them, not ${L.idle.filter((x) => !x).length} and ${pills}`);
    if (D.nodes.some((n) => !D.nodes.some((m, i) => m.v === n.v && !L.idle[i]))) bad.push("Steps tab: a spider has no node");
    if (/NaN|undefined/.test(v.steps.innerHTML)) bad.push("Steps tab: something has no place");
    const spots = [...all("circle.z")].map((c) => c.getAttribute("cx") + "," + c.getAttribute("cy"));
    if (new Set(spots).size !== spots.length) bad.push("Steps tab: nodes overlap");
    // Time runs to the right: each correction comes after its measurement.
    for (const x of D.vars) for (const c of L.cols.values()) if (c.to.size && c.m.includes(x.id) && x.pills.some((p) => p.x >= c.x)) bad.push(`Steps tab: a correction for ${x.id} is not after it`);
    const places = D.vars.flatMap((x) => x.pills.map((p) => p.x + "," + p.y));
    if (new Set(places).size !== places.length) bad.push("Steps tab: results overlap");
    // A wire that splits only later in the picture may carry one correction for two.
    const sites = new Map();
    for (const c of L.cols.values()) for (const q of c.to.values()) { const k = c.x + "," + L.rowEnd(q.e); if (sites.has(k) && sites.get(k) !== q.n) bad.push("Steps tab: corrections overlap"); sites.set(k, q.n); }
    if (D.vars.length) {
      const x = D.vars[0]; S.fix = { run: 0, id: x.id }; render(); await frame();
      const lit = [...all(".v:not(.dim)")];
      if (!lit.length || lit.some((g) => !g.dataset.v.split(" ").includes(x.id))) bad.push("Steps tab: a picked result does not stand out");
      if (!v.stepsinfo.textContent.includes(x.id)) bad.push("Steps tab: a picked result is not explained");
      S.fix = null;
    }
    // Classical wires are shown for the picked result only, or all if asked for.
    const wiresSeen = () => [...all(".bitwire")].filter((g) => getComputedStyle(g).display !== "none"), total = all(".bitwire").length;
    render(); await frame();
    if (wiresSeen().length) bad.push("Steps tab: classical wires shown with nothing picked");
    for (const x of D.vars.slice(0, 10)) {
      S.fix = { run: 0, id: x.id }; render();
      if (wiresSeen().some((g) => !g.dataset.v.split(" ").includes(x.id)) || (D.to.some((q) => q.m.includes(x.id)) && !wiresSeen().length)) bad.push(`Steps tab: not just the classical wires of ${x.id}`);
      S.fix = null;
    }
    v.stepswires.click(); await frame();
    if (wiresSeen().length !== total) bad.push("Steps tab: not all classical wires shown when asked for");
    v.stepswires.click(); await frame();
    // With a result picked, the Hadamard wires its X's go through stand out.
    for (const x of D.vars.slice(0, 40)) {
      S.fix = { run: 0, id: x.id }; render();
      const lit = [...all("[data-h]:not(.dim)")].map((g) => [+g.dataset.s, +g.dataset.r]), v = (i) => D.nodes[i].v, to = D.to.filter((q) => q.m.length === 1 && q.m[0] === x.id);
      for (const q of to) if (v(q.n) !== v(x.node) && q.pauli === (q.e[0] === "output" && D.outs[q.e[1]].had ? "Z" : "X")) for (const e of D.blue) if (e && D.nodes[e.a].t <= x.t && [v(e.a), v(e.b)].includes(v(q.n)) && [v(e.a), v(e.b)].includes(v(x.node)) && !lit.some((l) => l.includes(v(q.n)) && l.includes(v(x.node)))) bad.push(`Steps tab: the wire that ${x.id} is corrected through is not shown`);
      S.fix = null;
    }
    render();
    const n = all(".n")[0]; n.dispatchEvent(new MouseEvent("click", { bubbles: true })); await frame();
    if (S.spider !== D.nodes[+n.dataset.n].v) bad.push("Steps tab: a click does not select the spider");
    S.spider = null; render(); await frame();
    if (all(".dim").length) bad.push("Steps tab: still dimmed with nothing picked");
    return bad;
  });
  problems.push(...stepsTab);
  // Replay every step in every tab. Only the open one is drawn.
  const t0 = Date.now();
  await page.evaluate(() => { const { S, render } = window.__lattice; for (const tab of ["v3", "diagram", "steps", "circuit", "board"]) { S.tab = tab; for (let s = 0; s <= S.maxStep; s++) { S.step = s; render(); } } });
  const msPerStep = (Date.now() - t0) / Math.max(1, info.max);
  // Every merge names its wire: a Hadamard one joins a solid (Z) edge to a dashed (X) one.
  const merges = await page.evaluate(() => window.__lattice.S.runs.flatMap((r) => r.pipes.flatMap((ps, s) => ps.filter((p) => p.wire != null).map((p) => [p.had, mergeText(r, p, s)]))));
  for (const [had, text] of merges) if (/^(Z⊗X|X⊗Z)/.test(text) !== had) { problems.push(`a ${had ? "Hadamard" : "plain"} merge reads "${text}"`); break; }
  // The last slide is the end state: outputs only.
  const end = await page.evaluate(() => { const { S, render } = window.__lattice; S.step = S.maxStep; render(); return document.body.innerText.includes("End state"); });
  if (!end) problems.push("the last slide is not the end state");
  await page.keyboard.press("Home");
  await page.keyboard.press("ArrowRight");
  const step1 = await page.evaluate(() => window.__lattice.S.step);
  if (step1 !== 1) problems.push(`Home then arrow key went to step ${step1}`);
  for (const [k, tab] of [["board", "board"], ["st", "board"], ["use", "board"], ["diagram", "diagram"]]) {
    await openTab(page, tab);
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
  const blocks = await check3d(page, problems);
  return `${info.runs} run(s), ${info.max} steps, ${msPerStep.toFixed(1)} ms per step, 3D ${blocks} blocks${info.first ? `, opened at ${info.first.rule}` : ""}`;
}

// Wait until what was asked for is on the page (render() draws in the next frame).
const drawn = (page) => page.evaluate(() => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok))));

// The 3D card: blocks drawn, built up to the current step, a click on a
// block selects its spider, which stays pickable through its neighbours;
// the ZX diagram drawn in the volume is complete.
async function check3d(page, problems) {
  const cv = page.locator('canvas[data-k="v3"]').first();
  await openTab(page, "v3");
  await cv.evaluate((el) => el.scrollIntoView({ block: "center" }));
  const at = (s) => page.evaluate((s) => { const { S, render } = window.__lattice; S.spider = null; S.step = s; render(); }, s);
  await at(1); await drawn(page);
  const early = await page.evaluate(() => { const g = window.__lattice.views[0].v3geo || []; return { n: g.length, late: g.some((b) => b.z1 > 1) }; });
  if (early.late) problems.push("3D: built up to step 1 still shows later blocks");
  const N = await page.evaluate(() => window.__lattice.S.runs[0].N);
  await at(N); await drawn(page);
  const blocks = await page.evaluate(() => (window.__lattice.views[0].v3geo || []).length);
  if (!blocks) { problems.push("3D: no blocks drawn"); return 0; }
  for (const colour of ["role", "spider"]) {
    await page.locator('select[data-k="colour"]').first().selectOption(colour);
    // Choosing a colour may have scrolled the canvas out of the window.
    await cv.evaluate((el) => el.scrollIntoView({ block: "center" }));
    const target = await page.evaluate(() => {
      const view = window.__lattice.views[0], b = view.v3geo[view.v3geo.length - 1], r = view.v3.getBoundingClientRect();
      const cx = b.hull.reduce((s, p) => s + p[0], 0) / b.hull.length, cy = b.hull.reduce((s, p) => s + p[1], 0) / b.hull.length;
      return { x: r.left + cx, y: r.top + cy, v: b.v.spider };
    });
    await page.mouse.click(target.x, target.y);
    const got = await page.evaluate(() => window.__lattice.S.spider);
    if (got !== target.v) problems.push(`3D: clicking a block of spider ${target.v} selected ${got}`);
    await drawn(page);
    const sel = await page.evaluate(() => (window.__lattice.views[0].v3geo || []).filter((b) => b.rl === "sel").length);
    if (!sel) problems.push("3D: the selected spider is not drawn");
  }
  // The ZX diagram in the volume: every spider a node, every wire and state
  // drawn by the last step; a click on a node selects its spider.
  await at(N);
  await page.locator('input[data-k="zx"]').first().check();
  await cv.evaluate((el) => el.scrollIntoView({ block: "center" }));
  await drawn(page);
  const zx = await page.evaluate(() => {
    const { S, views } = window.__lattice, r = S.runs[0], view = views[0], { nodes, count } = view.v3dia, b = view.v3.getBoundingClientRect();
    const n = nodes[nodes.length - 1];
    return { nodes: nodes.length, ...count, want: [r.n, r.sch.wires.length, r.sch.injections.length], v: n.v.spider, x: b.left + n.p[0], y: b.top + n.p[1] };
  });
  if (`${[zx.nodes, zx.wires, zx.states]}` !== `${zx.want}`) problems.push(`3D: the ZX diagram has ${[zx.nodes, zx.wires, zx.states]} spiders, wires, states, not ${zx.want}`);
  await page.mouse.click(zx.x, zx.y);
  const node = await page.evaluate(() => window.__lattice.S.spider);
  if (node !== zx.v) problems.push(`3D: clicking the node of spider ${zx.v} selected ${node}`);
  await page.locator('input[data-k="zx"]').first().uncheck();
  const box = await cv.boundingBox();
  await page.mouse.move(box.x + 200, box.y + 200); await page.mouse.down(); await page.mouse.move(box.x + 260, box.y + 230); await page.mouse.up();
  await page.mouse.wheel(0, -300);
  await page.keyboard.press("Escape");
  return blocks;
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
    await page.waitForFunction(() => window.__lattice && window.__lattice.S.runs.length > 0);
    const problems = [];
    let what = "";
    try { what = await checkLayers(page, problems); }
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
