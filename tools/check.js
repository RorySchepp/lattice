// Headless check of viewer pages written by `weave viz`.
//
//   node check.js PAGE.html... [--shot DIR]
//
// Viewer: no script errors while it replays every step in every view;
// clicks on each view work; selecting a spider shows in the selection panel;
// clicking a spider in the diagram selects it; a page with checker findings
// opens at the first one; the 3D view draws all blocks or those of a window of
// steps, and selects a spider by clicking its block, or a wire by its Hadamard;
// the time rows; the export page. Exits 1 on failure.

const { chromium } = require("playwright");
const path = require("path");

// Open a page as a person does, and what is below the board, and wait until it is drawn.
async function openTab(page, tab, low) {
  await page.click(`#tabs [data-tab="${tab}"]`);
  if (low) await page.locator(`[data-low-tab="${low}"]`).first().click();
  await drawn(page);
}

async function checkLayers(page, problems) {
  const info = await page.evaluate(() => {
    const { S } = window.__lattice;
    const r = S.runs.find((r) => r.findings && r.findings.length);
    return { max: S.maxStep, runs: S.runs.length, step: S.step, fault: S.fault, first: r ? r.findings[0] : null };
  });
  if (!info.first && info.step !== info.max - 1) problems.push(`opened at step ${info.step}, not at the last`);
  if (info.first) {
    if (!info.fault) problems.push("has findings but did not open at one");
    if (!(await page.locator(".fault-banner").count())) problems.push("no fault banner");
  }
  await openTab(page, "board", "circuit");
  const circ = await page.evaluate(() => window.__lattice.S.runs.map((r, i) => {
    const cv = document.querySelectorAll('canvas[data-k="circuit"]')[i];
    return { has: !!r.circuit, gates: r.circuit ? r.circuit.gates.length : 0, shown: cv && cv.style.display !== "none" && cv.width > 0 };
  }));
  for (const c of circ) if (c.has && (!c.shown || !c.gates)) problems.push("circuit not drawn");
  // Its size slider scales it, and at the largest the last gate can be scrolled to and pointed at.
  if (circ[0].has) {
    const big = await page.evaluate(async () => {
      const { S, render, views } = window.__lattice, v = views[0], C = S.runs[0].circuit, frame = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
      const was = v.circuit.clientHeight, set = async (x) => { v.circzoom.value = x; v.circzoom.dispatchEvent(new Event("input")); await frame(); };
      await set(150);
      const tall = v.circuit.clientHeight, box = v.circuit.closest(".scroll"); box.scrollLeft = 1e9; await frame();
      const gt = C.gates.find((x) => x.col === C.cols - 1), G = v.circGeo, rect = v.circuit.getBoundingClientRect();
      const x = rect.left + (G.left + (gt.col + 0.5) * G.colW - G.sx) * G.zoom, y = rect.top + (G.top + gt.qubits[0] * G.rowH) * G.zoom;
      v.circuit.dispatchEvent(new MouseEvent("mousemove", { clientX: x, clientY: y }));
      const tip = document.getElementById("tooltip").textContent, seen = x < box.getBoundingClientRect().right;
      v.circuit.dispatchEvent(new MouseEvent("mouseleave")); box.scrollLeft = 0; await set(100);
      return { ok: Math.abs(tall - 1.5 * was) < 3 && v.circuit.clientHeight === was, seen, tip, name: gt.name };
    });
    if (!big.ok) problems.push("the circuit's size slider does not scale it");
    if (!big.seen || !big.tip.startsWith(big.name)) problems.push(`the circuit's last gate, ${big.name}, cannot be pointed at when enlarged`);
  }
  // Each run's step-1 instructions are listed.
  const ops = await page.evaluate(() => { const { S, render } = window.__lattice; S.step = 1; render(); return S.runs.map((r) => r.instr.get(1)?.length || 0); });
  await page.waitForTimeout(50);
  for (let ri = 0; ri < ops.length; ri++) {
    const shown = await page.evaluate((ri) => document.querySelectorAll('[data-k="instr"]')[ri].textContent.length, ri);
    if (!ops[ri] || shown < 20) problems.push(`run ${ri}: step 1's instructions not shown`);
  }
  // A step with a correction beyond its spider lists it, and picks it on a click.
  const fixStep = await page.evaluate(() => { const { S, render } = window.__lattice, r = S.runs[0]; const s = [...r.hard.keys()].find((s) => r.hard.get(s).some((x) => !x.fix && x.paulis.some((p) => p.spider !== x.spider))); if (s != null) { S.step = s; render(); } return s ?? null; });
  if (fixStep != null) {
    await drawn(page);
    const want = await page.evaluate(() => { const { S } = window.__lattice; return S.runs[0].hard.get(S.step).length; });
    const rows = page.locator('[data-k="corr"]').first().locator("li");
    if (await rows.count() !== want) problems.push(`step ${fixStep} lists ${await rows.count()} corrections, not ${want}`);
    await page.evaluate(() => document.querySelector('[data-k="corr"] li').click());
    await drawn(page);
    if (await page.locator('[data-k="corr"] li.current').count() !== 1) problems.push("clicking a correction does not pick it");
    await page.evaluate(() => { window.__lattice.S.fix = null; });
  }
  // The board: every merge is blue, but cells there in this step only are one
  // ancilla where they are joined; a T port is outside the board, and its tile
  // an ancilla only while a state comes in.
  await openTab(page, "board");
  problems.push(...await page.evaluate(async () => {
    const { S, render, views } = window.__lattice, r = S.runs[0], v = views[0], bad = [], was = S.step;
    const frame = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    const rgb = (name) => { const h = getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim(); return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)).join(); };
    const col = Object.fromEntries(["--b-merge", "--b-brief", "--b-patch", "--b-board"].map((k) => [k, rgb(k)]));
    const busy = [...new Set([1, r.N, ...r.sch.injections.filter((x) => x.kind === "T").slice(0, 3).map((x) => x.cell[2]), Math.ceil(r.N / 2)])];
    for (const s of busy) {
      S.step = s; render(); await frame();
      const d = window.devicePixelRatio || 1, g = v.board.getContext("2d"), at = (x, y) => [...g.getImageData(Math.round((v.ox + x * v.ts) * d), Math.round((v.oy + y * v.ts) * d), 1, 1).data].slice(0, 3).join();
      const mid = (a, b) => [((a % r.W) + (b % r.W) + 1) / 2, (Math.floor(a / r.W) + Math.floor(b / r.W) + 1) / 2];
      const stays = (t) => r.stays(s, t);
      for (const p of r.pipes[s]) {
        const want = stays(p.a) || stays(p.b) ? "--b-merge" : "--b-brief";
        if (at(...mid(p.a, p.b)) !== col[want]) bad.push(`board, step ${s}: tiles ${p.a} and ${p.b} are not joined in ${want}`);
      }
      const taken = new Set(r.inj[s].filter((x) => x.kind === "T").map((x) => x.from));
      for (const x of r.inj[s]) if (at(...mid(x.from, x.at)) !== col[x.kind === "T" && !stays(x.at) ? "--b-brief" : "--b-merge"]) bad.push(`board, step ${s}: a ${x.kind} state is not merged with its spider`);
      r.ports.forEach((f, i) => {
        const p = v.ports[i];
        if (!p !== !taken.has(f.pos)) bad.push(`board, step ${s}: T port ${i} is ${p ? "drawn though not" : "not drawn though"} in use`);
        if (!p) return;
        const W = v.ox + r.W * v.ts, H = v.oy + r.H * v.ts, x = p.x + p.w / 2, y = p.y + p.h / 2;
        if (x > v.ox && x < W && y > v.oy && y < H) bad.push(`board: T port ${i} is on the board`);
        const [px, py] = [f.pos % r.W + 0.5, Math.floor(f.pos / r.W) + 0.5], [qx, qy] = [(p.x + p.w / 2 - v.ox) / v.ts, (p.y + p.h / 2 - v.oy) / v.ts];
        if (taken.has(f.pos) && at((px + qx) / 2, (py + qy) / 2) !== col["--b-merge"]) bad.push(`board, step ${s}: the state of T port ${i} is not merged with its ancilla`);
        const want = taken.has(f.pos) ? "--b-brief" : r.layers[s].has(f.pos) || r.inj[s].some((q) => q.from === f.pos) ? null : "--b-board";
        if (want && at((f.pos % r.W) + 0.3, Math.floor(f.pos / r.W) + 0.3) !== col[want]) bad.push(`board, step ${s}: the tile of T port ${i} is not drawn as ${want}`);
      });
    }
    S.step = was; render(); await frame();
    return bad.slice(0, 5);
  }));
  // The ZX view: every spider, wire, input and output; inputs down the left and
  // outputs down the right in the order of the qubits; no two in one place, no
  // spider at an end; in the same places at every step.
  await openTab(page, "model");
  await page.evaluate(() => document.fonts.ready); await drawn(page);
  problems.push(...await page.evaluate(async () => {
    const { S, render, views } = window.__lattice, r = S.runs[0], v = views[0], d = r.sch.diagram, L = r.zx, P = v.diagPos, bad = [];
    const frame = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    const total = r.n + d.inputs.length + d.outputs.length;
    if (L.x.length !== total || L.wires.length !== r.wires.length + d.inputs.length + d.outputs.length) bad.push("ZX view: a spider, wire, input or output is missing");
    if (L.wires.some(([a, b, had], i) => i < r.wires.length && `${[a, b, had]}` !== `${r.wires[i]}`)) bad.push("ZX view: a wire is not the diagram's");
    const end = L.ends.map((e, i) => ({ ...e, x: L.x[r.n + i], y: L.y[r.n + i] }));
    for (const out of [false, true]) {
      const col = end.filter((e) => e.out === out).sort((a, b) => a.q - b.q);
      if (col.some((e, i) => e.x !== (out ? L.cols : -1) || (i && e.y <= col[i - 1].y))) bad.push(`ZX view: the ${out ? "outputs" : "inputs"} are not in a column in order`);
    }
    for (let a = 0; a < r.n; a++) {
      if (!(L.x[a] >= 0 && L.x[a] < L.cols && L.y[a] >= 0 && L.y[a] <= L.rows - 1)) bad.push(`ZX view: spider ${a} is not between the ends`);
      for (let b = 0; b < a; b++) if (Math.hypot(P.X(a) - P.X(b), P.Y(a) - P.Y(b)) < 2 * P.rad) bad.push(`ZX view: spiders ${a} and ${b} overlap`);
    }
    render(); await frame();
    const where = () => L.x.map((_, a) => `${v.diagPos.X(a)},${v.diagPos.Y(a)}`).join(), was = where(), step = S.step; S.step = 1; render(); await frame();
    if (where() !== was) bad.push("ZX view: moves with the step");
    S.step = step; render(); await frame();
    return bad;
  }));
  // The Steps view: every node that does something, result, state and correction is drawn, no two
  // nodes or corrections are in one place, a picked result shows only what it
  // reaches, and a click on a spider selects it.
  await openTab(page, "board", "steps");
  const stepsTab = await page.evaluate(async () => {
    const { S, render, views } = window.__lattice, r = S.runs[0], v = views[0], bad = [];
    const frame = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    if (r.steps.error) return ["Steps view: " + r.steps.error];
    const { D, L } = r.steps, all = (q) => v.steps.querySelectorAll(q);
    const pills = D.vars.reduce((n, x) => n + x.pills.length, 0) + D.states.length + [...L.cols.values()].reduce((n, c) => n + [...c.to.values()].reduce((m, q) => m + q.x + q.z, 0), 0);
    const dots = L.ys.reduce((n, l, i) => n + (L.idle[i] ? 0 : l.length), 0);
    if (all("circle.z").length !== dots || all("rect.z, rect.x").length !== pills) bad.push(`Steps view: drew ${all("circle.z").length} nodes and ${all("rect.z, rect.x").length} spiders on them, not ${dots} and ${pills}`);
    if (D.nodes.some((n) => !D.nodes.some((m, i) => m.v === n.v && !L.idle[i]))) bad.push("Steps view: a spider has no node");
    if (/NaN|undefined/.test(v.steps.innerHTML)) bad.push("Steps view: something has no place");
    const spots = [...all("circle.z")].map((c) => c.getAttribute("cx") + "," + c.getAttribute("cy"));
    if (new Set(spots).size !== spots.length) bad.push("Steps view: nodes overlap");
    // Plain wires are straight along a row, and each two dots of one spider are
    // joined, past all others and with no other wire in the same lane.
    if ([...all("path.plain")].some((w) => !w.closest("[data-v], .join") && !/^M[\d.]+ [\d.]+(H[\d.]+|L[\d.]+ [\d.]+H[\d.]+)$/.test(w.getAttribute("d")))) bad.push("Steps view: a plain wire is not straight");
    // No wire runs over a label: of those on a node, each that is drawn after a label starts past it.
    const order = [...all("path.plain, rect.z")], firstPill = order.findIndex((e) => e.tagName === "rect" && e.closest(".v:not([data-s])")), hang = D.vars.flatMap((x) => x.pills.filter((p) => p.kind === "node")).length;
    if (hang && order.slice(firstPill).some((e) => e.tagName === "path" && /L[\d.]+ [\d.]+H/.test(e.getAttribute("d")) && e.closest(".v"))) bad.push("Steps view: a wire runs over a result");
    if (all(".join").length !== L.ys.reduce((n, l) => n + l.length - 1, 0)) bad.push("Steps view: a merge is not drawn");
    const lanes = new Map();
    for (const [n, a, b, lane] of [...L.joins.map((q) => [q.n, q.a, q.b, q.lane]), ...D.blue.flatMap((e, i) => (e ? [[e.a, Math.min(...L.hadY[i]), Math.max(...L.hadY[i]), L.lane[i]]] : []))]) {
      const k = D.nodes[n].t + "," + lane, l = lanes.get(k) || []; lanes.set(k, l);
      if (!(lane > 15) || l.some(([c, d]) => a < d && c < b)) bad.push(`Steps view: wires run over each other or a spider in step ${D.nodes[n].t}`);
      l.push([a, b]);
    }
    // A Hadamard box on each such wire, past the results on both sides of it.
    const hads = D.blue.filter((e) => e).length, boxes = [...all(".hbox")], ends = [...D.ins, ...D.outs].filter((q) => q.had).length;
    if (boxes.length !== hads + ends) bad.push(`Steps view: drew ${boxes.length} Hadamard boxes, not ${hads + ends}`);
    for (const b of boxes) {
      const h = b.closest("g").dataset.h, Y = +b.getAttribute("y") + 6.5; if (h == null) continue;
      const [lo, hi] = [...L.hadY[h]].sort((p, q) => p - q), on = D.vars.flatMap((x) => x.pills.filter((p) => p.kind === "blue" && p.i === +h));
      if (!(Y > lo + 15 && Y < hi - 15) || on.some((p) => (p.y - Y) * p.dir > -15)) bad.push(`Steps view: the Hadamard box of wire ${h} is on the wrong side of a result or on a spider`);
    }
    // Time runs to the right: each correction comes after its measurement.
    for (const x of D.vars) for (const c of L.cols.values()) if (c.to.size && c.m.includes(x.id) && x.pills.some((p) => p.x >= c.x)) bad.push(`Steps view: a correction for ${x.id} is not after it`);
    // A classical wire goes on to a use: one with none beyond its own state ends there.
    for (const c of L.cols.values()) if (c.m.length === 1 && !c.to.size && c.fix.length) {
      const id = c.m[0], n = L.byId.get(id).node; if (c.fix.some((i) => L.chain[i].n !== n) || [...L.cols.values()].some((o) => o.m.length > 1 && o.m.includes(id))) continue;
      const wire = v.steps.querySelector(`.bitwire[data-v="${id}"] .bit`);
      const uses = [...all(".v")].filter((g) => g.dataset.v.split(" ").includes(id)).flatMap((g) => [...g.querySelectorAll("rect")].map((q) => +q.getAttribute("x") + +q.getAttribute("width")));
      const box = wire && (() => { let hi = -Infinity; for (let k = 0, len = wire.getTotalLength(); k <= 60; k++) hi = Math.max(hi, wire.getPointAtLength((len * k) / 60).x); return hi; })();
      if (!wire || box > Math.max(...uses)) bad.push(`Steps view: the classical wire of ${id} runs on past its last use`);
    }
    const places = D.vars.flatMap((x) => x.pills.map((p) => p.x + "," + p.y));
    if (new Set(places).size !== places.length) bad.push("Steps view: results overlap");
    // A wire that splits only later in the picture may carry one correction for two.
    const sites = new Map();
    for (const c of L.cols.values()) for (const q of c.to.values()) { const k = c.x + "," + L.rowEnd(q.e); if (sites.has(k) && sites.get(k) !== q.n) bad.push("Steps view: corrections overlap"); sites.set(k, q.n); }
    if (D.vars.length) {
      const x = D.vars[0]; S.fix = { run: 0, id: x.id }; render(); await frame();
      const lit = [...all(".v:not(.dim)")];
      if (!lit.length || lit.some((g) => !g.dataset.v.split(" ").includes(x.id))) bad.push("Steps view: a picked result does not stand out");
      if (!v.stepsinfo.textContent.includes(x.id)) bad.push("Steps view: a picked result is not explained");
      S.fix = null;
    }
    // Classical wires are shown for the picked result only, or all if asked for.
    const wiresSeen = () => [...all(".bitwire")].filter((g) => getComputedStyle(g).display !== "none"), total = all(".bitwire").length;
    render(); await frame();
    if (wiresSeen().length) bad.push("Steps view: classical wires shown with nothing picked");
    for (const x of D.vars.slice(0, 10)) {
      S.fix = { run: 0, id: x.id }; render();
      if (wiresSeen().some((g) => !g.dataset.v.split(" ").includes(x.id)) || (D.to.some((q) => q.m.includes(x.id)) && !wiresSeen().length)) bad.push(`Steps view: not just the classical wires of ${x.id}`);
      S.fix = null;
    }
    v.stepswires.click(); await frame();
    if (wiresSeen().length !== total) bad.push("Steps view: not all classical wires shown when asked for");
    v.stepswires.click(); await frame();
    // With a result picked, the Hadamard wires its X's go through stand out.
    for (const x of D.vars.slice(0, 40)) {
      S.fix = { run: 0, id: x.id }; render();
      const lit = [...all("[data-h]:not(.dim)")].map((g) => [+g.dataset.s, +g.dataset.r]), v = (i) => D.nodes[i].v, to = D.to.filter((q) => q.m.length === 1 && q.m[0] === x.id);
      for (const q of to) if (v(q.n) !== v(x.node) && q.pauli === (q.e[0] === "output" && D.outs[q.e[1]].had ? "Z" : "X")) for (const e of D.blue) if (e && D.nodes[e.a].t <= x.t && [v(e.a), v(e.b)].includes(v(q.n)) && [v(e.a), v(e.b)].includes(v(x.node)) && !lit.some((l) => l.includes(v(q.n)) && l.includes(v(x.node)))) bad.push(`Steps view: the wire that ${x.id} is corrected through is not shown`);
      S.fix = null;
    }
    render();
    const n = all(".n")[0]; n.dispatchEvent(new MouseEvent("click", { bubbles: true })); await frame();
    if (S.spider !== D.nodes[+n.dataset.n].v) bad.push("Steps view: a click does not select the spider");
    S.spider = null; render(); await frame();
    if (all(".dim").length) bad.push("Steps view: still dimmed with nothing picked");
    return bad;
  });
  problems.push(...stepsTab);
  // LaTeX: each kind is written, and a board has the tiles, ancillas, merges and T ports of its step.
  const tex = await page.evaluate(() => {
    const { S, texOf } = window.__lattice, r = S.runs[0], bad = [], o = { run: 0, whole: true, grey: false, width: 1, from: 1, to: 1, per: 24, classical: true };
    for (const what of ["circuit", "diagram", "steps", "table"]) {
      if (what === "circuit" && !r.circuit) continue;
      const { text } = texOf(what, S.runs, o), braces = text.replace(/\\[{}]/g, "").match(/[{}]/g);
      if (!/\\begin\{(quantikz|tikzpicture|tabular)\}/.test(text) || /undefined|NaN/.test(text) || braces.filter((c) => c === "{").length * 2 !== braces.length) bad.push(`LaTeX: the ${what} is not written well`);
    }
    // The tiles of a list, and the pairs of neighbours that its paths join.
    const read = (list) => {
      const tiles = new Set(), pairs = new Set(); let at = null, end = 0;
      for (const m of list.matchAll(/\((-?\d+),(-?\d+)\)/g)) {
        const to = [+m[1], +m[2]], path = at && list.slice(end, m.index).trim() === "--"; end = m.index + m[0].length;
        while (path && String(at) !== String(to)) { const next = at.map((v, i) => v + Math.sign(to[i] - v)); pairs.add([at, next].map(String).sort().join(" ")); tiles.add(String(next)); at = next; }
        tiles.add(String(to)); at = to;
      }
      return [tiles, pairs];
    };
    const same = (a, b) => a.size === b.size && [...a].every((x) => b.has(x)), name = (t) => `${t % r.W},${Math.floor(t / r.W)}`;
    for (let s = 1; s <= r.N && bad.length < 5; s++) {
      const { text } = texOf("board", S.runs, { ...o, from: s, to: s }), seen = { patch: new Set(), ancilla: new Set(), joined: new Set(), merge: new Set(), port: new Set() };
      for (const [, k, args] of text.matchAll(/\\(patch|qubit|ystate|ancilla|merge|port)((?:\[[^\]]*\])?(?:\{[^}]*\})+)/g)) {
        const [tiles, pairs] = read(/\{([^{}]*)\}$/.exec(args)[1]), into = k === "qubit" || k === "ystate" ? "patch" : k;
        for (const t of k === "merge" ? pairs : tiles) seen[into].add(t);
        if (k === "ancilla") for (const p of pairs) seen.joined.add(p);
      }
      const B = boardOf(r, s), pair = (a, b) => [name(a), name(b)].sort().join(" "), out = (t) => { const d = outerSide(r, t); return `${(t % r.W) + [1, -1, 0, 0][d]},${Math.floor(t / r.W) + [0, 0, 1, -1][d]}`; };
      const want = {
        patch: new Set([...[...B.cells.keys()].filter((t) => !B.ancilla.has(t)), ...B.inj.filter((x) => x.kind !== "T").map((x) => x.from)].map(name)), ancilla: new Set([...B.ancilla.keys()].map(name)),
        joined: new Set([...B.joined].map((k) => pair(...k.split(",").map(Number)))), port: new Set([...B.way.keys()].map(out)),
        merge: new Set([...B.merged.map(([a, b]) => pair(a, b)), ...[...B.way.keys()].map((t) => [name(t), out(t)].sort().join(" "))]),
      };
      for (const k in want) if (!same(want[k], seen[k])) bad.push(`LaTeX: the board of step ${s} has other ${k} tiles`);
    }
    return bad;
  });
  problems.push(...tex);
  // Replay every step on every page. Only the open one is drawn.
  const t0 = Date.now();
  await page.evaluate(() => { const { S, render } = window.__lattice; for (const [tab, low] of [["model", "time"], ["board", "steps"], ["board", "circuit"], ["board", "time"]]) { S.tab = tab; S.low = low; for (let s = 0; s <= S.maxStep; s++) { S.step = s; render(); } } });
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
  for (const [k, tab] of [["board", "board"], ["st", "board"], ["use", "board"], ["diagram", "model"]]) {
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
    S.tab = "board"; S.step = s; S.spider = c.v; S.tile = { run: 0, t }; render();
    return { spider: c.v, x: t % r.W, y: Math.floor(t / r.W), txt: "" };
  });
  await drawn(page);
  if (sel) sel.txt = await page.locator('[data-k="selection"]').first().textContent();
  if (sel && !(sel.txt.includes(`Spider ${sel.spider}`) && sel.txt.includes(`Tile (${sel.x}, ${sel.y})`))) problems.push("selection panel does not follow the selection");
  // A click on a merge tells of its wire.
  const merge = await page.evaluate(async () => {
    const { S, render, views } = window.__lattice, r = S.runs[0], v = views[0], s = r.pipes.findIndex((l) => l && l.some((p) => p.wire != null && (r.stays(r.pipes.indexOf(l), p.a) || r.stays(r.pipes.indexOf(l), p.b))));
    if (s < 1) return null;
    S.step = s; render(); await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    const p = r.pipes[s].find((p) => p.wire != null && (r.stays(s, p.a) || r.stays(s, p.b))), q = v.board.getBoundingClientRect(), mid = (f) => (f(p.a) + f(p.b) + 1) / 2;
    v.board.dispatchEvent(new MouseEvent("click", { clientX: q.left + v.ox + v.ts * mid((t) => t % r.W) + 1, clientY: q.top + v.oy + v.ts * mid((t) => Math.floor(t / r.W)) + 1 }));
    await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    return { wire: p.wire, text: v.selection.textContent };
  });
  if (merge && !merge.text.includes(`merge, wire ${merge.wire}`)) problems.push(`clicking the merge of wire ${merge.wire} shows "${merge.text}"`);
  // Click the spider in the diagram with most room around it.
  await openTab(page, "model");
  await page.locator('canvas[data-k="diagram"]').first().evaluate((el) => el.scrollIntoView({ block: "center" }));
  const target = await page.evaluate(async () => {
    const { S, views } = window.__lattice, r = S.runs[0], P = { X: (v) => views[0].diagPos.X(v), Y: (v) => views[0].diagPos.Y(v) };
    const cv = document.querySelector('canvas[data-k="diagram"]'); let rect = cv.getBoundingClientRect();
    const X = (v) => rect.left + P.X(v), Y = (v) => rect.top + P.Y(v);
    let best = 0, room = -1;
    for (let v = 0; v < r.n; v++) {
      let near = Infinity;
      for (let u = 0; u < r.n; u++) if (u !== v) near = Math.min(near, Math.hypot(X(u) - X(v), Y(u) - Y(v)));
      if (near > room) { room = near; best = v; }
    }
    // Scrolled to, as a large diagram does not fit.
    const box = cv.closest(".zx-box"); box.scrollLeft += P.X(best) - box.clientWidth / 2; box.scrollTop += P.Y(best) - box.clientHeight / 2;
    await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok))); rect = cv.getBoundingClientRect();
    return { v: best, x: X(best), y: Y(best) };
  });
  await page.mouse.click(target.x, target.y); await drawn(page);
  const picked = await page.evaluate(() => window.__lattice.S.spider);
  if (picked !== target.v) problems.push(`clicking spider ${target.v} in the diagram selected ${picked}`);
  // It is what the 3D view shows and what the time rows mark, and pointing alone does nothing.
  problems.push(...await page.evaluate(async (v) => {
    const { S, views } = window.__lattice, view = views[0], r = S.runs[0], bad = [];
    if (view.v3shown.sel !== v || !view.v3geo.some((b) => b.rl === "other")) bad.push("the 3D view does not show the spider picked in the ZX diagram");
    if (!view.info.textContent.startsWith(`Spider ${v}`)) bad.push("the bar does not tell of the spider picked");
    const y = r.lineOf.get(v) * view.timeGeo.rowH - view.timeGeo.sy;
    if (y < 0 || y + view.timeGeo.rowH > view.timeGeo.end + 1) bad.push("the picked spider's time row is not in sight");
    const was = view.diagram.toDataURL(), at = view.diagram.getBoundingClientRect();
    for (const cv of [view.diagram, view.v3, view.time]) cv.dispatchEvent(new PointerEvent("pointermove", { clientX: at.left + 60, clientY: at.top + 60 }));
    view.diagram.dispatchEvent(new MouseEvent("mousemove", { clientX: at.left + 60, clientY: at.top + 60 })); await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    if (view.diagram.toDataURL() !== was || getComputedStyle(document.getElementById("tooltip")).display !== "none") bad.push("pointing changes the picture");
    return bad;
  }, target.v));
  await checkTime(page, problems);
  const blocks = await check3d(page, problems);
  await checkExport(page, problems);
  return `${info.runs} run(s), ${info.max} steps, ${msPerStep.toFixed(1)} ms per step, 3D ${blocks} blocks${info.first ? `, opened at ${info.first.rule}` : ""}`;
}

// Wait until what was asked for is on the page (render() draws in the next frame).
const drawn = (page) => page.evaluate(() => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok))));

// The time rows: one for each spider, a click on it selects it; a click on a step's
// number goes there, and a drag along them is the 3D window.
async function checkTime(page, problems) {
  const spot = () => page.evaluate(() => { const v = window.__lattice.views[0], r = window.__lattice.S.runs[0], q = v.time.getBoundingClientRect(), G = v.timeGeo; return { left: q.left + G.left, top: q.top, sx: G.sx, end: G.end, sy: G.sy, rowH: G.rowH, N: r.N, lines: r.lines, n: r.sch.spiders.filter((s) => s.cells.length).length }; });
  await page.evaluate(() => { const v = window.__lattice.views[0]; v.time.closest(".rows").scrollTop = 0; }); await drawn(page);
  const g = await spot(), x = (s) => g.left + (s - 0.5) * g.sx;
  if (g.lines.length !== g.n || new Set(g.lines).size !== g.n) problems.push(`time: ${g.lines.length} rows for ${g.n} spiders`);
  await page.mouse.click(x(1), g.top + 1.5 * g.rowH); await drawn(page);
  const got = await page.evaluate(() => window.__lattice.S.spider);
  if (got !== g.lines[1]) problems.push(`time: a click on the row of spider ${g.lines[1]} selected ${got}`);
  await page.mouse.click(x(1), g.top + g.end + 10); await drawn(page);
  if (await page.evaluate(() => window.__lattice.S.step) !== 1) problems.push("time: a click on step 1 does not go there");
  if (g.N > 3) {
    await page.mouse.move(x(2), g.top + g.end + 10); await page.mouse.down(); await page.mouse.move(x(g.N - 1), g.top + g.end + 10, { steps: 3 }); await page.mouse.up(); await drawn(page);
    const w = await page.evaluate(() => window.__lattice.views[0].slice);
    if (w[0] !== 2 || w[1] !== g.N - 1) problems.push(`time: a drag from step 2 to ${g.N - 1} shows ${w.join(" to ")}`);
  }
  await page.locator('[data-window]').first().click(); await drawn(page);
  const fit = await page.evaluate(() => { const { S, views } = window.__lattice, r = S.runs[0]; return `${views[0].slice}` === `${[r.firstStep[S.spider], r.lastStep[S.spider]]}`; });
  if (!fit) problems.push("the 3D view does not zoom to the spider's steps");
  await page.locator('button[data-k="whole"]').first().click(); await drawn(page);
}

// The export page: each kind of figure is written; without a server it says why there is no PDF.
async function checkExport(page, problems) {
  await openTab(page, "export");
  const has = await page.evaluate(() => !!window.__lattice.S.runs[0].circuit);
  for (const k of ["diagram", ...(has ? ["circuit"] : []), "board", "steps", "table"]) {
    await page.click(`[data-kind="${k}"]`);
    const got = await page.evaluate(() => { const q = (k) => document.querySelector(`#tex [data-t="${k}"]`); return { code: q("code").value, why: q("none").textContent, pdf: !q("pdf").hidden }; });
    if (!got.code.includes("\\begin{") || got.pdf || !/weave serve/.test(got.why)) problems.push(`export: the ${k} has no code, or does not say why there is no PDF ("${got.why}")`);
  }
  for (const k of ["picture", "film"]) {
    await page.click(`[data-kind="${k}"]`); await drawn(page);
    if (!(await page.locator('button[data-k="blendsave"]').first().isVisible()) || await page.locator('button[data-k="blendrun"]').first().isVisible() || !(await page.locator('img[data-k="blendimg"]').first().isVisible())) problems.push(`export: a saved page offers no Blender script or preview of the ${k}, or to render it`);
  }
  await page.click('[data-kind="file"]');
  if (!(await page.locator("#export").isVisible())) problems.push("export: no schedule file to save");
  await openTab(page, "model");
}

// The 3D view: all blocks whatever the step, a click on a block selects its
// spider, which stays pickable through its neighbours.
async function check3d(page, problems) {
  const cv = page.locator('canvas[data-k="v3"]').first();
  await openTab(page, "model");
  await cv.evaluate((el) => el.scrollIntoView({ block: "center" }));
  const at = (s) => page.evaluate((s) => { const { S, render } = window.__lattice; S.spider = S.wire = null; S.step = s; render(); }, s);
  await at(1); await drawn(page);
  const early = await page.evaluate(() => { const g = window.__lattice.views[0].v3geo || []; return g.length; });
  const N = await page.evaluate(() => window.__lattice.S.runs[0].N);
  await at(N); await drawn(page);
  const blocks = await page.evaluate(() => (window.__lattice.views[0].v3geo || []).length);
  if (!blocks) { problems.push("3D: no blocks drawn"); return 0; }
  if (early !== blocks) problems.push("3D: not the whole volume at step 1");
  // Each Hadamard is two half bands, or one at an input or output, each state
  // a cell joined to its spider, and every piece's sides have a colour.
  problems.push(...await page.evaluate(() => {
    const { S, views } = window.__lattice, r = S.runs[0], d = r.sch.diagram, g = views[0].v3geo, bad = [];
    const had = 2 * r.sch.wires.filter((e) => r.wires[e.wire][2]).length + [...d.inputs, ...d.outputs].filter((e) => e.hadamard).length, got = g.filter((b) => b.had).length;
    if (got !== had) bad.push(`3D: drew ${got} half Hadamards, not ${had}`);
    if (g.filter((b) => b.label).length !== r.sch.injections.length) bad.push("3D: a state is missing");
    if (r.v3.vox.some((v) => !/^[XZ]{3}$/.test(v.kind) || v.legs.some((l) => { const o = [0, 0, 0]; o[l.d >> 1] = l.d & 1 ? 1 : -1; return l.d < 4 && !r.v3.vox.some((u) => u.x === v.x + o[0] && u.y === v.y + o[1] && u.z === v.z && u.legs.some((k) => k.d === (l.d ^ 1))); }))) bad.push("3D: a pipe has no colour or ends nowhere");
    return bad;
  }));
  // Every pipe is closed or meets another piece, and from above the view
  // is the board, not its mirror image.
  problems.push(...await page.evaluate(() => {
    const { S, views } = window.__lattice, r = S.runs[0], v = views[0], bad = [], was = { ...v.cam };
    const side = (b, q, facing) => { const i = q >> 1, p = [b.x + 0.5, b.y + 0.5, b.z0]; if (i < 2) p[i] += (q & 1 ? b.hi : b.lo)[i]; else p[2] = q & 1 ? b.T1 : b.T0; return [i, (q & 1) ^ facing, ...p.map((x) => x.toFixed(2))].join(); };
    const all = new Set(v.v3geo.flatMap((b) => [0, 1, 2, 3, 4, 5].map((q) => side(b, q, 0))));
    if (v.v3geo.some((b) => b.open.some((on, q) => on && !all.has(side(b, q, 1))))) bad.push("3D: a pipe is open at an end");
    Object.assign(v.cam, { yaw: 0, pitch: -1.5 }); draw3d(r, v);
    const at = (x, y) => v.v3spot({ x, y, T0: 0, T1: 0, lo: [0, 0, 0], hi: [0, 0, 0] });
    if (!(at(1, 0)[0] > at(0, 0)[0] && at(0, 1)[1] > at(0, 0)[1])) bad.push("3D: a mirror image of the board");
    Object.assign(v.cam, was); draw3d(r, v);
    return bad;
  }));
  // The window of steps: only its steps are drawn, by a handle or a typed number.
  problems.push(...await page.evaluate(() => {
    const { S, views } = window.__lattice, N = S.runs[0].N, v = views[0], bad = [];
    const put = (k, x, type) => { v[k].value = x; v[k].dispatchEvent(new Event(type)); draw3d(S.runs[0], v); };
    const want = (a, b, how) => { if (!v.v3geo.length || v.v3geo.some((q) => q.z0 < a || q.z1 > b) || v.v3head.textContent !== (a === 1 && b === N ? `all ${N} steps` : `steps ${a}–${b} of ${N}`) || +v.from.value !== a || +v.to.value !== b) bad.push(`3D: ${how} shows ${v.v3head.textContent}, not ${a} to ${b}`); };
    const a = Math.ceil(N / 3), b = Math.ceil((2 * N) / 3);
    put("from", a, "input"); want(a, N, "the first handle");
    put("tonum", b, "change"); want(a, b, "a typed end");
    put("from", N, "input"); want(N, N, "the first handle past the second");
    put("fromnum", 1, "change"); want(1, N, "a typed start");
    put("to", N, "input"); want(1, N, "the second handle");
    put("from", a, "input"); v.whole.click(); draw3d(S.runs[0], v); want(1, N, "Whole volume");
    return bad;
  }));
  // The graphics card's picture and the one without it show the same sides,
  // and what is picked at a point is what is drawn there.
  problems.push(...await page.evaluate(() => {
    const { S, views } = window.__lattice, r = S.runs[0], v = views[0], bad = [], was = { ...v.cam };
    if (!card()) return ["3D: no WebGL here to test"];
    const hue = ([R, G, B, A]) => (A < 200 ? "none" : B > R + 20 ? "blue" : R - B > 90 && G > R * 0.75 ? "yellow" : R > G + 30 ? "red" : Math.max(R, G, B) < 110 ? "line" : "other");
    for (const yaw of [0.65, 2.4, 4.1, 5.5]) {
      v.cam.yaw = yaw;
      const shot = (flat) => { S.flat = flat; draw3d(r, v); const c = v.v3; return c.getContext("2d").getImageData(0, 0, c.width, c.height); };
      const a = shot(true), b = shot(false), d = a.width / v.v3.clientWidth;
      let seen = 0, off = 0, miss = 0;
      for (let i = 0; i < 3000; i++) {
        const x = Math.floor(a.width * ((i * 0.754877) % 1)), y = Math.floor(a.height * ((i * 0.569841) % 1)), k = 4 * (y * a.width + x), p = hue(a.data.slice(k, k + 4)), q = hue(b.data.slice(k, k + 4));
        if (!["blue", "red"].includes(p) || !["blue", "red"].includes(q)) continue;
        seen++; if (p !== q) off++;
        if (!pick3d(v, x / d, y / d)) miss++;
      }
      if (seen < 50 || off > seen * 0.04 || miss > seen * 0.02) bad.push(`3D: turned to ${yaw}, of ${seen} points ${off} differ without the graphics card and ${miss} cannot be picked`);
    }
    S.flat = false; Object.assign(v.cam, was); draw3d(r, v);
    return bad;
  }));
  const target = await page.evaluate(() => {
    const view = window.__lattice.views[0], r = view.v3.getBoundingClientRect(), b = view.v3geo.find((b) => !b.had && pick3d(view, ...view.v3spot(b)) === b), [x, y] = view.v3spot(b);
    return { x: r.left + x, y: r.top + y, v: b.v.spider };
  });
  await page.mouse.click(target.x, target.y);
  await drawn(page);
  const got = await page.evaluate(() => window.__lattice.S.spider);
  if (got !== target.v) problems.push(`3D: clicking a block of spider ${target.v} selected ${got}`);
  // All but it and its own Hadamards, both halves of each, fade.
  problems.push(...await page.evaluate((v) => {
    const { S, views } = window.__lattice, r = S.runs[0], d = r.sch.diagram, g = views[0].v3geo, bad = [], ends = [...d.inputs, ...d.outputs];
    if (g.some((b) => !b.had && (b.rl === "sel") !== (b.v.spider === v)) || !g.some((b) => !b.had && b.rl === "sel")) bad.push("3D: not just the other spiders fade");
    const own = 2 * r.sch.wires.filter((e) => { const w = r.wires[e.wire]; return w[2] && (w[0] === v || w[1] === v); }).length + ends.filter((e) => e.hadamard && e.spider === v).length, hads = g.filter((b) => b.had && b.rl === "sel").length;
    if (hads !== own) bad.push(`3D: ${hads} half Hadamards stay with spider ${v}, not ${own}`);
    return bad;
  }, target.v));
  // The Blender script has these pieces, the others faded; what it was given is
  // read back from the script's text.
  problems.push(...await page.evaluate((v) => {
    const { S, views, blenderScene, blenderText } = window.__lattice, r = S.runs[0], view = views[0], bad = [], s = blenderScene(r, view), g = view.v3geo;
    const text = blenderText(s), line = text.match(/^SCENE = json\.loads\((.*)\)$/m);
    if (!line || JSON.stringify(JSON.parse(JSON.parse(line[1]))) !== JSON.stringify(s)) bad.push("3D: the Blender script does not hold its scene");
    if (s.boxes.length !== g.length || s.boxes.filter((b) => b[10]).length !== g.filter((b) => b.rl === "other").length) bad.push("3D: the Blender scene has other pieces");
    if (s.labels.length !== g.filter((b) => b.label).length || s.tiles.length !== r.W * r.H) bad.push("3D: the Blender scene lacks a state's name or a tile");
    if (s.boxes.some((b) => b.length !== 11 || b.some((x) => !Number.isFinite(x)) || [0, 1, 2].some((i) => b[i] >= b[i + 3])) || !(s.view.width > 0 && s.view.height > 0)) bad.push("3D: a piece of the Blender scene has no size");
    // An animation is of the window's steps, whatever the current one is, and leaves the view as it was.
    const was = S.step, whole = view.slice, film = (a, b) => {
      view.slice = [a, b]; view.film = true; const f = blenderScene(r, view), q = f.animation, end = b === r.N ? 1 : 0; view.film = false;
      if (q && (q.boards.length !== b - a + 2 + end || (b - a > 1 && new Set(q.boards).size < 3) || !(q.at[0] < 0 && q.at[2] > r.W && q.at[3] > r.H))) bad.push("3D: the animation's board is not the Board page's at each step");
      if (!q || q.steps !== b - a + 1 || q.first !== a || f.boxes.length !== view.v3geo.length || Math.abs(Math.max(...f.boxes.map((b) => b[5])) - q.steps * q.height) > 0.5) bad.push(`3D: the animation is not of steps ${a} to ${b}`);
      if (`${view.slice}` !== `${[a, b]}` || S.step !== 1) bad.push("3D: the animation changes the steps shown");
    };
    S.step = 1; film(1, r.N); film(Math.ceil(r.N / 3), Math.ceil((2 * r.N) / 3)); view.slice = whole; S.step = was; draw3d(r, view);
    if (blenderScene(r, view).animation) bad.push("3D: a picture is an animation");
    return bad;
  }, target.v));
  // A click on a Hadamard selects its wire, and both its spiders stay.
  await at(N); await drawn(page);
  const had = await page.evaluate(() => { const view = window.__lattice.views[0], q = view.v3.getBoundingClientRect(); for (const b of view.v3geo) { if (!b.had || b.to === b.v.spider) continue; const [x, y] = view.v3spot(b); if (pick3d(view, x, y) === b) return { x: q.left + x, y: q.top + y, ends: [b.v.spider, b.to].sort().join() }; } return null; });
  if (had) {
    await page.mouse.click(had.x, had.y); await drawn(page);
    const got = await page.evaluate(() => { const { S, views } = window.__lattice; return S.wire == null ? null : { ends: S.runs[0].wires[S.wire].slice(0, 2).sort().join(), shown: [views[0].v3shown.sel, views[0].v3shown.sel2].sort().join() }; });
    if (!got || got.ends !== had.ends || got.shown !== had.ends) problems.push(`3D: clicking the Hadamard between ${had.ends} selected ${got && got.ends}, shown ${got && got.shown}`);
  }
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
