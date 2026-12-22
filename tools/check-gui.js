// Headless check of the GUI (`weave serve`): the page loads without script
// errors, a few compiles run through all eight steps, with each step's
// progress shown, a schedule listed and the check passed, and the options the single pass
// does not use are gone.
//
//   node check-gui.js http://127.0.0.1:PORT/
//
// Exits 1 on failure.

const { chromium } = require("playwright");

const STEPS = ["input", "zx", "flow", "order", "width", "board", "pack", "check"];

async function compile(page, label, setup) {
  const problems = [];
  await setup(page);
  const before = await page.locator("#runs li input[data-sel]").count();
  await page.click("#compile");
  const seen = new Set();
  const t0 = Date.now();
  for (;;) {
    const states = await page.evaluate((steps) => steps.map((k) => document.getElementById(`chip-${k}`).className), STEPS);
    states.forEach((c, i) => seen.add(`${STEPS[i]}:${c.replace("chip", "").trim()}`));
    if (!(await page.locator("#compile").isDisabled())) break;
    if (Date.now() - t0 > 120000) { problems.push("did not finish in 2 minutes"); break; }
    await page.waitForTimeout(100);
  }
  const end = await page.evaluate((steps) => steps.map((k) => [k, document.getElementById(`chip-${k}`).className,
    document.getElementById(`prog-${k}`).textContent]), STEPS);
  for (const [k, cls, detail] of end) {
    if (!/\b(done|skipped)\b/.test(cls)) problems.push(`step ${k} ended as "${cls}": ${detail}`);
    if (/\bdone\b/.test(cls) && !detail) problems.push(`step ${k} shows no detail`);
  }
  const after = await page.locator("#runs li input[data-sel]").count();
  if (after !== before + 1) problems.push(`schedules listed: ${before} then ${after}`);
  const badge = await page.locator("#runs li").first().locator(".badge.err").count();
  if (badge) problems.push("the new schedule failed its check");
  console.log(`${problems.length ? "FAIL" : "ok  "} ${label} (states seen: ${[...seen].filter((s) => /running|waiting/.test(s)).join(", ") || "none live"})`);
  for (const p of problems) console.log(`     ${p}`);
  return problems.length;
}

(async () => {
  const url = process.argv[2];
  const browser = await chromium.launch();
  const page = await browser.newPage({ colorScheme: "dark" }); // white whatever the system's setting
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(url);
  await page.waitForFunction(() => document.querySelectorAll("#fixture option").length > 0);
  let bad = 0;
  // Each step's own settings open by its name; the circuit's by its choice.
  for (const k of ["zx", "order", "board", "pack"]) {
    const opts = page.locator(`[data-step="${k}"] .opts`);
    if (await opts.isVisible()) { console.log(`FAIL the ${k} step starts open`); bad++; }
    await page.click(`[data-step="${k}"] [data-open]`);
    if (!(await opts.isVisible())) { console.log(`FAIL the ${k} step does not open`); bad++; }
  }
  for (const pane of ["c-qasm", "c-random", "c-file", "c-example"]) {
    await page.selectOption("#source", pane);
    if (!(await page.locator(`#${pane}`).isVisible()) || (await page.locator(".pane.on").count()) !== 1) { console.log(`FAIL circuit ${pane} does not show its own settings only`); bad++; }
  }
  // The seed boxes are wide enough to read and type in.
  await page.selectOption("#source", "c-random");
  const seedW = (await page.locator("#r-s").boundingBox()).width;
  if (seedW < 80) { console.log(`FAIL the circuit's seed box is ${seedW} px wide`); bad++; }
  for (const id of ["b-kind", "routing", "s-fin", "b-t-mode", "rt-path", "st-path"]) {
    if (await page.locator(`#${id}`).count()) { console.log(`FAIL the page still has #${id}`); bad++; }
  }
  await page.selectOption("#source", "c-example");
  // White, not off-white, and the learned choices first.
  const bg = await page.evaluate(() => ["body", "aside"].map((q) => getComputedStyle(document.querySelector(q)).backgroundColor));
  if (bg.some((c) => c !== "rgb(255, 255, 255)")) { console.log(`FAIL the page is not white: ${bg.join(", ")}`); bad++; }
  for (const [id, first] of [["order", "auto"], ["board-kind", "learned"], ["route-kind", "learned"]]) {
    const v = await page.inputValue(`#${id}`);
    if (v !== first) { console.log(`FAIL #${id} starts at ${v}, not ${first}`); bad++; }
  }
  // Each choice shows only its own settings; constant weight has none.
  for (const [pick, own] of [["board-kind", { learned: "board-learned", size: "board-size", file: "board-file-row" }],
    ["route-kind", { constant: null, set: "route-set", learned: "route-learned" }],
    ["order", { auto: null, greedy: null, "greedy-random": "seed-row", given: "given-row", learned: "order-model" }]]) {
    for (const [value, shown] of Object.entries(own)) {
      await page.selectOption(`#${pick}`, value);
      for (const id of Object.values(own).filter(Boolean)) {
        if ((await page.locator(`#${id}`).isVisible()) !== (id === shown)) { console.log(`FAIL ${pick} ${value}: #${id} should ${id === shown ? "" : "not "}show`); bad++; }
      }
    }
    await page.selectOption(`#${pick}`, pick === "order" ? "auto" : "learned");
  }
  bad += await compile(page, "example, the defaults", async () => {});
  bad += await compile(page, "random circuit, new seed", async (p) => {
    await p.selectOption("#source", "c-random");
    const s0 = await p.inputValue("#r-s");
    await p.click('button[data-seed="r-s"]');
    if ((await p.inputValue("#r-s")) === s0) errors.push("New seed did not change the circuit's seed");
  });
  bad += await compile(page, "QASM, clifford level", async (p) => {
    await p.selectOption("#source", "c-qasm");
    await p.selectOption("#level", "clifford");
  });
  bad += await compile(page, "example, frontier order", async (p) => {
    await p.selectOption("#source", "c-example");
    await p.selectOption("#order", "frontier");
  });
  bad += await compile(page, "example, learned order, constant weight", async (p) => {
    await p.selectOption("#order", "learned");
    if (!(await p.locator("#o-path").isVisible())) errors.push("learned order: the model file is not shown");
    await p.selectOption("#route-kind", "constant");
  });
  bad += await compile(page, "example, a safe board of my own, set weights", async (p) => {
    await p.selectOption("#board-kind", "size");
    await p.fill("#b-c", "8"); await p.fill("#b-r", "8");
    await p.selectOption("#route-kind", "set");
    await p.fill("#w-0", "2.5");
  });
  // A board with too few slots is refused at the board step, with the reason.
  await page.fill("#b-c", "2"); await page.fill("#b-r", "3");
  await page.click("#compile");
  await page.waitForFunction(() => /error/.test(document.getElementById("chip-board").className), null, { timeout: 60000 });
  const why = await page.locator("#prog-board").textContent();
  if (!/6 slots, needs \d+/.test(why)) { console.log(`FAIL a board that is too small reads "${why}"`); bad++; }
  await page.waitForFunction(() => !document.getElementById("compile").disabled);
  await page.selectOption("#route-kind", "learned");
  bad += await compile(page, "example, best of all input layouts", async (p) => {
    await p.selectOption("#board-kind", "learned");
    await p.selectOption("#inputs", "best");
  });
  const packed = await page.locator("#prog-pack").textContent();
  if (!/inputs: /.test(packed)) { console.log(`FAIL the pack step does not name the best layout: "${packed}"`); bad++; }
  await page.selectOption("#inputs", "spread");
  await page.selectOption("#board-kind", "learned");
  bad += await compile(page, "random circuit, greedy with random ties, new seed", async (p) => {
    await p.selectOption("#source", "c-random");
    await p.selectOption("#order", "greedy-random");
    const w = (await p.locator("#seed").boundingBox()).width;
    if (w < 80) errors.push(`the order's seed box is ${w} px wide`);
    await p.click('button[data-seed="seed"]');
  });
  const named = await page.locator("#runs li").first().textContent();
  if (!/random ties/.test(named)) { console.log(`FAIL the newest schedule does not name its order: "${named.trim().slice(0, 80)}"`); bad++; }
  for (const [k, re] of [["width", /open at once/], ["board", /safe boards/], ["pack", /learned weights/]]) {
    const t = await page.locator(`#prog-${k}`).textContent();
    if (!re.test(t)) { console.log(`FAIL the ${k} step reads "${t}"`); bad++; }
  }
  for (const e of errors) console.log(`page error: ${e}`);
  await browser.close();
  process.exit(bad || errors.length ? 1 : 0);
})();
