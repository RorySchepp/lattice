// Headless check of the GUI (`weave serve`): the page loads without script
// errors, and a few compiles (one in safe-pass mode) run through all eight steps, with each step's
// progress shown, a schedule listed and the check passed.
//
//   node check-gui.js http://127.0.0.1:PORT/
//
// Exits 1 on failure.

const { chromium } = require("playwright");

const STEPS = ["input", "zx", "flow", "boards", "orders", "pack", "keep", "check"];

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
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(url);
  await page.waitForFunction(() => document.querySelectorAll("#fixture option").length > 0);
  let bad = 0;
  // Layout: the circuit tabs keep one height whichever is chosen, and the
  // seed boxes are wide enough to read and type in.
  const heights = new Set();
  for (const pane of ["c-example", "c-qasm", "c-random", "c-file"]) {
    await page.click(`[data-pane="${pane}"]`);
    heights.add(Math.round((await page.locator('[data-tabs="circ"]').boundingBox()).height));
  }
  if (heights.size !== 1) { console.log(`FAIL circuit tabs change height: ${[...heights].join(", ")} px`); bad++; }
  await page.click('[data-pane="c-random"]');
  const seedW = (await page.locator("#r-s").boundingBox()).width;
  if (seedW < 80) { console.log(`FAIL the circuit's seed box is ${seedW} px wide`); bad++; }
  await page.selectOption("#order", "shuffled");
  const orderSeedW = (await page.locator("#seed").boundingBox()).width;
  if (orderSeedW < 80) { console.log(`FAIL the order's seed box is ${orderSeedW} px wide`); bad++; }
  await page.selectOption("#order", "all");
  await page.click('[data-pane="c-example"]');
  bad += await compile(page, "example, board search, every order", async () => {});
  bad += await compile(page, "random circuit, new seed, fixed board, shuffled order", async (p) => {
    await p.click('[data-pane="c-random"]');
    const s0 = await p.inputValue("#r-s");
    await p.click('button[data-seed="r-s"]');
    if ((await p.inputValue("#r-s")) === s0) errors.push("New seed did not change the circuit's seed");
    await p.selectOption("#b-kind", "family");
    await p.click("#b-more summary");
    await p.selectOption("#b-t-mode", "set");
    await p.fill("#b-t", "2");
    await p.selectOption("#order", "shuffled");
    await p.click('button[data-seed="seed"]');
  });
  bad += await compile(page, "QASM, board search with 2 T factories, greedy, learned routing", async (p) => {
    await p.click('[data-pane="c-qasm"]');
    await p.selectOption("#b-kind", "search");
    await p.selectOption("#order", "greedy");
    await p.selectOption("#routing", "learned");
  });
  bad += await compile(page, "random circuit, safe pass, auto T factories", async (p) => {
    await p.click('[data-pane="c-random"]');
    await p.click('button[data-seed="r-s"]');
    await p.selectOption("#b-kind", "safe");
    await p.selectOption("#b-t-mode", "auto");
    await p.selectOption("#order", "all");
    await p.selectOption("#routing", "shortest");
    for (const id of ["b-safe", "o-safe", "pack-safe"]) {
      if (!(await p.locator(`#${id}`).isVisible())) errors.push(`safe pass: #${id} is not shown`);
    }
    if (await p.locator("#s-fin").isVisible()) errors.push("safe pass: the finalists box is shown");
  });
  const packed = await page.locator("#prog-pack").textContent();
  if (!/safe rules/.test(packed)) { console.log(`FAIL safe pass: the pack step reads "${packed}"`); bad++; }
  const newest = await page.locator("#runs li").first().textContent();
  if (!/safe pass/.test(newest)) { console.log(`FAIL safe pass: the new schedule is "${newest.trim().slice(0, 80)}"`); bad++; }
  for (const e of errors) console.log(`page error: ${e}`);
  await browser.close();
  process.exit(bad || errors.length ? 1 : 0);
})();
