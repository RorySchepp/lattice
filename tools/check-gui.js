// Headless check of the GUI (`weave serve`, or the web page of site/): the page loads without script
// errors, a few compiles run through all eight steps, with each step's
// progress shown, a schedule listed and the check passed, and the options the single pass
// does not use are gone.
//
//   node check-gui.js http://127.0.0.1:PORT/ [chromium|firefox|webkit]
//
// Exits 1 on failure.

const { readFileSync } = require("node:fs");
const playwright = require("playwright");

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
  const browser = await playwright[process.argv[3] ?? "chromium"].launch();
  const page = await browser.newPage({ colorScheme: "dark" }); // white whatever the system's setting
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(url);
  await page.waitForFunction(() => document.querySelectorAll("#fixture option").length > 0);
  let bad = 0;
  // Each step's own settings open by its name; the circuit's by its choice.
  for (const k of ["zx", "order", "board", "check"]) {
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
  for (const id of ["t-states", "board-kind", "route-kind", "inputs", "w-path"]) {
    if (await page.locator(`#${id}`).count()) { console.log(`FAIL the page still has #${id}`); bad++; }
  }
  await page.selectOption("#source", "c-example");
  // White, not off-white, and the greedy order first.
  const bg = await page.evaluate(() => ["body", "aside"].map((q) => getComputedStyle(document.querySelector(q)).backgroundColor));
  if (bg.some((c) => c !== "rgb(255, 255, 255)")) { console.log(`FAIL the page is not white: ${bg.join(", ")}`); bad++; }
  // Greedy is the default order; only random ties have a seed.
  if ((await page.inputValue("#order")) !== "greedy") { console.log("FAIL the order does not start at greedy"); bad++; }
  for (const [value, shown] of [["greedy", false], ["greedy-random", true], ["greedy", false]]) {
    await page.selectOption("#order", value);
    if ((await page.locator("#seed-row").isVisible()) !== shown) { console.log(`FAIL order ${value}: the seed should ${shown ? "" : "not "}show`); bad++; }
  }
  bad += await compile(page, "example, the defaults", async () => {});
  const label = await page.locator("#prog-board").textContent();
  if (!/T states free/.test(label)) { console.log(`FAIL the board step reads "${label}": not free T states`); bad++; }
  // Verified unless that is off.
  const proven = () => page.locator("#runs li").first().locator(".badge.ok", { hasText: "= circuit" }).count();
  if (!(await proven())) { console.log("FAIL the schedule is not verified"); bad++; }
  await page.uncheck("#verify");
  bad += await compile(page, "example, not verified", async () => {});
  if (await proven()) { console.log("FAIL a schedule is verified with Verify off"); bad++; }
  await page.check("#verify");
  // Save gives the schedule listed.
  const [saved] = await Promise.all([page.waitForEvent("download"), page.locator('#runs a[href$=".json"] button').first().click()]);
  const file = JSON.parse(readFileSync(await saved.path(), "utf8"));
  const volume = (await page.locator("#runs .vol").first().textContent()).replace(/\D/g, "");
  if (file.format !== "lattice-schedule" || String(file.volume) !== volume) { console.log(`FAIL Save gives ${file.format}, volume ${file.volume}, not ${volume}`); bad++; }
  // The export page compiles a figure as it is chosen, where there is LaTeX, and else says why not.
  const view = page.frameLocator("#viewer");
  await view.locator('[data-tab="export"]').click();
  await view.locator('[data-kind="table"]').click();
  const shown = view.locator('[data-t="pdf"]'), why = view.locator('[data-t="none"]');
  await Promise.race([shown.waitFor({ state: "visible", timeout: 60000 }), why.filter({ hasText: /LaTeX/ }).waitFor({ timeout: 60000 })]).catch(() => { console.log("FAIL the export page shows no PDF and does not say why"); bad++; });
  if (!/begin\{tabular\}/.test(await view.locator('[data-t="code"]').inputValue())) { console.log("FAIL the export page has no code"); bad++; }
  await view.locator('[data-tab="model"]').click();
  // So do the diagram and the viewer page, which shows it without a server.
  for (const [ext, re] of [["zx", /"format": "lattice-diagram"/], ["html", /"format": "lattice-viz"/]]) {
    const [d] = await Promise.all([page.waitForEvent("download"), page.locator(`#runs a[href$=".${ext}"] button`).first().click()]);
    if (!re.test(readFileSync(await d.path(), "utf8"))) { console.log(`FAIL the ${ext} file saved is not one`); bad++; }
  }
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
  bad += await compile(page, "random circuit, greedy with random ties, new seed", async (p) => {
    await p.selectOption("#source", "c-random");
    await p.selectOption("#order", "greedy-random");
    const w = (await p.locator("#seed").boundingBox()).width;
    if (w < 80) errors.push(`the order's seed box is ${w} px wide`);
    await p.click('button[data-seed="seed"]');
  });
  const named = await page.locator("#runs li").first().textContent();
  if (!/random ties/.test(named)) { console.log(`FAIL the newest schedule does not name its order: "${named.trim().slice(0, 80)}"`); bad++; }
  for (const [k, re] of [["width", /open at once/], ["board", /safe boards/], ["pack", /volume \d+/]]) {
    const t = await page.locator(`#prog-${k}`).textContent();
    if (!re.test(t)) { console.log(`FAIL the ${k} step reads "${t}"`); bad++; }
  }
  for (const e of errors) console.log(`page error: ${e}`);
  await browser.close();
  process.exit(bad || errors.length ? 1 : 0);
})();
