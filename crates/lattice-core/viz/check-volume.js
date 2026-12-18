// Volume viewer check: each page loads without errors, draws blocks,
// selects a spider by number and by clicking a block, and builds up by step.
//   node check-volume.js PAGE.html...
const { chromium } = require("playwright");
const path = require("path");

(async () => {
  const browser = await chromium.launch();
  let failed = 0;
  for (const file of process.argv.slice(2)) {
    const page = await browser.newPage({ viewport: { width: 1300, height: 850 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
    await page.goto("file://" + path.resolve(file));
    await page.waitForTimeout(200);
    const fail = (msg) => { errors.push(msg); };
    const blocks = await page.evaluate(() => (S.geo || []).length);
    if (!blocks) fail("no blocks drawn");
    // Select spider 0 by number: only its lifetime, its blocks solid.
    await page.fill("#pick", "0");
    await page.dispatchEvent("#pick", "change");
    const sel = await page.evaluate(() => ({ n: S.geo.filter((b) => b.v.spider === 0).length, info: document.getElementById("spider").textContent }));
    if (!sel.n || !sel.info.includes("phase")) fail("selecting spider 0 shows nothing");
    // Click the frontmost block's centre: selects that block's spider.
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
      if (got !== target.v) fail(`clicking a block of spider ${target.v} selected ${got}`);
      await page.click("#clear");
    }
    // Build up to step 1: only step-1 blocks remain.
    await page.evaluate(() => { const c = document.getElementById("cut"); c.value = 1; c.dispatchEvent(new Event("input")); });
    const early = await page.evaluate(() => S.geo.every((b) => b.z0 <= 1));
    if (!early) fail("build-up to step 1 still shows later blocks");
    // Turn and zoom.
    const box = await page.locator("#v3").boundingBox();
    await page.mouse.move(box.x + 200, box.y + 200); await page.mouse.down(); await page.mouse.move(box.x + 260, box.y + 230); await page.mouse.up();
    await page.mouse.wheel(0, -300);
    await page.waitForTimeout(100);
    if (errors.length) { failed++; console.log(`FAIL ${file}\n  ` + errors.join("\n  ")); }
    else console.log(`ok   ${file} (${blocks} blocks)`);
    await page.close();
  }
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
