// Opens the public page in a real browser, searches, and checks the answers and the time.
// Run: node test/live.mjs https://iliya-valizadeh.github.io/retail-search-ranking/
import { execSync } from "node:child_process";
import { createRequire } from "node:module";
import { join } from "node:path";

const root = execSync("npm root -g").toString().trim();
const { chromium } = await import("playwright").catch(() => createRequire(join(root, "x.js"))("playwright"));
const url = process.argv[2];
const LIMIT_MS = 4000;
const searches = [["cordless drill", /drill/i], ["kitchen faucet", /faucet/i], ["interior wall paint", /paint/i],
  ["snow shovel", /shovel/i], ["led light bulbs", /bulb|led/i], ["garden hose", /hose/i]];

const browser = await chromium.launch();
const page = await browser.newPage();
const outside = [];
const problems = [];
page.on("request", (r) => { if (!r.url().startsWith(new URL(url).origin) && !/^(data|blob):/.test(r.url())) outside.push(r.url()); });
page.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
const start = Date.now();
await page.goto(url);
await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Ready"), null, { timeout: 120000 });
console.log(`ready after ${((Date.now() - start) / 1000).toFixed(1)} s`);
const times = [];
for (const [query, want] of searches) {
  await page.fill("#query", query);
  await page.evaluate(() => { document.getElementById("time").textContent = ""; });
  await page.press("#query", "Enter");
  await page.waitForFunction(() => /seconds on your device/.test(document.getElementById("time").textContent), null, { timeout: 60000 });
  const ms = 1000 * Number((await page.textContent("#time")).match(/in ([\d.]+) seconds/)[1]);
  const top = await page.locator("#trained li span").allTextContents();
  const good = top.slice(0, 5).filter((t) => want.test(t)).length;
  times.push(ms);
  console.log(`${query}: ${ms} ms, ${good} of the top 5 fit`);
  if (good < 4) problems.push(`${query}: only ${good} of the top 5 fit`);
}
times.sort((a, b) => a - b);
if (times[Math.floor(times.length / 2)] > LIMIT_MS) problems.push(`slow: middle time ${times[Math.floor(times.length / 2)]} ms`);
if (outside.length) problems.push(`the page called another site: ${outside[0]}`);
await browser.close();
if (problems.length) { console.error(problems.join("\n")); process.exit(1); }
console.log("all good");
