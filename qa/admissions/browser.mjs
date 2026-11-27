/** Screenshot and assert the running Streamlit showcase in fresh Chrome viewports. */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";
import { setTimeout as pause } from "node:timers/promises";

const [base, output, ...requested] = process.argv.slice(2);
if (!base || !output) throw new Error("Usage: node browser.mjs BASE_URL OUTPUT_DIR [start research operations]");
const routes = { start: "", research: "research", operations: "operations" };
const pages = requested.length ? requested : Object.keys(routes);
const reconciliation = process.env.QA_RECONCILIATION
  ? JSON.parse(await readFile(process.env.QA_RECONCILIATION, "utf8"))
  : null;
const profile = await mkdtemp(join(tmpdir(), "alpha-factory-"));
await mkdir(output, { recursive: true });

const chrome = spawn(process.env.CHROME_BIN || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "about:blank",
], { stdio: ["ignore", "ignore", "pipe"] });
const endpoint = await Promise.race([
  new Promise((resolve, reject) => {
    chrome.once("error", reject);
    chrome.once("exit", (code) => reject(new Error(`Chrome exited before debugging was ready (${code})`)));
    chrome.stderr.on("data", (chunk) => {
      const match = String(chunk).match(/DevTools listening on ws:\/\/([^/]+)/);
      if (match) resolve(match[1]);
    });
  }),
  pause(8000).then(() => { throw new Error("Chrome debugging did not start within 8 seconds"); }),
]);

const targets = await (await fetch(`http://${endpoint}/json/list`)).json();
const socket = new WebSocket(targets.find((target) => target.type === "page").webSocketDebuggerUrl);
await once(socket, "open");
const pending = new Map();
let nextId = 0;
socket.addEventListener("message", (event) => {
  const { id, result, error } = JSON.parse(event.data);
  if (!pending.has(id)) return;
  const { resolve, reject } = pending.get(id);
  pending.delete(id);
  if (error) reject(new Error(error.message));
  else resolve(result);
});

function call(method, params = {}) {
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
}

async function evaluate(expression) {
  const response = await call("Runtime.evaluate", { expression, returnByValue: true });
  assert(!response.exceptionDetails, JSON.stringify(response.exceptionDetails));
  return response.result.value;
}

async function waitForPage(page) {
  const deadline = Date.now() + 25000;
  while (Date.now() < deadline) {
    const loaded = await evaluate(`Boolean(
      document.querySelector('nav [aria-current="page"][href="/${routes[page]}"]')
      && document.querySelector('[data-testid="stMainBlockContainer"] h1')
      && !document.querySelector('[data-testid="stStatusWidget"]')
    )`);
    if (loaded) return;
    await pause(250);
  }
  throw new Error(`Page did not render: ${page}\n${await evaluate("document.body.innerText.slice(0, 1000)")}`);
}

async function waitFor(expression, context) {
  const deadline = Date.now() + 20000;
  while (Date.now() < deadline) {
    const result = await evaluate(expression);
    if (result) return result;
    await pause(150);
  }
  throw new Error(`Timed out waiting for ${context}`);
}

function textLocator(selector, label) {
  return `[...document.querySelectorAll(${JSON.stringify(selector)})].find(
    el => el.getClientRects().length && el.innerText.trim() === ${JSON.stringify(label)}
  )`;
}

async function click(locator, label) {
  const [x, y] = await waitFor(`(() => {
    const el = ${locator};
    if (!el) return null;
    el.scrollIntoView({block:'center', inline:'nearest'});
    const r = el.getBoundingClientRect();
    return [r.left + r.width / 2, r.top + r.height / 2];
  })()`, label);
  await call("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1 });
  await call("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1 });
}

async function screenshot(name, width) {
  const image = await call("Page.captureScreenshot", { format: "png" });
  await writeFile(join(output, `${name}-${width}.png`), Buffer.from(image.data, "base64"));
}

async function layoutFits(width, context) {
  const overflow = await evaluate(`Math.max(document.documentElement.scrollWidth,
    document.querySelector('[data-testid="stMain"]').scrollWidth)`);
  if (overflow > width) {
    const offending = await evaluate(`[...document.querySelectorAll('[data-testid=stMain] *')].filter(el => {
      const rect = el.getBoundingClientRect();
      if (rect.right <= innerWidth + 1 || rect.height === 0) return false;
      for (let node = el.parentElement; node && node.dataset.testid !== 'stMain'; node = node.parentElement) {
        if (['hidden','clip','auto','scroll'].includes(getComputedStyle(node).overflowX)) return false;
      }
      return true;
    }).slice(0, 12).map(el => [el.tagName, el.dataset.testid, el.className, el.getBoundingClientRect().right])`);
    throw new Error(`${context} overflows ${width}px: ${overflow}; ${JSON.stringify(offending)}`);
  }
}

async function chartTooltip() {
  const locations = await waitFor(`(() => {
    const chart = document.querySelector('[data-testid=stVegaLiteChart]');
    const plot = chart?.querySelector('canvas, svg.marks');
    if (!plot) return null;
    plot.scrollIntoView({block: 'center'});
    const bounds = plot.getBoundingClientRect();
    const line = plot.querySelector('path.mark-line, .mark-line path');
    if (line?.getTotalLength() && line.getScreenCTM()) {
      return [0.25, 0.4, 0.6, 0.75].map(f => {
        const point = line.getPointAtLength(line.getTotalLength() * f).matrixTransform(line.getScreenCTM());
        return [point.x, point.y];
      });
    }
    if (plot instanceof HTMLCanvasElement) {
      const context = plot.getContext('2d');
      const { data } = context.getImageData(0, 0, plot.width, plot.height);
      const points = [];
      for (const fraction of [0.18, 0.3, 0.44, 0.56, 0.7, 0.82]) {
        const x = Math.round(plot.width * fraction);
        for (let y = 6; y < plot.height * 0.78; y += 1) {
          const offset = (y * plot.width + x) * 4;
          const [r, g, b, a] = data.slice(offset, offset + 4);
          if (a > 190 && Math.max(g, b) - r > 42 && r < 105) {
            points.push([bounds.left + bounds.width * x / plot.width,
              bounds.top + bounds.height * y / plot.height]);
          }
        }
      }
      if (points.length) return points;
    }
    return [0.24, 0.48, 0.68].flatMap(f => Array.from({length: 13}, (_, i) =>
      [bounds.left + bounds.width * f, bounds.top + bounds.height * (0.14 + 0.052 * i)]));
  })()`, "chart canvas");
  for (const [x, y] of locations) {
    await call("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    await pause(40);
    const tooltip = await evaluate(`[...document.querySelectorAll('.vg-tooltip, [role=tooltip]')]
      .find(el => getComputedStyle(el).visibility === 'visible' && el.innerText.trim())?.innerText`);
    if (tooltip) return tooltip;
  }
  return null;
}

async function readDownload(label, extension) {
  const folder = join(profile, "downloads");
  await mkdir(folder, { recursive: true });
  await call("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: folder });
  const locator = textLocator('button', label);
  await click(locator, label);
  const deadline = Date.now() + 14000;
  const retryAt = Date.now() + 2500;
  let retried = false;
  while (Date.now() < deadline) {
    const name = (await readdir(folder)).find(filename => filename.endsWith(extension));
    if (name) {
      assert(name.startsWith("SIMULATED"), `Download lacks simulation filename: ${name}`);
      const content = await readFile(join(folder, name));
      await rm(join(folder, name));
      return { name, content };
    }
    if (!retried && Date.now() > retryAt) {
      retried = true;
      await click(locator, label);
    }
    await pause(150);
  }
  throw new Error(`Download did not finish: ${label}`);
}

async function keyboardSourceScroll(code) {
  await evaluate(`document.activeElement.blur(); ${code}.scrollLeft = 0`);
  for (let i = 0; i < 45; i += 1) {
    await call("Input.dispatchKeyEvent", { type: "keyDown", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
    await call("Input.dispatchKeyEvent", { type: "keyUp", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
    if (!await evaluate(`document.activeElement === ${code}`)) continue;
    await call("Input.dispatchKeyEvent", { type: "keyDown", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
    await call("Input.dispatchKeyEvent", { type: "keyUp", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
    await pause(180);
    return await evaluate(`${code}.scrollLeft > 0`);
  }
  return false;
}

async function researchJourney(width) {
  await click(textLocator('[data-testid="stRadio"] label', "Factor library"), "Factor library");
  const code = "document.querySelector('[data-testid=stCode] pre')";
  async function verifyMetrics(expected) {
    if (!expected) return;
    await waitFor(`document.body.innerText.includes("Run ${expected.run.slice(0, 16)}")`, "reconciled run");
    const metric = await evaluate(`[...document.querySelectorAll('[data-testid=stMetric]')]
      .find(el => el.innerText.startsWith('Mean Rank IC'))
      ?.querySelector('[data-testid=stMetricValue]')?.innerText`);
    assert.equal(Number(metric.replace("−", "-")), expected.test_mean_rank_ic);
  }
  const library = await waitFor(`(() => {
    const code = ${code};
    if (!code?.textContent.includes('momentum')) return null;
    return {source: code.textContent, charts: document.querySelectorAll('[data-testid=stVegaLiteChart]').length};
  })()`, "momentum source");
  assert(library.charts > 0);
  await layoutFits(width, "Factor library");
  await screenshot("factor-results", width);
  await evaluate(`${code}.scrollIntoView({block: 'center'})`);
  await screenshot("factor-code", width);
  const codeScroll = await evaluate(`[...${code}.parentElement.querySelectorAll('*'), ${code}.parentElement]
    .filter(el => el.scrollWidth > el.clientWidth && ['auto','scroll'].includes(getComputedStyle(el).overflowX))
    .map(el => ({ width: el.clientWidth, scrollWidth: el.scrollWidth, tabIndex: el.tabIndex }))`);
  if (width === 390) assert(codeScroll.length > 0, "Source lacks bounded scrolling at 390px");
  const keyboardScroll = codeScroll.length > 0 ? await keyboardSourceScroll(code) : null;
  const tooltip = await chartTooltip();
  const momentum = reconciliation?.research[0];
  await verifyMetrics(momentum);
  if (tooltip && momentum) {
    const [displayedDate, value] = tooltip.replaceAll("−", "-").split(/\s*\n\s*/).filter((_, index) => index % 2);
    const isoDate = new Date(displayedDate + " UTC").toISOString().slice(0, 10);
    assert(Math.abs(Number(value) - momentum.test_rank_ic_by_date[isoDate]) < 1e-10, "Chart tooltip differs from synthetic run");
  }
  const runDownload = await readDownload("Download run and original Python", ".zip");
  assert.equal(runDownload.content.subarray(0, 2).toString(), "PK");

  const factorPicker = `[...document.querySelectorAll('[data-testid="stSelectbox"]')].find(
    el => el.querySelector('label')?.innerText.trim() === 'Factor')?.querySelector('input')`;
  async function chooseFactor(name, sourceName) {
    await click(factorPicker, "Factor select");
    await click(textLocator('[role="option"]', name), name);
    await waitFor(`${code}?.textContent.includes(${JSON.stringify(sourceName)})`, name + " source");
    await layoutFits(width, name);
    const factorIds = {
      momentum: "momentum_12_1", reversal: "reversal_5d", "def trend": "sma_trend",
      efficiency: "ker", volatility: "low_volatility",
    };
    const id = factorIds[sourceName] || sourceName;
    await verifyMetrics(reconciliation?.research.find(row => row.factor === id));
  }

  await chooseFactor("5-day reversal", "reversal");
  if (width === 1440) {
    for (const [name, source] of [
      ["SMA trend", "def trend"], ["Kaufman efficiency ratio (KER)", "efficiency"],
      ["Low volatility", "volatility"], ["Liquidity", "liquidity"],
      ["Earnings yield", "earnings_yield"], ["Book-to-price", "book_to_price"],
      ["Profitability", "profitability"], ["Sales growth", "sales_growth"],
    ]) await chooseFactor(name, source);
  }
  await chooseFactor("12–1 momentum", "momentum");
  const baselineRun = await waitFor(`document.body.innerText.match(/Run ([a-f0-9]{16})/i)?.[1]`, "baseline identity");
  await click(textLocator('[data-testid="stExpander"] summary p', "Edit or reopen a configuration"), "Edit configuration");
  const costPicker = `[...document.querySelectorAll('[data-testid="stSelectbox"]')].find(
    el => el.querySelector('label')?.innerText.trim() === 'Cost in basis points')?.querySelector('input')`;
  await click(costPicker, "Cost selector");
  await click(textLocator('[role="option"]', "25"), "25 basis points");
  assert(await evaluate(`document.body.innerText.includes('Run ${baselineRun}')`));
  await click(textLocator('[data-testid="stButton"] button', "Run simulated evaluation"), "Run evaluation");
  const changedRun = await waitFor(`(() => {
    const id = document.body.innerText.match(/Run ([a-f0-9]{16})/i)?.[1];
    return id && id !== '${baselineRun}' ? id : null;
  })()`, "variant run identity");
  assert.equal(await evaluate(`${code}.textContent`), library.source);
  await verifyMetrics(reconciliation?.research.at(-1));
  assert(await evaluate(`document.body.innerText.includes('"cost_bps":') && document.body.innerText.includes('25 bps · Session run')`));
  await layoutFits(width, "Recomputed factor");
  await click(textLocator('[data-testid="stRadio"] label', "Compare & conclude"), "Compare & conclude");
  const handoff = await waitFor(`[...document.querySelectorAll('a')].find(el =>
    el.href.includes('/operations?') && el.href.includes('SIM-EVIDENCE-momentum_12_1-V1'))?.href`, "Research to Operations evidence link");
  await call("Page.navigate", { url: handoff });
  await waitForPage("operations");
  await waitFor("document.body.innerText.includes('SIM-EVIDENCE-momentum_12_1-V1')", "Operations linked evidence");
  const backlink = await waitFor(`[...document.querySelectorAll('a')].find(el =>
    el.href.includes('/research?') && el.href.includes('SIM-EVIDENCE-momentum_12_1-V1'))?.href`, "Operations evidence backlink");
  await call("Page.navigate", { url: backlink });
  await waitForPage("research");
  await waitFor(`${code}?.textContent.includes('def momentum')`, "exact linked baseline source");
  assert(await evaluate(`document.body.innerText.includes('Run ${baselineRun}')`));
  const search = `document.querySelector('[data-testid=stTextInput] input')`;
  await click(search, "Search factors");
  await call("Input.insertText", { text: "no-such-synthetic-factor-qa" });
  await click(textLocator('h2', "Factor library"), "Commit factor search by leaving the field");
  await waitFor("document.body.innerText.includes('No matching factors')", "factor empty state");
  return {
    baselineRun, changedRun, codeUnchangedForCostOnly: true, codeScroll, keyboardScroll,
    tooltip, exactEvidenceRoundTrip: true, download: runDownload.name, emptyState: true,
  };
}

async function operationsJourney(width) {
  const tooltip = await chartTooltip();
  await click(textLocator('[data-testid="stRadio"] label', "Equity research"), "Equity research");
  const draft = "Send draft to plan review";
  await click(textLocator('button', draft), draft);
  await waitFor("document.body.innerText.includes('Review draft')", "review draft");
  await layoutFits(width, "Plan review");
  await screenshot("operations-plan", width);
  const confirm = "Add to historical replay";
  await click(textLocator('button', confirm), confirm);
  await waitFor("!document.body.innerText.includes('Review draft') && document.body.innerText.includes('Research evidence ·')", "plan monitoring");
  const previous = await waitFor("document.body.innerText.match(/Replay session (\\d{4}-\\d{2}-\\d{2})/)?.[1]", "replay date");
  await click(textLocator('button', "Advance one session"), "Advance one session");
  const next = await waitFor(`(() => {
    const day = document.body.innerText.match(/Replay session (\\d{4}-\\d{2}-\\d{2})/)?.[1];
    return day && day !== '${previous}' ? day : null;
  })()`, "next replay date");
  await click(textLocator('button', "Reset demo"), "Reset demo");
  await waitFor(`document.body.innerText.includes('Replay session ${previous}')`, "reset replay date");
  await click(textLocator('[data-testid="stRadio"] label', "Holdings & risk"), "Holdings & risk");
  const download = await readDownload("Download simulated trades (CSV)", ".csv");
  assert(download.content.toString().includes("Simulated data"), "Trade CSV lacks simulation disclosure");
  return { previous, next, reset: true, tooltip, download: download.name };
}

const results = [];
try {
  const viewports = [[1440, 900], [390, 844]].filter(([width]) => !process.env.QA_WIDTH || Number(process.env.QA_WIDTH) === width);
  assert(viewports.length, "QA_WIDTH must be 1440 or 390");
  for (const [width, height] of viewports) {
    await call("Emulation.setDeviceMetricsOverride", { width, height, mobile: false, deviceScaleFactor: 1 });
    for (const page of pages) {
      assert(Object.hasOwn(routes, page), `Unknown page: ${page}`);
      await call("Page.navigate", { url: new URL(routes[page], base.endsWith("/") ? base : base + "/").href });
      await waitForPage(page);
      const facts = await evaluate(`(() => {
        const main = document.querySelector('[data-testid="stMain"]');
        const shell = document.querySelector('nav[aria-label="Showcase"]');
        return {
          width: innerWidth,
          scroll: Math.max(document.documentElement.scrollWidth, main.scrollWidth),
          heading: main.querySelector('h1').innerText,
          disclosure: main.innerText.includes('Simulated data · Educational demonstration'),
          navigation: [...shell.querySelectorAll('a')].map((link) => link.innerText),
          captionStyle: (() => {
            const caption = [...main.querySelectorAll('p')].find((node) =>
              node.innerText.startsWith('Fictional portfolio') ||
              node.innerText.startsWith('Issuers, market data'));
            return caption && [caption, caption.parentElement, caption.parentElement.parentElement, caption.parentElement.parentElement.parentElement].map((node) => ({
              testId: node.dataset.testid, className: node.className,
              color: getComputedStyle(node).color, opacity: getComputedStyle(node).opacity,
            }));
          })(),
          errors: [...main.querySelectorAll('[data-testid="stException"]')].map((node) => node.innerText),
          codeBlocks: main.querySelectorAll('pre').length,
          charts: main.querySelectorAll('[data-testid="stVegaLiteChart"], [data-testid="stPlotlyChart"]').length,
        };
      })()`);
      await screenshot(page, width);
      await evaluate("document.activeElement.blur()");
      let keyboardLink;
      for (let tab = 0; tab < 12 && !keyboardLink; tab++) {
        await call("Input.dispatchKeyEvent", { type: "keyDown", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
        await call("Input.dispatchKeyEvent", { type: "keyUp", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
        keyboardLink = await evaluate(`document.activeElement.closest('.af-shell nav')
          ? [document.activeElement.innerText, getComputedStyle(document.activeElement).outlineWidth].join(': ')
          : null`);
      }
      const result = { page, ...facts, keyboardLink };
      results.push(result);
      assert.equal(facts.width, width);
      assert(facts.scroll <= width, `${page} overflows ${width}px: ${facts.scroll}`);
      assert(facts.disclosure, `Disclosure missing on ${page}`);
      assert.deepEqual(facts.navigation, ["Start", "Research", "Operations"]);
      assert.deepEqual(facts.errors, []);
      assert(keyboardLink?.includes("3px"), `Keyboard focus ring missing on ${page}`);
      try {
        if (process.env.QA_JOURNEY === "1" && page === "research") result.journey = await researchJourney(width);
        if (process.env.QA_JOURNEY === "1" && page === "operations") result.journey = await operationsJourney(width);
      } catch (error) {
        result.journeyError = error.message;
        await screenshot(`${page}-failure`, width);
      }
    }
  }
  assert(!results.some((result) => result.journeyError), "See browser.json and failure screenshots for journey errors");
} finally {
  await writeFile(join(output, "browser.json"), JSON.stringify(results, null, 2) + "\n");
  socket.close();
  if (chrome.exitCode === null && chrome.signalCode === null) {
    const stopped = once(chrome, "exit");
    chrome.kill();
    const timedOut = await Promise.race([stopped.then(() => false), pause(2500).then(() => true)]);
    if (timedOut) {
      chrome.kill("SIGKILL");
      await stopped;
    }
  }
  chrome.stderr.destroy();
  await rm(profile, { recursive: true, force: true });
}
