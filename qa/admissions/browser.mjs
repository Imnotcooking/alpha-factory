/** Screenshot and assert the running Streamlit showcase in fresh Chrome viewports. */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";
import { setTimeout as pause } from "node:timers/promises";

const [base, output, ...requested] = process.argv.slice(2);
if (!base || !output) throw new Error("Usage: node browser.mjs BASE_URL OUTPUT_DIR [start research operations]");
const routes = { start: "", research: "research", operations: "operations" };
const pages = requested.length ? requested : Object.keys(routes);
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

const results = [];
try {
  for (const [width, height] of [[1440, 900], [390, 844]]) {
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
          errors: [...main.querySelectorAll('[data-testid="stException"]')].map((node) => node.innerText),
          codeBlocks: main.querySelectorAll('pre').length,
          charts: main.querySelectorAll('[data-testid="stVegaLiteChart"], [data-testid="stPlotlyChart"]').length,
        };
      })()`);
      const image = await call("Page.captureScreenshot", { format: "png" });
      await writeFile(join(output, `${page}-${width}.png`), Buffer.from(image.data, "base64"));
      await evaluate("document.activeElement.blur()");
      let keyboardLink;
      for (let tab = 0; tab < 12 && !keyboardLink; tab++) {
        await call("Input.dispatchKeyEvent", { type: "keyDown", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
        await call("Input.dispatchKeyEvent", { type: "keyUp", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
        keyboardLink = await evaluate(`document.activeElement.closest('.af-shell nav')
          ? [document.activeElement.innerText, getComputedStyle(document.activeElement).outlineWidth].join(': ')
          : null`);
      }
      results.push({ page, ...facts, keyboardLink });
      assert.equal(facts.width, width);
      assert(facts.scroll <= width, `${page} overflows ${width}px: ${facts.scroll}`);
      assert(facts.disclosure, `Disclosure missing on ${page}`);
      assert.deepEqual(facts.navigation, ["Start", "Research", "Operations"]);
      assert.deepEqual(facts.errors, []);
      assert(keyboardLink?.includes("3px"), `Keyboard focus ring missing on ${page}`);
    }
  }
} finally {
  await writeFile(join(output, "browser.json"), JSON.stringify(results, null, 2) + "\n");
  socket.close();
  chrome.kill();
  await once(chrome, "exit");
  await rm(profile, { recursive: true, force: true });
}
