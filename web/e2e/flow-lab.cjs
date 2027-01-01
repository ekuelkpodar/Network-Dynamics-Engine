// Browser test of the Freight lab page (the expansion toolkit's two-hub experiment).
// Needs Playwright with Chromium and a running service with a built front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-lab.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const shot = async (page, name) => { if (out) await page.screenshot({ path: out + name, fullPage: true }); };
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(BASE + '/#/lab');
  await page.getByRole('heading', { name: 'Outstanding work over time' }).waitFor({ timeout: 30000 });
  const rows = page.locator('table.plain tbody tr');
  check(await rows.count() === 4, 'four policies listed');
  check((await rows.nth(0).innerText()).includes('1,020'), 'no transfers leaves 1,020 loads at 48 h');
  await shot(page, 'lab-100.png');
  const field = page.getByLabel('Hub 2 capacity (loads an hour)');
  await field.fill('90');
  await field.press('Enter');
  await page.waitForFunction(() => document.querySelector('table.plain tbody tr:nth-child(2)')?.textContent?.includes('600'));
  check((await rows.nth(1).innerText()).includes('600'), 'capacity 90: transfers end at the 600-load bound');
  await shot(page, 'lab-90.png');
  check(errors.length === 0, 'no console errors: ' + errors.join(' | '));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
