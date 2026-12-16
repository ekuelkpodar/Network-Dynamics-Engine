// Browser test of the Discover section (USDE). Needs Playwright with Chromium and a
// running service with a built front end and an EMPTY data directory:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-discover.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const fs = require('fs');
const os = require('os');
const path = require('path');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const shot = async (page, name) => { if (out) await page.screenshot({ path: out + name, fullPage: true }); };
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

(async () => {
  // a small table with a known law: y = 2.5 x^2 - 1
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'usde-e2e-'));
  const file = path.join(dir, 'quadratic.csv');
  let csv = 'x,y\n';
  for (let i = 0; i < 150; i++) { const x = -2 + 4 * i / 149; csv += `${x},${2.5 * x * x - 1}\n`; }
  fs.writeFileSync(file, csv);

  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 900 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.goto(BASE + '/');
  await page.getByRole('tab', { name: /Discover/ }).click();
  await page.waitForSelector('text=candidate (not a verified UNDE model)');
  check(true, 'Discover tab opens and states the candidate label');

  await page.getByLabel('Upload a data file').setInputFiles(file);
  await page.waitForSelector('text=Assessment', { timeout: 30000 });
  check(await page.getByText('quadratic.csv').count() >= 1, 'uploaded file is listed');
  await shot(page, 'discover-1-assessment.png');

  await page.waitForSelector('text=Search for an equation');
  await page.getByRole('button', { name: 'Run discovery' }).click();
  await page.waitForSelector('text=/Finished: /', { timeout: 240000 });
  check(await page.getByText('Finished: succeeded').count() === 1, 'discovery job succeeded: ' + (await page.locator('[role=status]').innerText()));
  await page.waitForSelector('text=Candidate equations');
  const rec = await page.locator('tr.recommended code').first().innerText();
  console.log('recommended:', rec);
  check(/x\*\*2|x\^2|square/.test(rec), 'recommended equation contains x squared');
  check(await page.locator('text=candidate (not a verified UNDE model)').count() >= 2, 'every row carries the candidate label');
  const href = await page.getByRole('link', { name: 'Open the full report' }).getAttribute('href');
  const report = await page.request.get(BASE + href);
  check(report.ok() && !(await report.text()).toLowerCase().includes('<script'), 'HTML report is served without scripts');
  await shot(page, 'discover-2-results.png');

  // candidate simulation (WP2): store the recommended equation and evaluate it
  await page.locator('tr.recommended').getByRole('button', { name: /^Simulate/ }).click();
  await page.waitForSelector('text=Simulated candidate', { timeout: 60000 });
  check(await page.locator('section', { hasText: 'Simulated candidate' }).getByText('candidate (not a verified UNDE model)').count() >= 1,
    'simulated candidate carries the candidate label');
  const cands = await (await page.request.get(BASE + '/api/usde/candidates')).json();
  check(cands.length >= 1 && cands.every(c => c.evidence_status === 'candidate'), 'candidate stored with status candidate');
  await shot(page, 'discover-3-simulated.png');

  check(errors.length === 0, 'no console errors' + (errors.length ? ': ' + errors.join(' | ') : ''));
  await browser.close();
  console.log('flow-discover: all checks passed');
})().catch(e => { console.error(e); process.exit(1); });
