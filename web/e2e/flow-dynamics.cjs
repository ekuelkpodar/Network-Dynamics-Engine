// Browser test of the Discover page in "Dynamics" mode (USDE D12). Needs Playwright with Chromium
// and a running service with a built front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-dynamics.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const fs = require('fs');
const os = require('os');
const path = require('path');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const shot = async (page, name) => { if (out) await page.screenshot({ path: out + name, fullPage: true }); };
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

// Lotka–Volterra x' = x - 0.5 x y, y' = 0.2 x y - 0.6 y from (4, 2), RK4 with a fine step, sampled
// at 1001 times on [0, 30], plus 1 % Gaussian noise (seeded generator, so the file is the same every run).
function lotkaVolterraCsv() {
  const f = ([x, y]) => [x - 0.5 * x * y, 0.2 * x * y - 0.6 * y];
  let s = [4, 2];
  const h = 0.001, every = 30;   // 30 steps of 0.001 = one sample every 0.03
  const rows = [[0, ...s]];
  for (let k = 1; k <= 1000 * every; k++) {
    const k1 = f(s), k2 = f(s.map((v, i) => v + h / 2 * k1[i])), k3 = f(s.map((v, i) => v + h / 2 * k2[i])), k4 = f(s.map((v, i) => v + h * k3[i]));
    s = s.map((v, i) => v + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    if (k % every === 0) rows.push([k * h, ...s]);
  }
  let seed = 12345;
  const uni = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return (seed + 0.5) / 2147483648; };
  const gauss = () => Math.sqrt(-2 * Math.log(uni())) * Math.cos(2 * Math.PI * uni());
  const sd = [1, 2].map(j => { const v = rows.map(r => r[j]); const m = v.reduce((a, b) => a + b) / v.length; return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length); });
  return 't,x,y\n' + rows.map(r => `${r[0].toFixed(4)},${r[1] + 0.01 * sd[0] * gauss()},${r[2] + 0.01 * sd[1] * gauss()}`).join('\n') + '\n';
}

(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'usde-e2e-'));
  const file = path.join(dir, 'predator-prey.csv');
  fs.writeFileSync(file, lotkaVolterraCsv());

  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 900 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.goto(BASE + '/');
  await page.getByRole('tab', { name: /Discover/ }).click();
  await page.getByLabel('Upload a data file').setInputFiles(file);
  await page.waitForSelector('text=Assessment', { timeout: 30000 });
  await page.waitForSelector('text=Search for differential equations');
  check(true, 'a table with a time column opens in Dynamics mode');
  check(await page.getByRole('checkbox', { name: 'x' }).isChecked() && await page.getByRole('checkbox', { name: 'y' }).isChecked(),
    'both non-time columns are selected as states');
  await shot(page, 'dynamics-1-setup.png');

  await page.getByRole('button', { name: 'Run discovery' }).click();
  await page.waitForSelector('text=/Finished: /', { timeout: 300000 });
  check(await page.getByText('Finished: succeeded').count() === 1, 'D12 job succeeded: ' + (await page.locator('[role=status]').innerText()));
  await page.waitForSelector('text=Candidate differential equations');
  const rec = await page.locator('tr.recommended code').allInnerTexts();
  console.log('recommended:', rec.join(' ; '));
  check(rec.length === 2, 'one recommended equation per state');
  check(rec.some(e => /^dx\/dt/.test(e) && /x\s*\*\s*y|y\s*\*\s*x/.test(e)), 'dx/dt contains the interaction term x*y');
  check(await page.locator('text=candidate (not a verified UNDE model)').count() >= 2, 'rows carry the candidate label');
  await shot(page, 'dynamics-2-results.png');

  await page.getByRole('button', { name: 'Simulate the recommended system' }).click();
  await page.waitForSelector('text=Simulated system', { timeout: 60000 });
  check(await page.locator('section', { hasText: 'Simulated system' }).getByText('candidate (not a verified UNDE model)').count() >= 1,
    'simulated system carries the candidate label');
  const cands = await (await page.request.get(BASE + '/api/usde/candidates')).json();
  check(cands.some(c => c.kind === 'ode' && c.evidence_status === 'candidate'), 'an ode candidate is stored with status candidate');
  await shot(page, 'dynamics-3-simulated.png');

  check(errors.length === 0, 'no console errors' + (errors.length ? ': ' + errors.join(' | ') : ''));
  await browser.close();
  console.log('flow-dynamics: all checks passed');
})().catch(e => { console.error(e); process.exit(1); });
