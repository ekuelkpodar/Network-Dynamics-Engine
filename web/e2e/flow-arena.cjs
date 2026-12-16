// Browser test of the Arena mode of the Discover page (USDE D27). Needs Playwright with Chromium
// and a running service with a built front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-arena.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const fs = require('fs');
const os = require('os');
const path = require('path');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const shot = async (page, name) => { if (out) await page.screenshot({ path: out + name, fullPage: true }); };
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

// SIR in a population of 1000 (beta 0.45, gamma 0.2, 10 infected at t = 0), RK4, daily prevalence
// with Poisson noise from a seeded generator (the same file every run).
function sirCsv() {
  const N = 1000, beta = 0.45, gamma = 0.2;
  const f = ([S, I]) => [-beta * S * I / N, beta * S * I / N - gamma * I];
  let s = [990, 10];
  const h = 0.01;
  let seed = 7;
  const uni = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return (seed + 0.5) / 2147483648; };
  const poisson = (lam) => { // Knuth for small means, normal approximation above 30
    if (lam > 30) return Math.max(0, Math.round(lam + Math.sqrt(lam) * Math.sqrt(-2 * Math.log(uni())) * Math.cos(2 * Math.PI * uni())));
    let k = 0, p = 1; const L = Math.exp(-lam); do { k++; p *= uni(); } while (p > L); return k - 1;
  };
  let csv = 't,I\n';
  for (let day = 0; day <= 60; day++) {
    if (day > 0) for (let k = 0; k < 100; k++) {
      const k1 = f(s), k2 = f(s.map((v, i) => v + h / 2 * k1[i])), k3 = f(s.map((v, i) => v + h / 2 * k2[i])), k4 = f(s.map((v, i) => v + h * k3[i]));
      s = s.map((v, i) => v + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    }
    csv += `${day},${poisson(s[1])}\n`;
  }
  return csv;
}

(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'usde-e2e-'));
  const file = path.join(dir, 'outbreak.csv');
  fs.writeFileSync(file, sirCsv());

  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 900 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.goto(BASE + '/');
  await page.getByRole('tab', { name: /Discover/ }).click();
  await page.getByLabel('Upload a data file').setInputFiles(file);
  await page.waitForSelector('text=Assessment', { timeout: 30000 });
  await page.getByText('Arena (compare models)', { exact: true }).click();
  await page.waitForSelector('text=Compare models');
  check(true, 'Arena mode opens');
  await page.getByLabel('Population size').fill('1000');
  await page.getByLabel('Population size').press('Tab');
  await shot(page, 'arena-1-setup.png');

  await page.getByRole('button', { name: 'Run the arena' }).click();
  await page.waitForSelector('text=/Finished: /', { timeout: 600000 });
  check(await page.getByText('Finished: succeeded').count() === 1, 'arena job succeeded: ' + (await page.locator('[role=status]').innerText()));
  await page.waitForSelector('text=Arena: which model predicts the held-out data best?');
  const rows = await page.locator('table.arena tbody tr').count();
  const failed = await page.locator('section', { hasText: 'Not ranked' }).locator('li').count();
  console.log('ranked:', rows, 'not ranked:', failed);
  check(rows + failed === 4, 'all four default contestants are listed (ranked or not ranked)');
  check(rows >= 2, 'at least two contestants are ranked');
  const first = await page.locator('table.arena tbody tr').first().innerText();
  console.log('rank 1:', first.replace(/\s+/g, ' '));
  check(/^1\b/.test(first.trim()), 'the first row has rank 1');
  check(await page.getByText(/no composite score/).count() >= 1, 'the ranking rule says there is no composite score');
  const href = await page.getByRole('link', { name: 'Open the full report' }).getAttribute('href');
  const md = await (await page.request.get(BASE + href.replace('format=html', 'format=md'))).text();
  check(md.includes('## Arena') && md.includes('held-out RMSE'), 'the report has the Arena table');
  await shot(page, 'arena-2-results.png');

  check(errors.length === 0, 'no console errors' + (errors.length ? ': ' + errors.join(' | ') : ''));
  await browser.close();
  console.log('flow-arena: all checks passed');
})().catch(e => { console.error(e); process.exit(1); });
