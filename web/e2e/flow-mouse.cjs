// Browser smoke test of the whole flow. Needs Playwright with Chromium and a running
// service with a built front end:
//   uv run unde serve --port 8011      (after: cd web && npm install && npm run build)
//   node web/e2e/flow-mouse.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.goto(BASE + '/');
  await page.waitForSelector('.model-list [role=option]');
  console.log('runnable rows', await page.locator('.model-list [role=option]').count());
  if (out) await page.screenshot({ path: out + '1-explorer-empty.png' });
  await page.getByText('All (323)').click();
  await page.waitForTimeout(300);
  console.log('all rows', await page.locator('.model-list [role=option]').count());
  await page.getByPlaceholder('Search by name or mechanism').fill('voter');
  await page.waitForTimeout(300);
  await page.locator('.model-list [role=option]').first().click();
  await page.waitForSelector('.detail h2');
  if (out) await page.screenshot({ path: out + '2-explorer-voter.png' });
  await page.getByPlaceholder('Search by name or mechanism').fill('SIR');
  await page.waitForTimeout(300);
  await page.locator('.model-list [role=option]', { hasText: /^PM-003/ }).click();
  await page.waitForSelector('text=Use this model');
  if (out) await page.screenshot({ path: out + '3-explorer-sir.png', fullPage: false });
  await page.getByRole('button', { name: /Use this model/ }).click();
  await page.waitForSelector('text=Build network');
  if (out) await page.screenshot({ path: out + '4-network-empty.png' });
  let t0 = Date.now();
  await page.getByRole('button', { name: 'Build network' }).click();
  await page.waitForSelector('text=Degree distribution', { timeout: 60000 });
  console.log('build ms', Date.now() - t0);
  await page.waitForSelector('text=Positions are for display only', { timeout: 60000 });
  console.log('layout+draw ms', Date.now() - t0);
  await page.waitForTimeout(800);
  if (out) await page.screenshot({ path: out + '5-network.png', fullPage: true });
  await page.getByRole('button', { name: /Continue to experiment/ }).click();
  await page.waitForSelector('h3:has-text("Parameters")');
  if (out) await page.screenshot({ path: out + '6-experiment-empty.png', fullPage: true });
  const beta = page.getByRole('textbox', { name: /Infection rate/i });
  await beta.fill('0.3'); await beta.blur();
  await page.waitForSelector('text=What to expect', { timeout: 10000 });
  if (out) await page.screenshot({ path: out + '7-experiment.png', fullPage: true });
  t0 = Date.now();
  await page.getByRole('button', { name: /^Run/ }).click();
  await page.waitForSelector('text=Nodes in each state over time');
  await page.waitForTimeout(2500);
  if (out) await page.screenshot({ path: out + '8-live-mid.png' });
  await page.waitForSelector('h3:has-text("Result")', { timeout: 120000 });
  console.log('live run ms', Date.now() - t0);
  await page.waitForTimeout(500);
  if (out) await page.screenshot({ path: out + '9-live-done.png', fullPage: true });
  console.log('status:', await page.locator('[role=status]').first().innerText());
  console.log('stats:', (await page.locator('.stat').allInnerTexts()).join(' | ').replace(/\n/g, ' '));
  // dark theme
  await page.getByRole('button', { name: /Switch to dark theme/ }).click();
  await page.waitForTimeout(600);
  if (out) await page.screenshot({ path: out + '10-live-dark.png', fullPage: true });
  // ensemble
  await page.getByRole('button', { name: 'Change settings' }).click();
  await page.getByText('Many realisations').click();
  await page.getByRole('button', { name: /^Run/ }).click();
  await page.waitForSelector('h3:has-text("Summary")', { timeout: 120000 });
  await page.waitForTimeout(500);
  if (out) await page.screenshot({ path: out + '11-ensemble-dark.png', fullPage: true });
  const prog = await page.locator('[role=status]:visible').last().innerText();
  console.log('ensemble:', prog);
  if (!/^(\S+) of \1 realisations/.test(prog)) throw new Error('ensemble did not finish: ' + prog);
  console.log('errors', JSON.stringify(errors, null, 1));
  await browser.close();
})().catch(e => { console.error('FAILED', e.message); process.exit(1); });
