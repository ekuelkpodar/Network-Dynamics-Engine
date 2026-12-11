// Browser smoke test of Results, Compare and Explain. Needs Playwright with Chromium and a
// running service with a built front end and an EMPTY data directory:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-results.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const shot = async (page, name, full = true) => { if (out) await page.screenshot({ path: out + name, fullPage: full }); };
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.goto(BASE + '/#/results');
  await page.waitForSelector('text=No saved results yet');
  await page.getByRole('tab', { name: /Compare/ }).click();
  await page.waitForSelector('text=Choose at least two results to compare');

  // model + network
  await page.getByRole('tab', { name: /Models/ }).click();
  await page.getByPlaceholder('Search by name or mechanism').fill('SIR');
  await page.locator('.model-list [role=option]', { hasText: /^PM-003/ }).click();
  await page.getByRole('button', { name: /Use this model/ }).click();
  await page.getByRole('button', { name: 'Build network' }).click();
  await page.waitForSelector('text=Degree distribution', { timeout: 60000 });
  await page.getByRole('button', { name: /Continue to experiment/ }).click();
  await page.waitForSelector('h3:has-text("Parameters")');

  const ensemble = async (beta, n) => {
    const b = page.getByRole('textbox', { name: /Infection rate/i });
    await b.fill(String(beta)); await b.blur();
    await page.getByText('Many realisations').click();
    const k = page.getByRole('textbox', { name: /Number of realisations/ });
    await k.fill(String(n)); await k.blur();
    await page.getByRole('button', { name: /^Run/ }).click();
    await page.getByRole('button', { name: /Tails and rare outcomes in Results/ }).click({ timeout: 120000 });
    await page.waitForSelector('h3:has-text("Is the tail a power law?")');
  };

  // ensemble near the threshold: heavy-tailed outbreak sizes
  await ensemble(0.14, 5000);
  await page.waitForSelector('text=Best fit: exponent', { timeout: 60000 });
  await page.waitForSelector('text=Exceeded once in');
  check(await page.locator('tr', { hasText: '1,000 runs' }).count() >= 1, 'return-level table has a 1-in-1,000 row');
  check(await page.locator('.badge.warn', { hasText: 'beyond the data' }).count() >= 1, 'extrapolated levels are marked');
  await shot(page, '20-results-ensemble.png');
  await page.getByRole('button', { name: /Test the fit and add intervals/ }).click();
  await page.waitForSelector('text=Goodness of fit: p', { timeout: 120000 });
  console.log('fit:', (await page.locator('p', { hasText: 'Best fit: exponent' }).innerText()).replace(/\s+/g, ' '));
  console.log('gof:', await page.locator('p.note', { hasText: 'Goodness of fit' }).innerText());
  const level = page.getByRole('textbox', { name: /Share of runs with/ });
  await level.fill('500'); await level.blur();
  await page.waitForSelector('text=With this many runs the true share is between');
  console.log('exceed:', (await page.locator('p[role=status]', { hasText: 'With this many runs' }).innerText()).replace(/\s+/g, ' '));
  await shot(page, '21-results-ensemble-tested.png');
  // table view of the chart
  await page.getByRole('button', { name: 'Show as table' }).nth(1).click();
  check(await page.locator('table th', { hasText: 'Share of runs at least this large' }).count() >= 1, 'CCDF has a table view');
  await page.getByRole('button', { name: 'Show chart' }).click();

  // second ensemble, above the threshold
  await page.getByRole('tab', { name: /Experiment/ }).click();
  await ensemble(0.25, 5000);
  check(await page.locator('.result-item').count() === 2, 'two saved results listed');

  // compare
  for (const box of await page.locator('.result-item .check').all()) await box.click();
  await page.getByRole('button', { name: 'Compare the ticked results' }).click();
  await page.waitForSelector('h3:has-text("What differs between them")');
  const diffRows = await page.locator('table:visible').first().locator('tbody tr').allInnerTexts();
  console.log('differences:', diffRows.map(r => r.replace(/\s+/g, ' ')).join(' | '));
  check(diffRows.some(r => /Parameter beta/.test(r)), 'the differing parameter is shown');
  check(!diffRows.some(r => /^Seed/.test(r)), 'identical settings are hidden by default');
  await page.waitForSelector('text=Mean minus A');
  console.log('summary:', (await page.locator('table:visible').nth(1).locator('tbody tr').allInnerTexts()).map(r => r.replace(/\s+/g, ' ')).join(' | '));
  await shot(page, '22-compare-ensembles.png');
  await page.getByRole('button', { name: /Switch to dark theme/ }).click();
  await page.waitForTimeout(400);
  await shot(page, '23-compare-dark.png');

  // single run, saved, early warning
  await page.getByRole('tab', { name: /Experiment/ }).click();
  await page.getByText('One realisation, live').click();
  await page.getByRole('button', { name: /^Run/ }).click();
  await page.getByRole('radio', { name: 'Fast' }).click({ force: true });
  await page.getByRole('button', { name: 'Open in Results' }).click({ timeout: 120000 });
  await page.waitForSelector('h3:has-text("Nodes in each state over time")');
  check(await page.locator('.result-item').count() === 3, 'the single run was saved too');
  await page.locator('summary', { hasText: 'Early-warning indicators' }).click();
  await page.getByRole('button', { name: 'Compute indicators' }).click();
  await page.waitForSelector('text=Trend (Kendall τ)', { timeout: 60000 });
  console.log('early warning:', (await page.locator('details table tbody tr').allInnerTexts()).map(r => r.replace(/\s+/g, ' ')).join(' | '));
  await shot(page, '24-results-single-dark.png');

  // mixed comparison is refused with an explanation
  await page.locator('.result-item .check').first().click();
  await page.getByRole('tab', { name: /Compare/ }).click();
  await page.waitForSelector('text=mixes single runs and ensembles');

  // explain panel: model text, glossary, keyboard close
  await page.getByRole('tab', { name: /Results/ }).click();
  await page.getByRole('button', { name: '? Explain this model' }).click();
  await page.waitForSelector('[role=dialog] h3:has-text("How it works")');
  check(await page.locator('[role=dialog] li', { hasText: 'at rate β' }).count() >= 1, 'explanation names the rule');
  await shot(page, '25-explain-dark.png', false);
  await page.getByRole('radio', { name: 'Glossary' }).click({ force: true });
  await page.getByLabel(/Search \d+ terms/).fill('percolation');
  await page.waitForTimeout(300);
  const terms = await page.locator('.glossary-item').count();
  check(terms >= 1 && terms < 40, `glossary search narrows the list (${terms} terms)`);
  await page.keyboard.press('Escape');
  await page.waitForSelector('[role=dialog]', { state: 'detached' });
  await page.getByRole('button', { name: /Switch to light theme/ }).click();
  await page.getByRole('button', { name: '? Explain', exact: true }).click();
  await page.waitForSelector('[role=dialog] h3:has-text("How it works")');
  await shot(page, '26-explain-light.png', false);
  await page.keyboard.press('Escape');

  // rename, reload (the result is still there), delete
  await page.getByRole('button', { name: 'Rename' }).click();
  await page.getByLabel('Name of this result').fill('baseline single run');
  await page.keyboard.press('Enter');
  await page.waitForSelector('.result-item .title:has-text("baseline single run")');
  await page.reload();
  await page.waitForSelector('.result-item .title:has-text("baseline single run")');
  check(await page.locator('.result-item').count() === 3, 'results survive a page reload');
  await shot(page, '27-results-light.png');
  await page.locator('.result-item .open', { hasText: 'baseline single run' }).click();
  await page.getByRole('button', { name: 'Delete…' }).click();
  await page.getByRole('button', { name: 'Yes, delete' }).click();
  await page.waitForFunction(() => document.querySelectorAll('.result-item').length === 2);
  check(true, 'delete removes the result after confirmation');
  console.log('errors', JSON.stringify(errors, null, 1));
  if (errors.length) process.exit(1);
  await browser.close();
})().catch(e => { console.error('FAILED', e.message); process.exit(1); });
