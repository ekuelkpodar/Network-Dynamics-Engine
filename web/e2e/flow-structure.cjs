// Browser test of Discover's network-structure mode (USDE D16). Needs Playwright with Chromium
// and a running service with a built front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-structure.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
// The run uses the "Quick look" settings and takes about two minutes on four cores.
const { chromium } = require('playwright');
const fs = require('fs');
const os = require('os');
const path = require('path');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

// a seeded preferential-attachment network: 400 nodes, each new node links to 3 existing ones
function barabasiAlbert(n, m, seed) {
  let s = seed >>> 0;
  const rand = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const edges = [];
  const ends = [];
  for (let v = m; v < n; v++) {
    const targets = new Set();
    while (targets.size < m) targets.add(v === m ? targets.size : ends[Math.floor(rand() * ends.length)]);
    for (const t of targets) { edges.push([v, t]); ends.push(v, t); }
  }
  return edges;
}

(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'usde-e2e-'));
  const file = path.join(dir, 'collaboration-network.edgelist');
  fs.writeFileSync(file, barabasiAlbert(400, 3, 7).map(([a, b]) => `${a} ${b}`).join('\n') + '\n');

  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 900 }, deviceScaleFactor: out ? 2 : 1 });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.goto(BASE + '/');
  await page.getByRole('tab', { name: /Discover/ }).click();
  await page.waitForSelector('text=What Discover can do');
  check(await page.getByText('Network structure').count() >= 1, 'the start screen lists the network-structure mode');
  if (out) await page.screenshot({ path: out + 'discover-start.png' });

  await page.getByLabel('Upload a data file').setInputFiles(file);
  await page.waitForSelector('text=The network at a glance', { timeout: 60000 });
  await page.waitForSelector('.discover .stat', { timeout: 60000 });
  check(await page.getByText('Find the process behind the network').count() === 1, 'a network dataset opens the structure setup');
  check(await page.getByText('Search for an equation').count() === 0, 'the equation setup is not offered for a network');
  if (out) {
    await page.setViewportSize({ width: 1366, height: 1700 });
    await page.screenshot({ path: out + 'discover-network-setup.png' });
  }

  await page.getByRole('button', { name: 'Find the generator' }).click();
  await page.waitForSelector('text=/Finished: /', { timeout: 600000 });
  check(await page.getByText('Finished: succeeded').count() === 1, 'structure job succeeded');
  await page.waitForSelector('text=Which process could have built this network?');
  check(await page.locator('table.structure tbody tr').count() >= 4, 'every compared generator has a row');
  check(await page.getByText('ABC random forest').count() >= 1, 'the forest second opinion is shown');
  check(await page.locator('section', { hasText: 'Which process could have built' }).getByText('candidate (not a verified UNDE model)').count() >= 1,
    'the result carries the candidate label');
  if (out) {
    const card = page.locator('section', { hasText: 'Which process could have built this network?' });
    await card.evaluate((el) => el.scrollIntoView({ block: 'start' }));
    await card.screenshot({ path: out + 'discover-structure.png' });
  }

  // growth-rule discovery on the same network (WP-S5 engine, WP-S6 screen), with the quick settings
  const growthChoice = page.locator('label', { hasText: 'Which growth rule?' });
  await growthChoice.scrollIntoViewIfNeeded();
  await growthChoice.click();
  check(await page.getByText('Growing network').count() >= 1, 'the growth-rule setup lists the processes');
  await page.getByRole('button', { name: 'Find the growth rule' }).click();
  await page.waitForSelector('text=Which growth rule could have built this network?', { timeout: 900000 });
  check(await page.getByText('Finished: succeeded').count() === 1, 'growth-rule job succeeded');
  const growth = page.locator('section', { hasText: 'Which growth rule could have built this network?' });
  check(await growth.locator('table.structure tbody tr').count() === 2, 'both processes have a row');
  check(await growth.locator('td code').count() >= 2, 'each best rule is shown as a formula');
  check(await growth.getByText('Benchmark caution.').count() === 1, 'the failed benchmark gate is shown (growth-gate-failed)');
  check(await growth.getByText('candidate (not a verified UNDE model)').count() >= 1, 'the growth result carries the candidate label');
  await growth.getByRole('button', { name: 'Build one network' }).first().click();
  await growth.locator('text=/[\\d,]+ nodes, [\\d,]+ links/').first().waitFor({ timeout: 120000 });
  check(await growth.getByText(/400 nodes, [\d,]+ links/).count() === 1, 'a network built from the rule has the observed size');
  if (out) {
    await growth.evaluate((el) => el.scrollIntoView({ block: 'start' }));
    await growth.screenshot({ path: out + 'discover-growth.png' });
  }

  // Laplacian renormalization group on the same network (WP-S7), with the fingerprint switched off to keep it quick
  const scalesChoice = page.locator('label', { hasText: 'How does it look across scales?' });
  await scalesChoice.scrollIntoViewIfNeeded();
  await scalesChoice.click();
  check(await page.getByRole('button', { name: 'Look across scales' }).count() === 1, 'the across-scales setup is shown');
  const fpOff = page.locator('label', { hasText: 'No (faster)' });
  await fpOff.scrollIntoViewIfNeeded();
  await fpOff.click();
  await page.getByRole('button', { name: 'Look across scales' }).click();
  await page.waitForSelector('text=How does the network look across scales?', { timeout: 600000 });
  check(await page.getByText('Finished: succeeded').count() === 1, 'laplacian-rg job succeeded');
  const scales = page.locator('section', { hasText: 'How does the network look across scales?' });
  check(await scales.locator('table.structure tbody tr').count() >= 3, 'at least three scales are listed');
  check(await scales.locator('canvas').count() >= 1, 'the specific-heat chart is drawn');
  check(await scales.getByText(/^(Looks the same across scales|Changes across scales|Partly the same across scales)$/).count() === 1,
    'a verdict is shown');
  check(await scales.getByText('candidate (not a verified UNDE model)').count() >= 1, 'the verdict carries the candidate label');
  check(await scales.getByText('Benchmark caution.').count() === 1, 'the failed benchmark item is shown (lrg-gate-failed)');
  await scales.getByRole('button', { name: /table/i }).first().click();
  check(await scales.getByRole('region', { name: /as a table/ }).count() === 1, 'the chart has a table view');
  if (out) {
    await scales.evaluate((el) => el.scrollIntoView({ block: 'start' }));
    await scales.screenshot({ path: out + 'discover-scales.png' });
  }
  check(errors.length === 0, 'no console errors: ' + errors.join(' | '));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
