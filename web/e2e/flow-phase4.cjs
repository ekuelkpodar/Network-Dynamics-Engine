// Browser smoke test of the Phase 4 models: no-network models (Bass, Galton-Watson, HawkesN),
// structural models, load cascades and a two-layer network. Needs Playwright with Chromium
// and a running service with a built front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-phase4.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const shot = async (page, name) => { if (out) await page.screenshot({ path: out + name, fullPage: true }); };
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  const panel = '#main [role=tabpanel]:visible ';
  const pick = async (name) => {
    await page.locator(panel + '.select-btn').first().click();
    await page.getByRole('option', { name: new RegExp('^' + name, 'i') }).click();
    await page.waitForSelector('h3:has-text("Parameters"), h3:has-text("This model needs a network")');
  };
  const fillEmpty = async (value) => {
    const ins = page.locator(panel + '.card:has(h3:has-text("Parameters")) input');
    for (let i = 0; i < await ins.count(); i++) if (!(await ins.nth(i).inputValue())) { await ins.nth(i).fill(value); await ins.nth(i).blur(); }
    await page.waitForTimeout(900);
  };
  const problems = async () => (await page.locator(panel + '.note.bad').allInnerTexts()).join(' | ');
  const run = async () => {
    await page.getByRole('button', { name: /^Run/ }).click();
    await page.waitForSelector('h3:has-text("Result")', { timeout: 90000 });
    await page.waitForTimeout(400);
    return (await page.locator(panel + '.stat').allInnerTexts()).map((s) => s.replace(/\n/g, ' '));
  };
  const back = () => page.getByRole('button', { name: 'Change settings' }).click();

  // a model without a network can be set up and run with no network built
  await page.goto(BASE + '/');
  await page.getByPlaceholder('Search by name or mechanism').fill('Bass');
  await page.locator('.model-list [role=option]').first().click();
  await page.getByRole('button', { name: /Use this model/ }).click();
  await page.waitForSelector('text=needs no network');
  check(await page.locator('h3:has-text("Starting condition")').count() === 0, 'Bass has no starting-condition card');
  check(await page.locator('button:has-text("Run ▶")').isDisabled(), 'Bass cannot run without a time limit');
  await page.getByText('Stopping and seed').click();
  const tl = page.getByRole('textbox', { name: /Time limit/ }); await tl.fill('20'); await tl.blur();
  let stats = await run();
  check(stats.some((s) => s.startsWith('0.9634')), 'Bass: 96.34 % adopted at time 20 with the source defaults');
  check(await page.locator(panel + '.chart').count() === 3, 'three separate charts, one per quantity');
  await shot(page, 'p4-1-bass.png');
  await page.getByRole('button', { name: 'Open in Results' }).click();
  await page.waitForSelector('h3:has-text("Sales rate over time")');
  await shot(page, 'p4-2-bass-results.png');
  await page.getByRole('tab', { name: /Experiment/ }).click();

  // list-valued parameter
  await pick('Galton');
  const off = page.getByRole('textbox', { name: /offspring/i });
  await off.fill('0.2, 0.3, 0.6'); await page.waitForTimeout(900);
  check((await problems()).includes('sum to 1'), 'offspring probabilities that do not sum to 1 are refused before running');
  await off.fill('0.5, 0.25, 0.25'); await page.waitForTimeout(900);
  check((await problems()) === '', 'valid offspring probabilities are accepted');
  check((await page.locator(panel + '.note.info').allInnerTexts()).join(' ').includes('0.75'), 'hint gives the mean number of offspring');
  stats = await run();
  check(stats.some((s) => s.startsWith('1 Died out')), 'subcritical Galton-Watson line dies out');
  await shot(page, 'p4-3-galton-watson.png');
  await back();
  await pick('HawkesN');
  stats = await run();
  check(stats.some((s) => /Events/.test(s)), 'HawkesN reports its number of events');
  await back();

  // network models: asks for a network, then runs
  await pick('Site percolation');
  check(await page.locator('h3:has-text("This model needs a network")').count() === 1, 'a network model without a network says so');
  await page.getByRole('button', { name: 'Go to the network builder' }).click();
  await page.getByText('Type of network').waitFor();
  const nodes = page.getByRole('textbox', { name: /^Nodes/ }).first(); await nodes.fill('2000'); await nodes.blur();
  await page.getByRole('button', { name: 'Build network' }).click();
  await page.waitForSelector('text=Positions are for display only');
  await page.getByRole('button', { name: /Continue to experiment/ }).click();
  await page.waitForSelector('h3:has-text("Parameters")');
  check((await problems()).includes('occupation'), 'site percolation has no default occupation probability');
  await fillEmpty('0.6');
  stats = await run();
  check(stats.some((s) => /Share of nodes in the giant component/.test(s)), 'site percolation reports the giant component');
  await shot(page, 'p4-4-site.png');
  await back();
  await pick('k-core'); await fillEmpty('3');
  stats = await run();
  check(stats.some((s) => /Nodes in the core/.test(s)), 'k-core reports the core');
  await back();
  await pick('Motter'); await fillEmpty('0.1');
  stats = await run();
  check(stats.some((s) => /\(G\)/.test(s)), 'Motter-Lai reports G');
  check((await page.locator(panel + '.legend .item').count()) === 3, 'three node states in the legend');
  await shot(page, 'p4-5-motter-lai.png');
  await back();

  // two-layer model on a one-layer network is refused; then run on two layers
  await pick('Interdependent'); await fillEmpty('0.7');
  check((await problems()).includes('two layers'), 'a one-layer network is refused for the interdependent model');
  await page.getByRole('tab', { name: /Network/ }).click();
  await page.locator(panel + '.select-btn').first().click();
  await page.getByRole('option', { name: /^Two interdependent/ }).click();
  const n2 = page.getByRole('textbox', { name: /^Nodes/ }).first(); await n2.fill('3000'); await n2.blur();
  await page.getByRole('button', { name: /Build/ }).click();
  await page.waitForSelector('text=depends on node i');
  await page.getByRole('button', { name: /Continue to experiment/ }).click();
  await page.waitForTimeout(1200);
  check((await problems()) === '', 'the two-layer network is accepted');
  stats = await run();
  check(stats.some((s) => /Stages/.test(s)), 'interdependent failure runs to the end');
  await shot(page, 'p4-6-interdependent.png');

  check(errors.length === 0, 'no console errors' + (errors.length ? ': ' + errors.slice(0, 3).join(' ; ') : ''));
  await browser.close();
  console.log('PASS');
})().catch(e => { console.error('FAILED', e.message.slice(0, 800)); process.exit(1); });
