// Browser smoke test of models added after Phase 5: each is chosen in the Experiment page,
// given a stopping limit where the page asks for one, run once, and must show a result with
// at least one reported quantity and no console error. Models without a network first, then
// models on a random graph. Needs Playwright with Chromium and a running service with a built
// front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-catalogue.cjs
// UNDE_URL overrides the address.
const { chromium } = require('playwright');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

// [name as listed, time limit, step limit, extra fields, value for parameters without a default]
const NO_NETWORK = [
  ['Gompertz', '45', null, []],
  ['Replicator', '50', null, []],
  ['Wilson–Cowan', '100', null, []],
  ['Cont–Bouchaud', '50', null, []],
  ['Kinetic wealth exchange', null, '100', []],
  ['Nagel–Schreckenberg', null, '200', []],
  ['Biham', null, '500', []],
  ['Intelligent driver', '100', null, []],
  ['Bayesian information cascade', null, null, [[/Number of agents/, '200']]],
  ['Minority game', null, '200', [[/Number of agents/, '101']], '6'],
  ['Attraction-repulsion', null, '200', []],
  ['Argument-exchange', null, '200', [[/Number of agents/, '50']]],
  ['Ross–Macdonald', '365', null, []],
  ['Vaccination game', '500', null, []],
  ['Multi-strain', '2', null, []],
  ['Fire-diffuse-fire', '4', null, []],
  ['Novelty-decay', null, '200', []],
  ['Cascading Poisson', '500', null, []],
  ['Cultural market', null, null, []],
  ['Exploration and preferential return', null, null, []],
  ['Bornholdt', '50', null, []],
  ['Collective-attention', '520', null, []],
  ['Self-organized bistability', '50', null, []],
  ['Renewal-equation', '30', null, []],
  ['SEISMIC', null, null, []],
  ['Long-term citation', null, null, []],
  ['Collaborative edit-conflict', null, '300', []],
  ['q-model', null, null, []],
  ['Log-periodic', '2', null, []],
  ['Bouchaud trap', '1000', null, []],
  ['Jain', null, '300', []],
  ['Tangled Nature', null, '300', []],
  ['Tag-based cooperation', null, '100', []],
  ['Reinforced Poisson', null, null, []],
  ['Hawkes intensity', null, null, []],
  ['Leverage cycle', null, '200', []],
  ['Epileptor', '50', null, []],
  ['Integrodifference', null, '10', []],
  ['KPZ', '5', null, []],
  ['Diamond-Dybvig', null, null, []],
  ['Spatiotemporal Hawkes', '5', null, []],
  ['Zero-intelligence', '200', null, []],
  ['Lorenz-96', '10', null, []],
  ['Stommel', '30', null, []],
  ['Kinase signalling', '1000', null, []],
  ['Swarmalators', null, '100', [[/Number of agents/, '100']]],
  ['Explosive percolation', null, null, [[/nodes/i, '20000']]],
  ['Overload breakdown', '300', null, []],
  ['Izhikevich', '200', null, []],
  ['SEIZ', '40', null, []],
  ['Path-vector', null, '200', []],
  ['Cucker', null, '200', []],
  ['Image scoring', null, '200', []],
  ['Replicator–mutator', '200', null, []],
  ['Schelling', null, null, []],
  ['Hill-function', '100', null, []],
  ['Synfire', '90', null, []],
  ['Bus bunching', null, null, []],
  ['Environmental-reservoir', '56', null, []],
  ['Abrams', '60', null, []],
  ['Self-organizing hierarchy', null, null, []],
  ['Ant colony', null, null, []],
  ['Slotted ALOHA', '3400', null, []],
  ['Pulse-coupled', '20', null, []],
  ['Leaky integrate', '100', null, []],
  ['Balanced', '120', null, []],
  ['Aw-Rascle', null, null, []],
  ['Frenkel', '50', null, []],
  ['Stuart', '50', null, []],
  ['Two-factor worm', '80', null, []],
  ['Yule-Simon', null, null, []],
  ['Levins', '300', null, []],
  ['Macroparasite', '15', null, []],
  ['Bullwhip', null, null, []],
  ['NK fitness', null, null, []],
  ['ETAS', '2000', null, []],
  ['Log-Gaussian', null, null, []],
];
const ON_NETWORK = [
  ['Polya urn', null, '100', []],
  ['Limited path', null, null, []],
  ['Elliott–Golub', null, null, []],
  ['Bouchaud', '20', null, []],
  ['Limited-attention', '10', null, []],
  ['Core percolation', null, null, []],
  ['Spontaneous recovery', null, '300', []],
  ['Extreme events', null, '200', []],
  ['Self-avoiding walk', null, null, []],
  ['Weighted-median', null, null, []],
  ['Galves', null, '300', []],
  ['Non-Markovian contagion', '20', null, [], '0.6'],
  ['Traffic-driven', '200', null, []],
  ['Payment-system', '50', null, []],
  ['Metapopulation', null, '200', []],
  ['Lateral inhibition', '20', null, []],
  ['Continuous-time quantum', '5', null, []],
  ['Rotor-router', null, null, []],
  ['Independent Cascade with negative', null, null, []],
  ['Local public goods', null, null, []],
  ['Logit response', '20', null, []],
  ['Learning from neighbours', null, null, []],
  ['Regret matching', null, '200', []],
  ['Allen-Gale', null, null, []],
  ['Adaptive flow', '20', null, []],
  ['Experience-weighted', null, null, []],
  ['Network game with strategic', null, null, []],
  ['Non-Bayesian', null, '200', []],
  ['Knowledge barter', null, null, []],
  ['Reinforced random walk', null, '200', []],
  ['Wave equation', '5', null, []],
  ['Production-network', null, null, []],
  ['Household epidemic', null, null, []],
  ['Topic-aware', null, null, []],
  ['Randomized gossip', null, null, []],
  ['Distributed subgradient', null, '200', []],
  ['Expressed-private', null, null, []],
  ['Influence and interaction', null, null, []],
  ['Continuous-Time Independent', null, null, []],
  ['General Threshold', null, null, []],
  ['Triggering', null, null, []],
  ['Push-sum', null, null, []],
  ['Blockchain', '20000', null, []],
  ['Connections model', null, null, []],
  ['Job-contact', null, null, []],
  ['Evolutionary graph', null, null, []],
  ['Distributed Bellman-Ford', null, null, []],
  ['Axelrod', null, '2000', []],
  ['Absolute-threshold', null, null, []],
  ['Public goods', null, '200', []],
  ['Insulated heat', null, null, []],
  ['Network coordination', null, null, []],
  ['Liquidity hoarding', null, null, []],
  ['Backpressure', '200', null, []],
  ['Generalized Lotka', '40', null, []],
  ['Reaction–diffusion', '20', null, []],
  ['Advection–diffusion', '10', null, []],
];

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR at ' + page.url() + ': ' + e.message));
  page.on('response', async r => { if (r.status() >= 400 && r.url().includes('/api/runs')) console.log('note: run refused:', (await r.text()).slice(0, 300)); });
  const panel = '#main [role=tabpanel]:visible ';
  const pick = async (name) => {
    await page.locator(panel + '.select-btn').first().click();
    await page.getByRole('option', { name: new RegExp('^' + name, 'i') }).first().click();
    await page.waitForSelector('h3:has-text("Parameters"), h3:has-text("This model needs a network")');
    await page.waitForTimeout(300);
  };
  const setField = async (name, value) => { const f = page.getByRole('textbox', { name }).first(); await f.fill(value); await f.blur(); };
  const limit = async (label, value) => {
    const field = page.getByRole('textbox', { name: label });
    const toggle = page.getByText('Stopping and seed');
    if (!(await field.first().isVisible()) && await toggle.count()) await toggle.first().click();
    if (await field.count()) await setField(label, value);
    else console.log('note: no field', String(label), 'for this model');
  };
  const problems = async () => (await page.locator(panel + '.note.bad').allInnerTexts()).join(' | ');
  const one = async ([name, time, steps, fields, empty]) => {
    await pick(name);
    if (empty) {
      const ins = page.locator(panel + '.card:has(h3:has-text("Parameters")) input');
      for (let i = 0; i < await ins.count(); i++) if (!(await ins.nth(i).inputValue())) { await ins.nth(i).fill(empty); await ins.nth(i).blur(); }
    }
    for (const [label, value] of fields) await setField(label, value);
    if (time) await limit(/Time limit/, time);
    if (steps) await limit(/Step limit/, steps);
    await page.waitForTimeout(900);
    const bad = await problems();
    check(bad === '', name + ': no problems before running' + (bad ? ': ' + bad : ''));
    const runBtn = page.getByRole('button', { name: /^Run/ });
    if (!(await runBtn.isEnabled())) {
      const notes = (await page.locator(panel + '.note').allInnerTexts()).join(' | ');
      check(false, name + ': the Run button is enabled; notes on the page: ' + notes);
    }
    await runBtn.click();
    await page.waitForSelector('h3:has-text("Result")', { timeout: 120000 });
    await page.waitForTimeout(400);
    const stats = await page.locator(panel + '.stat').allInnerTexts();
    check(stats.length > 0, name + ': ran and reports ' + stats.length + ' quantities');
    await page.getByRole('button', { name: 'Change settings' }).click();
  };

  await page.goto(BASE + '/');
  await page.getByPlaceholder('Search by name or mechanism').fill('Gompertz');
  await page.locator('.model-list [role=option]').first().click();
  await page.getByRole('button', { name: /Use this model/ }).click();
  await page.waitForSelector('text=needs no network');
  for (const m of NO_NETWORK) await one(m);

  await pick('Polya urn');
  await page.getByRole('tab', { name: /Network/ }).click();
  await page.locator(panel + '.select-btn').first().click();
  await page.getByRole('option', { name: /^Random graph/i }).click();
  await setField(/^Nodes/, '300');
  await page.getByRole('button', { name: /^Build (network|again)$/ }).click();
  await page.waitForSelector('text=Positions are for display only', { timeout: 60000 });
  await page.getByRole('button', { name: /Continue to experiment/ }).click();
  await page.waitForTimeout(1000);
  for (const m of ON_NETWORK) await one(m);

  check(errors.length === 0, 'no console errors' + (errors.length ? ': ' + errors.slice(0, 3).join(' ; ') : ''));
  await browser.close();
  console.log('PASS');
})().catch(e => { console.error('FAILED', e.message.slice(0, 800)); process.exit(1); });
