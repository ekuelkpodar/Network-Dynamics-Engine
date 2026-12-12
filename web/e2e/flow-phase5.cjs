// Browser smoke test of the Phase 5 models: agents and queues without a network, a model that
// runs with or without a network (Hawkes), oscillators, payment clearing and DebtRank on an
// ordinary network, a network solve, and the three new kinds of network (groups, activity-driven,
// assignment problem). Needs Playwright with Chromium and a running service with a built front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-phase5.cjs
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
  page.on('pageerror', e => errors.push('PAGEERROR at ' + page.url() + ': ' + e.message));
  const panel = '#main [role=tabpanel]:visible ';
  const pick = async (name) => {
    await page.locator(panel + '.select-btn').first().click();
    await page.getByRole('option', { name: new RegExp('^' + name, 'i') }).click();
    await page.waitForSelector('h3:has-text("Parameters"), h3:has-text("This model needs a network")');
    await page.waitForTimeout(300);
  };
  const fillEmpty = async (value) => {
    const ins = page.locator(panel + '.card:has(h3:has-text("Parameters")) input');
    for (let i = 0; i < await ins.count(); i++) if (!(await ins.nth(i).inputValue())) { await ins.nth(i).fill(value); await ins.nth(i).blur(); }
    await page.waitForTimeout(900);
  };
  const setField = async (name, value) => { const f = page.getByRole('textbox', { name }).first(); await f.fill(value); await f.blur(); };
  const timeLimit = async (value) => {
    if (!(await page.getByRole('textbox', { name: /Time limit/ }).isVisible())) await page.getByText('Stopping and seed').click();
    await setField(/Time limit/, value);
  };
  const problems = async () => (await page.locator(panel + '.note.bad').allInnerTexts()).join(' | ');
  const hints = async () => (await page.locator(panel + '.note.info, ' + panel + '.note.warn').allInnerTexts()).join(' ');
  const run = async () => {
    await page.waitForTimeout(700);
    check((await problems()) === '', 'no problems before running: ' + (await problems()));
    await page.getByRole('button', { name: /^Run/ }).click();
    await page.waitForSelector('h3:has-text("Result")', { timeout: 120000 });
    await page.waitForTimeout(400);
    return (await page.locator(panel + '.stat').allInnerTexts()).map((s) => s.replace(/\n/g, ' '));
  };
  const back = () => page.getByRole('button', { name: 'Change settings' }).click();
  const build = async (type, fields, marker) => {
    await page.getByRole('tab', { name: /Network/ }).click();
    await page.locator(panel + '.select-btn').first().click();
    await page.getByRole('option', { name: new RegExp('^' + type, 'i') }).click();
    for (const [name, value] of fields) await setField(name, value);
    await page.getByRole('button', { name: /^Build (network|again)$/ }).click();
    await page.waitForSelector(marker, { timeout: 60000 });
    await page.getByRole('button', { name: /Continue to experiment/ }).click();
    await page.waitForTimeout(1000);
  };

  // ---- models without a network
  await page.goto(BASE + '/');
  await page.getByPlaceholder('Search by name or mechanism').fill('Hegselmann');
  await page.locator('.model-list [role=option]').first().click();
  await page.getByRole('button', { name: /Use this model/ }).click();
  await page.waitForSelector('text=needs no network');
  await fillEmpty('0.2');
  await setField(/Number of agents/, '200');
  let stats = await run();
  check(stats.some((s) => /Different opinions at the end/.test(s)), 'Hegselmann-Krause reports the number of opinions left');
  check(await page.locator(panel + '.chart').count() === 3, 'three separate charts, one per quantity');
  await shot(page, 'p5-1-hegselmann-krause.png');
  await back();

  await pick('Vicsek');
  await setField(/noise/i, '1'); await setField(/side of the square/i, '5');
  await setField(/Number of particles/, '100');
  await page.getByText('Stopping and seed').click();
  await setField(/Step limit/, '80');
  stats = await run();
  check(stats.some((s) => /Order parameter at the end/.test(s)), 'Vicsek reports the order parameter');
  await back();

  await pick('Supermarket');
  await setField(/number of servers, each/i, '50'); await setField(/arrival rate/i, '0.9'); await setField(/each arriving customer samples/i, '2');
  await page.waitForTimeout(600);
  check((await problems()).includes('time limit'), 'the supermarket model asks for a time limit');
  await timeLimit('200');
  await page.waitForTimeout(900);
  check(/2\.6/.test(await hints()), 'hint gives the expected time for two choices (2.61 at arrival rate 0.9)');
  stats = await run();
  check(stats.some((s) => /Average time in the system/.test(s)), 'supermarket model reports the time in the system');
  await shot(page, 'p5-2-supermarket.png');
  await back();

  await pick('Priority');
  await setField(/number of tasks on the list/i, '100'); await setField(/probability that the highest/i, '0.999');
  await timeLimit('20000');
  stats = await run();
  check(stats.some((s) => /Longest wait/.test(s)), 'priority-list model reports the longest wait');
  await back();

  // ---- with or without a network
  await pick('Hawkes process');
  check(await page.getByText('Where it runs').count() === 1, 'Hawkes offers the choice of running with or without a network');
  await timeLimit('30');
  stats = await run();
  check(stats.some((s) => /Events triggered by earlier events/.test(s)), 'Hawkes (one stream) separates background and triggered events');
  await back();

  // ---- ordinary network
  await pick('Kuramoto');
  check(await page.locator('h3:has-text("This model needs a network")').count() === 1, 'Kuramoto asks for a network');
  await build('Random graph', [[/^Nodes/, '300']], 'text=Positions are for display only');
  await fillEmpty('0.5'); await timeLimit('20');
  stats = await run();
  check(stats.some((s) => /Order parameter r at the end/.test(s)), 'Kuramoto reports r');
  await shot(page, 'p5-3-kuramoto.png');
  await back();

  await pick('Hawkes process');
  await page.getByRole('radio', { name: 'On the network I built' }).click({ force: true });
  await setField(/neighbouring node/i, '0.2'); await timeLimit('5');
  stats = await run();
  check(stats.some((s) => /Events/.test(s)), 'Hawkes runs on the network');
  await back();

  await pick('Eisenberg');
  await fillEmpty('2');
  await page.waitForTimeout(600);
  check(/could not pay/.test(await hints()), 'hint counts the nodes that cannot pay even if all others do');
  stats = await run();
  check(stats.some((s) => /Nodes in default/.test(s)), 'Eisenberg-Noe reports the defaults');
  check((await page.locator(panel + '.legend .item').count()) === 2, 'two node states in the legend');
  check(await page.locator(panel + '.chart').count() === 3, 'node counts on one chart, payments and shortfall on their own');
  await shot(page, 'p5-4-eisenberg-noe.png');
  await back();

  await pick('DebtRank');
  await fillEmpty('8');
  stats = await run();
  check(stats.some((s) => /^[0-9.]+ DebtRank$/.test(s)), 'DebtRank reports DebtRank');
  check((await page.locator(panel + '.legend .item').count()) === 3, 'three node states in the legend');
  await back();

  // ---- a network solve on a three-node line
  await pick('DC power flow');
  await build('Path', [[/^Nodes/, '3']], 'text=Positions are for display only');
  await fillEmpty('1, 0, -1');
  stats = await run();
  check(stats.some((s) => /^1 Largest flow on a line/.test(s)), 'DC power flow: one unit flows along the line');
  await back();

  // ---- the new kinds of network
  await pick('Majority rule');
  await page.waitForTimeout(900);
  check((await problems()).includes('network of groups'), 'majority rule refuses an ordinary network');
  await build('Gatherings', [[/^Nodes/, '1200']], 'text=A network of groups');
  await setField(/Number of nodes in favour/, '1000');
  await page.waitForTimeout(900);
  check(/74\.5/.test(await hints()), 'hint gives the tipping point of the source (74.5 %)');
  stats = await run();
  check(stats.some((s) => /Share in favour at the end/.test(s)), 'majority rule reports the final support');
  await shot(page, 'p5-5-majority-rule.png');
  await back();

  await pick('Echo');
  await setField(/interaction strength/i, '3'); await setField(/controversial/i, '3'); await setField(/homophily/i, '1');
  await timeLimit('3');
  await page.waitForTimeout(900);
  check((await problems()).includes('Activity-driven'), 'echo chambers refuse a network of groups');
  await build('Activity-driven', [[/^Nodes/, '200']], 'text=no permanent links');
  stats = await run();
  check(stats.some((s) => /Average opinion at the end/.test(s)), 'echo chambers run on the activity-driven network');
  check(await page.locator(panel + 'p:has-text("Only the nodes are drawn")').count() === 1, 'the picture says that links are not drawn');
  await shot(page, 'p5-6-echo-chambers.png');
  await back();

  await pick('Auction');
  await build('Assignment problem', [[/^Persons/, '12']], 'text=Positions are for display only');
  await fillEmpty('0.05');
  stats = await run();
  check(stats.some((s) => /^12 Persons holding an object/.test(s)), 'the auction assigns every person an object');
  await shot(page, 'p5-7-auction.png');

  await page.getByRole('button', { name: 'Open in Results' }).click();
  await page.waitForSelector('text=Auction algorithm');
  check(errors.length === 0, 'no console errors' + (errors.length ? ': ' + errors.slice(0, 3).join(' ; ') : ''));
  await browser.close();
  console.log('PASS');
})().catch(e => { console.error('FAILED', e.message.slice(0, 800)); process.exit(1); });
