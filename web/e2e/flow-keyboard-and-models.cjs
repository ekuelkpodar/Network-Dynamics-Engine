// Browser smoke test of the whole flow. Needs Playwright with Chromium and a running
// service with a built front end:
//   uv run unde serve --port 8011      (after: cd web && npm install && npm run build)
//   node web/e2e/flow-keyboard-and-models.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto(BASE + '/');
  console.log('theme from OS:', await page.evaluate(() => document.documentElement.dataset.theme));
  await page.waitForSelector('.model-list [role=option]');

  // ---- keyboard only: pick Watts Cascade, build a network, run it
  const key = (k) => page.keyboard.press(k);
  const focusName = () => page.evaluate(() => { const e = document.activeElement; return (e.getAttribute('aria-label') || e.textContent || e.tagName).trim().slice(0, 40); });
  await key('Tab'); console.log('1st tab stop:', await focusName());
  await key('Tab'); console.log('2nd:', await focusName());         // nav tab
  await key('Tab'); console.log('3rd:', await focusName());         // guides
  await key('Tab'); console.log('4th:', await focusName());         // explain
  await key('Tab'); console.log('5th:', await focusName());         // theme
  await key('Tab'); console.log('6th:', await focusName());         // search
  if (!(await focusName()).startsWith('Search models')) throw new Error('the sixth tab stop should be the model search');
  await page.keyboard.type('watts');
  await page.waitForTimeout(300);
  for (let i = 0; i < 4; i++) { await key('Tab'); if (await page.evaluate(() => !!document.activeElement.closest('.model-list'))) break; }
  console.log('in list:', await focusName());
  await key('Enter');
  await page.waitForSelector('.detail h2:has-text("Watts Cascade")');
  for (let i = 0; i < 6; i++) { await key('Tab'); if ((await focusName()).startsWith('Use this model')) break; }
  await key('Enter');
  await page.waitForSelector('h2:has-text("Network builder")');
  // focus the Nodes field by tabbing
  for (let i = 0; i < 12; i++) { await key('Tab'); if (await page.evaluate(() => document.activeElement.tagName === 'INPUT' && document.activeElement.closest('.field')?.textContent.startsWith('Nodes'))) break; }
  await key('Control+a'); await page.keyboard.type('3000');
  await key('Tab'); await key('Control+a'); await page.keyboard.type('3');
  for (let i = 0; i < 4; i++) { await key('Tab'); if ((await focusName()).startsWith('Build')) break; }
  await key('Enter');
  await page.waitForSelector('text=Positions are for display only');
  // go to experiment with the keyboard via the nav tabs
  await page.locator('[role=tab]', { hasText: 'Experiment' }).focus();
  await key('Enter');
  await page.waitForSelector('h3:has-text("Parameters")');
  await page.waitForSelector('text=What to expect');
  console.log('hint:', (await page.locator('.note.info').first().innerText()).slice(0, 160));
  await page.locator('button:has-text("Run")').last().focus();
  await key('Enter');
  await page.waitForSelector('h3:has-text("Result")', { timeout: 60000 });
  console.log('watts:', (await page.locator('.stat').allInnerTexts()).slice(-2).join(' | ').replace(/\n/g, ' '));
  if (out) await page.screenshot({ path: out + '12-watts-dark-1280.png' });

  // ---- a linear model with values on nodes
  const pickModel = async (name) => {
    await page.getByRole('button', { name: 'Change settings' }).click();
    await page.locator('.select-btn').filter({ hasText: /./ }).first().waitFor();
    await page.locator('#main [role=tabpanel]:visible .select-btn').first().click();
    await page.getByRole('option', { name: new RegExp('^' + name) }).click();
  };
  await page.getByRole('button', { name: 'Switch to light theme' }).click();
  await page.goto(BASE + '/#/network'); await page.reload();
  await page.getByText('Type of network').waitFor();
  await page.locator('.select-btn:visible').first().click();
  await page.getByRole('option', { name: /^Lattice/ }).click();
  const shape = page.getByRole('textbox', { name: 'Side lengths' }); await shape.fill('[40, 40]');
  await page.getByRole('button', { name: 'Build network' }).click();
  await page.waitForSelector('text=Positions are for display only');
  await page.getByRole('button', { name: /Choose a model/ }).click();
  await page.getByPlaceholder('Search by name or mechanism').fill('Laplacian');
  await page.locator('.model-list [role=option]').first().click();
  await page.getByRole('button', { name: /Use this model/ }).click();
  await page.waitForSelector('text=This model has no end state: set a time limit');
  if (out) await page.screenshot({ path: out + '13-experiment-blocked.png' });
  console.log('run disabled without time limit:', await page.locator('button:has-text("Run ▶")').isDisabled());
  await page.getByText('Stopping and seed').click();
  const tl = page.getByRole('textbox', { name: /Time limit/ }); await tl.fill('60'); await tl.blur();
  await page.getByText('Nodes I pick').click();
  const nn = page.getByRole('textbox', { name: /Node numbers/ }); await nn.fill('820');
  await page.getByRole('button', { name: /^Run/ }).click();
  await page.waitForSelector('h3:has-text("Result")', { timeout: 60000 });
  await page.waitForTimeout(400);
  if (out) await page.screenshot({ path: out + '14-diffusion.png' });

  // ---- random walk on the same lattice
  await page.getByRole('button', { name: 'Change settings' }).click();
  await page.locator('#main .select-btn:visible').first().click();
  await page.getByRole('option', { name: /^Random walk/ }).first().click();
  await page.waitForTimeout(500);
  await page.getByText('Stopping and seed').click();
  const sl = page.getByRole('textbox', { name: /Step limit/ }); await sl.fill('3000'); await sl.blur();
  await page.getByRole('button', { name: /^Run/ }).click();
  await page.waitForSelector('h3:has-text("Result")', { timeout: 60000 });
  await page.waitForTimeout(400);
  if (out) await page.screenshot({ path: out + '15-walk.png' });
  console.log('walk:', (await page.locator('.stat').allInnerTexts()).join(' | ').replace(/\n/g, ' '));
  await page.getByText('Reproduce this run').click();
  await page.waitForSelector('pre.code:has-text("unde.rerun")');
  console.log('reproduce ok');

  // ---- upload
  await page.goto(BASE + '/#/network');
  await page.getByText('Your own data').click();
  await page.getByLabel('Edge list').fill('a b\nb c\nc a\nc d\nd e\n');
  await page.getByRole('button', { name: /^Build/ }).click();
  await page.waitForSelector('text=Uploaded data is not stored');
  if (out) await page.screenshot({ path: out + '16-upload.png' });
  await page.getByLabel('Edge list').fill('nonsense\n');
  await page.getByRole('button', { name: /^Build/ }).click();
  await page.waitForSelector('[role=alert]');
  console.log('upload error:', await page.locator('[role=alert]').first().innerText());
  console.log('errors', JSON.stringify(errors));
  await browser.close();
})().catch(e => { console.error('FAILED', e.message.slice(0, 600)); process.exit(1); });
