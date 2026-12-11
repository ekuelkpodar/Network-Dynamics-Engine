// Browser smoke test of the guided walkthroughs: every step of every guide is carried out
// with its own button, and each run must finish. Needs Playwright with Chromium and a
// running service with a built front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-guides.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.goto(BASE + '/');
  await page.waitForSelector('.model-list [role=option]');
  await page.getByRole('button', { name: 'Guides' }).click();
  const cards = page.locator('.sheet .card');
  const nGuides = await cards.count();
  check(nGuides >= 4, `${nGuides} guides listed`);
  await page.keyboard.press('Escape');

  for (let g = 0; g < nGuides; g++) {
    await page.getByRole('button', { name: 'Guides' }).click();
    const title = await cards.nth(g).locator('h3').innerText();
    await cards.nth(g).getByRole('button', { name: 'Start' }).click();
    const bar = page.locator('.guidebar');
    await bar.waitFor();
    let steps = 0;
    for (;;) {
      steps++;
      const stepTitle = await bar.locator('h3').innerText();
      const action = bar.locator('.btn.primary');
      if (await action.count()) {
        const label = await action.innerText();
        await action.click();
        await page.waitForFunction(() => !/Working/.test(document.querySelector('.guidebar .btn.primary')?.textContent ?? ''), null, { timeout: 60000 });
        check(await bar.locator('.note.bad').count() === 0, `${title} / ${stepTitle}: "${label}" worked`);
        if (/^Run|^Keep/.test(label)) {
          await page.waitForSelector('h3:has-text("Result"), h3:has-text("Summary")', { timeout: 120000 });
          await page.waitForTimeout(300);
        }
        if (out) await page.screenshot({ path: `${out}guide-${g + 1}-${steps}.png` });
      }
      const next = bar.getByRole('button', { name: 'Next step' });
      if (await next.count()) await next.click();
      else { await bar.getByRole('button', { name: 'Finish' }).click(); break; }
    }
    check(await page.locator('.guidebar').count() === 0, `${title}: finished after ${steps} steps`);
  }
  // keyboard: the guide strip is reachable and operable without a mouse
  await page.getByRole('button', { name: 'Guides' }).focus();
  await page.keyboard.press('Enter');
  await page.locator('.sheet .card').last().getByRole('button', { name: 'Start' }).focus();
  await page.keyboard.press('Enter');
  await page.locator('.guidebar .btn.primary').focus();
  await page.keyboard.press('Enter');
  await page.waitForSelector('h3:has-text("Parameters")');
  check(true, 'a guide can be started and its action pressed from the keyboard');
  check(errors.length === 0, 'no console errors' + (errors.length ? ': ' + errors.slice(0, 3).join(' ; ') : ''));
  await browser.close();
  console.log('PASS');
})().catch(e => { console.error('FAILED', e.message.slice(0, 800)); process.exit(1); });
