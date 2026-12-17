// Browser test of documents to network (WP-S6): build a co-occurrence network from three documents in Discover,
// check the counts shown, then ask D16 which generator could have built it. Needs Playwright with Chromium and a
// running service with a built front end:
//   uv run unde serve --port 8011 --data-dir /some/empty/dir
//   node web/e2e/flow-documents.cjs
// UNDE_URL overrides the address; UNDE_SHOTS is a directory for screenshots (default: none).
const { chromium } = require('playwright');
const fs = require('fs');
const os = require('os');
const path = require('path');
const BASE = process.env.UNDE_URL || 'http://localhost:8011';
const out = process.env.UNDE_SHOTS ? process.env.UNDE_SHOTS.replace(/\/?$/, '/') : null;
const check = (ok, what) => { if (!ok) throw new Error('check failed: ' + what); console.log('ok:', what); };

// 60 made-up names and seeded sentences naming two of them; the expected network follows by construction
function corpus(seed) {
  let s = seed >>> 0;
  const rand = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const C = 'bdfgklmnprstvz', V = 'aeiou';
  const names = [];
  while (names.length < 60) {
    const w = C[Math.floor(rand() * C.length)].toUpperCase() + V[Math.floor(rand() * 5)] + C[Math.floor(rand() * C.length)] + V[Math.floor(rand() * 5)];
    if (!names.includes(w)) names.push(w);
  }
  const docs = [[], [], []];
  const pairs = new Set();
  const used = new Set();
  for (let k = 0; k < 180; k++) {
    // a preferential pick, so the network has hubs
    const a = names[Math.floor(Math.pow(rand(), 2) * names.length)];
    let b = a;
    while (b === a) b = names[Math.floor(rand() * names.length)];
    pairs.add([a, b].sort().join('|'));
    used.add(a); used.add(b);
    docs[k % 3].push(`${a} met ${b} at the fair.`);
  }
  const para = (lines) => lines.map((l, i) => (i % 4 === 3 ? l + '\n\n' : l + ' ')).join('');
  return { names, nodes: used.size, links: pairs.size,
    files: [['minutes-1.txt', para(docs[0])], ['minutes-2.txt', para(docs[1])],
            ['notes.md', '# Notes\n\n' + para(docs[2]).replace(/^(\w+) met/gm, '**$1** met')]] };
}

(async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'usde-e2e-docs-'));
  const c = corpus(11);
  const paths = c.files.map(([n, text]) => { const p = path.join(dir, n); fs.writeFileSync(p, text); return p; });

  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1366, height: 1000 }, deviceScaleFactor: out ? 2 : 1 });
  const errors = [];
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', e => errors.push('PAGEERROR ' + e.message));
  await page.goto(BASE + '/');
  await page.getByRole('tab', { name: /Discover/ }).click();
  await page.waitForSelector('text=Or build a network from documents');

  await page.getByLabel('Choose documents').setInputFiles(paths);
  check(await page.getByText('3 documents chosen').count() === 1, 'three documents chosen');
  await page.getByLabel('Names, one per line').fill(c.names.join('\n'));
  await page.getByRole('button', { name: 'Build the network' }).click();
  await page.waitForSelector('text=/names and/', { timeout: 60000 });
  const summary = await page.locator('.docs-builder [role=status]').first().innerText();
  check(summary.includes(`${c.nodes} names`) && summary.includes(`${c.links} links`),
    `the counts match the construction (${c.nodes} names, ${c.links} links): ${summary.split('\n')[0]}`);
  check(summary.includes('extracted'), 'the network is labelled extracted');
  await page.getByText('Strongest links and where they were seen').click();
  check(await page.getByText(/minutes-1\.txt|minutes-2\.txt|notes\.md/).count() >= 1, 'links show where they were seen');
  await page.waitForSelector('text=The network at a glance', { timeout: 60000 });
  check(await page.getByText('Find the process behind the network').count() === 1, 'the extracted network opens the structure setup');
  if (out) await page.screenshot({ path: out + 'discover-documents.png', fullPage: true });

  await page.getByRole('button', { name: 'Find the generator' }).click();
  await page.waitForSelector('text=/Finished: /', { timeout: 600000 });
  check(await page.getByText('Finished: succeeded').count() === 1, 'structure job on the extracted network succeeded');
  await page.waitForSelector('text=Which process could have built this network?');
  check(await page.locator('table.structure tbody tr').count() >= 4, 'every compared generator has a row');
  check(errors.length === 0, 'no console errors: ' + errors.join(' | '));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
