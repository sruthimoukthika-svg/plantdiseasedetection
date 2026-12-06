/** End-to-end smoke test: drives the real site against the live model.
 *  Asserts the scan gating contract, the accepted path, and that a rejected
 *  image shows NO prediction UI at all. */
const { chromium } = require('playwright');
const { resolveFixtures } = require('./fixtures');
const { LEAF, NONPLANT } = resolveFixtures();

let failed = 0;
const check = (name, cond) => {
  console.log(`  ${cond ? 'PASS' : 'FAIL'}  ${name}`);
  if (!cond) failed++;
};
(async () => {
  const b = await chromium.launch({ args: ['--no-sandbox'] });
  const ctx = await b.newContext({ viewport: { width: 1280, height: 900 } });
  const pg = await ctx.newPage();
  const errs = [];
  pg.on('pageerror', e => errs.push(e.message));
  pg.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });

  for (const p of ['/', '/scanner', '/plants', '/about']) {
    const r = await pg.goto('http://127.0.0.1:3000' + p, { waitUntil: 'networkidle' });
    check(`${p} returns 200`, r.status() === 200);
  }

  await pg.goto('http://127.0.0.1:3000/scanner', { waitUntil: 'networkidle' });
  const scan = pg.getByRole('button', { name: /Scan leaf/i });
  check('scan disabled with no image', await scan.isDisabled());
  await pg.setInputFiles('input[type=file]', LEAF);
  await pg.waitForTimeout(500);
  check('scan still disabled before confirmation', await scan.isDisabled());
  await pg.getByRole('checkbox').check();
  check('scan enabled after confirmation', await scan.isEnabled());

  await scan.click();
  await pg.getByRole('heading', { level: 2 }).first().waitFor({ timeout: 60000 });
  await pg.waitForTimeout(700);
  const t = await pg.locator('body').innerText();
  check('accepted: shows a condition heading', !/Unsupported Image/.test(t));
  check('accepted: confidence note present', /not the probability/i.test(t));
  check('accepted: symptoms present', /Common visible symptoms/i.test(t));
  check('accepted: result is a live region',
    await pg.locator('[role=status][aria-live=polite]').count() > 0);

  // modal keyboard contract
  await pg.getByRole('button', { name: /Enlarge uploaded image/i }).click();
  await pg.waitForTimeout(300);
  check('modal opens', await pg.getByRole('dialog').count() === 1);
  await pg.keyboard.press('Escape');
  await pg.waitForTimeout(300);
  check('modal closes on Escape', await pg.getByRole('dialog').count() === 0);

  await pg.getByRole('button', { name: /Scan another image/i }).click();
  await pg.waitForTimeout(300);
  await pg.setInputFiles('input[type=file]', NONPLANT);
  await pg.waitForTimeout(500);
  await pg.getByRole('checkbox').check();
  await pg.getByRole('button', { name: /Scan leaf/i }).click();
  await pg.getByRole('heading', { name: /Unsupported Image/i }).waitFor({ timeout: 60000 });
  const rt = await pg.locator('body').innerText();
  check('rejected: shows Unsupported Image', /Unsupported Image/.test(rt));
  check('rejected: NO confidence shown', !/Condition confidence/.test(rt));
  check('rejected: NO alternatives shown', !/Other possibilities/.test(rt));

  const mob = await ctx.newPage();
  await mob.setViewportSize({ width: 390, height: 844 });
  await mob.goto('http://127.0.0.1:3000/scanner', { waitUntil: 'networkidle' });
  check('mobile 390px: no horizontal overflow', !(await mob.evaluate(() =>
    document.documentElement.scrollWidth > document.documentElement.clientWidth + 1)));

  check('no JS console errors', errs.length === 0);
  if (errs.length) console.log('   errors:', errs.slice(0, 3));
  console.log(failed ? `\n${failed} CHECK(S) FAILED` : '\nALL CHECKS PASSED');
  await b.close();
  process.exit(failed ? 1 : 0);
})();
