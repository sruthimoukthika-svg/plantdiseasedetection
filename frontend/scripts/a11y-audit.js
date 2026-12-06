const { chromium } = require('playwright');
const { AxeBuilder } = require('@axe-core/playwright');

const { resolveFixtures } = require('./fixtures');
const { LEAF } = resolveFixtures();
const PAGES = [['home','/'],['scanner','/scanner'],['plants','/plants'],['about','/about']];

(async () => {
  const b = await chromium.launch({ args: ['--no-sandbox'] });
  const ctx = await b.newContext({ viewport: { width: 1280, height: 900 } });
  let total = 0;

  for (const [name, path] of PAGES) {
    const pg = await ctx.newPage();
    await pg.goto('http://127.0.0.1:3000' + path, { waitUntil: 'networkidle' });
    const r = await new AxeBuilder({ page: pg })
      .withTags(['wcag2a','wcag2aa','wcag21a','wcag21aa','best-practice']).analyze();
    console.log(`\n### ${name} — ${r.violations.length} violation(s)`);
    for (const v of r.violations) {
      total += v.nodes.length;
      console.log(`  [${v.impact}] ${v.id}: ${v.help}  (${v.nodes.length} node(s))`);
      v.nodes.slice(0,2).forEach(n => console.log(`      ${n.html.slice(0,120)}`));
    }
    await pg.close();
  }

  // scanner in its RESULT state — axe only sees rendered DOM, so scan first
  const pg = await ctx.newPage();
  await pg.goto('http://127.0.0.1:3000/scanner', { waitUntil: 'networkidle' });
  await pg.setInputFiles('input[type=file]', LEAF);
  await pg.waitForTimeout(500);
  await pg.getByRole('checkbox').check();
  await pg.getByRole('button', { name: /Scan leaf/i }).click();
  await pg.getByRole('heading', { level: 2 }).first().waitFor({ timeout: 60000 });
  await pg.waitForTimeout(600);
  let r = await new AxeBuilder({ page: pg })
    .withTags(['wcag2a','wcag2aa','wcag21a','wcag21aa','best-practice']).analyze();
  console.log(`\n### scanner (result state) — ${r.violations.length} violation(s)`);
  for (const v of r.violations) {
    total += v.nodes.length;
    console.log(`  [${v.impact}] ${v.id}: ${v.help}  (${v.nodes.length} node(s))`);
    v.nodes.slice(0,2).forEach(n => console.log(`      ${n.html.slice(0,120)}`));
  }

  // enlarge modal state
  await pg.getByRole('button', { name: /Enlarge uploaded image/i }).click();
  await pg.waitForTimeout(400);
  r = await new AxeBuilder({ page: pg })
    .withTags(['wcag2a','wcag2aa','wcag21a','wcag21aa','best-practice']).analyze();
  console.log(`\n### scanner (enlarge modal) — ${r.violations.length} violation(s)`);
  for (const v of r.violations) {
    total += v.nodes.length;
    console.log(`  [${v.impact}] ${v.id}: ${v.help}  (${v.nodes.length} node(s))`);
  }

  // ---- keyboard & focus behaviour (axe cannot test these)
  console.log('\n### keyboard / focus checks');
  const esc = await (async () => {
    await pg.keyboard.press('Escape');
    await pg.waitForTimeout(300);
    return await pg.getByRole('dialog').count();
  })();
  console.log(`  modal closes on Escape          : ${esc === 0 ? 'YES' : 'NO'}`);

  const pg2 = await ctx.newPage();
  await pg2.goto('http://127.0.0.1:3000/scanner', { waitUntil: 'networkidle' });
  const reachable = [];
  for (let i = 0; i < 14; i++) {
    await pg2.keyboard.press('Tab');
    reachable.push(await pg2.evaluate(() => {
      const a = document.activeElement;
      if (!a) return 'none';
      return (a.getAttribute('aria-label') || a.textContent || a.tagName).trim().slice(0, 36);
    }));
  }
  console.log('  tab order:', JSON.stringify(reachable.slice(0, 10)));
  const browseFocusable = reachable.some(t => /Browse files/i.test(t));
  console.log(`  "Browse files" reachable by Tab : ${browseFocusable ? 'YES' : 'NO'}`);

  console.log(`\nTOTAL violation nodes: ${total}`);
  await b.close();
})();
