/** Shared test-fixture resolution for the browser-driven scripts.
 *
 *  LEAF / NONPLANT may be set explicitly; otherwise one of each is found in
 *  the prepared corpus. Both scripts previously read process.env directly and
 *  handed undefined to Playwright, which failed inside Playwright's own bundle
 *  with "Cannot read properties of undefined" - an error that says nothing
 *  about the actual problem. Resolution fails here instead, naming the reason
 *  and the fix.
 *
 *  LEAF prefers PlantVillage imagery on purpose. Checks that exercise the
 *  accepted path need a leaf the model actually accepts, and the shipped model
 *  declines most in-the-wild photographs by design, so an auto-picked PlantDoc
 *  image would fail those checks for a reason that is correct behaviour.
 */
const fs = require('fs');
const path = require('path');

const REPO = path.resolve(__dirname, '..', '..');
const IMG = /\.(jpe?g|png|webp)$/i;

function firstFile(dir, depth = 3, prefer = null) {
  let st;
  try { st = fs.statSync(dir); } catch { return null; }
  if (st.isFile()) return IMG.test(dir) ? dir : null;
  if (depth === 0) return null;
  const entries = fs.readdirSync(dir).sort();
  // Two passes, so a preferred source wins over alphabetical order even when
  // it sits in a later subdirectory.
  for (const pass of prefer ? [prefer, null] : [null]) {
    for (const e of entries) {
      const full = path.join(dir, e);
      let isDir = false;
      try { isDir = fs.statSync(full).isDirectory(); } catch { continue; }
      if (pass && !isDir && !pass.test(e)) continue;
      const hit = firstFile(full, depth - 1, prefer);
      if (hit && (!pass || pass.test(path.basename(hit)))) return hit;
    }
  }
  return null;
}

function resolveFixtures({ quiet = false } = {}) {
  const leaf = process.env.LEAF
    || firstFile(path.join(REPO, 'datasets/prepared/images/grape'), 3,
                 /^plantvillage_/)
    || firstFile(path.join(REPO, 'datasets/prepared/images/grape'));
  const nonplant = process.env.NONPLANT
    || firstFile(path.join(REPO, 'datasets/ood/non_plant_objects'));

  for (const [name, v, hint] of [
    ['LEAF', leaf, 'datasets/prepared/images/<crop>/...'],
    ['NONPLANT', nonplant, 'datasets/ood/non_plant_objects/...'],
  ]) {
    if (!v || !fs.existsSync(v)) {
      console.error(`FATAL: no ${name} fixture. Set ${name}=/path/to/image.jpg,`
        + ` or run the data stages so ${hint} exists.`);
      process.exit(2);
    }
  }
  if (!quiet) {
    console.log(`  fixtures: LEAF=${path.relative(REPO, leaf)}  `
      + `NONPLANT=${path.relative(REPO, nonplant)}`);
  }
  return { LEAF: leaf, NONPLANT: nonplant, REPO };
}

module.exports = { resolveFixtures, firstFile, REPO };
