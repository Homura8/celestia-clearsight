/** Print Markdown tables from scripts/effectiveness/results/*.json (used to build the docs). */
import fs from 'node:fs';
import path from 'node:path';
const dir = path.join(path.dirname(new URL(import.meta.url).pathname), 'results');
const order = ['desk-myopia-0.5', 'desk-myopia-1.0', 'desk-myopia-1.5', 'desk-presby-1.0', 'desk-astig-1.25', 'hidpi-myopia-1.0'];
const f2 = (v: number) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2);
for (const id of order) {
  const file = path.join(dir, `${id}.json`);
  if (!fs.existsSync(file)) continue;
  const d = JSON.parse(fs.readFileSync(file, 'utf8'));
  const orig = d.results[0];
  const [s1, s2] = d.reserveSizes.map((x: number) => x.toFixed(2));
  console.log(`\n#### ${d.condition.label} (${d.pixelsPerDegree.toFixed(1)} px/deg, PSF ${d.designPsf.size}px ${d.designPsf.reliability}, 1st OTF null ${d.designPsf.firstNullCpd?.toFixed(1) ?? '—'} cpd)\n`);
  console.log(`| Method | Acuity matched (sharp / ideal) | Δ vs Original | −0.25 D | +0.25 D | −0.5 D | In focus ("glasses") | Reserve @${s1} matched | Reserve @${s2} matched | Reserve @${s1} in focus | Chroma p99 | ms (256²) |`);
  console.log('| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |');
  for (const r of d.results) {
    const a = r.acuity;
    const cens = (c: string) => (c === 'ceiling' ? '≥' : c === 'floor' ? '≤' : '');
    console.log(
      `| ${r.method} | ${cens(a.matched.censoredSharp)}${a.matched.sharp.toFixed(2)} / ${a.matched.ideal.toFixed(2)} | ${f2(a.matched.sharp - orig.acuity.matched.sharp)} | ${a['-0.25'].sharp.toFixed(2)} | ${a['+0.25'].sharp.toFixed(2)} | ${a['-0.5'].sharp.toFixed(2)} | ${cens(a.focus.censoredSharp)}${a.focus.sharp.toFixed(2)} | ${r.reserve[s1].matched.sharp.toFixed(2)} | ${r.reserve[s2].matched.sharp.toFixed(2)} | ${r.reserve[s1].focus.sharp.toFixed(2)} | ${r.chromaP99.toFixed(3)} (b ${r.chromaMeanSignedB >= 0 ? '+' : ''}${r.chromaMeanSignedB.toFixed(3)}) | ${r.timeMs256.toFixed(0)} |`
    );
  }
}

// Cross-condition headline table (shipped configurations vs. references), sharp observer.
const pick = ['Original', 'CSF-ADMM (current default)', 'ClearSight Legibility (shipped, 8 it)', 'Legibility-RT FIR (shipped)'];
console.log('\n#### Headline: shipped configurations across conditions (sharp observer)\n');
console.log('| Condition | Acuity matched: Orig / CSF-ADMM / **Legibility** / Legibility-RT | Acuity −0.5 D offset | Acuity in focus ("glasses") | Reserve @+0.1 logMAR matched | Chroma p99 (CSF-ADMM) |');
console.log('| :-- | :-- | :-- | :-- | :-- | --: |');
for (const id of order) {
  const file = path.join(dir, `${id}.json`);
  if (!fs.existsSync(file)) continue;
  const d = JSON.parse(fs.readFileSync(file, 'utf8'));
  const rows = pick.map((m) => d.results.find((r: { method: string }) => r.method === m));
  if (rows.some((r) => !r)) continue;
  const s1 = d.reserveSizes[0].toFixed(2);
  const col = (fn: (r: any) => number) => rows.map((r, i) => (i === 2 ? `**${fn(r).toFixed(2)}**` : fn(r).toFixed(2))).join(' / ');
  console.log(
    `| ${d.condition.label} | ${col((r) => r.acuity.matched.sharp)} | ${col((r) => r.acuity['-0.5'].sharp)} | ${col((r) => r.acuity.focus.sharp)} | ${col((r) => r.reserve[s1].matched.sharp)} | ${rows[1].chromaP99.toFixed(3)} |`
  );
}

// Control baselines (tuning conditions): is the gain optical compensation or luminance remapping?
const controls = ['Original', 'ClearSight Legibility (shipped, 8 it)', 'Control: contrast remap only (no inverse)', 'Control: Legibility designed for in-focus eye (placebo)'];
console.log('\n#### Control baselines (sharp observer, matched eye)\n');
console.log('| Condition | Original | **Legibility (shipped)** | Contrast remap only | Placebo: designed for in-focus eye |');
console.log('| :-- | --: | --: | --: | --: |');
for (const id of order) {
  const file = path.join(dir, `${id}.json`);
  if (!fs.existsSync(file)) continue;
  const d = JSON.parse(fs.readFileSync(file, 'utf8'));
  const rows = controls.map((m) => d.results.find((r: { method: string }) => r.method === m));
  if (rows.some((r) => !r)) continue;
  console.log(`| ${d.condition.label} | ${rows.map((r, i) => (i === 1 ? `**${r.acuity.matched.sharp.toFixed(2)}**` : r.acuity.matched.sharp.toFixed(2))).join(' | ')} |`);
}

// Held-out validation: conditions and observer seed never used to choose any Legibility parameter.
const hoDir = path.join(dir, 'heldout');
if (fs.existsSync(hoDir)) {
  const ho = ['Original', 'CSF-ADMM (current default)', 'ClearSight Legibility (shipped, 8 it)', 'Legibility-RT FIR (shipped)', 'Control: contrast remap only (no inverse)', 'Control: Legibility designed for in-focus eye (placebo)'];
  console.log('\n#### Held-out validation (sharp observer; matched / −0.5 D / in focus)\n');
  console.log('| Held-out condition | Original | CSF-ADMM | **Legibility** | Legibility-RT | Contrast remap | Placebo |');
  console.log('| :-- | :-- | :-- | :-- | :-- | :-- | :-- |');
  for (const f of fs.readdirSync(hoDir).filter((x) => x.endsWith('.json')).sort()) {
    const d = JSON.parse(fs.readFileSync(path.join(hoDir, f), 'utf8'));
    const rows = ho.map((m) => d.results.find((r: { method: string }) => r.method === m));
    if (rows.some((r) => !r)) continue;
    const cell = (r: any, i: number) => {
      const t = `${r.acuity.matched.sharp.toFixed(2)} / ${r.acuity['-0.5'].sharp.toFixed(2)} / ${r.acuity.focus.sharp.toFixed(2)}`;
      return i === 2 ? `**${t}**` : t;
    };
    console.log(`| ${d.condition.label.replace(/^Held-out: /, '')} | ${rows.map(cell).join(' | ')} |`);
  }
}
