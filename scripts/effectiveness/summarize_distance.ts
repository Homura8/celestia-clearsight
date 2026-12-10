/** Markdown tables from scripts/effectiveness/results/distance/tolerance_*.json (docs §13.1). */
import fs from 'node:fs';
import path from 'node:path';
const dir = path.join(path.dirname(new URL(import.meta.url).pathname), 'results', 'distance');
const files = fs.readdirSync(dir).filter((f) => f.startsWith('tolerance_') && f.endsWith('.json'));
type Row = { sphereD: number; setCm: number; actCm: number; factor: number; vergenceErrorD: number; residualAtActualD: number; original: number; admmFixed: number; admmTracked: number; rtFixed: number; rtTracked: number };
const all: Row[] = files.flatMap((f) => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8')).rows as Row[]);
all.sort((a, b) => a.sphereD - b.sphereD || a.setCm - b.setCm || a.factor - b.factor);
const retained = (orig: number, fixed: number, tracked: number) =>
  orig - tracked < 0.04 ? '—' : `${Math.round((100 * (orig - fixed)) / (orig - tracked))}%`;
console.log('| Eye (spectacle Rx) · setting | Actual distance (× setting) | Vergence error | Original | Legibility fixed / tracked | Gain kept | Legibility-RT fixed / tracked | Gain kept |');
console.log('| :-- | :-- | --: | --: | :-- | --: | :-- | --: |');
for (const r of all) {
  const harm = (fixed: number) => (fixed > r.original + 0.02 ? ' ⚠' : '');
  console.log(
    `| ${r.sphereD} D · ${r.setCm} cm | ${r.actCm} cm (×${r.factor}) | ${r.vergenceErrorD >= 0 ? '+' : '−'}${Math.abs(r.vergenceErrorD).toFixed(2)} D | ${r.original.toFixed(2)} | ` +
      `${r.admmFixed.toFixed(2)}${harm(r.admmFixed)} / ${r.admmTracked.toFixed(2)} | ${retained(r.original, r.admmFixed, r.admmTracked)} | ` +
      `${r.rtFixed.toFixed(2)}${harm(r.rtFixed)} / ${r.rtTracked.toFixed(2)} | ${retained(r.original, r.rtFixed, r.rtTracked)} |`
  );
}
