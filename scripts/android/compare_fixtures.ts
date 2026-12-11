/**
 * Compares two directories of Android parity fixtures (committed vs freshly regenerated) with
 * numeric tolerances, so CI catches stale fixtures without failing on last-bit floating-point
 * differences between platforms (macOS arm64 vs Linux x64 V8 transcendental functions).
 *
 *   npx tsx scripts/android/compare_fixtures.ts <committedDir> <regeneratedDir>
 *
 * Tolerances sit well inside the Kotlin parity tests' own (images 2e-6, observer proportion
 * correct 0.01), so any real change to the TypeScript reference still fails the check.
 */
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const [, , committedDir, freshDir] = process.argv;
const REL = 1e-7;
const ABS = 1e-8;
const PC_ABS = 0.005; // Monte-Carlo proportion correct: a flipped near-tie decision moves it by 1/trials

interface Worst { path: string; diff: number; a: number; b: number }
let failures: string[] = [];
let worst: Worst = { path: '', diff: 0, a: 0, b: 0 };

function walk(a: unknown, b: unknown, path: string, key: string): void {
  if (typeof a === 'number' && typeof b === 'number') {
    const d = Math.abs(a - b);
    const tol = key === 'pc' ? PC_ABS : ABS + REL * Math.abs(a);
    if (d > worst.diff) worst = { path, diff: d, a, b };
    if (!(d <= tol) && !(Number.isNaN(a) && Number.isNaN(b))) failures.push(`${path}: ${a} vs ${b} (|diff| ${d.toExponential(2)} > ${tol.toExponential(2)})`);
    return;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) { failures.push(`${path}: length ${a.length} vs ${b.length}`); return; }
    a.forEach((v, i) => walk(v, b[i], `${path}[${i}]`, key));
    return;
  }
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    const ka = Object.keys(a as object).sort();
    const kb = Object.keys(b as object).sort();
    if (ka.join() !== kb.join()) { failures.push(`${path}: keys differ`); return; }
    for (const k of ka) walk((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k], `${path}.${k}`, k);
    return;
  }
  if (a !== b) failures.push(`${path}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`);
}

let failed = false;
for (const f of readdirSync(committedDir).filter((n) => n.endsWith('.json')).sort()) {
  failures = [];
  worst = { path: '', diff: 0, a: 0, b: 0 };
  walk(JSON.parse(readFileSync(join(committedDir, f), 'utf8')), JSON.parse(readFileSync(join(freshDir, f), 'utf8')), f, '');
  console.log(`${f}: max |diff| ${worst.diff.toExponential(2)}${worst.path ? ` at ${worst.path}` : ''} — ${failures.length ? 'STALE' : 'ok'}`);
  failures.slice(0, 10).forEach((m) => console.log(`  ${m}`));
  if (failures.length) failed = true;
}
if (failed) {
  console.error('Parity fixtures are stale: regenerate them with scripts/android/export_*.ts and commit.');
  process.exit(1);
}
