import { extractFeatures, toVector, weightedDistance } from '../src/lib/hand';
import { buildHand, SHAPES, type ShapeName } from '../src/lib/synthetic';

const names = Object.keys(SHAPES) as ShapeName[];
const vectors = new Map<ShapeName, number[]>();

for (const name of names) {
  const features = extractFeatures(buildHand(SHAPES[name]), 'Right');
  const vector = toVector(features);
  vectors.set(name, vector);
  const ext = features.extension.map((n) => n.toFixed(2)).join(' ');
  console.log(
    `${name.padEnd(8)} ext[${ext}] up=${features.fingerUp.toFixed(2)} fold=${features.thumbFold.toFixed(2)} hook=${features.indexHook.toFixed(2)} cross=${features.indexMiddleCross.toFixed(2)} cluster=${features.tipCluster.toFixed(2)} front=${features.thumbInFront.toFixed(2)} down=${features.thumbDown.toFixed(2)} peek=${features.thumbPeek.toFixed(2)} ti=${features.thumbIndex.toFixed(2)} im=${features.indexMiddle.toFixed(2)}`,
  );
}

const letters = new Set<string>([
  'A','B','C','D','E','F','G','H','I','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y',
]);

console.log('\nNearest other letter:');
for (const name of names) {
  let best = '';
  let bestD = Infinity;
  for (const other of names) {
    if (other === name || !letters.has(other)) continue;
    const d = weightedDistance(vectors.get(name)!, vectors.get(other)!);
    if (d < bestD) {
      bestD = d;
      best = other;
    }
  }
  console.log(`  ${name.padEnd(8)} -> ${best.padEnd(8)} ${bestD.toFixed(3)}`);
}

console.log('\nTEMPLATES');
for (const name of names) {
  if (!letters.has(name)) continue;
  const v = vectors.get(name)!.map((n) => n.toFixed(3)).join(', ');
  console.log(`  { label: '${name}', vector: [${v}] },`);
}
