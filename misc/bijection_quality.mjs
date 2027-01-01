/* How close keyed bijections come to random permutations, three ways (after
 * camel-cdr, github.com/camel-cdr/cauldron, tools/random/permute).
 *
 * ---- bias: avalanche of input and key bits (CPU, JS mirrors) ----
 *
 *   node misc/bijection_quality.mjs bias [bijections] [log2 sizes] [--samples=N] [--seeds=S]
 *   node misc/bijection_quality.mjs bias feistel4,feistel8,kensler 16,20,24
 *
 * For each bijection f on its own power-of-two domain of D bits (n = 2^k;
 * balanced Feistel rounds an odd k up to D = k + 1), over N random inputs x
 * spread over S seeds:
 *
 *   input bits  P(bit j of f(x) changes when bit i of x is flipped), all i, j < D
 *   key bits    P(bit j of f(x) changes when bit b of the 32-bit seed is flipped)
 *
 * An ideal permutation changes each bit with probability 1/2 (input flips:
 * 2^(D-1) / (2^D - 1), since f(x') never equals f(x)). The tool reports
 *
 *   bias/noise   sqrt(mean over (i, j) of (p_ij - ideal)^2), divided by what
 *                a random permutation would show: sampling noise, plus (small
 *                domains) each seed's permutation's own deviation, together
 *                sqrt(ideal (1 - ideal) (1/N + 1/(S 2^(D-1)))) for input bits,
 *                2^D for key bits. About 1.0 is indistinguishable from random
 *                permutations at this N; 2.0 is twice the noise
 *   max |z|      the worst single (i, j): about 3.5-4 for D^2 pairs of pure
 *                noise
 *
 * "random" is a real random permutation (Fisher-Yates, sizes up to 2^24; its
 * key flips compare two independent permutations), to show what ideal looks
 * like with the same N. Bias is hash-prospector's measure (nullprogram.com,
 * 2018), and it only sees single-bit avalanche: passing it is necessary, not
 * sufficient.
 *
 * ---- small: uniformity at tiny n (CPU, JS mirrors) ----
 *
 *   node misc/bijection_quality.mjs small [bijections] [sizes] [--seeds=S]
 *   node misc/bijection_quality.mjs small feistel8u,feistel8us 3,4,5,6,7,8
 *
 * For tiny n every outcome can be counted. Over S seeds, chi-squared tests of
 * where each index lands (pos) and, for n <= 7, of which of the n!
 * permutations came out (perm), as z scores: about -2 to 3 is uniform. Walk
 * and scan order the values differently, so test both.
 *
 * ---- practrand: a byte stream for PractRand (GPU) ----
 *
 *   node misc/bijection_quality.mjs practrand <bijection> <log2 n> | RNG_test stdin8 -tf 2 -te 1 -tlmax 34
 *
 * For seed after seed: fill an array of n random bytes, sort it, and write
 * out[i] = sorted[f(i)] for i < n (f from the GPU primitive, cycle-walked to
 * [0, n)). For a uniformly random permutation this is exactly a stream of
 * independent random bytes (a random shuffle of sorted i.i.d. bytes), so
 * whatever PractRand finds is structure in f.
 *
 * Each byte effectively shows only the top 8 bits of f(i), and PractRand
 * compares nearby stream positions, so on its own this tests f's top output
 * bits against its low input bits. Kensler's permute() passes 8 GB at 2^26,
 * though there flipping input bit 25 always flips output bit 0 (its right
 * shifts total 25 bits, so at 26 bits that is the only path from the top
 * bit to bit 0); --reverse-input --rotate=25 puts that pair in view. Two options move the window, each by a fixed bijection, so that an
 * ideal permutation still gives independent random bytes:
 *
 *   --reverse-input   position i shows f(bit-reverse of i in k bits): inputs
 *                     that differ in high bits become neighbours
 *   --rotate=r        rank f(x) rotated left by r of its k bits: other output
 *                     bits become the top 8 the bytes show
 *
 * Seeds are random 32-bit values
 * (crypto), or 1, 2, 3, ... with --sequential-seeds (which also tests how
 * well the seed is mixed in). Bytes are random from crypto. The stream ends
 * when its reader stops reading.
 */
import { randomFillSync } from "node:crypto";
import { bijections, cpuDevice, pickBijections, sizeName } from "./bijection_configs.mjs";

const positional = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const option = (name) => process.argv.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);
const mode = positional[0];

const randomU32 = () => randomFillSync(new Uint32Array(1))[0];

/* ---------------------------------------------------------------- bias */

/** a random permutation of [0, 2^D) as a bijection: { domainBits, bijectionJS } */
function randomPermutation(D) {
  const size = 2 ** D;
  const table = Uint32Array.from({ length: size }, (_, i) => i);
  const r = randomFillSync(new Uint32Array(size));
  for (let i = size - 1; i > 0; i--) {
    const j = Math.floor((r[i] / 2 ** 32) * (i + 1));
    const t = table[i];
    table[i] = table[j];
    table[j] = t;
  }
  return { domainBits: D, bijectionJS: (x) => table[x] };
}

/** { input: { ratio, maxZ }, key: { ratio, maxZ } } for maker at n = 2^k */
function bias(make, k, samples, seedCount) {
  const n = 2 ** k;
  const seeds = Array.from({ length: seedCount }, randomU32);
  const isRandom = make === "random";
  const first = isRandom ? randomPermutation(k) : make({ device: cpuDevice, n, seed: seeds[0] });
  const D = first.domainBits ?? k;
  const domainMask = 2 ** D;
  const inputCounts = new Float64Array(D * D);
  const keyCounts = new Float64Array(32 * D);
  const perSeed = Math.ceil(samples / seedCount);
  const r = new Uint32Array(1);
  for (let s = 0; s < seedCount; s++) {
    const f = s === 0 ? first : isRandom ? randomPermutation(D) : make({ device: cpuDevice, n, seed: seeds[s] });
    const flipped = isRandom
      ? []
      : Array.from({ length: 32 }, (_, b) => make({ device: cpuDevice, n, seed: (seeds[s] ^ (1 << b)) >>> 0 }));
    for (let t = 0; t < perSeed; t++) {
      const x = Math.floor((randomFillSync(r)[0] / 2 ** 32) * domainMask);
      const y = f.bijectionJS(x);
      for (let i = 0; i < D; i++) {
        const d = y ^ f.bijectionJS((x ^ (1 << i)) >>> 0);
        for (let j = 0; j < D; j++) inputCounts[i * D + j] += (d >>> j) & 1;
      }
      for (let b = 0; b < flipped.length; b++) {
        const d = y ^ flipped[b].bijectionJS(x);
        for (let j = 0; j < D; j++) keyCounts[b * D + j] += (d >>> j) & 1;
      }
    }
  }
  const N = perSeed * seedCount;
  /* the noise an ideal permutation would show: sampling (1/N), plus each
   * seed's permutation's own deviation from ideal, which a small domain makes
   * visible (2^(D-1) disjoint input pairs per seed, 2^D outputs per key pair) */
  const summarize = (counts, ideal, domainTerm) => {
    if (!counts) return null;
    const sd = Math.sqrt(ideal * (1 - ideal) * (1 / N + domainTerm));
    let sumSq = 0,
      maxZ = 0;
    for (const c of counts) {
      const dev = c / N - ideal;
      sumSq += dev * dev;
      maxZ = Math.max(maxZ, Math.abs(dev) / sd);
    }
    return { ratio: Math.sqrt(sumSq / counts.length) / sd, maxZ };
  };
  return {
    D,
    input: summarize(inputCounts, 2 ** (D - 1) / (2 ** D - 1), 1 / (seedCount * 2 ** (D - 1))),
    key: isRandom ? null : summarize(keyCounts, 0.5, 1 / (seedCount * 2 ** D)),
  };
}

if (mode === "bias") {
  const names = (positional[1] ?? "random,feistel4,feistel8,feistel24,feistel4u,feistel8u,kensler,mitchell").split(",");
  const logSizes = (positional[2] ?? "16,20,24").split(",").map(Number);
  const samples = Number(option("samples") ?? 2 ** 18);
  const seedCount = Number(option("seeds") ?? 8);
  console.log(
    `avalanche bias over ${samples} inputs and ${seedCount} seeds: bias/noise (1.0 is ideal), max |z| in brackets`,
  );
  console.log(`${"".padEnd(12)}${logSizes.map((k) => `2^${k}`.padEnd(40)).join("")}`);
  console.log(`${"".padEnd(12)}${logSizes.map(() => "input bits          key bits            ".padEnd(40)).join("")}`);
  const fmt = (s) => (s ? `${s.ratio.toFixed(2)} [${s.maxZ.toFixed(1)}]` : "").padEnd(20);
  const notes = [];
  for (const name of names) {
    const make = name === "random" ? "random" : pickBijections(name)[0][1];
    let line = name.padEnd(12);
    for (const k of logSizes) {
      if (name === "random" && k > 24) {
        line += "".padEnd(40);
        continue;
      }
      const result = bias(make, k, samples, seedCount);
      line += fmt(result.input) + fmt(result.key);
      if (result.D !== k) notes.push(`${name} at 2^${k} works on ${result.D} bits`);
    }
    console.log(line);
  }
  if (notes.length) console.log(notes.join("; "));
  process.exit(0);
}

/* ---------------------------------------------------------------- small */

/** z scores { pos, perm } of maker's permutations of [0, n) over seedCount seeds */
function smallUniformity(make, n, seedCount) {
  const zScore = (counts, outcomes, expected, df) => {
    let chi = (outcomes - counts.length) * expected; /* outcomes never seen */
    for (const c of counts) chi += (c - expected) ** 2 / expected;
    return (chi - df) / Math.sqrt(2 * df);
  };
  const pos = new Uint32Array(n * n);
  const perms = new Map();
  for (let s = 0; s < seedCount; s++) {
    const out = make({ device: cpuDevice, n, seed: randomU32() }).reference();
    for (let i = 0; i < n; i++) pos[i * n + out[i]]++;
    if (n <= 7) perms.set(out.join(), (perms.get(out.join()) ?? 0) + 1);
  }
  let factorial = 1;
  for (let i = 2; i <= n; i++) factorial *= i;
  return {
    pos: zScore(pos, n * n, seedCount / n, (n - 1) ** 2),
    perm: n <= 7 ? zScore([...perms.values()], factorial, seedCount / factorial, factorial - 1) : null,
  };
}

if (mode === "small") {
  const chosen = pickBijections(positional[1] ?? "feistel8u,feistel8us,feistel24u,feistel24us,mitchell,mitchellscan");
  const sizes = (positional[2] ?? "2,3,4,5,6,7,8,20,100").split(",").map(Number);
  const seedCount = Number(option("seeds") ?? 60000);
  console.log(`uniformity at small n over ${seedCount} seeds: z scores, where each index lands / which permutation`);
  console.log(`${"".padEnd(14)}${sizes.map((n) => `n=${n}`.padStart(14)).join("")}`);
  for (const [name, make] of chosen) {
    const cells = sizes.map((n) => {
      const { pos, perm } = smallUniformity(make, n, seedCount);
      return `${pos.toFixed(1)} / ${perm === null ? "-" : perm.toFixed(1)}`.padStart(14);
    });
    console.log(name.padEnd(14) + cells.join(""));
  }
  process.exit(0);
}

/* ---------------------------------------------------------------- practrand */

if (mode === "practrand") {
  const name = positional[1];
  const k = Number(positional[2]);
  if (!bijections[name] || !(k >= 1 && k <= 30)) {
    console.error(
      "usage: node misc/bijection_quality.mjs practrand <bijection> <log2 n> [--sequential-seeds] [--reverse-input] [--rotate=r]",
    );
    process.exit(1);
  }
  const sequential = process.argv.includes("--sequential-seeds");
  const reverseInput = process.argv.includes("--reverse-input");
  const rotate = Number(option("rotate") ?? 0) % k;
  const n = 2 ** k;
  /* stream position -> input (bit-reversed), and output -> the value ranked (rotated) */
  const order = reverseInput
    ? Uint32Array.from({ length: n }, (_, i) => {
        let r = 0;
        for (let b = 0; b < k; b++) r |= ((i >>> b) & 1) << (k - 1 - b);
        return r >>> 0;
      })
    : null;
  const rotl = (x) => (((x << rotate) | (x >>> (k - rotate))) & (n - 1)) >>> 0;
  const { createNodeDevice } = await import("./node_device.mjs");
  const { adapter, device } = await createNodeDevice();
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
  const outputBuffer = device.createBuffer({ size: n * 4, usage });
  const readback = device.createBuffer({
    size: n * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const stdout = process.stdout;
  let open = true;
  stdout.on("error", () => (open = false)); /* EPIPE: the reader stopped */
  const write = (bytes) => new Promise((resolve) => (stdout.write(bytes) ? resolve() : stdout.once("drain", resolve)));
  const sorted = new Uint8Array(n);
  const out = new Uint8Array(n);
  console.error(
    `practrand: ${name} on n = ${sizeName(n)}, ${sequential ? "sequential" : "random"} seeds` +
      `${reverseInput ? ", inputs bit-reversed" : ""}${rotate ? `, outputs rotated by ${rotate}` : ""}` +
      `, ${adapter.info.vendor} ${adapter.info.architecture}`,
  );
  for (let s = 1; open; s++) {
    const seed = sequential ? s : randomU32();
    const perm = bijections[name]({ device, adapter, n, seed });
    await perm.execute({ outputBuffer });
    perm.destroy();
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, n * 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const f = new Uint32Array(readback.getMappedRange());
    /* sorted random bytes, by counting sort */
    const counts = new Uint32Array(256);
    for (const b of randomFillSync(out)) counts[b]++;
    for (let v = 0, p = 0; v < 256; v++) sorted.fill(v, p, (p += counts[v]));
    if (order && rotate) for (let i = 0; i < n; i++) out[i] = sorted[rotl(f[order[i]])];
    else if (order) for (let i = 0; i < n; i++) out[i] = sorted[f[order[i]]];
    else if (rotate) for (let i = 0; i < n; i++) out[i] = sorted[rotl(f[i])];
    else for (let i = 0; i < n; i++) out[i] = sorted[f[i]];
    readback.unmap();
    if (open) await write(Buffer.from(out)); /* a copy: out is reused while stdout may still hold it */
  }
  process.exit(0);
}

console.error("usage: node misc/bijection_quality.mjs bias|small|practrand ...   (see the comment at the top)");
process.exit(1);
