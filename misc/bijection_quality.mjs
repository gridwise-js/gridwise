/* How close keyed bijections come to random permutations, three ways (after
 * camel-cdr, github.com/camel-cdr/cauldron, tools/random/permute).
 *
 * ---- bias: avalanche of input and key bits (CPU, JS mirrors) ----
 *
 *   node misc/bijection_quality.mjs bias [bijections] [sizes] [--samples=N] [--seeds=S]
 *   node misc/bijection_quality.mjs bias feistel4,feistel8,kensler 16,20,24
 *   node misc/bijection_quality.mjs bias feistel8f 16+1,20+12345
 *
 * Sizes are log2 n, or k+m for 2^k + m. Test a bijection whose domain follows
 * n (FeistelPerm's fitted halves) at sizes that are not powers of two: at 2^k
 * it is the unbalanced one.
 *
 * For each bijection f, on its own domain if that is a power of two (balanced
 * Feistel rounds an odd k up to D = k + 1 bits), else restricted to [0, n) by
 * cycle walking, over N random inputs x spread over S seeds:
 *
 *   input bits  P(bit j of f(x) changes when bit i of x is flipped), all i, j < D
 *   key bits    P(bit j of f(x) changes when bit b of the 32-bit seed is flipped)
 *
 * An ideal permutation changes each bit with probability 1/2 (input flips:
 * 2^(D-1) / (2^D - 1), since f(x') never equals f(x)). On [0, n), flips that
 * leave the range are skipped, and the ideal for output bit j is the chance
 * that two different values below n differ there. The tool reports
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
 * permutations came out (perm), and the share of odd permutations (odd, ideal
 * 1/2), as z scores: about -2 to 3 is uniform (odd: -3 to 3). Walk and scan
 * order the values differently, so test both.
 *
 * ---- practrand: a byte stream for PractRand (GPU) ----
 *
 *   node misc/bijection_quality.mjs practrand <bijection> <size> | RNG_test stdin8 -tf 2 -te 1 -tlmax 34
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
 * (For n not a power of two, each is taken on the next one and restricted to
 * [0, n), which is still a fixed bijection.)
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
import { bijections, cpuDevice, pickBijections, parseSizes, sizeName } from "./bijection_configs.mjs";

const positional = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const option = (name) => process.argv.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);
const mode = positional[0];

const randomU32 = () => randomFillSync(new Uint32Array(1))[0];

/* ---------------------------------------------------------------- bias */

/** a random permutation of [0, 2^D) as a bijection: { domain, bijectionJS } */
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
  return { domain: size, bijectionJS: (x) => table[x] };
}

/** { input: { ratio, maxZ }, key: { ratio, maxZ } } for maker at n */
function bias(make, n, samples, seedCount) {
  const seeds = Array.from({ length: seedCount }, randomU32);
  const isRandom = make === "random";
  const first = isRandom ? randomPermutation(Math.log2(n)) : make({ device: cpuDevice, n, seed: seeds[0] });
  const ownDomain = first.domain ?? n;
  /* the range tested: f's domain if a power of two, else [0, n) by cycle walking */
  const whole = Number.isInteger(Math.log2(ownDomain));
  const size = whole ? ownDomain : n;
  const evaluate = (f) => (whole ? (x) => f.bijectionJS(x) : (x) => f.walkJS(x));
  const D = Math.ceil(Math.log2(size));
  const inputCounts = new Float64Array(D * D);
  const inputTrials = new Float64Array(D);
  const keyCounts = new Float64Array(32 * D);
  const perSeed = Math.ceil(samples / seedCount);
  const r = new Uint32Array(1);
  for (let s = 0; s < seedCount; s++) {
    const f = evaluate(
      s === 0 ? first : isRandom ? randomPermutation(D) : make({ device: cpuDevice, n, seed: seeds[s] }),
    );
    const flipped = isRandom
      ? []
      : Array.from({ length: 32 }, (_, b) =>
          evaluate(make({ device: cpuDevice, n, seed: (seeds[s] ^ (1 << b)) >>> 0 })),
        );
    for (let t = 0; t < perSeed; t++) {
      const x = Math.floor((randomFillSync(r)[0] / 2 ** 32) * size);
      const y = f(x);
      for (let i = 0; i < D; i++) {
        const x2 = (x ^ (1 << i)) >>> 0;
        if (x2 >= size) continue;
        inputTrials[i]++;
        const d = y ^ f(x2);
        for (let j = 0; j < D; j++) inputCounts[i * D + j] += (d >>> j) & 1;
      }
      for (let b = 0; b < flipped.length; b++) {
        const d = y ^ flipped[b](x);
        for (let j = 0; j < D; j++) keyCounts[b * D + j] += (d >>> j) & 1;
      }
    }
  }
  /* the chance that two values below size differ in bit j: independent, and distinct */
  const differ = Array.from({ length: D }, (_, j) => {
    const period = 2 ** (j + 1);
    const ones = Math.floor(size / period) * 2 ** j + Math.max(0, (size % period) - 2 ** j);
    return 2 * (ones / size) * (1 - ones / size);
  });
  /* the noise an ideal permutation would show: sampling (1/trials), plus each
   * seed's permutation's own deviation from ideal, which a small domain makes
   * visible (size/2 disjoint input pairs per seed, size outputs per key pair) */
  const summarize = (counts, trials, ideal, domainTerm) => {
    let sumSq = 0,
      maxZ = 0,
      cells = 0;
    counts.forEach((c, at) => {
      const N = trials(Math.floor(at / D)),
        p = ideal(at % D);
      if (N * p < 100) return; /* a bit that is almost never set, or a flip that almost never fits */
      const z = (c / N - p) / Math.sqrt(p * (1 - p) * (1 / N + domainTerm));
      sumSq += z * z;
      maxZ = Math.max(maxZ, Math.abs(z));
      cells++;
    });
    return { ratio: Math.sqrt(sumSq / cells), maxZ };
  };
  return {
    size,
    input: summarize(
      inputCounts,
      (i) => inputTrials[i],
      (j) => (differ[j] * size) / (size - 1),
      2 / (seedCount * size),
    ),
    key: isRandom
      ? null
      : summarize(
          keyCounts,
          () => perSeed * seedCount,
          (j) => differ[j],
          1 / (seedCount * size),
        ),
  };
}

if (mode === "bias") {
  const names = (positional[1] ?? "random,feistel4,feistel8,feistel24,feistel4u,feistel8u,kensler,mitchell").split(",");
  const sizes = parseSizes(positional[2] ?? "16,20,24");
  const samples = Number(option("samples") ?? 2 ** 18);
  const seedCount = Number(option("seeds") ?? 8);
  console.log(
    `avalanche bias over ${samples} inputs and ${seedCount} seeds: bias/noise (1.0 is ideal), max |z| in brackets`,
  );
  console.log(`${"".padEnd(12)}${sizes.map((n) => sizeName(n).padEnd(40)).join("")}`);
  console.log(`${"".padEnd(12)}${sizes.map(() => "input bits          key bits            ".padEnd(40)).join("")}`);
  const fmt = (s) => (s ? `${s.ratio.toFixed(2)} [${s.maxZ.toFixed(1)}]` : "").padEnd(20);
  const notes = [];
  for (const name of names) {
    const make = name === "random" ? "random" : pickBijections(name)[0][1];
    let line = name.padEnd(12);
    for (const n of sizes) {
      if (name === "random" && !(n <= 2 ** 24 && Number.isInteger(Math.log2(n)))) {
        line += "".padEnd(40);
        continue;
      }
      const result = bias(make, n, samples, seedCount);
      line += fmt(result.input) + fmt(result.key);
      if (result.size !== n) notes.push(`${name} at ${sizeName(n)} is tested on its domain, ${result.size}`);
    }
    console.log(line);
  }
  if (notes.length) console.log(notes.join("; "));
  process.exit(0);
}

/* ---------------------------------------------------------------- small */

/** is the permutation odd? n minus its number of cycles, mod 2 */
function isOdd(perm) {
  const seen = new Uint8Array(perm.length);
  let odd = perm.length & 1;
  for (let i = 0; i < perm.length; i++) {
    if (seen[i]) continue;
    odd ^= 1;
    for (let j = i; !seen[j]; j = perm[j]) seen[j] = 1;
  }
  return odd;
}

/** z scores { pos, perm, odd } of maker's permutations of [0, n) over seedCount seeds */
function smallUniformity(make, n, seedCount) {
  const zScore = (counts, outcomes, expected, df, scale = 1) => {
    let chi = (outcomes - counts.length) * expected; /* outcomes never seen */
    for (const c of counts) chi += (c - expected) ** 2 / expected;
    return (chi * scale - df) / Math.sqrt(2 * df);
  };
  const pos = new Uint32Array(n * n);
  const perms = new Map();
  let odd = 0;
  for (let s = 0; s < seedCount; s++) {
    const out = make({ device: cpuDevice, n, seed: randomU32() }).reference();
    for (let i = 0; i < n; i++) pos[i * n + out[i]]++;
    odd += isOdd(out);
    if (n <= 7) perms.set(out.join(), (perms.get(out.join()) ?? 0) + 1);
  }
  let factorial = 1;
  for (let i = 2; i <= n; i++) factorial *= i;
  return {
    /* rows and columns both sum to seedCount, which shrinks the cells' variance by (n - 1) / n */
    pos: zScore(pos, n * n, seedCount / n, (n - 1) ** 2, (n - 1) / n),
    perm: n <= 7 ? zScore([...perms.values()], factorial, seedCount / factorial, factorial - 1) : null,
    odd: (odd - seedCount / 2) / Math.sqrt(seedCount / 4),
  };
}

if (mode === "small") {
  const chosen = pickBijections(positional[1] ?? "feistel8f,feistel8fs,feistel24f,mitchell,mitchellscan");
  const sizes = (positional[2] ?? "2,3,4,5,6,7,8,20,100,256").split(",").map(Number);
  const seedCount = Number(option("seeds") ?? 60000);
  console.log(`uniformity at small n over ${seedCount} seeds: z scores, pos / perm / odd`);
  console.log(`${"".padEnd(14)}${sizes.map((n) => `n=${n}`.padStart(21)).join("")}`);
  for (const [name, make] of chosen) {
    const cells = sizes.map((n) => {
      const { pos, perm, odd } = smallUniformity(make, n, seedCount);
      return `${pos.toFixed(1)} / ${perm === null ? "-" : perm.toFixed(1)} / ${odd.toFixed(1)}`.padStart(21);
    });
    console.log(name.padEnd(14) + cells.join(""));
  }
  process.exit(0);
}

/* ---------------------------------------------------------------- practrand */

if (mode === "practrand") {
  const name = positional[1];
  const n = positional[2] ? parseSizes(positional[2])[0] : 0;
  if (!bijections[name] || !(n >= 2 && n <= 2 ** 30)) {
    console.error(
      "usage: node misc/bijection_quality.mjs practrand <bijection> <size> [--sequential-seeds] [--reverse-input] [--rotate=r]",
    );
    process.exit(1);
  }
  const sequential = process.argv.includes("--sequential-seeds");
  const reverseInput = process.argv.includes("--reverse-input");
  const k = Math.ceil(Math.log2(n)); /* bits of an index */
  const rotate = Number(option("rotate") ?? 0) % k;
  /* stream position -> input (bit-reversed), and output -> the value ranked (rotated) */
  let order = null;
  if (reverseInput) {
    order = new Uint32Array(n);
    for (let i = 0, at = 0; i < 2 ** k; i++) {
      let r = 0;
      for (let b = 0; b < k; b++) r |= ((i >>> b) & 1) << (k - 1 - b);
      if (r >>> 0 < n) order[at++] = r;
    }
  }
  const rotateOnce = (x) => (((x << rotate) | (x >>> (k - rotate))) & (2 ** k - 1)) >>> 0;
  const rotl = (x) => {
    do x = rotateOnce(x);
    while (x >= n); /* cycle walking, if n is not a power of two */
    return x;
  };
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
