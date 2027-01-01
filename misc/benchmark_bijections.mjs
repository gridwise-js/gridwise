/* Throughput of keyed-bijection permutations at powers of two and just
 * above them, where cycle walking costs the most.
 *
 *   node misc/benchmark_bijections.mjs [bijections] [sizes]
 *   node misc/benchmark_bijections.mjs feistel4,feistel4u,kensler,mitchell 22,22+1,24,24+1,26,26+1
 *
 * Bijections are named in misc/bijection_configs.mjs (default: all but
 * swapornot); sizes are log2 n, with +m for 2^k + m (default
 * 22,22+1,24,24+1,26,26+1). Per run: the domain the bijection works on, as a
 * multiple of n (cycle walking averages that many evaluations per element),
 * the median GPU time after a 1 s warm-up, and elements per second. Each
 * output is checked: it must be a permutation of [0, n), and match the JS
 * mirror at 4,096 positions (walk: the first, the last and random ones; scan:
 * the first 4,096). For scan, a separate counted run reports fallbacks per
 * tile as fb=..., if there were any. */
import { createNodeDevice } from "./node_device.mjs";
import { pickBijections, parseSizes, sizeName } from "./bijection_configs.mjs";

const positional = process.argv.slice(2).filter((a) => !a.startsWith("--"));
const chosen = pickBijections(
  positional[0] ??
    "feistel4,feistel8,feistel4u,feistel8u,feistel24u,feistel4us,feistel8us,feistel24us,kensler,kenslerscan,mitchell,mitchellscan",
);
const sizes = parseSizes(positional[1] ?? "22,22+1,24,24+1,26,26+1");

const { adapter, device } = await createNodeDevice();
console.log(`adapter: ${adapter.info.vendor} ${adapter.info.architecture} ${adapter.info.description ?? ""}`);
if (!device.features.has("timestamp-query")) throw new Error("needs GPU timestamps");

const header = `${"".padEnd(14)}${sizes.map((n) => sizeName(n).padStart(18)).join("")}`;
console.log("G elements/s (domain / n in brackets)");
console.log(header);
for (const [name, make] of chosen) {
  let line = name.padEnd(14);
  for (const n of sizes) {
    const outputBuffer = device.createBuffer({
      size: n * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const perm = make({ device, adapter, n, seed: 0x5eed });
    const { ns } = await perm.benchmark({ outputBuffer, warmMs: 1000 });
    /* check the output */
    const readback = device.createBuffer({
      size: n * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, n * 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(readback.getMappedRange());
    let wrong = "";
    const seen = new Uint8Array(n);
    for (let i = 0; i < n && !wrong; i++) if (out[i] >= n || seen[out[i]]++) wrong = ` NOT A PERMUTATION at ${i}`;
    const scan = perm.resolvedMode === "scan";
    for (let t = 0, x = 0, s = 12345; t < Math.min(n, 4096) && !wrong; t++) {
      let i = t;
      let expected;
      if (scan) {
        do expected = perm.bijectionJS(x++);
        while (expected >= n);
      } else {
        if (t > 0) i = t === 1 ? n - 1 : (s = (Math.imul(s, 1103515245) + 12345) >>> 0) % n;
        expected = perm.walkJS(i);
      }
      if (out[i] !== expected) wrong = ` WRONG at ${i}`;
    }
    readback.unmap();
    readback.destroy();
    let fallbacks = "";
    if (scan) {
      const counted = make({ device, adapter, n, seed: 0x5eed, countFallbacks: true });
      await counted.execute({ outputBuffer, trials: 20 });
      const stats = await counted.scanStats();
      if (stats.fallbacks) fallbacks = ` fb=${(stats.fallbacks / stats.tiles / 20).toFixed(3)}`;
      counted.destroy();
    }
    outputBuffer.destroy();
    const domain = 2 ** perm.domainBits / n;
    perm.destroy();
    line += `${(n / ns).toFixed(2)} [${domain.toFixed(2)}]${fallbacks}${wrong}`.padStart(18);
  }
  console.log(line);
}
process.exit(0);
