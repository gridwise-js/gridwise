/* The keyed bijections that misc/bijection_quality.mjs and
 * misc/benchmark_bijections.mjs compare, by name. Each entry makes a
 * BijectionPerm for n and seed; device may be a stand-in ({ features, limits })
 * when only the JS mirrors are used (bijectionJS, walkJS).
 *
 *   feistel4, feistel8, feistel24      balanced halves, triple32 rounds
 *   feistel4u, feistel8u, feistel24u   unbalanced halves (domain under 2n)
 *   feistel4us, feistel8us, feistel24us   the same, compacted by a scan
 *                                      instead of cycle walking (mode "scan")
 *   kensler, kenslerscan               Kensler's permute() (domain under 2n)
 *   feistel8ua                         unbalanced 8 rounds, mode "auto" (the
 *                                      library default): walk at 2^k, else scan
 * Every other entry names its mode (walk unless it says scan).
 *   mitchell                           Thrust's bijection, 24 rounds, cycle-walked
 *   mitchellscan                       the same, Thrust's scan compaction
 *   swapornot                          swap-or-not, 6 lg n rounds (domain n)
 */
import { FeistelPerm, KenslerPerm, MitchellPerm, SwapOrNotPerm } from "../src/bijectionperm.mjs";

export const bijections = {
  feistel4: (o) => new FeistelPerm({ ...o, rounds: 4, halves: "balanced", mode: "walk" }),
  feistel8: (o) => new FeistelPerm({ ...o, rounds: 8, halves: "balanced", mode: "walk" }),
  feistel24: (o) => new FeistelPerm({ ...o, rounds: 24, halves: "balanced", mode: "walk" }),
  feistel4u: (o) => new FeistelPerm({ ...o, rounds: 4, halves: "unbalanced", mode: "walk" }),
  feistel8u: (o) => new FeistelPerm({ ...o, rounds: 8, halves: "unbalanced", mode: "walk" }),
  feistel24u: (o) => new FeistelPerm({ ...o, rounds: 24, halves: "unbalanced", mode: "walk" }),
  feistel4us: (o) => new FeistelPerm({ ...o, rounds: 4, halves: "unbalanced", mode: "scan" }),
  feistel8us: (o) => new FeistelPerm({ ...o, rounds: 8, halves: "unbalanced", mode: "scan" }),
  feistel24us: (o) => new FeistelPerm({ ...o, rounds: 24, halves: "unbalanced", mode: "scan" }),
  feistel8ua: (o) => new FeistelPerm({ ...o, rounds: 8, halves: "unbalanced" }),
  feistel4f: (o) => new FeistelPerm({ ...o, rounds: 4, halves: "fitted", mode: "walk" }),
  feistel8f: (o) => new FeistelPerm({ ...o, rounds: 8, halves: "fitted", mode: "walk" }),
  feistel24f: (o) => new FeistelPerm({ ...o, rounds: 24, halves: "fitted", mode: "walk" }),
  feistel8fs: (o) => new FeistelPerm({ ...o, rounds: 8, halves: "fitted", mode: "scan" }),
  kensler: (o) => new KenslerPerm({ ...o, mode: "walk" }),
  kenslerscan: (o) => new KenslerPerm({ ...o, mode: "scan" }),
  mitchell: (o) => new MitchellPerm({ ...o, mode: "walk" }),
  mitchellscan: (o) => new MitchellPerm({ ...o, mode: "scan" }),
  swapornot: (o) => new SwapOrNotPerm({ ...o, mode: "walk" }),
};

/** a device for the JS mirrors only */
export const cpuDevice = { features: new Set(), limits: {}, adapterInfo: {} };

/** "a,b" -> the named makers, or throws */
export function pickBijections(list) {
  return list.split(",").map((name) => {
    if (!bijections[name])
      throw new Error(`unknown bijection ${name}; choose from ${Object.keys(bijections).join(", ")}`);
    return [name, bijections[name]];
  });
}

/** "22,22+1,24" -> [2^22, 2^22 + 1, 2^24] */
export function parseSizes(list) {
  return list.split(",").map((s) => {
    const [k, plus = "0"] = s.split("+");
    return 2 ** Number(k) + Number(plus);
  });
}
export const sizeName = (n) => {
  const k = Math.floor(Math.log2(n));
  return n === 2 ** k ? `2^${k}` : `2^${k}+${n - 2 ** k}`;
};
