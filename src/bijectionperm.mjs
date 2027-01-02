/**
 * Random permutations from keyed bijections: perm[i] = f(i), where f is a
 * pseudorandom permutation of [0, n) chosen by the seed. One kernel, one
 * 4-byte write per element (or, with gather, out[i] = in[f(i)]).
 *
 *   const perm = new FeistelPerm({ device, n, seed });
 *   await perm.execute({ outputBuffer });                 // n u32s
 *   const perm = new MitchellPerm({ device, n, seed, gather: true });
 *   await perm.execute({ inputBuffer, outputBuffer });   // n 64-bit values each
 *
 * Four bijections:
 *
 *   FeistelPerm     Feistel network with a triple32 or multiply-shift round
 *                   function (cheap; a heuristic pseudorandom permutation), on
 *                   a domain fitted to n: about n + sqrt(n)
 *   KenslerPerm     Kensler's permute() (Pixar, "Correlated Multi-Jittered
 *                   Sampling", 2013): one invertible hash on the next power of
 *                   two, domain under 2n
 *   SwapOrNotPerm   Hoang, Morris and Rogaway's swap-or-not cipher (CRYPTO
 *                   2012), directly on [0, n): no padding
 *   MitchellPerm    Mitchell, Stokes, Frank and Holmes, "Bandwidth-Optimal
 *                   Random Shuffling for GPUs" (ACM TOPC 2022), as NVIDIA
 *                   Thrust's thrust::shuffle implements it, bit for bit
 *
 * A bijection on a domain larger than n is restricted to [0, n) in one of
 * two ways (option mode), each in one kernel:
 *
 *   "walk"   cycle walking: apply f until the value is below n (i's cycle
 *            contains i, so this ends). Each invocation walks a different
 *            distance, and a subgroup waits for its longest walk, so just
 *            above a power of two this costs several times the domain's ratio
 *            to n. With a domain of exactly n there is no walking.
 *   "scan"   what Thrust does: evaluate f once on every index of the domain,
 *            keep the values below n, and compact them in index order with a
 *            scan fused into the same pass (see scanWGSL). Every invocation
 *            does the same work. Needs n < 2^30. The output is a different
 *            permutation from walk's: both are f restricted to [0, n), in
 *            different orders.
 *
 * "auto", the default except for MitchellPerm, walks when the domain is at
 * most 1.01n (or n >= 2^30) and scans otherwise. On power-of-two domains with
 * 8 Feistel rounds, walking is 1.1x (M5 Pro) and 1.5x (V100) scan's speed at
 * 2^24, and scan is 2.2-2.5x walking's at 2^24 + 1. (For a bijection as cheap
 * as KenslerPerm's, walking can win there too, as on a V100.)
 *
 * Fairness: a keyed bijection reaches at most 2^(key bits) of the n!
 * permutations, so none of these is uniform; their quality rests on f being
 * a good pseudorandom permutation. The output does not depend on the
 * hardware: walk uses no atomics, and scan's only carry counts, whose sums
 * do not depend on timing. reference() computes it on the CPU.
 *
 * Common options: n (required, 1..2^31), mode, seed (default 0x2545f491), gather
 * (default false: write the permutation; true: out[i] = inputBuffer[f(i)]),
 * valueType (gathered values' WGSL type, default "vec2u"), phaseLimit (run
 * only the first phaseLimit of `phases`). Scan mode also has:
 *
 *   perThread        domain indices per invocation (default 4: of 2, 4, 8 and
 *                    16, the fastest or within 1% of it at 2^24 + 1, with 8
 *                    Feistel rounds and Mitchell's 24, on an M5 Pro and a V100)
 *   maxSpins         reads of an earlier tile's unposted count before counting
 *                    that tile here (default 1024, which left no fallbacks on
 *                    those GPUs). Too few is costly: a fallback repeats a whole
 *                    tile's work, and the dearer f is, the later a tile posts.
 *                    4 spins gave 0.8-1.3 fallbacks per tile with 8 rounds
 *   countFallbacks   count fallbacks and lookback steps, for scanStats()
 *   simulateStalls   testing: tiles that are multiples of this never post, so
 *                    every later tile must fall back over them
 *
 * Buffers: outputBuffer (n u32s, or n values with gather), inputBuffer
 * (gather only). Internal: round keys, parameters and, in scan mode, one word
 * per tile (`spine`) and the tile counter (`bump`).
 *
 * Origin: written for the random-permutations paper (Owens et al.), where the
 * round keys are derived from the seed exactly as here.
 */
import { BasePrimitive, Kernel, AllocateBuffer, UniformStruct } from "./primitive.mjs";
import { BinOpAdd } from "./binop.mjs";
import { randomBitsWGSL, MULHI_WGSL, pmT32JS, pmRandJS, pmBoundedJS, mulhiJS } from "./random.mjs";

const WORKGROUP_SIZE = 256;
const WALK_MAX_DOMAIN = 1.01; /* "auto" walks on domains up to this many times n */
const SCAN_MAX_N = 2 ** 30; /* scan mode: a count and two flags share 32 bits */
const bitWidth = (x) => (x === 0 ? 0 : 32 - Math.clz32(x));
const isPowerOfTwo = (x) => bitWidth(x) !== bitWidth(x - 1);
const VALUE_WORDS = {
  u32: 1,
  i32: 1,
  f32: 1,
  vec2u: 2,
  vec2i: 2,
  vec2f: 2,
  vec4u: 4,
  vec4i: 4,
  vec4f: 4,
};

/** Base class: a subclass supplies the bijection (WGSL fn bijection(x) and a
 * bit-exact JS bijectionJS(x)), its round keys and its parameters. The
 * parameters struct must start with n; WGSL sees it as `bp` and the keys as
 * `roundKeys: array<u32>`. */
export class BijectionPerm extends BasePrimitive {
  constructor(args) {
    super(args);
    if (!(Number.isInteger(this.n) && this.n >= 1 && this.n <= 2 ** 31)) {
      throw new Error(`${this.constructor.name}: requires an integer n in [1, 2^31]`);
    }
    this.seed = (this.seed ?? 0x2545f491) >>> 0;
    this.gather ??= false;
    this.valueType ??= "vec2u";
    if (this.gather && !(this.valueType in VALUE_WORDS)) {
      throw new Error(`${this.constructor.name}: unknown valueType ${this.valueType}`);
    }
    this.mode ??= this.defaultMode;
    if (!["auto", "walk", "scan"].includes(this.mode))
      throw new Error(`${this.constructor.name}: unknown mode ${this.mode}`);
    this.knownBuffers = this.gather ? ["inputBuffer", "outputBuffer"] : ["outputBuffer"];
    this.workgroupSize = WORKGROUP_SIZE;
    this.datatype = "u32";
    this.binop = new BinOpAdd({ datatype: "u32" }); /* scan mode's workgroup scans */
    if (this.mode === "scan" && this.n >= SCAN_MAX_N) {
      throw new Error(`${this.constructor.name}: mode "scan" needs n < 2^30; use mode "walk"`);
    }
    this.perThread ??= 4;
    this.maxSpins ??= 1024;
    this.countFallbacks ??= false;
    this.simulateStalls ??= 0;
    for (const [name, least] of [
      ["perThread", 1],
      ["maxSpins", 1],
      ["simulateStalls", 0],
    ]) {
      if (!(Number.isInteger(this[name]) && this[name] >= least)) {
        throw new Error(`${this.constructor.name}: ${name} must be an integer of at least ${least}`);
      }
    }
  }
  get defaultMode() {
    return "auto";
  }
  /** the mode that runs: "auto" walks when the domain is n, or so little
   * larger that a second step is rare even for a whole subgroup, or when n is
   * too large for scan; it scans otherwise */
  get resolvedMode() {
    if (this.mode !== "auto") return this.mode;
    return this.domain <= WALK_MAX_DOMAIN * this.n || this.n >= SCAN_MAX_N ? "walk" : "scan";
  }
  get phases() {
    return [this.resolvedMode === "scan" ? "scan" : "bijection"];
  }
  /** the bijection's domain: 2^domainBits (n when a subclass sets none) */
  get domain() {
    return this.domainBits === undefined ? this.n : 2 ** this.domainBits;
  }
  /** scan mode's tiles */
  get tiles() {
    return Math.ceil(this.domain / (WORKGROUP_SIZE * this.perThread));
  }

  /** WGSL type of an output element */
  get elementType() {
    return this.gather ? this.valueType : "u32";
  }
  get elementWords() {
    return this.gather ? VALUE_WORDS[this.valueType] : 1;
  }

  /* ---- what a subclass supplies ---- */
  /** WGSL: fn bijection(x: u32) -> u32, and anything it needs */
  bijectionWGSL() {
    throw new Error("BijectionPerm: subclass must define bijectionWGSL()");
  }
  /** the same function in JavaScript, bit for bit */
  bijectionJS(x) {
    throw new Error("BijectionPerm: subclass must define bijectionJS()");
  }
  /** the round keys (Uint32Array) */
  get roundKeys() {
    throw new Error("BijectionPerm: subclass must define roundKeys");
  }
  /** { params: UniformStruct (starts with n), values } */
  get parameters() {
    throw new Error("BijectionPerm: subclass must define parameters");
  }

  /* ---- shared ---- */
  /** f restricted to [0, n) by cycle walking */
  walkJS(i) {
    let x = this.bijectionJS(i);
    while (x >= this.n) x = this.bijectionJS(x);
    return x;
  }

  /** the indices execute() writes (with gather, the input positions it
   * reads): cycle walking, or (scan) f's values below n in index order */
  reference() {
    if (this.resolvedMode === "walk") return Uint32Array.from({ length: this.n }, (_, i) => this.walkJS(i));
    const out = new Uint32Array(this.n);
    for (let i = 0, pos = 0; pos < this.n; i++) {
      const k = this.bijectionJS(i);
      if (k < this.n) out[pos++] = k;
    }
    return out;
  }

  /** "" if the output is reference() (gathered, with gather), else the first differences */
  validate = (args = {}) => {
    const out = args.outputBuffer?.cpuBuffer ?? args.outputBuffer ?? this.getBuffer("outputBuffer").cpuBuffer;
    const inp = this.gather
      ? (args.inputBuffer?.cpuBuffer ?? args.inputBuffer ?? this.getBuffer("inputBuffer").cpuBuffer)
      : null;
    const ref = this.reference();
    const w = this.elementWords;
    const problems = [];
    for (let i = 0; i < this.n && problems.length < 5; i++) {
      for (let j = 0; j < w; j++) {
        const expected = this.gather ? inp[ref[i] * w + j] : ref[i];
        if (out[i * w + j] !== expected) {
          problems.push(`position ${i}${w > 1 ? ` word ${j}` : ""}: expected ${expected}, got ${out[i * w + j]}`);
          break;
        }
      }
    }
    return problems.length ? "\n" + problems.join("\n") : "";
  };

  /** buffer declarations every kernel shares */
  get commonBuffers() {
    const { params } = this.parameters;
    return [
      { name: "roundKeys", access: "read", type: "array<u32>" },
      { name: "bp", buffer: "bijectionParams", uniform: params },
    ];
  }
  get ioBuffers() {
    const T = this.elementType;
    return [
      { name: "outputBuffer", access: "read_write", type: `array<${T}>` },
      ...(this.gather ? [{ name: "inputBuffer", access: "read", type: `array<${T}>` }] : []),
    ];
  }
  /** output = f(x), or the gathered input value */
  emit(x) {
    return this.gather ? `inputBuffer[${x}]` : x;
  }

  walkWGSL = () => /* wgsl */ `
${this.fnDeclarations.include("computeLinearizedGridParametersSplit")}
${this.bijectionWGSL()}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(builtinsUniform: BuiltinsUniform, builtinsNonuniform: BuiltinsNonuniform) {
  ${this.fnDeclarations.computeLinearizedGridParametersSplit()}
  if (gid >= bp.n) { return; }
  var x = bijection(gid);
  loop {                       /* cycle walking */
    if (x < bp.n) { break; }
    x = bijection(x);
  }
  outputBuffer[gid] = ${this.emit("x")};
}`;

  /** actions every mode starts with */
  setupActions() {
    const outputLength = this.getBuffer("outputBuffer")?.size / (4 * this.elementWords);
    if (!(outputLength >= this.n)) {
      throw new Error(`${this.constructor.name}: outputBuffer must hold n = ${this.n} ${this.elementType}s`);
    }
    const { params, values } = this.parameters;
    const keys = this.roundKeys;
    return [
      params.allocate("bijectionParams", values),
      new AllocateBuffer({
        label: "roundKeys",
        size: Math.max(16, keys.byteLength),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        populateWith: keys,
      }),
    ];
  }

  /** scan mode: thrust::shuffle's compaction, in one pass. Each workgroup
   * takes the next tile (256 * perThread domain indices) from an atomic
   * counter, evaluates f on it, counts the values below n, and posts the count
   * to the tile's word of `spine`. It then looks back over earlier tiles,
   * adding their counts until it meets one that has posted its inclusive sum
   * (the count of everything up to and including it), posts its own inclusive
   * sum, and writes its values.
   *
   * WebGPU does not promise that an earlier workgroup makes progress, so
   * waiting for its count could hang. As in DLDFScan (Thomas Smith's decoupled
   * fallback), a workgroup that has read the same unposted word maxSpins times
   * stops waiting and counts that tile's values itself, by evaluating f on it.
   *
   * This does not use DLDFScan, which scans a buffer; here the values come
   * from f, and the same invocations must write them. It is also simpler: a
   * sum never exceeds n, so for n < 2^30 it shares one atomic u32 with its two
   * flags, is never torn, and needs one invocation to look back and no
   * subgroups. Only relaxed atomics on that one word are used; no tile reads
   * another's output. */
  scanWGSL = () => {
    const posts = this.simulateStalls ? `(tile % ${this.simulateStalls}u) != 0u` : "true";
    const count = (i) => (this.countFallbacks ? `atomicAdd(&stats[${i}], 1u);` : "");
    return /* wgsl */ `
${this.fnDeclarations.include("wgScan")}
${this.bijectionWGSL()}

const PER_THREAD = ${this.perThread}u;
const TILE = ${WORKGROUP_SIZE}u * PER_THREAD;
const INVALID = 0xffffffffu;
/* a word of spine: 0 until posted, then one flag and a count */
const READY = 0x40000000u;      /* this tile's count */
const INCLUSIVE = 0x80000000u;  /* the count of every tile up to this one */
const COUNT = 0x3fffffffu;
const NONE = 0xffffffffu;

var<workgroup> wgTile: u32;
var<workgroup> wgStalled: u32;  /* the tile to fall back on, or NONE: lookback is done */
var<workgroup> wgBefore: u32;   /* the count of every earlier tile */

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(builtinsUniform: BuiltinsUniform, builtinsNonuniform: BuiltinsNonuniform) {
  let lidx = builtinsNonuniform.lidx;
  if (lidx == 0u) { wgTile = atomicAdd(&bump, 1u); }
  let tile = workgroupUniformLoad(&wgTile);
  if (tile >= sp.tiles) { return; }  /* past the last tile (a split dispatch) */

  var keys: array<u32, PER_THREAD>;
  var c = 0u;
  for (var k = 0u; k < PER_THREAD; k++) {
    let i = tile * TILE + lidx * PER_THREAD + k;
    keys[k] = INVALID;
    if (i < sp.domain) {
      let key = bijection(i);
      if (key < bp.n) { keys[k] = key; c += 1u; }
    }
  }
  var total: u32;
  let prefix = wgExclusiveScan(c, &total, builtinsUniform, builtinsNonuniform);
  if (lidx == 0u && ${posts}) {
    atomicStore(&spine[tile], total | select(READY, INCLUSIVE, tile == 0u));
  }

  /* invocation 0's state: before is the count of tiles [next, tile) */
  var before = 0u;
  var next = tile;
  loop {
    if (lidx == 0u) {
      var spins = 0u;
      while (next > 0u && spins < ${this.maxSpins}u) {
        let word = atomicLoad(&spine[next - 1u]);
        if (word == 0u) { spins += 1u; continue; }
        ${count(1)}
        before += word & COUNT;
        next = select(next - 1u, 0u, (word & INCLUSIVE) != 0u);
        spins = 0u;
      }
      wgStalled = select(next - 1u, NONE, next == 0u);
    }
    let stalled = workgroupUniformLoad(&wgStalled);
    if (stalled == NONE) { break; }

    /* fallback: count the stalled tile's values here */
    var c2 = 0u;
    for (var k = 0u; k < PER_THREAD; k++) {
      let i = stalled * TILE + lidx * PER_THREAD + k;
      if (i < sp.domain) { c2 += select(0u, 1u, bijection(i) < bp.n); }
    }
    var total2: u32;
    _ = wgExclusiveScan(c2, &total2, builtinsUniform, builtinsNonuniform);
    if (lidx == 0u) {
      ${count(0)}
      /* post it for others; max never replaces INCLUSIVE with READY, and if
       * the tile posted meanwhile, its word (perhaps INCLUSIVE) is as good */
      let mine = total2 | select(READY, INCLUSIVE, stalled == 0u);
      let word = max(mine, atomicMax(&spine[stalled], mine));
      before += word & COUNT;
      next = select(stalled, 0u, (word & INCLUSIVE) != 0u);
    }
  }
  if (lidx == 0u) {
    if (${posts}) { atomicStore(&spine[tile], (before + total) | INCLUSIVE); }
    wgBefore = before;
  }

  var pos = workgroupUniformLoad(&wgBefore) + prefix;
  for (var k = 0u; k < PER_THREAD; k++) {
    if (keys[k] != INVALID) { outputBuffer[pos] = ${this.emit("keys[k]")}; pos += 1u; }
  }
}`;
  };

  scanCompute() {
    const { tiles, domain } = this;
    this.scanParams ??= new UniformStruct("ScanParams", { domain: "u32", tiles: "u32" });
    const atomics = (name) => ({ name, access: "read_write", type: "array<atomic<u32>>" });
    return [
      ...this.setupActions(),
      this.scanParams.allocate("scanParams", { domain, tiles }),
      /* all cleared on every execute */
      new AllocateBuffer({ label: "spine", size: Math.max(16, tiles * 4) }),
      new AllocateBuffer({ label: "bump", size: 16 }),
      ...(this.countFallbacks ? [new AllocateBuffer({ label: "stats", size: 16 })] : []),
      new Kernel({
        kernel: this.scanWGSL,
        entryPoint: "main",
        label: `${this.constructor.name} scan`,
        buffers: [
          atomics("spine"),
          { name: "bump", access: "read_write", type: "atomic<u32>" },
          ...(this.countFallbacks ? [atomics("stats")] : []),
          ...this.ioBuffers,
          ...this.commonBuffers,
          { name: "sp", buffer: "scanParams", uniform: this.scanParams },
        ],
        resetBuffersForBenchmarkingOnly: ["spine", "bump"],
        getDispatchGeometry: () => this.getSimpleDispatchGeometry({ workgroupCount: tiles }),
        enable: 0 < (this.phaseLimit ?? Infinity),
      }),
    ];
  }

  /** scan mode with countFallbacks: { tiles, fallbacks, lookbacks } of the
   * last execute (summed over its trials) */
  async scanStats() {
    if (!this.countFallbacks || this.resolvedMode !== "scan") {
      throw new Error(`${this.constructor.name}: scanStats() needs scan mode and countFallbacks: true`);
    }
    const readback = this.device.createBuffer({ size: 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.getBuffer("stats").buffer.buffer, 0, readback, 0, 8);
    this.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const [fallbacks, lookbacks] = new Uint32Array(readback.getMappedRange());
    readback.destroy();
    return { tiles: this.tiles, fallbacks, lookbacks };
  }

  compute() {
    if (this.resolvedMode === "scan") return this.scanCompute();
    let step = 0;
    return [
      ...this.setupActions(),
      new Kernel({
        kernel: this.walkWGSL,
        entryPoint: "main",
        label: `${this.constructor.name} bijection`,
        buffers: [...this.ioBuffers, ...this.commonBuffers],
        getDispatchGeometry: () =>
          this.getSimpleDispatchGeometry({
            workgroupCount: Math.ceil(this.n / WORKGROUP_SIZE),
          }),
        enable: step++ < (this.phaseLimit ?? Infinity),
      }),
    ];
  }

  get bytesTransferred() {
    return this.n * 4 * this.elementWords * (this.gather ? 2 : 1);
  }
}

/* ================================================================ Feistel */

/* A round function hashes one half and a round key to 32 bits; the caller
 * reduces that to the other half's size. wgsl(src, key) is its WGSL. */
const FEISTEL_ROUND_FUNCTIONS = {
  triple32: {
    wgsl: (src, key) => `pm_t32(${src} ^ roundKeys[${key}])`,
    js: (src, key) => pmT32JS((src ^ key) >>> 0) >>> 0,
    highBits: false /* a power-of-two half takes the hash's low bits */,
  },
  mulshift: {
    wgsl: (src, key) => `((${src} ^ roundKeys[${key}]) * 0x9e3779b1u)`,
    js: (src, key) => Math.imul((src ^ key) >>> 0, 0x9e3779b1) >>> 0,
    highBits: true /* only its high bits are mixed */,
  },
};

/* floor(h * m / 2^32): a 32-bit hash to [0, m), for m <= 2^16 */
const REDUCE_WGSL = /* wgsl */ `
fn reduceTo(h: u32, m: u32) -> u32 {
  return ((h >> 16u) * m + (((h & 0xffffu) * m) >> 16u)) >> 16u;
}`;
const reduceToJS = (h, m) => Math.floor((h * m) / 2 ** 32); /* exact: under 2^48 */

/**
 * FeistelPerm: a keyed Feistel network, restricted to [0, n).
 *
 * An index splits into a left half L and a right half R, x = L * 2^rBits + R.
 * Rounds alternate: even rounds update L from a hash of R, odd rounds R from a
 * hash of L. Let b be the bit width of n - 1, but at least 8 (as in Thrust's
 * shuffle): on narrower domains a half has so few values that 8 rounds are
 * visibly non-uniform (misc/bijection_quality.mjs small). R has ceil(b/2) bits.
 * halves chooses the size of L, and so the domain:
 *
 *   "fitted" (default)  just enough to cover n: lSize = ceil(n / 2^rBits), so
 *                       the domain exceeds n by less than 2^rBits, about
 *                       sqrt(n), and cycle walking almost never takes a second
 *                       step. L is updated by addition mod lSize. (Black and
 *                       Rogaway, "Ciphers with Arbitrary Finite Domains",
 *                       CT-RSA 2002, with one half kept a power of two so that
 *                       splitting x needs no division.) When n is a power of
 *                       two this is "unbalanced"
 *   "unbalanced"        floor(b/2) bits (as Mitchell et al. do): the domain is
 *                       the next power of two, under 2n. L is updated by XOR
 *   "balanced"          ceil(b/2) bits, the classic network, which swaps its
 *                       halves every round: domain up to 4n
 *
 * Parity: XORing a half with a function of the other is an even permutation,
 * so a Feistel network on a power-of-two domain can only give even
 * permutations, half of them (NVIDIA/cccl issue #12970). So a last step swaps
 * the values 0 and 1 if a bit drawn from the seed says so.
 *
 * Round functions (a half and a 32-bit round key to 32 bits):
 *   "triple32" (default)  triple32(half ^ key): 3 multiplies, 4 xorshifts
 *   "mulshift"            (half ^ key) * 0x9e3779b1: one multiply
 *                         (multiply-shift hashing; needs more rounds)
 * Options: rounds (default 24), roundFunction. Round key r is
 * pmRandJS(seed, r, 0x6a09e667).
 */
export class FeistelPerm extends BijectionPerm {
  constructor(args) {
    super(args);
    this.rounds ??= 24;
    this.roundFunction ??= "triple32";
    if (!(this.roundFunction in FEISTEL_ROUND_FUNCTIONS)) {
      throw new Error(`FeistelPerm: unknown round function ${this.roundFunction}`);
    }
    this.halves ??= "fitted";
    const b = Math.max(8, bitWidth(this.n - 1));
    this.rBits = Math.ceil(b / 2);
    switch (this.halves) {
      case "fitted":
        this.lSize = Math.ceil(Math.max(this.n, 2 ** 8) / 2 ** this.rBits);
        break;
      case "unbalanced":
        this.lSize = 2 ** Math.floor(b / 2);
        break;
      case "balanced":
        this.lSize = 2 ** this.rBits;
        break;
      default:
        throw new Error(`FeistelPerm: unknown halves ${this.halves}`);
    }
    this.params = new UniformStruct("FeistelParams", {
      n: "u32",
      rounds: "u32",
      lSize: "u32",
      rBits: "u32",
      swap01: "u32" /* 1: swap the values 0 and 1 at the end */,
    });
    this.config = {
      roundFunction: this.roundFunction,
      rounds: this.rounds,
      halves: this.halves,
      mode: this.mode,
      gather: this.gather,
      domain: this.domain,
    };
    if (!("label" in args)) this.label += this.makeParamString(["roundFunction", "rounds", "halves", "mode", "gather"]);
  }
  get domain() {
    return this.lSize * 2 ** this.rBits;
  }
  get roundKeys() {
    return (this._keys ??= Uint32Array.from({ length: this.rounds }, (_, r) => pmRandJS(this.seed, r, 0x6a09e667)));
  }
  get swap01() {
    return pmRandJS(this.seed, 0, 0x3c6ef372) & 1;
  }
  get parameters() {
    const { n, rounds, lSize, rBits, swap01 } = this;
    return {
      params: this.params,
      values: { n, rounds, lSize, rBits, swap01 },
    };
  }
  /* A balanced round is also defined to swap the halves. Updating them in turn
   * needs no swaps, but after an odd number of rounds the halves are the
   * other way around. */
  get endsSwapped() {
    return this.halves === "balanced" && this.rounds % 2 === 1;
  }
  bijectionWGSL() {
    const F = FEISTEL_ROUND_FUNCTIONS[this.roundFunction];
    /* half ^= hash, cut to the half's power-of-two size by lCut or rCut: a
     * mask or a shift, computed once, before the loop */
    const cut = (bits) => (F.highBits ? `32u - ${bits}` : `(1u << ${bits}) - 1u`);
    const xorHash = (half, hash, by) => `${half} ^= ${hash} ${F.highBits ? ">>" : "&"} ${by};`;
    const updateL = (key) => {
      const hash = F.wgsl("R", key);
      return isPowerOfTwo(this.lSize)
        ? xorHash("L", hash, "lCut")
        : /* L = (L + hash) mod lSize; L - lSize wraps to a large value when L < lSize */
          `L += reduceTo(${hash}, bp.lSize); L = min(L, L - bp.lSize);`;
    };
    const updateR = (key) => xorHash("R", F.wgsl("L", key), "rCut");
    return /* wgsl */ `
${randomBitsWGSL(null)}
${REDUCE_WGSL}
fn bijection(x: u32) -> u32 {
  let lBits = countTrailingZeros(bp.lSize); /* used if lSize is a power of two */
  let lCut = ${cut("lBits")};
  let rCut = ${cut("bp.rBits")};
  var L = x >> bp.rBits;
  var R = x & ((1u << bp.rBits) - 1u);
  /* two rounds per iteration, so no round tests which half it updates */
  var r = 0u;
  for (; r + 1u < bp.rounds; r += 2u) {
    ${updateL("r")}
    ${updateR("r + 1u")}
  }
  if (r < bp.rounds) { /* an odd number of rounds */
    ${updateL("r")}
  }
  let y = ${this.endsSwapped ? "(R << lBits) | L" : "(L << bp.rBits) | R"};
  return y ^ select(0u, bp.swap01, y < 2u);
}`;
  }
  bijectionJS(x) {
    const F = FEISTEL_ROUND_FUNCTIONS[this.roundFunction];
    const { lSize, rBits } = this;
    const rSize = 2 ** rBits;
    const cut = (hash, size) => (F.highBits ? reduceToJS(hash, size) : hash % size);
    let L = Math.floor(x / rSize),
      R = x % rSize;
    this.roundKeys.forEach((key, r) => {
      if (r % 2 === 1) R ^= cut(F.js(L, key), rSize);
      else if (isPowerOfTwo(lSize)) L ^= cut(F.js(R, key), lSize);
      else L = (L + reduceToJS(F.js(R, key), lSize)) % lSize;
    });
    const y = this.endsSwapped ? R * lSize + L : L * rSize + R;
    return y < 2 ? y ^ this.swap01 : y;
  }
}

/* ================================================================ Kensler */

/**
 * KenslerPerm: Andrew Kensler's permute() ("Correlated Multi-Jittered
 * Sampling", Pixar Technical Memo 13-01, 2013), in the form of camel-cdr's
 * kensler.c (github.com/camel-cdr/cauldron, tools/random/permute): an
 * invertible hash of the low b bits, b = bit width of n - 1, keyed by the
 * 32-bit seed, cycle-walked to [0, n). The domain is under 2n.
 *
 * Each step is invertible on the low b bits: XOR with seed bits, multiply by
 * an odd constant, and x ^= (x & mask) >> s, so the low b bits of the result
 * depend only on the low b bits of x. (Kensler's own version ends with
 * (i + p) mod n after walking; this one XORs the seed inside the walk.)
 * About 6 multiplies, against 3 per triple32 Feistel round. Its quality
 * depends on b: camel-cdr measured its avalanche bias at the ideal level only
 * for b from 23 to 25, worse below 2^15, and degrading past 2^27, as Kensler
 * warned. The seed goes in roundKeys[0].
 */
const KENSLER_JS = (x, seed, mask) => {
  let i = (x ^ seed) >>> 0;
  i = Math.imul(i, 0xe170893d) >>> 0;
  i = (i ^ (seed >>> 16)) >>> 0;
  i = (i ^ ((i & mask) >>> 4)) >>> 0;
  i = (i ^ (seed >>> 8)) >>> 0;
  i = Math.imul(i, 0x0929eb3f) >>> 0;
  i = (i ^ (seed >>> 23)) >>> 0;
  i = (i ^ ((i & mask) >>> 1)) >>> 0;
  i = Math.imul(i, (1 | (seed >>> 27)) >>> 0) >>> 0;
  i = Math.imul(i, 0x6935fa69) >>> 0;
  i = (i ^ ((i & mask) >>> 11)) >>> 0;
  i = Math.imul(i, 0x74dcb303) >>> 0;
  i = (i ^ ((i & mask) >>> 2)) >>> 0;
  i = Math.imul(i, 0x9e501cc3) >>> 0;
  i = (i ^ ((i & mask) >>> 2)) >>> 0;
  i = Math.imul(i, 0xc860a3df) >>> 0;
  i = (i & mask) >>> 0;
  i = (i ^ (i >>> 5)) >>> 0;
  return ((i ^ seed) & mask) >>> 0;
};

export class KenslerPerm extends BijectionPerm {
  constructor(args) {
    super(args);
    this.domainBits = bitWidth(this.n - 1);
    this.mask = (2 ** this.domainBits - 1) >>> 0;
    this.params = new UniformStruct("KenslerParams", { n: "u32", mask: "u32" });
    this.config = { mode: this.mode, gather: this.gather, domainBits: this.domainBits };
    if (!("label" in args)) this.label += this.makeParamString(["mode", "gather"]);
  }
  get roundKeys() {
    return (this._keys ??= Uint32Array.of(this.seed));
  }
  get parameters() {
    return { params: this.params, values: { n: this.n, mask: this.mask } };
  }
  bijectionWGSL() {
    return /* wgsl */ `
fn bijection(x: u32) -> u32 {
  let seed = roundKeys[0];
  let mask = bp.mask;
  var i = x ^ seed;
  i *= 0xe170893du;
  i ^= seed >> 16u;
  i ^= (i & mask) >> 4u;
  i ^= seed >> 8u;
  i *= 0x0929eb3fu;
  i ^= seed >> 23u;
  i ^= (i & mask) >> 1u;
  i *= 1u | (seed >> 27u);
  i *= 0x6935fa69u;
  i ^= (i & mask) >> 11u;
  i *= 0x74dcb303u;
  i ^= (i & mask) >> 2u;
  i *= 0x9e501cc3u;
  i ^= (i & mask) >> 2u;
  i *= 0xc860a3dfu;
  i &= mask;
  i ^= i >> 5u;
  return (i ^ seed) & mask;
}`;
  }
  bijectionJS(x) {
    return KENSLER_JS(x, this.seed, this.mask);
  }
}

/* ================================================================ swap-or-not */

/**
 * SwapOrNotPerm: Hoang, Morris and Rogaway's swap-or-not cipher on [0, n).
 * Round r, with K_r uniform in [0, n) and a one-bit round function F_r:
 *
 *   partner = (K_r - x) mod n;  if F_r(max(x, partner)) = 1 then x = partner
 *
 * F_r is the low bit of triple32(max(x, partner) ^ k_r): a heuristic choice
 * (the security proof needs a real pseudorandom function). Options: rounds
 * (default 6 ceil(log2 n), a parameter rather than the paper's bound). Keys:
 * K_r = pmBoundedJS(n, r, seed), k_r = pmRandJS(r, 1, seed ^ 0xbb67ae85).
 */
export class SwapOrNotPerm extends BijectionPerm {
  constructor(args) {
    super(args);
    this.rounds ??= 6 * Math.ceil(Math.log2(this.n));
    this.params = new UniformStruct("SwapOrNotParams", {
      n: "u32",
      rounds: "u32",
    });
    this.config = { rounds: this.rounds, gather: this.gather };
    if (!("label" in args)) this.label += this.makeParamString(["rounds", "gather"]);
  }
  /** (K_r, k_r) interleaved */
  get roundKeys() {
    if (!this._keys) {
      this._keys = new Uint32Array(2 * this.rounds);
      for (let r = 0; r < this.rounds; r++) {
        this._keys[2 * r] = pmBoundedJS(this.n, r, this.seed);
        this._keys[2 * r + 1] = pmRandJS(r, 1, (this.seed ^ 0xbb67ae85) >>> 0);
      }
    }
    return this._keys;
  }
  get parameters() {
    return { params: this.params, values: { n: this.n, rounds: this.rounds } };
  }
  bijectionWGSL() {
    return /* wgsl */ `
${randomBitsWGSL(null)}
fn bijection(x0: u32) -> u32 {
  var x = x0;
  for (var r = 0u; r < bp.rounds; r++) {
    let K = roundKeys[2u * r];
    /* (K - x) mod n, without overflow for n <= 2^31 */
    let partner = select(K - x, K + (bp.n - x), K < x);
    if ((pm_t32(max(x, partner) ^ roundKeys[2u * r + 1u]) & 1u) == 1u) { x = partner; }
  }
  return x;
}`;
  }
  bijectionJS(x) {
    const n = this.n,
      keys = this.roundKeys;
    for (let r = 0; r < this.rounds; r++) {
      const K = keys[2 * r];
      const partner = K >= x ? K - x : K + (n - x);
      if (pmT32JS((Math.max(x, partner) ^ keys[2 * r + 1]) >>> 0) & 1) x = partner;
    }
    return x;
  }
}

/* ================================================================ Mitchell et al. (Thrust) */

/**
 * MitchellPerm: thrust::shuffle (thrust/detail/random_bijection.h,
 * feistel_bijection; thrust/system/detail/generic/shuffle.inl, shuffle_copy).
 *
 * The bijection ("VariablePhilox") on [0, 2^b), b = max(8, bit_width(n - 1)),
 * r_bits = ceil(b / 2), l_bits = floor(b / 2): L = x >> r_bits, R = x & r_mask,
 * then per round with key k:
 *   product = 0xD2B74407B1CE6E93 * L          (64-bit, mod 2^64)
 *   L' = ((product >> 32) ^ k ^ R) & l_mask
 *   R' = ((u32(product) << (r_bits - l_bits)) | (R >> l_bits)) & r_mask
 * result (L << r_bits) | R.
 *
 * Modes (see the top): "scan", the default, is Thrust's output, bit for bit,
 * computed as Thrust does, in one pass that evaluates f once per index
 * (plus a fallback, since WebGPU does not promise forward progress between
 * workgroups). "walk": for n a power of two (>= 256) the domain is n and this
 * is exactly Thrust's output too.
 * Options: rounds (default 24, Thrust's). Round key r is
 * pmRandJS(seed, r, 0x510e527f).
 */
export class MitchellPerm extends BijectionPerm {
  get defaultMode() {
    return "scan";
  }
  constructor(args) {
    super(args);
    this.rounds ??= 24;
    const b = Math.max(8, bitWidth(this.n - 1));
    this.domainBits = b;
    this.rBits = Math.ceil(b / 2);
    this.lBits = Math.floor(b / 2);
    this.params = new UniformStruct("MitchellParams", {
      n: "u32",
      rBits: "u32",
      lBits: "u32",
      rounds: "u32",
    });
    this.config = {
      mode: this.mode,
      gather: this.gather,
      rounds: this.rounds,
      domainBits: b,
    };
    if (!("label" in args)) this.label += this.makeParamString(["mode", "rounds", "gather"]);
  }
  get roundKeys() {
    return (this._keys ??= Uint32Array.from({ length: this.rounds }, (_, r) => pmRandJS(this.seed, r, 0x510e527f)));
  }
  get parameters() {
    const { n, rBits, lBits, rounds } = this;
    return {
      params: this.params,
      values: { n, rBits, lBits, rounds },
    };
  }
  bijectionWGSL() {
    return /* wgsl */ `
${MULHI_WGSL}
/* Thrust's feistel_bijection::operator() */
fn bijection(x: u32) -> u32 {
  let rMask = (1u << bp.rBits) - 1u;
  let lMask = (1u << bp.lBits) - 1u;
  var L = x >> bp.rBits;
  var R = x & rMask;
  for (var i = 0u; i < bp.rounds; i++) {
    /* product = 0xD2B74407B1CE6E93 * L mod 2^64, as (hi, lo) 32-bit words */
    let lo = 0xB1CE6E93u * L;
    let hi = philox_mulhi(0xB1CE6E93u, L) + 0xD2B74407u * L;
    let lPrime = (hi ^ roundKeys[i]) ^ R;
    let rPrime = (lo << (bp.rBits - bp.lBits)) | (R >> bp.lBits);
    L = lPrime & lMask;
    R = rPrime & rMask;
  }
  return (L << bp.rBits) | R;
}`;
  }
  bijectionJS(x) {
    const rMask = (2 ** this.rBits - 1) >>> 0,
      lMask = (2 ** this.lBits - 1) >>> 0,
      shift = this.rBits - this.lBits;
    let L = x >>> this.rBits,
      R = (x & rMask) >>> 0;
    for (const key of this.roundKeys) {
      const lo = Math.imul(0xb1ce6e93, L) >>> 0;
      const hi = (mulhiJS(0xb1ce6e93, L) + Math.imul(0xd2b74407, L)) >>> 0;
      const lPrime = (hi ^ key ^ R) >>> 0;
      const rPrime = ((lo << shift) | (R >>> this.lBits)) >>> 0;
      L = (lPrime & lMask) >>> 0;
      R = (rPrime & rMask) >>> 0;
    }
    return ((L << this.rBits) | R) >>> 0;
  }
}
