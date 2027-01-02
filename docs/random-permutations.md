---
layout: page
title: "Gridwise Random Permutations"
category: gridwise
permalink: /random-permutations/
excerpt: "MultisplitPerm: an unbiased, optionally bit-reproducible GPU random permutation built from a multisplit and a per-group shuffle."
order: 14
---

`MultisplitPerm` writes a uniformly random permutation of 0..n-1 into an output buffer:

```js
import { MultisplitPerm } from "gridwise";

const perm = new MultisplitPerm({ device, n, seed });
await perm.execute({ outputBuffer }); // outputBuffer holds n u32s
```

## How it works

Each index gets a random key. The top G bits of the key choose a group, with G about log2(n / 2048), so groups average about 2,048 elements. One or more multisplit passes of at most 8 bits each move every element into its group. A final kernel then shuffles each group in workgroup memory, one workgroup per group.

Each multisplit pass is a histogram kernel, an exclusive scan of the histogram (a `DLDFScan`, run with the `ExecutePrimitive` action described below), and a scatter kernel. The scatter ranks elements within a digit using workgroup atomics, so the order inside a bucket depends on the hardware's atomic arrival order. That order never reaches the output: the final shuffle draws its own randomness, and every arrangement of a group is equally likely whatever order the group arrives in.

With `reproducible: true`, the final shuffle sorts each of its sub-buckets before shuffling them. The output then depends only on which elements are in each group, so it is bit-identical on every GPU and in every run. `perm.reference()` computes the same permutation on the CPU, and `validate()` compares against it.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `n` | (required) | permutation length |
| `seed` | `0x2545f491` | 32-bit seed |
| `groupSize` | 2048 (1024 when reproducible) | mean group size for the final shuffle |
| `split` | `"auto"` | how the group bits divide into passes: `"even"`, `"wide-first"`, `"narrow-first"`, `"passes:3"`, or explicit widths such as `"5+5+5"` |
| `carry` | `"keys"` (`"indices"` with Philox) | what the passes move: hashed keys (inverted at the end; keyed hash only), `"indices"`, or `"pairs"` (index plus random word; Philox only) |
| `reproducible` | `false` | bit-identical output on every GPU |
| `rng` | `null` | `null` for the keyed hash, or `{ key: [lo, hi], rounds }` for Philox4x32 |
| `phaseLimit` | all | run only the first steps of `perm.phases` (for per-phase timing) |

The fastest `groupSize` and `split` depend on the GPU. `tuneMultisplitPerm({ device, n })` times the candidates on the device and returns the best options. Reproducible output depends on the group size, so for reproducible runs, keep the group size fixed across devices and tune only the split.

## ShunPerm: parallel Fisher-Yates

`ShunPerm` is Shun, Gu, Blelloch, Fineman and Gibbons's parallel Fisher-Yates ("Sequential Random Permutation, List Contraction and Tree Contraction are Highly Parallel", SODA 2015). Its output is bit-identical to sequential Fisher-Yates with the same random swap targets, on any GPU and in any run; `reference()` computes it on the CPU.

```js
import { ShunPerm } from "gridwise";
const perm = new ShunPerm({ device, n, seed });
await perm.execute({ outputBuffer });   // n u32s
await perm.roundsUsed();                // rounds needed; Infinity if maxRounds ran out
```

The iterations run in rounds (reserve both locations of each pending swap with `atomicMax`, then commit the swaps that own both). The number of rounds is about 3 log2 n with high probability and only known on the GPU, so `ShunPerm` records `maxRounds` rounds (default `ceil(3 log2 n) + 16`) and sizes each round with an indirect dispatch: a one-invocation kernel writes the round's workgroup count from the number of iterations still pending, with no trip to the CPU, and rounds after the last dispatch no workgroups. Its kernels cannot be repeated in place, so `trials` must be 1. Options: `n`, `seed`, `rng` (Philox, as for `MultisplitPerm`), `maxRounds`.

## Keyed bijections: FeistelPerm, KenslerPerm, SwapOrNotPerm, MitchellPerm

These write `perm[i] = f(i)` for a pseudorandom bijection `f` of `[0, n)` chosen by the seed. One kernel does it, with no data movement besides one 4-byte write per element. With `gather: true` they write `out[i] = in[f(i)]` instead (64-bit values by default; `valueType` sets the WGSL type). The output depends only on `n` and the seed, and `reference()` computes it on the CPU.

```js
import { FeistelPerm, KenslerPerm, SwapOrNotPerm, MitchellPerm } from "gridwise";
const perm = new FeistelPerm({ device, n, seed, rounds: 8 });
await perm.execute({ outputBuffer });                       // n u32s
const thrust = new MitchellPerm({ device, n, seed, gather: true });
await thrust.execute({ inputBuffer, outputBuffer });       // n vec2u values each
```

- **`FeistelPerm`**: a Feistel network with a `triple32` (default) or one-multiply `mulshift` round function. Options: `rounds` (default 24; 8 are enough, see below) and `roundFunction`. Three choices matter:
  - **The domain is fitted to `n`.** An index splits into a left half of `lSize` values and a right half of 2^`rBits`, about √n each, with `lSize` just enough to cover `n`. So the domain is at most about n + √n, and cycle walking almost never takes a second step. This is Black and Rogaway's a × b construction ("Ciphers with Arbitrary Finite Domains", CT-RSA 2002) with one half kept a power of two, so that splitting an index needs no division.
  - **Rounds add instead of XORing.** Even rounds add a hash of the right half to the left, mod `lSize`; odd rounds the reverse, mod 2^`rBits`. With XOR, a Feistel network on a power-of-two domain can only give even permutations, half of them, as [Thrust's does](https://github.com/NVIDIA/cccl/issues/12970). With addition, odd and even are equally likely.
  - **The domain is at least 256,** as in Thrust. On a domain of 8, 8 rounds were visibly non-uniform.
- **`KenslerPerm`**: Andrew Kensler's `permute()` ("Correlated Multi-Jittered Sampling", Pixar Technical Memo 13-01, 2013), as in camel-cdr's [`kensler.c`](https://github.com/camel-cdr/cauldron/blob/main/tools/random/permute/README.md). It is one invertible hash of the low b bits, keyed by the 32-bit seed: XORs with seed bits, multiplies by odd constants, and `x ^= (x & mask) >> s`, about 6 multiplies in all. Its domain is the next power of two, under 2n. camel-cdr measured its avalanche bias as ideal only from 2^23 to 2^25 (and Kensler warned of degradation past 2^27).
- **`SwapOrNotPerm`**: Hoang, Morris and Rogaway's swap-or-not cipher ("An Enciphering Scheme Based on a Card Shuffle", CRYPTO 2012). It works directly on `[0, n)`. Option: `rounds` (default `6 ceil(log2 n)`).
- **`MitchellPerm`**: Mitchell, Stokes, Frank and Holmes ("Bandwidth-Optimal Random Shuffling for GPUs", ACM TOPC 2022), ported from NVIDIA Thrust's `thrust::shuffle`. It gives the same output as Thrust, bit for bit, for the same round keys.
  - `mode: "scan"` (default) is Thrust's output, bit for bit, computed the way Thrust does: one pass that evaluates `f` on its power-of-two domain and compacts the values below `n` in index order.
  - `mode: "walk"` uses cycle walking in one kernel instead.

When `f`'s domain is larger than `n`, every one of these restricts it to `[0, n)` in one of two ways, chosen by `mode`, each in one kernel. The default, `"auto"` (except for `MitchellPerm`, whose default is `"scan"`, Thrust's output), walks when the domain is at most 1.01n (or `n` is at least 2^30) and scans otherwise. So `FeistelPerm` walks except at small `n`, and scan matters for the bijections whose domain is a power of two.

- **`"walk"`**: cycle walking, in one kernel. Apply `f` until the value is below `n`; this always ends, because `i`'s cycle contains `i`. With a domain under 2n the average walk is under 2 evaluations, but each invocation walks a different distance and a subgroup waits for its longest walk, so just above a power of two this costs several times more than at a power of two.
- **`"scan"`**: Thrust's compaction, for any of the bijections, for `n` under 2^30. Every invocation does the same work, and `f` is evaluated once per domain index. The output is a different permutation from walk's: the same `f` restricted to `[0, n)`, in a different order.

**How scan works.** Each workgroup takes the next tile of 1,024 domain indices, evaluates `f` on them, and counts the values below `n`. To know where to write them, it needs the count of every earlier tile. So each tile posts its count to one shared word, looks back over earlier tiles' words, and adds them up until it meets a tile that has already posted the sum of everything up to itself. It then posts its own sum and writes its values.

An earlier tile may not have posted yet, and WebGPU does not promise that its workgroup is still making progress. So a tile waits only so long (`maxSpins`, 1,024 reads) and then counts the missing tile itself, by evaluating `f` on it. This is Thomas Smith's decoupled fallback, which `DLDFScan` also uses. Two things make it much simpler here than in `DLDFScan`: a tile can always be recounted from `f`, with no input to read, and a count never exceeds `n`, so below 2^30 it fits in one atomic word together with its two flags.

On an M5 Pro and a V100 no tile needed the fallback at 1,024 spins. It is there for correctness, and waiting too briefly is costly, because a fallback repeats a whole tile's work: at 4 spins, 8 Feistel rounds fell back about once per tile. To check another GPU, `countFallbacks: true` and `scanStats()` report how often it happens.

None of these is uniform: a keyed bijection reaches at most 2^(key bits) of the n! permutations. Their quality rests on `f` being a good pseudorandom permutation. They are the fastest way to get a permutation that looks random.

A new keyed bijection is a subclass of `BijectionPerm` that supplies four things:

- `bijectionWGSL()`: a WGSL `fn bijection(x: u32) -> u32`;
- `bijectionJS(x)`: its bit-exact JavaScript mirror;
- `roundKeys`: a `Uint32Array`;
- `parameters`: a `UniformStruct` that starts with `n`, and its values.

`BijectionPerm` provides the buffers, the cycle-walking kernel, gather, `reference()` and `validate()`.

### How fast are they?

G elements/s on an Apple M5 Pro (20 GPU cores) and an NVIDIA V100, January 2027. Bold is the faster mode.

| | M5 Pro, 2^24 | M5 Pro, 2^24 + 1 | V100, 2^24 | V100, 2^24 + 1 |
|---|---|---|---|---|
| `FeistelPerm`, 8 rounds, walk | **29.9** | **26.8** | **80.5** | **64.6** |
| `FeistelPerm`, 8 rounds, scan | 23.3 | 22.8 | 35.6 | 34.8 |
| `MitchellPerm` (24 rounds), walk | **10.9** | 1.80 | **23.5** | 3.97 |
| `MitchellPerm` (24 rounds), scan | 9.86 | **4.95** | 19.3 | **9.71** |

- **Fitting the domain beats compacting a larger one.** An earlier `FeistelPerm` worked on the next power of two, as Mitchell et al. do. At 2^24 + 1 on the V100, both with looped rounds, it ran at 18.7 with scan and the fitted one at 43.4. Sizes that are not powers of two are now 10% (M5 Pro) to 20% (V100) slower than 2^24, for the modular addition.
- **Unrolling the rounds matters in WebGPU.** JavaScript writes out every round, naming its key in a uniform. As a loop over a storage buffer of keys, which WebGPU bounds-checks at every access, `FeistelPerm` ran at 50.8 instead of 80.5 at 2^24 on the V100 and 18.7 instead of 29.9 on the M5 Pro, and `MitchellPerm` at 14.5 instead of 23.5 and 7.0 instead of 10.9.
- **That is close to CUDA.** The same bijection in CUDA runs at 84.7 and 70.4 on the same V100, and NVIDIA's own `thrust::shuffle_copy` (3.6.1, which `MitchellPerm` ports) at 22.1 and 11.2 when it reuses its temporary memory.
- **On a power-of-two domain, walking is about 6× slower just above a power of two,** though the domain only doubles, because a subgroup waits for its longest walk. Scan costs about what the domain says: 2.0× slower.
- **A two-pass scan is half as fast.** An earlier version counted, ran `DLDFScan`, and evaluated `f` again to write.
- **For a very cheap bijection, walking can win anyway.** On the V100, `KenslerPerm` walks at 43.6 at 2^24 + 1 and scanned at 36.8 (with tiles of 2,048 indices), so pass `mode: "walk"` there.

`misc/benchmark_bijections.mjs` measures these and checks every output.

### How random are they?

`misc/bijection_quality.mjs` measures it three ways, which miss different flaws:

- **`bias`** (CPU): for every input bit and output bit, how often flipping the input bit changes the output bit, against what random permutations show at the same sample count (1.0 is random). It sees every bit pair, but only single-bit changes.
- **`practrand`** (GPU, after camel-cdr's [method](https://github.com/camel-cdr/cauldron/blob/main/tools/random/permute/README.md)): permute a sorted array of random bytes and feed the result to [PractRand](https://pracrand.sourceforge.net/). A random permutation gives independent random bytes, so whatever PractRand finds is structure in the bijection. The plain stream shows only the top 8 or so output bits against neighbouring inputs; `--reverse-input` (bit-reversed input order) and `--rotate=r` (rotate the output before ranking) move that window, and an ideal permutation still gives random bytes.
- **`small`** (CPU): at tiny n, count over many seeds where each index lands and which of the n! permutations comes out. This is what set the 8-bit minimum domain: on a 3-bit domain, 8 rounds gave z scores of 20 to 300 at n = 5 to 7; on 8 bits they are consistent with uniform.

Results to 8 GB per run (PractRand 0.94, Apple M5 Pro, December 2026 and January 2027):

| Bijection | Bias test, 2^12 to 2^26 | PractRand |
|---|---|---|
| `FeistelPerm`, 4 rounds | biased below 2^22 | an earlier form (XOR rounds, power-of-two domain) failed at every size from 2^16 to 2^24 |
| `FeistelPerm`, 8 rounds | clean, at powers of two and between them | passes 30 runs: n = 2^16 + 1, 2^20, 2^20 + 300,000, 2^24 + 1 and 2^26, each with inputs in order and bit-reversed, and outputs rotated by 0, 8 and 16 bits |
| `FeistelPerm`, 24 rounds; `MitchellPerm`; `SwapOrNotPerm` | clean | `MitchellPerm` passes at 2^16 to 2^26 |
| `KenslerPerm` | biased at 2^16 to 2^22; broken from 2^26 | fails at 2^26 at 128 MB with `--reverse-input --rotate=25` (passes the plain stream) |

At 2^26, flipping Kensler's input bit 25 always flips output bit 0: its right shifts total 25 bits, so at 26 bits that is the only path from the top bit to bit 0. So use at least 8 Feistel rounds, and don't use `KenslerPerm` where quality matters, however fast it is (58 to 67 G elements/s at 2^22 to 2^26 on an M5 Pro, against 23 to 30 for 8 Feistel rounds). These are empirical results, not a proof that any of these is a pseudorandom permutation.

## Pieces other primitives can use

Writing this primitive added several general-purpose pieces to Gridwise:

- **`ExecutePrimitive` action** (see [Composing Primitives](../composing-primitives/)). A primitive's `compute()` can run another primitive on the same encoder, binding the child's named buffers to its own: `new ExecutePrimitive({ primitive: this.scan, buffers: { inputBuffer: "counts", outputBuffer: "offsets" } })`. Create the child once (for example, in the constructor), not in `compute()`. GPU timing counts and records the child's kernels together with the parent's.
- **`wgScan` in `wgslFunctions`.** An exclusive or inclusive scan of one value per invocation across a workgroup, for any binop: the scan counterpart of `wgReduce`. The subgroup version handles any subgroup size from 4 up. The version for devices without subgroups uses only workgroup barriers, not emulated subgroups, so it does not depend on forward progress.
- **`wgHistogram` in `wgslFunctions`, and bin functions in `bins.mjs`.** The histogram pass counts each element's digit (`RadixBins`) into a workgroup histogram; the [`Histogram`](../histogram/) primitive is built from the same two pieces.
- **`random.mjs`.** WGSL random bits (a keyed invertible hash and Philox4x32) with bit-exact JavaScript mirrors for validation. See [Random Numbers](../random-numbers/).
- **Indirect dispatch.** A `Kernel` with `indirect: "args"` takes its workgroup counts from a GPU buffer, written by an earlier kernel with the `indirectDispatch` WGSL helper (which keeps each dimension within the device's limit). `ShunPerm` sizes each round this way.
- **`destroy()` frees internal buffers.** `BasePrimitive.destroy()` now destroys the GPU buffers the primitive allocated itself with `AllocateBuffer`. Buffers the caller passed in are left alone.
