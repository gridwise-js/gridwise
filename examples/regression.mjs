import {
  BinOpAdd,
  BinOpMin,
  BinOpMax,
  BinOpMultiply,
} from "../src/binop.mjs";
import { datatypeToTypedArray, getBrowserName } from "../src/util.mjs";
import { DLDFScan } from "../src/scandldf.mjs";
import { HierarchicalScan } from "../src/scan.mjs";
import { randomBitsWGSL, randomBitsJS, pmMixJS, philox4x32JS } from "../src/random.mjs";
import {
  BasePrimitive,
  Kernel,
  AllocateBuffer,
  ExecutePrimitive,
  UniformStruct,
} from "../src/primitive.mjs";
import { OneSweepSort } from "../src/onesweep.mjs";
import { MultisplitPerm } from "../src/multisplitperm.mjs";
import { Multisplit } from "../src/multisplit.mjs";
import { ShunPerm } from "../src/shunperm.mjs";
import { FeistelPerm, KenslerPerm, SwapOrNotPerm, MitchellPerm } from "../src/bijectionperm.mjs";
import { SuffixArray, suffixArrayReference, checkSuffixArray } from "../src/suffixarray.mjs";
import { Histogram } from "../src/histogram.mjs";
import { EvenBins, RangeBins, RadixBins } from "../src/bins.mjs";

export async function main(navigator) {
  const isNode = typeof window === "undefined";

  /* ------------------------------------------------------------------ */
  /* Runner factory — independent pass/total counters per suite           */
  /* ------------------------------------------------------------------ */

  /* Run only the tests whose names match a regular expression: TEST_FILTER in
   * Node (e.g. TEST_FILTER=u64), ?filter= in the browser. */
  const filterSource = isNode ? globalThis.process?.env?.TEST_FILTER : new URLSearchParams(globalThis.location?.search).get("filter");
  const testFilter = filterSource ? new RegExp(filterSource) : null;

  function makeRunner(listEl, summaryEl) {
    let passed = 0;
    let total = 0;

    function report(name, success, message = "") {
      total++;
      if (success) passed++;
      const prefix = success ? "PASS" : "FAIL";
      const detail = message ? ` — ${message}` : "";
      console.log(`[${prefix}] ${name}${detail}`);
      if (listEl) {
        const li = document.createElement("li");
        li.className = success ? "pass" : "fail";
        li.textContent = `${name}${detail}`;
        listEl.appendChild(li);
      }
    }

    function summarize() {
      const msg = `Results: ${passed}/${total} tests passed`;
      console.log(`\n${msg}`);
      if (summaryEl) {
        summaryEl.textContent = msg;
        summaryEl.className = passed === total ? "all-pass" : "some-fail";
      }
    }

    async function runTest(name, testFn) {
      if (testFilter && !testFilter.test(name)) return;
      try {
        const errorStr = await testFn();
        report(name, errorStr === "", errorStr.split("\n")[0]);
      } catch (e) {
        report(name, false, e.message);
      }
    }

    return { report, summarize, runTest };
  }

  /* ------------------------------------------------------------------ */
  /* Device setup                                                         */
  /* ------------------------------------------------------------------ */

  const summaryEl = document.getElementById("summary");
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) {
    const msg = "Fatal: no GPU adapter";
    console.error(msg);
    if (summaryEl) {
      summaryEl.textContent = msg;
      summaryEl.className = "summary some-fail";
    }
    return;
  }
  let useEmu = false;
  if (!isNode) {
    const urlParams = new URLSearchParams(window.location.search);
    if (urlParams.get("disableSubgroups") === "true") {
      useEmu = true;
    }
  }
  const hasSubgroups = adapter.features.has("subgroups") && !useEmu;
  const device = await adapter.requestDevice({
    requiredFeatures: [...(hasSubgroups ? ["subgroups"] : [])],
    requiredLimits: {
      maxComputeWorkgroupStorageSize: 32768 /* required for sort */,
    },
  });
  if (!device) {
    const msg = "Fatal: device creation failed";
    console.error(msg);
    if (summaryEl) {
      summaryEl.textContent = msg;
      summaryEl.className = "summary some-fail";
    }
    return;
  }

  if (!isNode) {
    const platformInfo = document.getElementById("platform-info");
    if (platformInfo) {
      const browserName = getBrowserName();
      const mode = hasSubgroups ? "hardware subgroups" : "emulated subgroups";
      platformInfo.textContent = `(${browserName}, ${mode})`;
    }
  }

  /* ------------------------------------------------------------------ */
  /* Scan / reduce helpers                                                */
  /* ------------------------------------------------------------------ */

  function generateScanInput(datatype, binop, size) {
    const TypedArray = datatypeToTypedArray(datatype);
    const data = new TypedArray(size);
    const isMultiply = binop instanceof BinOpMultiply;
    for (let i = 0; i < size; i++) {
      if (isMultiply) {
        /* keep values tiny to avoid overflow: alternate 1 and 2 */
        data[i] = datatype === "u32" ? (i % 2 === 0 ? 1 : 2) : i % 2 === 0 ? 1 : 2;
      } else {
        switch (datatype) {
          case "u32":
            data[i] = Math.floor(Math.random() * 1000);
            break;
          case "i32":
            data[i] = Math.round((Math.random() - 0.5) * 2000);
            break;
          case "f32":
            /* use small integers: exactly representable, sum stays exact */
            data[i] = Math.round((Math.random() - 0.5) * 200);
            break;
        }
      }
    }
    return data;
  }

  async function runScanTest({ type, datatype, binop, size, Primitive = DLDFScan }) {
    const TypedArray = datatypeToTypedArray(datatype);
    const memsrc = generateScanInput(datatype, binop, size);
    const isReduce = type === "reduce";
    const destBytes = isReduce ? 4 : memsrc.byteLength;

    const primitive = new Primitive({ device, binop, type, datatype });

    const srcBuffer = device.createBuffer({
      size: memsrc.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(srcBuffer, 0, memsrc);

    const destBuffer = device.createBuffer({
      size: destBytes,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });

    const mappableDest = device.createBuffer({
      size: destBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    await primitive.execute({ inputBuffer: srcBuffer, outputBuffer: destBuffer });

    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(destBuffer, 0, mappableDest, 0, destBytes);
    device.queue.submit([encoder.finish()]);

    await mappableDest.mapAsync(GPUMapMode.READ);
    const memdest = new TypedArray(mappableDest.getMappedRange().slice());
    mappableDest.unmap();

    srcBuffer.destroy();
    destBuffer.destroy();
    mappableDest.destroy();

    return primitive.validate({ inputBuffer: memsrc, outputBuffer: memdest });
  }

  /* DLDFScan `length`: one primitive scans the first lengths[j] elements of a
   * buffer of capacity elements, execute after execute; outputs before
   * lengths[j] must match a CPU scan of those elements */
  async function runScanLengthTest({ type, binop, capacity, lengths }) {
    const primitive = new DLDFScan({ device, binop, type, datatype: "u32" });
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const input = device.createBuffer({ size: capacity * 4, usage });
    const output = device.createBuffer({ size: capacity * 4, usage });
    const mappable = device.createBuffer({ size: capacity * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const op = binop instanceof BinOpMax ? (a, b) => Math.max(a, b) : (a, b) => (a + b) >>> 0;
    const identity = 0; /* for both add and max over u32 */
    let errors = "";
    for (const length of lengths) {
      const data = Uint32Array.from({ length: capacity }, () => Math.floor(Math.random() * 1000));
      device.queue.writeBuffer(input, 0, data);
      primitive.length = length;
      await primitive.execute({ inputBuffer: input, outputBuffer: output });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(output, 0, mappable, 0, capacity * 4);
      device.queue.submit([encoder.finish()]);
      await mappable.mapAsync(GPUMapMode.READ);
      const out = new Uint32Array(mappable.getMappedRange().slice(0));
      mappable.unmap();
      let acc = identity, budget = 3;
      for (let i = 0; i < length && budget > 0; i++) {
        const inclusive = op(acc, data[i]);
        const expected = type === "inclusive" ? inclusive : acc;
        if (out[i] !== expected) {
          errors += `\nlength ${length}, position ${i}: expected ${expected}, got ${out[i]}`;
          budget--;
        }
        acc = inclusive;
      }
    }
    for (const b of [input, output, mappable]) b.destroy();
    primitive.destroy();
    return errors;
  }

  /* ------------------------------------------------------------------ */
  /* Sort helpers                                                         */
  /* ------------------------------------------------------------------ */

  /* keys: "random" (default), or for u64 two patterns that isolate one 32-bit
   * word, which OneSweep sorts in separate passes: "high" (random high word,
   * constant low word) and "fewUnique" (16 distinct keys spread over both
   * words: many ties, so a key-value sort also tests stability) */
  const u32Random = () => Math.floor(Math.random() * 2 ** 32);
  function generateSortInput(datatype, size, keys = "random") {
    const TypedArray = datatypeToTypedArray(datatype);
    const data = new TypedArray(size);
    if (datatype === "u64") {
      const distinct = Array.from({ length: 16 }, () => (BigInt(u32Random()) << 32n) | BigInt(u32Random()));
      for (let i = 0; i < size; i++) {
        switch (keys) {
          case "high":
            data[i] = (BigInt(u32Random()) << 32n) | 0x12345678n;
            break;
          case "fewUnique":
            data[i] = distinct[Math.floor(Math.random() * distinct.length)];
            break;
          default:
            data[i] = (BigInt(u32Random()) << 32n) | BigInt(u32Random());
        }
      }
      return data;
    }
    for (let i = 0; i < size; i++) {
      switch (datatype) {
        case "u32":
          /* Use 2^28 range so duplicate keys are extremely rare even at
           * multi-million element sizes (avoids sensitivity to sort stability) */
          data[i] = Math.floor(Math.random() * (1 << 28));
          break;
        case "i32":
          data[i] = Math.round((Math.random() - 0.5) * (1 << 28));
          break;
        case "f32":
          data[i] = (Math.random() - 0.5) * 2000;
          break;
      }
    }
    return data;
  }

  async function runSortTest({ type, datatype, direction, size, keyBits, keys, copyOutputToTemp = true }) {
    const TypedArray = datatypeToTypedArray(datatype);
    const memsrcKeys = generateSortInput(datatype, size, keys);
    const isKeyValue = type === "keyvalue";

    let memsrcPayload = null;
    if (isKeyValue) {
      memsrcPayload = new Uint32Array(size);
      for (let i = 0; i < size; i++) memsrcPayload[i] = i;
    }

    const primitive = new OneSweepSort({
      device,
      datatype,
      inputLength: size,
      type: isKeyValue ? "keyvalue" : "keysonly",
      direction,
      /* true: output guaranteed in keysTemp. false: output stays wherever
       * the last pass wrote it; read primitive.outputKeysBufferName. */
      copyOutputToTemp,
      ...(keyBits !== undefined ? { KEY_BITS: keyBits } : {}),
    });

    const keysInOut = device.createBuffer({
      size: memsrcKeys.byteLength,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(keysInOut, 0, memsrcKeys);

    const keysTemp = device.createBuffer({
      size: memsrcKeys.byteLength,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });

    const mappableKeys = device.createBuffer({
      size: memsrcKeys.byteLength,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    const executeArgs = { keysInOut, keysTemp };

    let payloadInOut, payloadTemp, mappablePayload;
    if (isKeyValue) {
      payloadInOut = device.createBuffer({
        size: memsrcPayload.byteLength,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(payloadInOut, 0, memsrcPayload);

      payloadTemp = device.createBuffer({
        size: memsrcPayload.byteLength,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST,
      });

      mappablePayload = device.createBuffer({
        size: memsrcPayload.byteLength,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });

      executeArgs.payloadInOut = payloadInOut;
      executeArgs.payloadTemp = payloadTemp;
    }

    await primitive.execute(executeArgs);

    const outKeys = { keysInOut, keysTemp }[primitive.outputKeysBufferName];
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outKeys, 0, mappableKeys, 0, outKeys.size);
    if (isKeyValue) {
      const outPayload = { payloadInOut, payloadTemp }[
        primitive.outputPayloadBufferName
      ];
      encoder.copyBufferToBuffer(
        outPayload,
        0,
        mappablePayload,
        0,
        outPayload.size
      );
    }
    device.queue.submit([encoder.finish()]);

    await mappableKeys.mapAsync(GPUMapMode.READ);
    const memdestKeys = new TypedArray(mappableKeys.getMappedRange().slice());
    mappableKeys.unmap();

    let memdestPayload = null;
    if (isKeyValue) {
      await mappablePayload.mapAsync(GPUMapMode.READ);
      memdestPayload = new Uint32Array(mappablePayload.getMappedRange().slice());
      mappablePayload.unmap();
    }

    keysInOut.destroy();
    keysTemp.destroy();
    mappableKeys.destroy();
    if (isKeyValue) {
      payloadInOut.destroy();
      payloadTemp.destroy();
      mappablePayload.destroy();
    }

    if (keyBits !== undefined) {
      return validatePartialKeySort({
        keyBits, direction,
        inputKeys: memsrcKeys, outputKeys: memdestKeys,
        inputPayload: memsrcPayload, outputPayload: memdestPayload,
      });
    }
    const validateArgs = { inputKeys: memsrcKeys, outputKeys: memdestKeys };
    if (isKeyValue) {
      validateArgs.inputPayload = memsrcPayload;
      validateArgs.outputPayload = memdestPayload;
    }
    return primitive.validate(validateArgs);
  }

  /* `length`: one primitive sorts the first lengths[j] elements of buffers of
   * capacity elements, execute after execute (the suffix array's pattern:
   * a shrinking working set). Each result must be the sorted first
   * lengths[j] input elements, with their payloads. */
  async function runSortLengthTest({ type, datatype, capacity, lengths, keyBits }) {
    const isKeyValue = type === "keyvalue";
    const primitive = new OneSweepSort({
      device,
      datatype,
      type: isKeyValue ? "keyvalue" : "keysonly",
      direction: "ascending",
      copyOutputToTemp: true,
      ...(keyBits !== undefined ? { KEY_BITS: keyBits } : {}),
    });
    const bytes = datatype === "u64" ? 8 : 4;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const keysInOut = device.createBuffer({ size: capacity * bytes, usage });
    const keysTemp = device.createBuffer({ size: capacity * bytes, usage });
    const payloadInOut = isKeyValue ? device.createBuffer({ size: capacity * 4, usage }) : null;
    const payloadTemp = isKeyValue ? device.createBuffer({ size: capacity * 4, usage }) : null;
    const read = async (buffer, size) => {
      const mappable = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, mappable, 0, size);
      device.queue.submit([encoder.finish()]);
      await mappable.mapAsync(GPUMapMode.READ);
      const copy = mappable.getMappedRange().slice(0);
      mappable.destroy();
      return copy;
    };
    let errors = "";
    for (const length of lengths) {
      const keys = generateSortInput(datatype, capacity, keyBits !== undefined ? "random" : "fewUnique");
      const payload = Uint32Array.from({ length: capacity }, (_, i) => i);
      device.queue.writeBuffer(keysInOut, 0, keys);
      if (isKeyValue) device.queue.writeBuffer(payloadInOut, 0, payload);
      primitive.length = length;
      await primitive.execute({ keysInOut, keysTemp, ...(isKeyValue && { payloadInOut, payloadTemp }) });
      const TypedArray = datatypeToTypedArray(datatype);
      const outKeys = new TypedArray(await read(keysTemp, length * bytes));
      const outPayload = isKeyValue ? new Uint32Array(await read(payloadTemp, length * 4)) : null;
      const inKeys = keys.slice(0, length);
      const inPayload = payload.slice(0, length);
      const err =
        keyBits !== undefined
          ? validatePartialKeySort({ keyBits, direction: "ascending", inputKeys: inKeys, outputKeys: outKeys, inputPayload: isKeyValue ? inPayload : null, outputPayload: outPayload })
          : validateStableSort({ inputKeys: inKeys, outputKeys: outKeys, inputPayload: isKeyValue ? inPayload : null, outputPayload: outPayload });
      if (err) errors += `\nlength ${length}:${err}`;
    }
    for (const b of [keysInOut, keysTemp, payloadInOut, payloadTemp]) b?.destroy();
    primitive.destroy();
    return errors;
  }

  /* the output must be the input stably sorted (ascending): keys and, for a
   * key-value sort, payloads */
  function validateStableSort({ inputKeys, outputKeys, inputPayload, outputPayload }) {
    const order = Array.from(inputKeys, (_, i) => i).sort((a, b) =>
      inputKeys[a] < inputKeys[b] ? -1 : inputKeys[a] > inputKeys[b] ? 1 : a - b
    );
    let errors = "";
    let budget = 5;
    for (let i = 0; i < order.length && budget > 0; i++) {
      const k = inputKeys[order[i]];
      if (outputKeys[i] !== k || (outputPayload && outputPayload[i] !== inputPayload[order[i]])) {
        errors += `\nposition ${i}: expected (${k}${outputPayload ? `, ${inputPayload[order[i]]}` : ""}), got (${outputKeys[i]}${outputPayload ? `, ${outputPayload[i]}` : ""})`;
        budget--;
      }
    }
    return errors;
  }

  /* A sort with KEY_BITS < key width. OneSweep runs ceil(KEY_BITS / 8)
   * passes of 8-bit digits, so it sorts on the low 8 * ceil(KEY_BITS / 8)
   * bits; the output must be ordered by those bits and must hold the same
   * (key, payload) pairs as the input. Stability-agnostic: many keys share
   * their low bits, and this does not depend on how ties are ordered.
   * Returns "" on success, as primitive.validate() does. */
  function validatePartialKeySort({ keyBits, direction, inputKeys, outputKeys, inputPayload, outputPayload }) {
    const sortedBits = 8 * Math.ceil(keyBits / 8);
    const big = inputKeys instanceof BigUint64Array;
    const mask = big ? (1n << BigInt(sortedBits)) - 1n : sortedBits >= 32 ? 0xffffffff : 2 ** sortedBits - 1;
    const low = big ? (k) => k & mask : (k) => (k & mask) >>> 0;
    let errors = "", budget = 5;
    for (let i = 1; i < outputKeys.length && budget > 0; i++) {
      const a = low(outputKeys[i - 1]), b = low(outputKeys[i]);
      if (direction === "ascending" ? a > b : a < b) {
        errors += `\nOrder error at ${i} (low ${sortedBits} bits): ${a} then ${b}`;
        budget--;
      }
    }
    /* same multiset of (key, payload) pairs, compared as sorted lists */
    const pairs = (keys, vals) => {
      const p = Array.from(keys, (k, i) => [big ? k : k >>> 0, vals ? vals[i] : 0]);
      p.sort((x, y) => (x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : x[1] - y[1]));
      return p;
    };
    if (budget > 0) {
      const pin = pairs(inputKeys, inputPayload), pout = pairs(outputKeys, outputPayload);
      for (let i = 0; i < pin.length && budget > 0; i++) {
        if (pin[i][0] !== pout[i][0] || pin[i][1] !== pout[i][1]) {
          errors += `\nOutput is not a permutation of the input: sorted pair ${i} is (${pout[i]}), expected (${pin[i]})`;
          budget--;
        }
      }
    }
    return errors;
  }

  /* ------------------------------------------------------------------ */
  /* Test definitions                                                     */
  /* ------------------------------------------------------------------ */

  /* [type, datatype, BinOpClass, size] */
  const scanTests = [
    /* cover all three scan types × all three datatypes with Add */
    ["exclusive", "i32", BinOpAdd, 256],
    ["exclusive", "u32", BinOpAdd, 256],
    ["exclusive", "f32", BinOpAdd, 256],
    ["inclusive", "i32", BinOpAdd, 256],
    ["inclusive", "u32", BinOpAdd, 256],
    ["inclusive", "f32", BinOpAdd, 256],
    ["reduce", "i32", BinOpAdd, 256],
    ["reduce", "u32", BinOpAdd, 256],
    ["reduce", "f32", BinOpAdd, 256],
    /* cover all binops */
    ["exclusive", "i32", BinOpMin, 256],
    ["exclusive", "i32", BinOpMax, 256],
    ["exclusive", "i32", BinOpMultiply, 16] /* small size avoids overflow */,
    ["inclusive", "u32", BinOpMin, 256],
    ["inclusive", "u32", BinOpMax, 256],
    ["reduce", "i32", BinOpMin, 256],
    ["reduce", "i32", BinOpMax, 256],
    /* edge-case sizes */
    ["exclusive", "i32", BinOpAdd, 4] /* smaller than one workgroup */,
    ["exclusive", "i32", BinOpAdd, 65536] /* spans many workgroups */,
    ["reduce", "u32", BinOpAdd, 65536],
  ];

  /* [type, datatype, direction, size, keyBits (optional: sort on the low keyBits bits)] */
  const sortTests = [
    /* cover all datatypes ascending */
    ["keysonly", "u32", "ascending", 256],
    ["keysonly", "i32", "ascending", 256],
    ["keysonly", "f32", "ascending", 256],
    /* descending */
    ["keysonly", "u32", "descending", 256],
    ["keysonly", "i32", "descending", 256],
    ["keysonly", "f32", "descending", 256],
    /* edge-case sizes */
    ["keysonly", "u32", "ascending", 32] /* smaller than one tile */,
    ["keysonly", "u32", "ascending", 4096],
    /* key-value */
    ["keyvalue", "u32", "ascending", 256],
    ["keyvalue", "i32", "ascending", 256],
    ["keyvalue", "u32", "descending", 256],
    ["keyvalue", "i32", "descending", 256],
    /* partial key widths (KEY_BITS < 32): only the low digits are sorted.
     * 12 and 20 are not multiples of the 8-bit digit (rounded up to 16, 24) */
    ["keysonly", "u32", "ascending", 1000, 8],
    ["keysonly", "u32", "ascending", 1000, 12],
    ["keysonly", "u32", "ascending", 4096, 16],
    ["keysonly", "u32", "ascending", 4096, 24],
    ["keyvalue", "u32", "ascending", 4096, 20],
    /* 64-bit keys (vec2u). 8 passes for a full key; passes 5-8 sort the high
     * word. A 64b tile is 12 keys/thread x 256 = 3072 keys. */
    ["keysonly", "u64", "ascending", 256],
    ["keysonly", "u64", "descending", 256],
    ["keysonly", "u64", "ascending", 32] /* smaller than one tile */,
    ["keysonly", "u64", "ascending", 10000] /* not a whole number of tiles */,
    ["keysonly", "u64", "ascending", 4096, undefined, "high"] /* only the high-word passes matter */,
    ["keyvalue", "u64", "ascending", 4096],
    ["keyvalue", "u64", "descending", 4096],
    ["keyvalue", "u64", "ascending", 4096, undefined, "fewUnique"] /* ties: stability */,
    ["keyvalue", "u64", "descending", 4096, undefined, "fewUnique"],
    /* partial 64-bit keys: the low KEY_BITS of the whole 64-bit value */
    ["keysonly", "u64", "ascending", 4096, 8] /* 1 pass */,
    ["keysonly", "u64", "ascending", 4096, 32] /* exactly the low word */,
    ["keysonly", "u64", "ascending", 4096, 40] /* crosses into the high word */,
    ["keyvalue", "u64", "ascending", 4096, 48] /* e.g. a packed pair of 24-bit ranks */,
    ["keyvalue", "u64", "descending", 4096, 56],
  ];

  /* No copyOutputToTemp: the output stays in whichever buffer the last pass
   * wrote (keysTemp for an odd pass count, keysInOut for even), and the test
   * reads the buffer that outputKeysBufferName names.
   * [type, datatype, direction, size, keyBits] */
  const sortNoCopyTests = [
    ["keysonly", "u32", "ascending", 4096, 8] /* 1 pass: keysTemp */,
    ["keysonly", "u32", "ascending", 4096, 16] /* 2 passes: keysInOut */,
    ["keyvalue", "u32", "ascending", 4096, 24] /* 3 passes: keysTemp */,
    ["keyvalue", "u32", "ascending", 4096] /* 4 passes: keysInOut */,
    ["keyvalue", "u64", "ascending", 4096, 40] /* 5 passes: keysTemp */,
    ["keyvalue", "u64", "ascending", 4096] /* 8 passes: keysInOut */,
  ];

  /* Large tests: MB-sized buffers (4 bytes/element), sizes divisible by 4,
   * not powers of 2. BinOpMultiply omitted (overflow at large sizes). */
  const largeScanTests = [
    ["exclusive", "i32", BinOpAdd, 1_000_000],
    ["exclusive", "u32", BinOpAdd, 1_000_000],
    ["exclusive", "f32", BinOpAdd, 1_000_000],
    ["inclusive", "i32", BinOpAdd, 3_000_000],
    ["inclusive", "u32", BinOpAdd, 3_000_000],
    ["inclusive", "f32", BinOpAdd, 3_000_000],
    ["reduce", "i32", BinOpAdd, 1_000_000],
    ["reduce", "u32", BinOpAdd, 1_000_000],
    ["reduce", "f32", BinOpAdd, 1_000_000],
    ["exclusive", "i32", BinOpMin, 2_000_000],
    ["exclusive", "u32", BinOpAdd, 16_777_216] /* one large scan: 2^24 elements */,
    ["exclusive", "i32", BinOpMax, 2_000_000],
    ["reduce", "u32", BinOpMin, 3_000_000],
    ["reduce", "u32", BinOpMax, 3_000_000],
  ];

  const largeSortTests = [
    ["keysonly", "u32", "ascending",  1_000_000],
    ["keysonly", "i32", "ascending",  1_000_000],
    ["keysonly", "f32", "ascending",  1_000_000],
    ["keysonly", "u32", "descending", 3_000_000],
    ["keysonly", "i32", "descending", 3_000_000],
    ["keysonly", "f32", "descending", 3_000_000],
    ["keyvalue", "u32", "ascending",  2_000_000],
    ["keyvalue", "i32", "ascending",  2_000_000],
    ["keyvalue", "u32", "descending", 2_000_000],
    ["keyvalue", "i32", "descending", 2_000_000],
    /* partial key widths at a size spanning many partitions */
    ["keysonly", "u32", "ascending", 1_048_576, 12],
    ["keyvalue", "u32", "ascending", 1_048_576, 20],
    /* 64-bit keys: many partitions, so the lookback and fallback run on vec2u keys */
    ["keysonly", "u64", "ascending",  1_000_000],
    ["keysonly", "u64", "descending", 1_000_000],
    ["keyvalue", "u64", "ascending",  1_000_000],
    ["keyvalue", "u64", "ascending",  1_048_576, 48],
    /* one large sort (2^24 elements, 64 MiB of keys) */
    ["keysonly", "u32", "ascending", 16_777_216],
  ];

  /* ------------------------------------------------------------------ */
  /* Run small tests                                                      */
  /* ------------------------------------------------------------------ */

  /* destroy() frees the buffers a primitive allocated itself (here, DLDFScan's
   * spine and parameters) but not the caller's; executing again reallocates. */
  async function runDestroyTest() {
    const size = 65536;
    const binop = new BinOpAdd({ datatype: "u32" });
    const input = new Uint32Array(size).fill(1);
    const inputBuffer = device.createBuffer({
      size: size * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(inputBuffer, 0, input);
    const outputBuffer = device.createBuffer({
      size: size * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST /* zeroed below */,
    });
    const mappable = device.createBuffer({
      size: size * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const primitive = new DLDFScan({ device, binop, type: "exclusive", datatype: "u32" });
    await primitive.execute({ inputBuffer, outputBuffer });
    primitive.destroy();
    let errors = "";
    if (primitive.hasBuffer("spine")) errors += "\nspine still registered after destroy()";
    if (!primitive.hasBuffer("inputBuffer")) errors += "\ncaller's inputBuffer was dropped";
    /* the caller's buffers must still work, and execute() must reallocate */
    device.queue.writeBuffer(outputBuffer, 0, new Uint32Array(size));
    await primitive.execute({ inputBuffer, outputBuffer });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, size * 4);
    device.queue.submit([encoder.finish()]);
    await mappable.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(mappable.getMappedRange().slice());
    mappable.unmap();
    for (let i = 0; i < size && errors === ""; i++) {
      if (out[i] !== i) errors += `\nafter destroy(): element ${i} is ${out[i]}, expected ${i}`;
    }
    primitive.destroy();
    for (const b of [inputBuffer, outputBuffer, mappable]) b.destroy();
    return errors;
  }

  /* ExecutePrimitive: a primitive that runs a DLDFScan into a buffer it
   * allocates itself, then adds 1 to every element in its own kernel. The
   * scan's output buffer exists only as this primitive's AllocateBuffer, so
   * counting kernels (for GPU timing) has to allocate it early. */
  class ScanPlusOne extends BasePrimitive {
    constructor(args) {
      super(args);
      this.knownBuffers = ["inputBuffer", "outputBuffer"];
      this.workgroupSize = 256;
      this.scan = new DLDFScan({
        device: this.device,
        binop: new BinOpAdd({ datatype: "u32" }),
        type: "exclusive",
        datatype: "u32",
        ...(this.disableSubgroups && { disableSubgroups: true }),
      });
    }
    compute() {
      const size = this.getBuffer("inputBuffer").size;
      return [
        new AllocateBuffer({ label: "scanned", size, clearBufferOnReuse: false }),
        new ExecutePrimitive({
          primitive: this.scan,
          buffers: { inputBuffer: "inputBuffer", outputBuffer: "scanned" },
        }),
        new Kernel({
          kernel: /* wgsl */ `
@group(0) @binding(0) var<storage, read> scanned: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputBuffer: array<u32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u,
                                      @builtin(num_workgroups) nwg: vec3u) {
  let i = id.x + id.y * nwg.x * 256u;
  if (i < arrayLength(&outputBuffer)) { outputBuffer[i] = scanned[i] + 1u; }
}`,
          bufferTypes: [["read-only-storage", "storage"]],
          bindings: [["scanned", "outputBuffer"]],
          getDispatchGeometry: () =>
            this.getSimpleDispatchGeometry({ workgroupCount: Math.ceil(size / 4 / 256) }),
        }),
      ];
    }
    destroy() {
      super.destroy();
      this.scan.destroy();
    }
  }

  async function runExecutePrimitiveTest() {
    const size = 65536 + 1024;
    const input = new Uint32Array(size);
    for (let i = 0; i < size; i++) input[i] = (i * 7 + 3) % 11;
    const inputBuffer = device.createBuffer({
      size: size * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(inputBuffer, 0, input);
    const outputBuffer = device.createBuffer({
      size: size * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const mappable = device.createBuffer({
      size: size * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const primitive = new ScanPlusOne({ device, ...(useEmu && { disableSubgroups: true }) });
    let errors = "";
    /* counting before the first execute must work (allocates "scanned" early) */
    primitive.registerBuffer({ label: "inputBuffer", buffer: inputBuffer, device });
    primitive.registerBuffer({ label: "outputBuffer", buffer: outputBuffer, device });
    const kernels = primitive.countKernels();
    if (kernels !== 2) errors += `\ncountKernels() is ${kernels}, expected 2 (the scan's and our own)`;
    await primitive.execute({ inputBuffer, outputBuffer });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, size * 4);
    device.queue.submit([encoder.finish()]);
    await mappable.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(mappable.getMappedRange().slice());
    mappable.unmap();
    let sum = 0;
    for (let i = 0; i < size && errors === ""; i++) {
      if (out[i] !== sum + 1) errors += `\nelement ${i}: expected ${sum + 1}, saw ${out[i]}`;
      sum += input[i];
    }
    primitive.destroy();
    for (const b of [inputBuffer, outputBuffer, mappable]) b.destroy();
    return errors;
  }

  /* random.mjs: the JS Philox against Random123's known-answer vectors, then
   * the WGSL functions against their JS mirrors for 4096 inputs. */
  /* Core: a Kernel's declared buffers (two bind groups, a buffer bound under
   * another name) and a UniformStruct with u32, i32 and f32 fields and
   * padding. The kernel copies the parameters out; a second execute with one
   * value changed must upload it. */
  class DeclaredBuffersTest extends BasePrimitive {
    constructor(args) {
      super(args);
      this.knownBuffers = ["outputBuffer"];
      this.params = new UniformStruct("TestParams", { a: "u32", b: "i32", c: "f32", d: "u32", e: "u32" });
    }
    compute() {
      return [
        this.params.allocate("testParams", this.values),
        new AllocateBuffer({
          label: "scale",
          size: 16,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          populateWith: new Uint32Array([10, 0, 0, 0]),
        }),
        new Kernel({
          kernel: /* wgsl */ `
@compute @workgroup_size(1) fn main() {
  out[0] = params.a * scale[0];
  out[1] = bitcast<u32>(params.b);
  out[2] = bitcast<u32>(params.c);
  out[3] = params.d;
  out[4] = params.e;
}`,
          buffers: [
            [
              { name: "out", buffer: "outputBuffer", access: "read_write", type: "array<u32>" },
              { name: "params", buffer: "testParams", uniform: this.params },
            ],
            [{ name: "scale", access: "read", type: "array<u32>" }],
          ],
          getDispatchGeometry: () => [1],
        }),
      ];
    }
  }

  async function runDeclaredBuffersTest() {
    const outputBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const mappable = device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const primitive = new DeclaredBuffersTest({ device });
    let errors = "";
    if (primitive.params.byteLength !== 32) errors += `
UniformStruct byteLength ${primitive.params.byteLength}, expected 32`;
    const f32bits = (x) => new Uint32Array(Float32Array.of(x).buffer)[0];
    for (const e of [42, 43]) {
      primitive.values = { a: 7, b: -3, c: 1.5, d: 0xffffffff, e };
      await primitive.execute({ outputBuffer });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, 32);
      device.queue.submit([encoder.finish()]);
      await mappable.mapAsync(GPUMapMode.READ);
      const out = Array.from(new Uint32Array(mappable.getMappedRange().slice(0, 20)));
      mappable.unmap();
      const want = [70, -3 >>> 0, f32bits(1.5), 0xffffffff, e];
      if (out.join() !== want.join()) errors += `
execute with e = ${e}: got [${out}], expected [${want}]`;
    }
    primitive.destroy();
    outputBuffer.destroy();
    mappable.destroy();
    return errors;
  }

  /* Core: include() emits each helper and dependency once, in a valid order
   * (enable first), and workgroupBytes() counts what it declares. Checked by
   * compiling the module as well. */
  async function runIncludeTest() {
    let errors = "";
    const scan = new HierarchicalScan({
      device,
      datatype: "u32",
      binop: new BinOpAdd({ datatype: "u32" }),
      ...(useEmu && { disableSubgroups: true }),
    });
    const fd = scan.fnDeclarations;
    /* emulated when the device has no subgroups (in Node, DISABLE_SUBGROUPS
     * hides them from the device; useEmu is the browser's URL switch) */
    const emulated = !scan.useSubgroups;
    const code = fd.include(
      "wgScan",
      ["wgScan", { scanType: "inclusive" }],
      "wgScan" /* again: no second copy */,
      ["wgHistogram", { name: "h", numBins: 64, workgroupSize: 256 }],
      "subgroupInclusiveOpScan",
      "computeLinearizedGridParametersSplit"
    );
    const count = (re) => (code.match(re) ?? []).length;
    const expectOnce = {
      "fn binop": /fn binop\b/g,
      "struct BuiltinsUniform": /struct BuiltinsUniform\b/g,
      "fn wgExclusiveScan": /fn wgExclusiveScan\b/g,
      "fn wgInclusiveScan": /fn wgInclusiveScan\b/g,
      "fn hAdd": /fn hAdd\b/g,
    };
    for (const [what, re] of Object.entries(expectOnce)) {
      if (count(re) !== 1) errors += `\n${what} appears ${count(re)} times, expected once`;
    }
    if (!emulated && !code.trimStart().startsWith("enable subgroups;")) errors += "\ninclude() does not start with enable subgroups;";
    const info = await device.createShaderModule({ code: code + "\n@compute @workgroup_size(1) fn main() {}" }).getCompilationInfo();
    for (const m of info.messages.filter((m) => m.type === "error")) errors += `\ncompile error: ${m.message}`;
    const scanBytes = emulated ? 256 * 4 : 64 * 4; /* one entry per invocation, or per smallest subgroup */
    const want = 2 * scanBytes + 64 * 4;
    const got = fd.workgroupBytes("wgScan", ["wgScan", { scanType: "inclusive" }], ["wgHistogram", { name: "h", numBins: 64, workgroupSize: 256 }]);
    if (got !== want) errors += `\nworkgroupBytes ${got}, expected ${want}`;
    return errors;
  }

  /* Core: indirect dispatch. A one-invocation kernel writes the workgroup
   * count (indirectDispatch); the next kernel, dispatched indirectly, counts
   * the workgroups that run and the largest linearized workgroup id. */
  class IndirectDispatchTest extends BasePrimitive {
    constructor(args) {
      super(args);
      this.knownBuffers = ["outputBuffer"];
      this.workgroupSize = 1;
      this.params = new UniformStruct("IndirectParams", { count: "u32" });
    }
    compute() {
      return [
        this.params.allocate("indirectParams", { count: this.count }),
        /* rewritten by the first kernel each execute: no clear on reuse */
        new AllocateBuffer({ label: "args", size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT, clearBufferOnReuse: false }),
        new Kernel({
          kernel: () => /* wgsl */ `
${this.fnDeclarations.include("indirectDispatch")}
@compute @workgroup_size(1) fn main() {
  setDispatchSize(p.count);
  atomicStore(&out[0], 0u);
  atomicStore(&out[1], 0u);
}`,
          label: "size the dispatch",
          buffers: [
            { name: "args", access: "read_write", type: "array<u32>" },
            { name: "out", buffer: "outputBuffer", access: "read_write", type: "array<atomic<u32>>" },
            { name: "p", buffer: "indirectParams", uniform: this.params },
          ],
          getDispatchGeometry: () => [1],
        }),
        new Kernel({
          kernel: () => /* wgsl */ `
${this.fnDeclarations.include("computeLinearizedGridParametersSplit")}
@compute @workgroup_size(1) fn main(builtinsUniform: BuiltinsUniform, builtinsNonuniform: BuiltinsNonuniform) {
  ${this.fnDeclarations.computeLinearizedGridParametersSplit()}
  if (wgid >= p.count) { return; }
  atomicAdd(&out[0], 1u);
  atomicMax(&out[1], wgid);
}`,
          label: "counted (indirect)",
          buffers: [
            { name: "out", buffer: "outputBuffer", access: "read_write", type: "array<atomic<u32>>" },
            { name: "p", buffer: "indirectParams", uniform: this.params },
          ],
          indirect: "args",
        }),
      ];
    }
  }

  async function runIndirectDispatchTest() {
    const outputBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const mappable = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const primitive = new IndirectDispatchTest({ device });
    const maxDim = device.limits.maxComputeWorkgroupsPerDimension;
    let errors = "";
    for (const count of [0, 5, maxDim + 3 /* needs a second dimension */]) {
      primitive.count = count;
      await primitive.execute({ outputBuffer });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, 16);
      device.queue.submit([encoder.finish()]);
      await mappable.mapAsync(GPUMapMode.READ);
      const [ran, maxId] = new Uint32Array(mappable.getMappedRange().slice(0, 8));
      mappable.unmap();
      if (ran !== count || (count > 0 && maxId !== count - 1)) {
        errors += `\ncount ${count}: ${ran} workgroups ran, largest id ${maxId}`;
      }
    }
    primitive.destroy();
    outputBuffer.destroy();
    mappable.destroy();
    return errors;
  }

  /* ShunPerm: bit-identical to sequential Fisher-Yates (reference()), done
   * within maxRounds; trials > 1 is refused (its kernels are not repeatable) */
  async function runShunTest({ n, options }) {
    const primitive = new ShunPerm({ device, n, seed: 0x5eed, ...options });
    const outputBuffer = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const mappable = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    await primitive.execute({ outputBuffer });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, n * 4);
    device.queue.submit([encoder.finish()]);
    await mappable.mapAsync(GPUMapMode.READ);
    const output = new Uint32Array(mappable.getMappedRange().slice());
    mappable.unmap();
    let errors = primitive.validate({ outputBuffer: output });
    const rounds = await primitive.roundsUsed();
    if (!Number.isFinite(rounds)) errors += `\nnot finished after ${primitive.maxRounds} rounds`;
    try {
      await primitive.execute({ outputBuffer, trials: 2 });
      errors += "\ntrials: 2 was accepted";
    } catch {
      /* expected */
    }
    primitive.destroy();
    outputBuffer.destroy();
    mappable.destroy();
    return errors;
  }

  /* Keyed-bijection permutations: the output equals reference() (the
   * bijection's JS mirror), which is a permutation of 0..n-1; with gather,
   * each output is the input value at that index. Phases run to the end. */
  const bijectionClasses = { FeistelPerm, KenslerPerm, SwapOrNotPerm, MitchellPerm };
  async function runBijectionTest({ cls, n, options, trials = 1 }) {
    const primitive = new bijectionClasses[cls]({ device, adapter, n, seed: 0x5eed, ...options });
    const words = options.gather ? 2 : 1;
    const bytes = n * 4 * words;
    const outputBuffer = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const mappable = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    let input, inputBuffer;
    if (options.gather) {
      input = Uint32Array.from({ length: 2 * n }, (_, j) => (j & 1 ? ~(j >> 1) >>> 0 : Math.imul(j >> 1, 0x9e3779b1) >>> 0));
      inputBuffer = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(inputBuffer, 0, input);
    }
    await primitive.execute({ outputBuffer, ...(inputBuffer && { inputBuffer }), trials });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await mappable.mapAsync(GPUMapMode.READ);
    const output = new Uint32Array(mappable.getMappedRange().slice());
    mappable.unmap();
    let errors = primitive.validate({ outputBuffer: output, inputBuffer: input });
    if (options.simulateStalls) {
      const { fallbacks } = await primitive.scanStats();
      if (fallbacks === 0) errors += "\nsimulated stalls, but no tile fell back";
    }
    const seen = new Uint8Array(n);
    for (const x of primitive.reference()) {
      if (x >= n || seen[x]++) {
        errors += `\nreference() is not a permutation (${x})`;
        break;
      }
    }
    primitive.destroy();
    outputBuffer.destroy();
    mappable.destroy();
    inputBuffer?.destroy();
    return errors;
  }

  /* Multisplit: buckets in order, the same elements, bucket offsets */
  async function runMultisplitTest({ bins, n, keyOf, type = "keysonly", values, length }) {
    const keys = Uint32Array.from({ length: n }, (_, i) => keyOf(i));
    const vals = Uint32Array.from({ length: n }, (_, i) => (Math.imul(i, 0x9e3779b9) >>> 0) ^ 0x5a5a);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const buf = (data) => {
      const b = device.createBuffer({ size: Math.max(16, n * 4), usage });
      if (data) device.queue.writeBuffer(b, 0, data);
      return b;
    };
    const args = { keysIn: buf(keys), keysOut: buf(), bucketOffsets: device.createBuffer({ size: 4 * (bins.numBins + 4), usage }) };
    if (type === "keyvalue") args.valuesIn = buf(vals);
    if (type === "keyvalue" || values) args.valuesOut = buf();
    const primitive = new Multisplit({ device, bins, type, values, length: length ?? n /* buffers are at least 16 bytes */ });
    await primitive.execute(args);
    const read = async (b, words) => {
      const m = device.createBuffer({ size: words * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const e = device.createCommandEncoder();
      e.copyBufferToBuffer(b, 0, m, 0, words * 4);
      device.queue.submit([e.finish()]);
      await m.mapAsync(GPUMapMode.READ);
      const out = new Uint32Array(m.getMappedRange().slice(0));
      m.destroy();
      return out;
    };
    const errors = primitive.validate({
      keysIn: keys,
      valuesIn: vals,
      keysOut: await read(args.keysOut, n),
      valuesOut: args.valuesOut ? await read(args.valuesOut, n) : undefined,
      bucketOffsets: await read(args.bucketOffsets, bins.numBins + 1),
    });
    primitive.destroy();
    for (const b of Object.values(args)) b?.destroy?.(); /* execute() adds non-buffer fields (trials) */
    return errors;
  }

  /* SuffixArray test inputs: name -> n -> Uint8Array */
  const saInputs = {
    random2: (n) => saRandomText(n, 2),
    random4: (n) => saRandomText(n, 4),
    random256: (n) => saRandomText(n, 256),
    allA: (n) => new Uint8Array(n).fill(65),
    zeros: (n) => new Uint8Array(n) /* byte 0 must not act as a terminator */,
    periodic: (n) => Uint8Array.from({ length: n }, (_, i) => "abcab"[i % 5].charCodeAt(0)),
    fibonacci: (n) => {
      /* the Fibonacci word: many long repeats, a classic hard case */
      let a = "a", b = "ab";
      while (b.length < n) [a, b] = [b, b + a];
      return new TextEncoder().encode(b.slice(0, n));
    },
    english: (n) => {
      const words = "the quick brown fox jumps over a lazy dog and then the dog sleeps while the fox runs".split(" ");
      let s = "";
      for (let i = 0; s.length < n; i++) s += words[(i * 7 + (i >> 3)) % words.length] + " ";
      return new TextEncoder().encode(s.slice(0, n));
    },
  };
  function saRandomText(n, sigma) {
    let x = 0x9e3779b9 ^ n ^ (sigma << 20);
    return Uint8Array.from({ length: n }, () => {
      x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
      return (x >>> 0) % sigma;
    });
  }

  /* SuffixArray: matches the CPU reference and passes the linear checker;
   * for odd n, also returns the rank array (rank[SA[j]] = j + 1) */
  async function runSuffixArrayTest({ input, n, options = {}, expectSpeculation }) {
    const withRank = n % 2 === 1;
    const text = saInputs[input](n);
    const padded = new Uint8Array(Math.ceil(n / 4) * 4);
    padded.set(text);
    const inputBuffer = device.createBuffer({ size: padded.length, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(inputBuffer, 0, padded);
    const outputBuffer = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const mappable = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const rankBuffer = withRank ? device.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }) : undefined;
    const primitive = new SuffixArray({ device, n, ...options });
    await primitive.execute({ inputBuffer, outputBuffer, ...(withRank && { rankBuffer }) });
    const read = async (buffer) => {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, mappable, 0, n * 4);
      device.queue.submit([encoder.finish()]);
      await mappable.mapAsync(GPUMapMode.READ);
      const data = new Uint32Array(mappable.getMappedRange().slice());
      mappable.unmap();
      return data;
    };
    const sa = await read(outputBuffer);
    let errors = checkSuffixArray(text, sa);
    if (expectSpeculation !== undefined && (primitive.speculatedRounds > 0) !== expectSpeculation) {
      errors += `\nspeculated ${primitive.speculatedRounds} rounds; expected ${expectSpeculation ? "some" : "none"}`;
    }
    if (withRank && !errors) {
      const rank = await read(rankBuffer);
      const j = sa.findIndex((i, p) => rank[i] !== p + 1);
      if (j >= 0) errors += `\nrank[${sa[j]}] = ${rank[sa[j]]}, expected ${j + 1}`;
    }
    if (!errors && n <= 1 << 20) {
      const reference = suffixArrayReference(text);
      const j = reference.findIndex((v, i) => v !== sa[i]);
      if (j >= 0) errors += `\nSA[${j}] = ${sa[j]}, expected ${reference[j]}`;
    }
    primitive.destroy();
    for (const b of [inputBuffer, outputBuffer, mappable, rankBuffer]) b?.destroy();
    return errors;
  }

  class RandomBitsTest extends BasePrimitive {
    constructor(args) {
      super(args);
      this.knownBuffers = ["outputBuffer"];
    }
    compute() {
      return [
        new Kernel({
          kernel: /* wgsl */ `
${randomBitsWGSL(this.rng)}
@group(0) @binding(0) var<storage, read_write> outputBuffer: array<u32>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  var ctr = 0u;
  outputBuffer[4u * i] = pm_mix(i, 0x2545f491u);
  outputBuffer[4u * i + 1u] = pm_unmix(pm_mix(i, 77u), 77u);
  outputBuffer[4u * i + 2u] = pm_rand(i, i >> 3u, 0x5eedu);
  outputBuffer[4u * i + 3u] = pm_bounded(i + 1u, i, 9u, &ctr);
}`,
          bufferTypes: [["storage"]],
          bindings: [["outputBuffer"]],
          getDispatchGeometry: () => [16],
        }),
      ];
    }
  }

  async function runRandomBitsTest(rng) {
    let errors = "";
    if (!rng) {
      const hex = (a) => a.map((x) => x.toString(16).padStart(8, "0")).join(" ");
      const kat = [
        [[0, 0, 0, 0], [0, 0], "6627e8d5 e169c58d bc57ac4c 9b00dbd8"],
        [[0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff], [0xffffffff, 0xffffffff], "408f276d 41c83b0e a20bc7c6 6d5451fd"],
        [[0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0], "d16cfe09 94fdcceb 5001e420 24126ea1"],
      ];
      for (const [c, k, want] of kat) {
        const got = hex(philox4x32JS(c, k));
        if (got !== want) errors += `\nphilox4x32JS(${hex(c)}): ${got}, expected ${want}`;
      }
    }
    const n = 4096;
    const outputBuffer = device.createBuffer({
      size: n * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const mappable = device.createBuffer({
      size: n * 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const primitive = new RandomBitsTest({ device, rng });
    await primitive.execute({ outputBuffer });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, n * 16);
    device.queue.submit([encoder.finish()]);
    await mappable.mapAsync(GPUMapMode.READ);
    const out = new Uint32Array(mappable.getMappedRange().slice());
    mappable.unmap();
    const R = randomBitsJS(rng);
    for (let i = 0; i < n && errors.split("\n").length < 5; i++) {
      const want = [pmMixJS(i, 0x2545f491), i, R.rand(i, i >>> 3, 0x5eed), R.bounded(i + 1, i, 9, { value: 0 })];
      for (let j = 0; j < 4; j++) {
        if (out[4 * i + j] !== want[j]) {
          errors += `\ninput ${i}, function ${["pm_mix", "pm_unmix", "pm_rand", "pm_bounded"][j]}: GPU ${out[4 * i + j]}, JS ${want[j]}`;
        }
      }
    }
    primitive.destroy();
    outputBuffer.destroy();
    mappable.destroy();
    return errors;
  }

  /* ------------------------------------------------------------------ */
  /* Random permutations                                                  */
  /* ------------------------------------------------------------------ */

  /* MultisplitPerm writes a permutation of 0..n-1; validate() checks it is a
   * permutation in group order and, when reproducible, that it equals the
   * CPU reference bit for bit. */
  async function runPermTest({ n, options }) {
    const primitive = new MultisplitPerm({
      device,
      n,
      seed: 0x5eed,
      ...(useEmu && { disableSubgroups: true }),
      ...options,
    });
    const outputBuffer = device.createBuffer({
      size: n * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const mappable = device.createBuffer({
      size: n * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    await primitive.execute({ outputBuffer });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, n * 4);
    device.queue.submit([encoder.finish()]);
    await mappable.mapAsync(GPUMapMode.READ);
    const output = new Uint32Array(mappable.getMappedRange().slice());
    mappable.unmap();
    mappable.destroy();
    outputBuffer.destroy();
    const result = primitive.validate({ outputBuffer: output });
    primitive.destroy();
    return result;
  }

  /* Histogram: counts on the GPU against the bins' JavaScript mirror.
   * gen(i) gives sample i; repeat > 1 executes into the same output again,
   * which must not accumulate (the output is cleared each time). */
  async function runHistogramTest({ bins, n, gen, repeat = 1 }) {
    const TypedArray = datatypeToTypedArray(bins.datatype);
    const input = TypedArray.from({ length: n }, (_, i) => gen(i));
    const inputBuffer = device.createBuffer({
      size: input.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(inputBuffer, 0, input);
    const outputBuffer = device.createBuffer({
      size: bins.numBins * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const mappable = device.createBuffer({
      size: bins.numBins * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const primitive = new Histogram({ device, bins });
    for (let r = 0; r < repeat; r++) await primitive.execute({ inputBuffer, outputBuffer });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, bins.numBins * 4);
    device.queue.submit([encoder.finish()]);
    await mappable.mapAsync(GPUMapMode.READ);
    const output = new Uint32Array(mappable.getMappedRange().slice());
    mappable.unmap();
    let errors = primitive.validate({ inputBuffer: input, outputBuffer: output });
    if (primitive.workgroupBins !== (bins.numBins * primitive.copies * 4 <= device.limits.maxComputeWorkgroupStorageSize)) {
      errors += "\nworkgroupBins does not match the device limit";
    }
    primitive.destroy();
    for (const b of [inputBuffer, outputBuffer, mappable]) b.destroy();
    return errors;
  }
  /* a deterministic pseudo-random value in [0, 1) for sample i */
  const unit = (i) => ((Math.imul(i, 0x9e3779b1) >>> 0) ^ (Math.imul(i >>> 7, 0x85ebca6b) >>> 0)) / 2 ** 32;
  /* [name, bins, n, gen, repeat] */
  const histogramTests = [
    ["even f32 256 bins [0,1), samples in [-0.25,1.25)", new EvenBins({ datatype: "f32", numBins: 256, lower: 0, upper: 1 }), 100003, (i) => unit(i) * 1.5 - 0.25],
    ["even f32 10 bins [-5,5)", new EvenBins({ datatype: "f32", numBins: 10, lower: -5, upper: 5 }), 65536, (i) => (unit(i) + unit(i + 1) - 1) * 6],
    ["even u32 1024 bins [0,2^20)", new EvenBins({ datatype: "u32", numBins: 1024, lower: 0, upper: 2 ** 20 }), 65536, (i) => Math.floor(unit(i) * 2 ** 21)],
    ["even u32 16 bins [0,2^32)", new EvenBins({ datatype: "u32", numBins: 16, lower: 0, upper: 2 ** 32 }), 65536, (i) => Math.floor(unit(i) * 2 ** 32)],
    ["even i32 100 bins [-1000,1000)", new EvenBins({ datatype: "i32", numBins: 100, lower: -1000, upper: 1000 }), 50000, (i) => Math.floor(unit(i) * 3000) - 1500],
    ["even u32 16384 bins (global-memory bins)", new EvenBins({ datatype: "u32", numBins: 16384, lower: 0, upper: 16384 }), 100000, (i) => Math.floor(unit(i) * 17000)],
    ["range f32 7 uneven bins", new RangeBins({ datatype: "f32", levels: [-1, -0.5, 0, 0.1, 0.2, 0.5, 1, 10] }), 65536, (i) => (unit(i) - 0.2) * 3],
    ["range u32 powers of two", new RangeBins({ datatype: "u32", levels: Array.from({ length: 21 }, (_, k) => (k === 0 ? 0 : 2 ** (k - 1))) }), 65536, (i) => Math.floor(unit(i) * 2 ** 21)],
    ["range i32", new RangeBins({ datatype: "i32", levels: [-100, -10, -1, 0, 1, 10, 100] }), 4099, (i) => Math.floor(unit(i) * 300) - 150],
    ["radix u32 bits [8,16)", new RadixBins({ shift: 8, bits: 8 }), 65536, (i) => Math.floor(unit(i) * 2 ** 32)],
    ["radix u32 bits [4,20) (65536 bins, global-memory bins)", new RadixBins({ shift: 4, bits: 16 }), 100000, (i) => Math.floor(unit(i) * 2 ** 32)],
    ["even f32 256 bins, executed twice into one output", new EvenBins({ datatype: "f32", numBins: 256, lower: 0, upper: 1 }), 4096, (i) => unit(i), 2],
  ];
  const largeHistogramTests = [
    ["even f32 256 bins [0,1)", new EvenBins({ datatype: "f32", numBins: 256, lower: 0, upper: 1 }), 1 << 24, (i) => unit(i)],
    ["radix u32 bits [0,8)", new RadixBins({ shift: 0, bits: 8 }), 1 << 24, (i) => i],
  ];

  /* [n, options] */
  const permTests = [
    [65536, {}],
    [65536, { reproducible: true }],
    [100003, { carry: "indices" }] /* not a power of two */,
    [131072, { reproducible: true, split: "3+3+1" }] /* three passes */,
    [5000, { reproducible: true, localCap: 256 }] /* overflow path */,
    [16384, { reproducible: true, rng: { key: [1, 2], rounds: 7 }, carry: "pairs" }],
  ];
  const largePermTests = [
    [1 << 20, { reproducible: true }] /* CPU reference: keep it modest */,
    [1 << 24, {}],
  ];

  /* One DLDFScan executed on inputs of three sizes, then the first size again.
   * Its uniform parameters (input length, tile count) change between runs
   * while the parameter buffer is reused, so each change must be uploaded;
   * repeating a run may skip the upload. */
  async function runReexecuteTest() {
    const primitive = new DLDFScan({
      device,
      binop: new BinOpAdd({ datatype: "u32" }),
      type: "exclusive",
      datatype: "u32",
      ...(useEmu && { disableSubgroups: true }),
    });
    let errors = "";
    for (const size of [65536, 4096 * 3, 1 << 20, 65536, 65536]) {
      const inputBuffer = device.createBuffer({
        size: size * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(inputBuffer, 0, new Uint32Array(size).fill(1));
      const outputBuffer = device.createBuffer({
        size: size * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const mappable = device.createBuffer({
        size: size * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      await primitive.execute({ inputBuffer, outputBuffer });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(outputBuffer, 0, mappable, 0, size * 4);
      device.queue.submit([encoder.finish()]);
      await mappable.mapAsync(GPUMapMode.READ);
      const out = new Uint32Array(mappable.getMappedRange().slice());
      mappable.unmap();
      for (let i = 0; i < size; i++) {
        if (out[i] !== i) {
          errors += `\nsize ${size}: element ${i} is ${out[i]}, expected ${i}`;
          break;
        }
      }
      for (const b of [inputBuffer, outputBuffer, mappable]) b.destroy();
    }
    primitive.destroy();
    return errors;
  }

  const listEl = isNode ? null : document.getElementById("test-list");
  const { runTest, summarize } = makeRunner(listEl, summaryEl);

  for (const [type, datatype, BinOpClass, size] of scanTests) {
    const binop = new BinOpClass({ datatype });
    const opName = BinOpClass.name.replace("BinOp", "").toLowerCase();
    const name = `scan  ${type.padEnd(9)} ${datatype}  ${opName.padEnd(8)} size=${size}`;
    await runTest(name, () => runScanTest({ type, datatype, binop, size }));
  }

  /* the same scans with HierarchicalScan (reduce-then-scan built on wgScan
   * and ExecutePrimitive), which also runs without subgroups using barriers only */
  for (const [type, datatype, BinOpClass, size] of scanTests) {
    const binop = new BinOpClass({ datatype });
    const opName = BinOpClass.name.replace("BinOp", "").toLowerCase();
    const name = `hscan ${type.padEnd(9)} ${datatype}  ${opName.padEnd(8)} size=${size}`;
    await runTest(name, () => runScanTest({ type, datatype, binop, size, Primitive: HierarchicalScan }));
  }

  const sortName = (type, datatype, direction, size, keyBits, keys) =>
    `sort  ${type.padEnd(9)} ${datatype}  ${direction.padEnd(10)} size=${size}` +
    `${keyBits !== undefined ? ` keyBits=${keyBits}` : ""}${keys ? ` keys=${keys}` : ""}`;
  for (const [type, datatype, direction, size, keyBits, keys] of sortTests) {
    const name = sortName(type, datatype, direction, size, keyBits, keys);
    await runTest(name, () => runSortTest({ type, datatype, direction, size, keyBits, keys }));
  }

  for (const [type, BinOpClass, capacity, lengths] of [
    ["exclusive", BinOpAdd, 20000, [20000, 13001, 4096, 4097, 3, 1]],
    ["inclusive", BinOpMax, 20000, [19999, 8191, 2]],
  ]) {
    const name = `scan  ${type.padEnd(9)} u32  ${BinOpClass.name.replace("BinOp", "").toLowerCase().padEnd(8)} length=${lengths.join(",")} of ${capacity}`;
    await runTest(name, () => runScanLengthTest({ type, binop: new BinOpClass({ datatype: "u32" }), capacity, lengths }));
  }

  /* [type, datatype, capacity, lengths, keyBits] */
  for (const [type, datatype, capacity, lengths, keyBits] of [
    ["keysonly", "u32", 10000, [10000, 9999, 3073, 1]],
    ["keyvalue", "u32", 10000, [7000, 3840, 3841, 17]] /* a whole tile, a tile + 1 */,
    ["keyvalue", "u64", 10000, [10000, 6000, 3072, 3073, 2]],
    ["keyvalue", "u64", 10000, [9000, 5000, 100], 48] /* 6 passes */,
    ["keyvalue", "u64", 10000, [9000, 5000, 100], 40] /* 5 passes: odd */,
  ]) {
    const name = `sort  ${type.padEnd(9)} ${datatype}  length=${lengths.join(",")} of ${capacity}${keyBits !== undefined ? ` keyBits=${keyBits}` : ""}`;
    await runTest(name, () => runSortLengthTest({ type, datatype, capacity, lengths, keyBits }));
  }

  for (const [type, datatype, direction, size, keyBits] of sortNoCopyTests) {
    const name = `sort  ${type.padEnd(9)} ${datatype}  ${direction.padEnd(10)} size=${size}${keyBits !== undefined ? ` keyBits=${keyBits}` : ""} no-copy`;
    await runTest(name, () =>
      runSortTest({ type, datatype, direction, size, keyBits, copyOutputToTemp: false })
    );
  }

  await runTest("primitive destroy() frees its own buffers, then re-executes", runDestroyTest);
  await runTest("ExecutePrimitive: scan nested in another primitive", runExecutePrimitiveTest);
  await runTest("re-execute one scan at changing sizes (uniform uploads)", runReexecuteTest);
  await runTest("core: Kernel buffers and UniformStruct (two bind groups; values re-uploaded on change)", runDeclaredBuffersTest);
  await runTest("core: wgslFunctions.include() declares each helper once; workgroupBytes()", runIncludeTest);
  await runTest("random bits: keyed hash, WGSL = JS; Philox known answers", () => runRandomBitsTest(null));
  await runTest("random bits: Philox4x32-7, WGSL = JS", () => runRandomBitsTest({ key: [0x12345678, 0x9abcdef0], rounds: 7 }));

  for (const [n, options] of permTests) {
    const name = `perm  MultisplitPerm n=${n} ${JSON.stringify(options)}`;
    await runTest(name, () => runPermTest({ n, options }));
  }

  await runTest("core: indirect dispatch (counts 0, 5, past one dimension)", runIndirectDispatchTest);
  for (const [n, options] of [
    [2, {}],
    [1000, {}],
    [100003, {}] /* not a power of two */,
    [16384, { rng: { key: [1, 2], rounds: 7 } }] /* Philox */,
  ]) {
    await runTest(`perm  ShunPerm n=${n} ${JSON.stringify(options)}`, () => runShunTest({ n, options }));
  }

  for (const [cls, n, options] of [
    ["FeistelPerm", 1, { halves: "balanced" }],
    ["FeistelPerm", 1000, { halves: "balanced" }],
    ["FeistelPerm", 5, { rounds: 8 }] /* domain 256: mostly invalid keys */,
    ["FeistelPerm", 4096, { rounds: 4 }] /* a power of 4: no cycle walking */,
    ["FeistelPerm", 100003, { halves: "balanced", roundFunction: "mulshift", rounds: 7 }] /* odd rounds end swapped */,
    ["FeistelPerm", 5000, { halves: "balanced", gather: true }],
    ["FeistelPerm", 1, {}],
    ["FeistelPerm", 2, { rounds: 4 }],
    ["FeistelPerm", 65537, { rounds: 8 }] /* fitted: 129 x 2^9 */,
    ["FeistelPerm", 300, { rounds: 8, mode: "walk" }] /* 10 x 2^5: some walking */,
    ["FeistelPerm", 65537, { halves: "unbalanced", rounds: 8 }] /* 2^8 x 2^9; auto scans */,
    ["FeistelPerm", 100003, { halves: "unbalanced", roundFunction: "mulshift", rounds: 7 }],
    ["FeistelPerm", 100003, { roundFunction: "mulshift", rounds: 7 }],
    ["FeistelPerm", 5000, { gather: true }],
    ["KenslerPerm", 1, {}],
    ["KenslerPerm", 2, {}],
    ["KenslerPerm", 65537, {}],
    ["KenslerPerm", 1 << 16, {}] /* a power of two: no cycle walking */,
    ["KenslerPerm", 100003, { gather: true }],
    ["FeistelPerm", 65537, { rounds: 8, mode: "scan" }],
    ["FeistelPerm", 100003, { mode: "scan", gather: true }],
    ["FeistelPerm", 65537, { halves: "balanced", mode: "scan" }] /* domain 4n */,
    ["FeistelPerm", 1, { mode: "scan" }],
    ["FeistelPerm", 1 << 16, { mode: "scan" }] /* domain n: every key valid */,
    ["KenslerPerm", 65537, { mode: "scan" }],
    ["SwapOrNotPerm", 1000, { mode: "scan" }] /* domain n */,
    ["FeistelPerm", 65537, { halves: "unbalanced", mode: "walk" }],
    ["KenslerPerm", 65537, { mode: "walk" }],
    ["FeistelPerm", 1 << 20, { rounds: 8 }] /* auto at a power of two: walks */,
    /* scan's tiles and its fallback (simulateStalls forces it) */
    ["FeistelPerm", 65537, { halves: "unbalanced", mode: "scan", rounds: 4, perThread: 3 }] /* tile does not divide the domain */,
    ["FeistelPerm", 100003, { mode: "scan", rounds: 4, countFallbacks: true, simulateStalls: 1 }] /* nobody posts */,
    ["FeistelPerm", 100003, { mode: "scan", rounds: 4, countFallbacks: true, simulateStalls: 3, maxSpins: 1 }],
    ["SwapOrNotPerm", 2, {}],
    ["SwapOrNotPerm", 100003, {}],
    ["MitchellPerm", 7, {}] /* domain 256: mostly invalid keys */,
    ["MitchellPerm", 65537, {}] /* Thrust's worst case: 2^16 + 1 */,
    ["MitchellPerm", 100003, { gather: true }],
    ["MitchellPerm", 65537, { mode: "walk" }],
    ["MitchellPerm", 4096, { mode: "walk", gather: true }],
  ]) {
    await runTest(`perm  ${cls} n=${n} ${JSON.stringify(options)}`, () => runBijectionTest({ cls, n, options }));
    /* benchmark() repeats kernels in place: the tile counter and spine must reset */
    if (n === 65537) {
      await runTest(`perm  ${cls} n=${n} ${JSON.stringify(options)} trials=3`, () => runBijectionTest({ cls, n, options, trials: 3 }));
    }
  }
  {
    const hash = (i) => (Math.imul(i ^ 0x2545f491, 0x2c1b3c6d) ^ (i >>> 7)) >>> 0;
    const f32Word = (x) => new Uint32Array(new Float32Array([x]).buffer)[0];
    for (const [label, args] of [
      ["radix 8 bits, keys only", { bins: new RadixBins({ shift: 24, bits: 8 }), n: 100003, keyOf: hash }],
      ["radix 8 bits, key-value", { bins: new RadixBins({ shift: 8, bits: 8 }), n: 65536, keyOf: hash, type: "keyvalue" }],
      ["radix 4 bits, values: index", { bins: new RadixBins({ shift: 0, bits: 4 }), n: 40000, keyOf: hash, values: "index" }],
      ["radix 1 bit, skewed", { bins: new RadixBins({ shift: 31, bits: 1 }), n: 30000, keyOf: (i) => (i % 97 === 0 ? 0x80000000 : 5) }],
      ["even u32 10 bins", { bins: new EvenBins({ datatype: "u32", numBins: 10, lower: 0, upper: 1000 }), n: 50001, keyOf: (i) => hash(i) % 1000 }],
      ["even f32 256 bins, key-value", { bins: new EvenBins({ datatype: "f32", numBins: 256, lower: 0, upper: 1 }), n: 20000, keyOf: (i) => f32Word((hash(i) % 1000000) / 1e6), type: "keyvalue" }],
      ["radix 8 bits, length 12345 of 50000", { bins: new RadixBins({ shift: 16, bits: 8 }), n: 50000, keyOf: hash, type: "keyvalue", length: 12345 }],
      ["radix 8 bits, n = 1", { bins: new RadixBins({ shift: 0, bits: 8 }), n: 1, keyOf: () => 77, values: "index" }],
    ]) {
      await runTest(`msplit Multisplit ${label}`, () => runMultisplitTest(args));
    }
  }

  for (const [input, sizes] of [
    ["random4", [1, 2, 3, 7, 8, 1000, 4097]],
    ["random2", [100, 10001]],
    ["random256", [5, 65537]],
    ["allA", [1, 2, 9, 1000]],
    ["zeros", [6, 1000]],
    ["periodic", [999]],
    ["fibonacci", [4181]],
    ["english", [20000]],
  ]) {
    for (const n of sizes) await runTest(`sa    SuffixArray ${input} n=${n}`, () => runSuffixArrayTest({ input, n }));
  }
  /* rounds submitted before the last count is read back (speculation), and not */
  await runTest("sa    SuffixArray allA n=3001 speculating", () => runSuffixArrayTest({ input: "allA", n: 3001, expectSpeculation: true }));
  await runTest("sa    SuffixArray allA n=3001 {speculate: false}", () =>
    runSuffixArrayTest({ input: "allA", n: 3001, options: { speculate: false }, expectSpeculation: false })
  );
  /* local scatter (on by default from 2^23), forced on at small n */
  for (const [input, n] of [["random4", 4097], ["random256", 65537], ["allA", 3001], ["english", 20000], ["fibonacci", 4181], ["random4", 1]]) {
    await runTest(`sa    SuffixArray ${input} n=${n} {localScatter: true}`, () =>
      runSuffixArrayTest({ input, n, options: { localScatter: true } })
    );
  }
  await runTest("sa    SuffixArray english n=20000 {speculate: false}", () =>
    runSuffixArrayTest({ input: "english", n: 20000, options: { speculate: false }, expectSpeculation: false })
  );

  for (const [label, bins, n, gen, repeat] of histogramTests) {
    await runTest(`hist  ${label} n=${n}`, () => runHistogramTest({ bins, n, gen, repeat }));
  }

  summarize();

  /* ------------------------------------------------------------------ */
  /* Large tests                                                          */
  /* ------------------------------------------------------------------ */

  async function runLargeTests(largeListEl, largeSummaryEl) {
    console.log("\n--- Large Tests ---");
    const { runTest: runLarge, summarize: summarizeLarge } = makeRunner(
      largeListEl,
      largeSummaryEl
    );

    for (const [type, datatype, BinOpClass, size] of largeScanTests) {
      const binop = new BinOpClass({ datatype });
      const opName = BinOpClass.name.replace("BinOp", "").toLowerCase();
      const name = `scan  ${type.padEnd(9)} ${datatype}  ${opName.padEnd(8)} size=${size}`;
      await runLarge(name, () => runScanTest({ type, datatype, binop, size }));
    }
    for (const [type, datatype, BinOpClass, size] of largeScanTests) {
      const binop = new BinOpClass({ datatype });
      const opName = BinOpClass.name.replace("BinOp", "").toLowerCase();
      const name = `hscan ${type.padEnd(9)} ${datatype}  ${opName.padEnd(8)} size=${size}`;
      await runLarge(name, () => runScanTest({ type, datatype, binop, size, Primitive: HierarchicalScan }));
    }

    for (const [type, datatype, direction, size, keyBits, keys] of largeSortTests) {
      const name = sortName(type, datatype, direction, size, keyBits, keys);
      await runLarge(name, () => runSortTest({ type, datatype, direction, size, keyBits, keys }));
    }

    for (const [n, options] of largePermTests) {
      const name = `perm  MultisplitPerm n=${n} ${JSON.stringify(options)}`;
      await runLarge(name, () => runPermTest({ n, options }));
    }
    await runLarge("perm  ShunPerm n=1048576 {}", () => runShunTest({ n: 1 << 20, options: {} }));
    for (const cls of ["FeistelPerm", "KenslerPerm", "SwapOrNotPerm", "MitchellPerm"]) {
      await runLarge(`perm  ${cls} n=1048577 {}`, () => runBijectionTest({ cls, n: (1 << 20) + 1, options: {} }));
    }
    for (const [input, n] of [
      ["random256", (1 << 22) + 3],
      ["english", 1 << 22],
    ]) {
      await runLarge(`sa    SuffixArray ${input} n=${n}`, () => runSuffixArrayTest({ input, n }));
    }

    for (const [label, bins, n, gen] of largeHistogramTests) {
      await runLarge(`hist  ${label} n=${n}`, () => runHistogramTest({ bins, n, gen }));
    }

    summarizeLarge();
  }

  if (!isNode) {
    const btn = document.getElementById("run-large-btn");
    btn.disabled = false;
    btn.onclick = async () => {
      btn.disabled = true;
      const largeSection = document.getElementById("large-section");
      largeSection.style.display = "block";
      const largeListEl = document.getElementById("large-test-list");
      const largeSummaryEl = document.getElementById("large-summary");
      await runLargeTests(largeListEl, largeSummaryEl);
      device.destroy();
    };
  } else {
    /* SKIP_LARGE=true (Node only) skips the large tests, e.g., on a GPU simulator */
    if (globalThis.process?.env?.SKIP_LARGE !== "true") {
      await runLargeTests(null, null);
    }
    device.destroy();
  }
}

main(navigator);
