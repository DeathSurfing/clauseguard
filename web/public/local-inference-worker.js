/* ClauseGuard on-device inference worker.
 *
 * This is a classic worker so it can load the ONNX Runtime Web UMD build from
 * a CDN without bundling 29 MB of WASM into the Next.js build. The model is
 * cached in Cache Storage after the first download.
 */

/* global ort */
importScripts(
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.js",
);

ort.env.wasm.wasmPaths =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";

// Keep the original cache name. The fp16 model is already stored under it in
// browsers that ran an earlier worker, and the cache key is the model URL.
const CACHE_NAME = "clauseguard-model-int4-v1";
// One row at a time. A 24-row chunk at 1,024 tokens needs a >1 GB attention
// buffer, which Firefox's WebGPU rejects. Single rows also avoid the slow
// batch path in the quantized kernels.
const CHUNK_ROWS = 1;
const PROGRESS_EVERY_ROWS = 4;
// Kept for the life of the worker: one analysis sends two batches, the clause
// types and then the rules, and both must use the same loaded model.
let sessionPromise = null;

function post(message, transfer) {
  self.postMessage(message, transfer);
}

function decodeBase64(value) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function int64Tensor(value, dims) {
  const bytes = decodeBase64(value);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const data = new BigInt64Array(bytes.byteLength / 8);
  for (let i = 0; i < data.length; i++) {
    data[i] = view.getBigInt64(i * 8, true);
  }
  return new ort.Tensor("int64", data, dims);
}

function boolTensor(value, dims) {
  return new ort.Tensor("bool", decodeBase64(value), dims);
}

async function downloadModel(url) {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(url);
  if (cached) {
    post({ type: "cached" });
    return new Uint8Array(await cached.arrayBuffer());
  }

  const response = await fetch(url, { mode: "cors" });
  if (!response.ok || !response.body) {
    throw new Error(`model download failed with HTTP ${response.status}`);
  }
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    post({ type: "download", loaded, total });
  }
  const blob = new Blob(chunks, { type: "application/octet-stream" });
  // Keep a copy for the next visit. The current run uses the in-memory blob.
  await cache.put(url, new Response(blob));
  return new Uint8Array(await blob.arrayBuffer());
}

async function ensureSession(modelUrl) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const bytes = await downloadModel(modelUrl);
      post({ type: "initializing" });
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      post({ type: "ready" });
      return session;
    })().catch((error) => {
      sessionPromise = null;
      throw error;
    });
  }
  return sessionPromise;
}

self.onmessage = async (event) => {
  const message = event.data;
  try {
    if (message.type === "init") {
      await ensureSession(message.modelUrl);
      return;
    }
    if (message.type !== "run") return;

    const session = await ensureSession(message.modelUrl);
    const { batch } = message;
    const count = batch.count;
    const sequenceLength = batch.sequence_length;
    const markerCount = batch.marker_count;

    const inputIds = int64Tensor(batch.input_ids, [count, sequenceLength]).data;
    const attentionMask = int64Tensor(batch.attention_mask, [
      count,
      sequenceLength,
    ]).data;
    const markerPos = int64Tensor(batch.marker_pos, [
      count,
      markerCount,
    ]).data;
    const markerMask = boolTensor(batch.marker_mask, [
      count,
      markerCount,
    ]).data;
    const qtype = int64Tensor(batch.qtype, [count]).data;

    let logits = null;
    let actLogits = null;
    for (let start = 0; start < count; start += CHUNK_ROWS) {
      const end = Math.min(count, start + CHUNK_ROWS);
      const rows = end - start;
      const feeds = {
        input_ids: new ort.Tensor(
          "int64",
          inputIds.slice(start * sequenceLength, end * sequenceLength),
          [rows, sequenceLength],
        ),
        attention_mask: new ort.Tensor(
          "int64",
          attentionMask.slice(start * sequenceLength, end * sequenceLength),
          [rows, sequenceLength],
        ),
        marker_pos: new ort.Tensor(
          "int64",
          markerPos.slice(start * markerCount, end * markerCount),
          [rows, markerCount],
        ),
        marker_mask: new ort.Tensor(
          "bool",
          markerMask.slice(start * markerCount, end * markerCount),
          [rows, markerCount],
        ),
        qtype: new ort.Tensor("int64", qtype.slice(start, end), [rows]),
      };
      const outputs = await session.run(feeds);
      const chunkLogits = outputs.logits.data;
      const chunkAct = outputs.act_logits.data;
      const nAct = outputs.act_logits.dims[1];
      if (!logits) {
        logits = new Float32Array(count * markerCount);
        actLogits = new Float32Array(count * nAct);
      }
      logits.set(chunkLogits, start * markerCount);
      actLogits.set(chunkAct, start * nAct);
      if (end === count || end % PROGRESS_EVERY_ROWS === 0) {
        post({ type: "progress", done: end, total: count });
      }
    }

    post(
      {
        type: "result",
        logits,
        act_logits: actLogits,
      },
      [logits.buffer, actLogits.buffer],
    );
  } catch (error) {
    post({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
