# Browser model variants

Measured on 6 December 2026 in Chrome with ONNX Runtime Web 1.31.1, WebGPU
execution provider, on an NVIDIA RTX 4080 SUPER. The browser ran the model on
the local GPU. No server inference was involved.

Inputs were the fused Laya signature: `input_ids`, `attention_mask`,
`marker_pos` (6 markers), `marker_mask`, and `qtype`. Times are the median of
three runs after one warmup pass, which absorbs shader compilation.

| Variant | Model size | With tokenizer | 128 tokens | 512 tokens | 1024 tokens | Session init |
| --- | --- | --- | --- | --- | --- | --- |
| fp32 | 1.29 GB | 1.32 GB | 29 ms | 50 ms | 87 ms | 2.55 s |
| fp16 | 646 MB | 680 MB | 41 ms | 58 ms | 77 ms | 2.15 s |
| int8 | 335 MB | 369 MB | 674 ms | 2.0 s | 4.2 s | 1.62 s |
| int4 | 186 MB | 220 MB | 48 ms | 127 ms | 264 ms | 1.28 s |

The localhost session-init times exclude the network download. A real first
load is bounded by the visitor's bandwidth. At 50 Mbps, 220 MB takes about
35 seconds and 680 MB about 1.8 minutes. At 10 Mbps, they take about 3 and
9 minutes.

## Accuracy

Compared through the Rust engine on the two-clause `contract.docx` fixture
(16 findings):

| Variant | Decisions | Risk | Review | Mean confidence delta |
| --- | --- | --- | --- | --- |
| fp16 | 16/16 | 16/16 | 16/16 | 0.0008 |
| int4 | 14/16 | 14/16 | 16/16 | 0.0771 |
| int8 | 14/16 | 10/16 | 8/16 | 0.0901 |

The int4 decision mismatches were both accept-to-redline shifts on the second
clause, which the fp32 model itself scored with low confidence. That is not
enough evidence to call int4 safe for production; it needs a real legal eval
set, and the base model is not legal-tuned.

## Decision

- Use **fp16** for the browser default. It matches fp32 on the fixture, is
  the fastest variant at 1,024 tokens, and avoids the int4 kernels that
  Firefox's WebGPU rejected.
- Use **int4** only when first-load size is the hard constraint. It is about
  3x smaller, but a long clause takes roughly 18 seconds in one-row chunks and
  the 24-row batch path fails WebGPU validation on Firefox.
- Drop **int8** for browser inference. ORT Web does not accelerate
  `MatMulInteger` on WebGPU, so it fell back to the CPU and was both slower
  and less accurate than int4.

## Large documents

A real 80-clause PDF produced 1,920 rows, a 42 MB prepared batch, and a
1,024-token sequence length. fp16 runs it one row at a time; the first five
clauses were reached in 23 seconds, including the 646 MB local model download
and session setup. The full document is roughly five minutes on an RTX 4080,
and longer on a MacBook, but it never leaves the device.

The browser must not batch long clauses. A 24-row chunk at 1,024 tokens needs
a >1 GB attention buffer, which Firefox's WebGPU rejects with a validation
error. One-row chunks fit and are faster on this model anyway.

## Implemented browser path

1. `POST /v1/analyze/local/prepare` extracts the document, tokenizes it with
   the same Laya tokenizer, builds the marker batch, and returns base64
   tensors plus a short-lived batch id. The server does no forward pass.
2. A browser worker loads `fp16/model.onnx` from the web origin, caches it in
   Cache Storage, runs one row at a time, and returns the logits.
3. `POST /v1/analyze/local/complete` decodes the logits, applies the
   playbook, and returns the same review response as the server path.
4. If WebGPU, the model download, or the decode fails, the client falls back
   to the existing server job API.

The feature is behind `NEXT_PUBLIC_LOCAL_INFERENCE=true`. The worker and
server keep the document on the device for inference; extraction and encoding
still happen on the server.

## Remaining before making it the default

1. Run a legal eval set on int4 and on the new legal checkpoint before
   claiming decision parity.
2. Test on integrated GPUs and mobile devices, not only a discrete desktop GPU.
3. Decide whether to move document extraction and tokenization into the
   browser for a fully local mode.
