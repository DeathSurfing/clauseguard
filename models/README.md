# Model artifacts

This directory is the mount point for the exported ONNX checkpoint. Weights are
ignored by git; only this README is tracked.

The runner does not train or export models. Produce the checkpoint in the
training environment, export it to ONNX, then copy the exported directory here.

## Expected layout

The Rust SDK auto-detects two layouts.

Fused export (produced by `laya-rust/tools/export_onnx.py`):

```text
models/clauseguard-laya-indic/
├── model.onnx
├── model.onnx.data
├── rl_agent_config.json
└── tokenizer/
    ├── tokenizer.json
    └── tokenizer_config.json
```

Split export:

```text
models/clauseguard-laya-indic/
├── encoder.onnx
├── head.onnx
├── rl_agent_config.json
└── tokenizer/
```

`model.onnx.data` is not optional for the fused layout. The exporter stores the
weights in an external-data sidecar; copying only `model.onnx` produces a
checkpoint that fails to load.

## Export

From a checkout of <https://github.com/NandhaKishorM/laya> in the training
environment:

```bash
python laya-rust/tools/export_onnx.py \
  /path/to/clauseguard-laya-indic \
  --out /path/to/export \
  --verify
```

`--verify` reloads the exported model in ONNX Runtime and compares it with the
PyTorch checkpoint. Use it before shipping the artifact.

The exporter writes:

```text
/path/to/export/clauseguard-laya-indic/
├── model.onnx
├── model.onnx.data
├── rl_agent_config.json
└── tokenizer/
```

Copy that directory to `models/clauseguard-laya-indic/`, or point `MODEL_DIR`
at it.

## Compatibility checks

- **Base:** the checkpoint must be fine-tuned from the multilingual Laya base
  (mmBERT) for Hindi and Hinglish. An English-only `typed-decisions` base cannot
  become Indic-first by fine-tuning on Hindi.
- **Questions:** the training data must ask exactly the questions the runner
  builds from `src/playbook.rs`: `decision` (choice: `accept`, `redline`,
  `escalate`), `risk` (score: `low`, `medium`, `high`, `critical`), and `review`
  (yes/no). The prompt template in `playbooks/indic_legal.yaml` must also match
  the training state template.
- **Context:** the multilingual checkpoint uses a 1,024-token context. Keep
  `max_len` at 1,024 and clauses below the runner's `MAX_CLAUSE_CHARS` limit.
  Longer clauses are sent through `predict_long`, but the model was trained on
  clause-sized inputs.
- **Tokenizer:** `tokenizer/` must contain the tokenizer that was used during
  training. Do not substitute the base tokenizer if the fine-tune changed it.

## Validation without a model

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

With the model directory absent:

```bash
MODEL_REQUIRED=false cargo run
curl -s http://127.0.0.1:8080/health
```

The service reports `degraded`; `/v1/audit` returns `503` until the checkpoint
loads. A successful startup logs `model loaded` and `/ready` returns `200`.
