# Model artifacts

This directory is the mount point for the exported ONNX checkpoint. Weights are
ignored by git; only this README is tracked.

The runner does not train or export models. Produce the checkpoint with the
scripts in [`training/`](../training/README.md), export it to ONNX, then copy the
exported directory here.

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
  builds in `crates/api/src/playbook.rs`: `clause_type` (choice: the nine topics
  with their definitions), `decision` (choice: `accept`, `redline`, `escalate`),
  `risk` (score: `low`, `medium`, `high`, `critical`), and `review` (yes/no).
- **Prompts:** the clause type is asked with `clause_type_prompt_template` and
  the other three with `prompt_template`, both in `playbooks/indic_legal.yaml`.
  Training must use the same text. A checkpoint trained before playbook version
  2 has never seen the clause-type question, so its routing cannot be trusted.
- **Thresholds:** `run_threshold` and `min_confidence` in the playbook depend on
  how well the checkpoint is calibrated. Tune them again on validation data when
  the checkpoint changes.
- **Context:** the multilingual checkpoint uses a 1,024-token context. Keep
  `max_len` at 1,024 and clauses below the runner's `MAX_CLAUSE_CHARS` limit.
  Clauses over 2,500 characters are sent through `predict_long`, but the model
  was trained on clause-sized inputs. On-device analysis refuses them and the
  document goes to the server.
- **Tokenizer:** `tokenizer/` must contain the tokenizer that was used during
  training. Do not substitute the base tokenizer if the fine-tune changed it.

## Checking a new checkpoint

Run the same synthetic contract through the server and on-device paths and
compare the reviews (see [`training/README.md`](../training/README.md)):

```bash
python training/bench/parity.py --runner target/release/clauseguard-runner \
  --model-dir models/clauseguard-laya-indic
```

On the 40-clause synthetic contract (`training/bench/contract40.py`), server and
on-device inference agreed with **0 discrete differences** on `base`
(`models/multilingual`, 0 numeric diff), `std-core_cuad_alea-s2` (max numeric
diff `0.0001`), `std-core_cuad_alea-s2-48k-int8` (175 MiB, `accuracy_level=1`,
0 diff), `small-plain-s0-48k-int8` (110 MiB, `accuracy_level=1`, 0 diff), and
unrolled 2-loop `small-loop-s0-k2` (0 diff). Rust `MODEL_DIR` serving also
matched Python `cgtrain.predict` with 0 mismatches (`max_prob_diff: 0.0`) on
all 63 validation checks for the trained exports. See
[`training/REPORT.md`](../training/REPORT.md) for the full comparison.

A clean parity run shows the two paths agree. It says nothing about whether the
answers are right, or whether the checkpoint is ready for real contracts.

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
