# ClauseGuard

An open-source model runner for an Indic-first contract redliner. It serves a
fine-tuned Laya typed-decision checkpoint over HTTP, applies a versioned legal
playbook, and returns per-clause findings with redline text.

Status: runner implementation, plus the scripts that build training data and
evaluate a checkpoint in [`training/`](training/README.md). Weights and dataset
text stay outside this repository. The runner does not train, download weights,
or generate free-form contract text.

## What it does

ClauseGuard reads a contract in two steps.

**1. Find the clause type.** The model picks one of nine topics for each clause:
the eight the playbook covers, or `other`. The result is one of three states:

| State | When | What happens |
| --- | --- | --- |
| `covered` | The likely topics add up to enough confidence and at least one has a rule | The rules for those topics run |
| `not_covered` | The model is confident the clause is about something else | No rule runs. The clause is reported as not covered by the playbook, not as accepted |
| `uncertain` | The likely topics do not add up to enough confidence | The clause is flagged for a lawyer. Any rule that looked plausible still runs, but the flag stays whatever it answers |

A clause can cover two topics, so every topic at or above `run_threshold` has
its rule run. Both thresholds are in the playbook.

**2. Run the rules for that type.** For each rule, the model answers three typed
questions:

| Question | Type | Output |
| --- | --- | --- |
| Does the clause meet the playbook requirement, and can the pre-approved fallback fix it? | choice | `accept`, `redline`, or `escalate` |
| How much legal risk does this clause create for the Customer? | score | `low`, `medium`, `high`, or `critical` |
| Does this clause require review by an Indian-qualified lawyer before signature? | yes/no | probability and route |

The playbook supplies the rule, its bilingual requirement, and the fallback
language. A `redline` decision replaces the clause with that pre-approved
fallback. An `escalate` decision leaves the clause alone and flags it for a
lawyer. The model classifies; it does not author replacement text.

The response also includes confidence, review probability, citations, summary
counts, and the highest risk level. It is a review aid, not legal advice.

The clause-type step can be wrong. A clause typed as `other` by mistake gets no
rule, so `not_covered` means "nobody checked this", never "this is fine".

## Quick start

The runner needs an exported ONNX checkpoint. It is not bundled.

```bash
mkdir -p models/clauseguard-laya-indic
# Put the exported checkpoint files in that directory. See models/README.md.

docker compose up --build
```

Then:

```bash
curl -s http://localhost:8080/health
curl -s http://localhost:8080/v1/rules
curl -s http://localhost:8080/v1/audit \
  -H 'content-type: application/json' \
  -d '{
    "text": "1. The aggregate liability is capped at the fees paid.\n\n2. Payment is due in 90 days.",
    "language": "en"
  }'
```

If the model directory is missing, the container stops by default. To inspect
the API without a model:

```bash
MODEL_REQUIRED=false docker compose up --build
curl -s http://localhost:8080/health   # status: degraded
```

`GET /ready` returns `503` until the model is loaded.

## PDF support

PDF extraction and annotated export use the native
[Pdfium](https://pdfium.googlesource.com/pdfium/) library at runtime. It is not
compiled into the binary and is not committed.

```powershell
./scripts/fetch-pdfium.ps1
$env:PDFIUM_LIBRARY_PATH = "$PWD/vendor/pdfium/win-x64/bin/pdfium.dll"
```

On Windows the runner also looks for the vendored library at
`vendor/pdfium/win-x64/bin/pdfium.dll` when `PDFIUM_LIBRARY_PATH` is unset.
Linux and macOS builds look under `vendor/pdfium/linux-x64/lib` and
`vendor/pdfium/mac-x64/lib`; download the matching `pdfium-*.tgz` from
[pdfium-binaries](https://github.com/bblanchon/pdfium-binaries) and point
`PDFIUM_LIBRARY_PATH` at the library.

Without the library the service still starts and DOCX uploads work. PDF
analysis and export answer `503` with error code `pdf_unavailable`.

## API

### `POST /v1/audit`

Send either `text` or `clauses`, not both.

```json
{
  "text": "The agreement is governed by the laws of Singapore.",
  "language": "auto",
  "rules": ["dispute_resolution"]
}
```

- `text`: full document. The runner splits it into clauses.
- `clauses`: explicit clause array, if the caller already segmented the document.
- `language`: `auto`, `hi`, `en`, or `hi-en`. `auto` detects Devanagari and
  mixed Devanagari/Latin text. Hinglish written only in Latin script must be
  sent as `hi-en`; it is indistinguishable from English by script alone.
- `rules`: optional list of playbook rule ids. Named rules run on every clause
  and skip the clause-type step. Omit it to let each clause's type choose.

The response:

```json
{
  "model": "laya-rl-agent",
  "jurisdiction": "India",
  "language": "en",
  "clauses": [
    {
      "index": 1,
      "text": "...",
      "clause_type": {
        "status": "covered",
        "id": "liability",
        "title": "Liability",
        "confidence": 0.93,
        "matched": [
          { "id": "liability", "title": "Liability", "probability": 0.93 }
        ],
        "requires_review": false
      },
      "requires_review": false,
      "findings": [
        {
          "rule_id": "liability_cap",
          "title": "Limitation of liability",
          "issue": "liability",
          "severity": "high",
          "decision": "redline",
          "risk": "medium",
          "risk_score": 1.0,
          "review": false,
          "requires_review": false,
          "confidence": 0.91,
          "action_probability": 0.84,
          "replacement": "...",
          "citations": [
            {
              "instrument": "Indian Contract Act, 1872",
              "provision": "ss. 23, 73",
              "note": "..."
            }
          ]
        }
      ]
    }
  ],
  "redlines": [
    {
      "clause_index": 1,
      "rule_id": "liability_cap",
      "title": "Limitation of liability",
      "original": "...",
      "replacement": "..."
    }
  ],
  "escalations": [],
  "summary": {
    "clauses": 1,
    "findings": 1,
    "accept": 0,
    "redline": 1,
    "escalate": 0,
    "requires_review": 0,
    "clauses_requiring_review": 0,
    "uncertain": 0,
    "not_covered": 0,
    "model_calls": 2,
    "highest_risk": "medium"
  },
  "disclaimer": "..."
}
```

On a finding, `requires_review` is true when the model chooses `escalate` or the
review question is true. On a clause, it is true when any finding needs review
or the clause type is uncertain. `redlines` contains only clauses the model
marked `redline`. `escalations` contains only findings that need a lawyer, so
read `clauses[].requires_review` to catch uncertain clauses as well.

In `clause_type`, `id` and `confidence` are the most likely type and its
probability, and `matched` lists the types whose rules ran. `clause_type` is
`null` when the request named the rules. In `summary`, `requires_review` counts
findings and `clauses_requiring_review` counts clauses. `model_calls` counts one
call per clause for the type and one per rule that ran.

### Other endpoints

- `GET /health`: process and model status. Returns `200` even when degraded.
- `GET /ready`: `200` when the model is loaded, otherwise `503`.
- `GET /v1/rules`: the parsed playbook, including clause types, citations and
  fallbacks.
- `POST /v1/analyze`: multipart DOCX or PDF in, the full review out. Each entry
  in `clauses` has `clause`, `clause_type`, `requires_review` and `findings`.
- `POST /v1/analyze/jobs`, then `GET` or `DELETE /v1/analyze/jobs/{job_id}`: the
  same analysis as a job, to poll or cancel. This is what the web client uses.

Job progress has a `phase`: `classify` while finding clause types, then `rules`.
`done` counts model calls and never goes down. `total` is an estimate of two
calls per clause until the types are known, and exact from the first rule on.
Cancelling takes effect before the next model call in either phase.

### On-device analysis

The browser can run the model itself with WebGPU. The server still reads the
document, builds the token batches and turns the logits into findings, so both
paths apply the same playbook logic. There are two model stages:

1. `POST /v1/analyze/local/prepare` with the document returns
   `{batch_id, stage, document, batch}`. `stage` is `clause_type`, or `rules`
   when the request named the rules.
2. `POST /v1/analyze/local/route` with the clause-type `{batch_id, logits,
   act_logits}` returns the same shape for the `rules` stage, with a new
   `batch_id`. `batch` is `null` when no rule applies to any clause.
3. `POST /v1/analyze/local/complete` with the rule logits, or empty arrays when
   `batch` was `null`, returns the same body as `POST /v1/analyze`.

Each batch is answered once and expires after 10 minutes.

| Error | Status | Meaning |
| --- | --- | --- |
| `wrong_stage` | 409 | The logits went to the other endpoint. The batch is kept |
| `not_found` | 404 | The batch was already answered or has expired |
| `local_clause_too_long` | 413 | A clause is over 2,500 characters. The server reads those in windows and the browser cannot, so use the server path |
| `local_batch_too_large` | 413 | One stage needs more than 2,400 model rows. Use the server path |

`training/bench/parity.py` compares the two paths on a real checkpoint.

## Model layout

The runner uses [`laya-onnx`](https://github.com/NandhaKishorM/laya), the Rust
ONNX Runtime SDK for Laya. It does not use Python at runtime.

`MODEL_DIR` must contain one of the two layouts the SDK auto-detects.

Fused export:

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

The checkpoint must be trained with the same prompts and question text the runner
builds from the playbook (`crates/api/src/playbook.rs`):

- `clause_type`: choice with the nine topics and their one-line definitions,
  asked with its own prompt that carries no rule text.
- `decision`: choice with `accept`, `redline`, `escalate`.
- `risk`: score with `low`, `medium`, `high`, `critical`.
- `review`: yes/no.

A training/serving mismatch here silently degrades accuracy. The fine-tuned
base must be multilingual (mmBERT) for Hindi and Hinglish behavior. See
[models/README.md](models/README.md) for the export and placement notes.

### Using the public base model

For local development, the public base Laya multilingual checkpoint from
[`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) can
stand in for the legal checkpoint. Export it to ONNX with the Laya SDK
(`laya-rust/tools/export_onnx.py --model multilingual`), place it under
`models/multilingual/`, and run:

```bash
MODEL_BACKEND=laya MODEL_DIR=models/multilingual \
  MODEL_LABEL="Laya base" MODEL_CHECKPOINT=multilingual \
  cargo run -p clauseguard-runner
```

The base checkpoint is not legal-tuned. On contract clauses it tends to accept
or escalate rather than redline, and its risk scores are not a statement of
Indian law. Use it to verify the pipeline, not for review decisions.

On our synthetic and external clause benchmarks (see
[`training/REPORT.md`](training/REPORT.md) for raw counts, 95% confidence
intervals, confusion matrices, and calibration errors):

- **Clause type:** `base` scored `3/10` (`30%`, macro F1 `0.38`) on the
  `redline` test split and `182/446` (`41%`, macro F1 `0.40`) on US external
  clauses; the chosen full-size checkpoint (`std-core_cuad_alea-s2`, 1,263 MiB)
  reached `8/10` (`80%`, F1 `0.88`) and `407/446` (`91%`, F1 `0.92`), and the
  distilled 10-layer 48k-vocab int8 checkpoint (`small-plain-s0-48k-int8`,
  110 MiB) reached `9/10` (`90%`, F1 `0.94`, ECE `0.038`) and `420/446` (`94%`,
  F1 `0.94`).
- **Decisions:** `base` accepted `5/5` problem clauses on `test` and `15/15` on
  held-out synthetic clauses. `std-core_cuad_alea-s2` cut that to `1/5` (`test`,
  `1/3` false redlines) and `5/15` (`heldout_synthetic`, `3/35` false redlines);
  `small-plain-s0-48k-int8` reached `1/5` (`0/3` false redlines) and `2/15`
  (`5/35` false redlines).
- **Speed on the 40-clause synthetic contract (8-core CPU, median of 3 runs):**
  clause-type routing cut `base` from `157.11 s` (`320` calls, `960` rows) to
  `27.25 s` (`85` calls, `175` rows, `5.8×` faster), `std-core_cuad_alea-s2`
  from `157.01 s` to `18.73 s` (`67` calls, `121` rows, `8.4×` faster), and
  `small-plain-s0-48k-int8` to `14.39 s` (`68` calls, `124` rows, `10.9×` faster
  than `base` before routing).

Those tests use synthetic clauses. They do not show that any checkpoint is ready
for real contracts.

When the Laya-format legal checkpoint is ready, export it to ONNX, point
`MODEL_DIR` at the exported directory, set `MODEL_LABEL` to its display name,
and restart. `MODEL_CHECKPOINT` selects the Laya family; a legal checkpoint
fine-tuned from the multilingual base keeps `multilingual`.

## Playbook

`playbooks/indic_legal.yaml` is the runtime policy. It defines:

- the jurisdiction and supported languages;
- the exact prompt templates: one for the rule questions, one for the clause type;
- the clause types, their one-line definitions, and the two routing thresholds;
- the output contract (decision labels, risk levels, review type);
- eight rules, each with its clause type, bilingual requirement, risk mapping,
  fallback clauses, and citations.

The current rules cover liability caps, indemnity, termination, payment, data
protection, IP ownership, dispute resolution, and employment non-competes. They
are starting positions, not a statement of Indian law. Every fallback needs
review by an Indian-qualified lawyer before use.

Edit the YAML, not the Rust code, to change a rule. `GET /v1/rules` shows the
parsed result. The loader rejects duplicate ids, missing language fallbacks,
missing citations, output contracts that do not match the model questions, and
rules whose clause type is missing or unknown.

The thresholds are under `clause_types`. `run_threshold` (0.25) is the
probability at which a type's rule runs. `min_confidence` (0.6) is how much the
types that pass it, `other` included, must add up to; below that the clause is
`uncertain`. Tune them on validation data for each checkpoint. The prompts,
question and definitions are different: changing one means retraining.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `BIND_ADDR` | `0.0.0.0:8080` | HTTP listen address |
| `MODEL_DIR` | `/models/clauseguard-laya-indic` | ONNX checkpoint directory |
| `MODEL_BACKEND` | `laya` | `laya` for the checkpoint, `fake` for deterministic tests. The fake finds the clause type by keyword and answers `uncertain` for a clause containing "ambiguous" |
| `MODEL_LABEL` | `laya-rl-agent` | Name reported by inference and shown in the client |
| `MODEL_CHECKPOINT` | `multilingual` | Laya checkpoint family: `multilingual`, `english`, `typed-decisions` |
| `PLAYBOOK_PATH` | `playbooks/indic_legal.yaml` | Playbook YAML |
| `MODEL_REQUIRED` | `true` | Stop at startup if the model cannot load |
| `DEVICE` | `cpu` | `cpu`, `cuda`, or `directml` |
| `ENGINE_THREADS` | unset | ONNX intra-op threads |
| `MAX_CLAUSES` | `200` | Maximum clauses per request |
| `MAX_CLAUSE_CHARS` | `12000` | Maximum characters per clause |
| `MAX_BODY_BYTES` | `5242880` | Maximum request body |
| `PDFIUM_LIBRARY_PATH` | vendored path when present | Native Pdfium library for PDF support |
| `RUST_LOG` | `info` | Tracing filter |

`docker-compose.yml` mounts `./models` read-only at `/models` and `./playbooks`
read-only at `/app/playbooks`. Set `PORT`, `MODEL_DIR`, `DEVICE`,
`ENGINE_THREADS`, and `MODEL_REQUIRED` in the environment or a local `.env`.

## Development

```bash
cargo fmt --check
cargo check
cargo test
cargo clippy --all-targets -- -D warnings
```

PDF tests bind the native library and skip with a printed `skip:` line when
`PDFIUM_LIBRARY_PATH` is unset. To run them:

```powershell
$env:PDFIUM_LIBRARY_PATH = "$PWD/vendor/pdfium/win-x64/bin/pdfium.dll"
cargo test
```

The service can run without a model for API work:

```bash
MODEL_REQUIRED=false cargo run -p clauseguard-runner
```

The first build fetches `laya-onnx` from git and downloads the ONNX Runtime CPU
binary through `ort`'s `download-binaries` feature.

## Limits

- The model is a classifier over supplied questions. It does not draft
  contract language. Fallback text comes from the playbook.
- The model card for the public Laya checkpoint describes a specialist for
  four synthetic workflows, not a legal model. A legal checkpoint needs
  legal-domain training and evaluation; this repository does not claim either.
- `auto` language detection is script-based. Latin-only Hinglish is treated as
  English unless the caller sends `language: "hi-en"`.
- Clause splitting is conservative. Numbered lines, blank-line paragraphs, and
  short headings are handled; nested schedules are not. PDF text is split at
  Pdfium text segments (visual lines), so multi-column layouts can interleave.
- The Docker image has not been validated on a machine with Docker in this
  workspace. `cargo check`, tests, and clippy pass locally.

## Repository layout

```text
crates/
├── api/
│   ├── src/
│   │   ├── main.rs       startup, model loading, routes
│   │   ├── api.rs        HTTP handlers and errors
│   │   ├── audit.rs      clause type, then the rules that apply
│   │   ├── clause_type.rs  turns type probabilities into rules and flags
│   │   ├── local.rs      on-device analysis: token batches in, logits back
│   │   ├── config.rs     environment configuration
│   │   ├── playbook.rs   playbook schema, validation, questions, prompts
│   │   ├── segment.rs    clause splitting
│   │   └── state.rs      shared application state
│   └── build.rs          macOS compiler-rt link shim
└── docs/                 pure document pipeline; no HTTP or model
playbooks/
└── indic_legal.yaml
models/
└── README.md     checkpoint layout; weights are ignored by git
training/
├── README.md     data build, training, evaluation
└── bench/        40-clause benchmark and server/on-device comparison
```

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. The
project is early, so open an issue before a large change.

## Security

Report vulnerabilities through GitHub Security Advisories. See
[SECURITY.md](SECURITY.md).

## License

Apache-2.0. See [LICENSE](LICENSE).

ClauseGuard is not a law firm and does not provide legal advice.
