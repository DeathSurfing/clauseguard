# ClauseGuard

An open-source model runner for an Indic-first contract redliner. It serves a
fine-tuned Laya typed-decision checkpoint over HTTP, applies a versioned legal
playbook, and returns per-clause findings with redline text.

Status: runner implementation. The model checkpoint and training data live
outside this repository. The runner does not train, download weights, or
generate free-form contract text.

## What it does

For each clause in a contract, ClauseGuard asks the model three typed questions:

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
- `rules`: optional subset of playbook rule ids. Omit to run all rules.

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
    "highest_risk": "medium"
  },
  "disclaimer": "..."
}
```

`requires_review` is true when the model chooses `escalate` or the review
question is true. `redlines` contains only clauses the model marked `redline`;
`escalations` contains only clauses that need a lawyer.

### Other endpoints

- `GET /health`: process and model status. Returns `200` even when degraded.
- `GET /ready`: `200` when the model is loaded, otherwise `503`.
- `GET /v1/rules`: the parsed playbook, including citations and fallbacks.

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

The checkpoint must be trained with the same question text the runner builds
from `crates/api/src/playbook.rs`:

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

When the Laya-format legal checkpoint is ready, export it to ONNX, point
`MODEL_DIR` at the exported directory, set `MODEL_LABEL` to its display name,
and restart. `MODEL_CHECKPOINT` selects the Laya family; a legal checkpoint
fine-tuned from the multilingual base keeps `multilingual`.

## Playbook

`playbooks/indic_legal.yaml` is the runtime policy. It defines:

- the jurisdiction and supported languages;
- the exact prompt template used for every question;
- the output contract (decision labels, risk levels, review type);
- eight rules with bilingual requirements, risk mappings, fallback clauses,
  and citations.

The current rules cover liability caps, indemnity, termination, payment, data
protection, IP ownership, dispute resolution, and employment non-competes. They
are starting positions, not a statement of Indian law. Every fallback needs
review by an Indian-qualified lawyer before use.

Edit the YAML, not the Rust code, to change a rule. `GET /v1/rules` shows the
parsed result. The loader rejects duplicate ids, missing language fallbacks,
missing citations, and output contracts that do not match the model questions.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `BIND_ADDR` | `0.0.0.0:8080` | HTTP listen address |
| `MODEL_DIR` | `/models/clauseguard-laya-indic` | ONNX checkpoint directory |
| `MODEL_BACKEND` | `laya` | `laya` for the checkpoint, `fake` for deterministic tests |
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
│   │   ├── audit.rs      clause x rule inference loop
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
