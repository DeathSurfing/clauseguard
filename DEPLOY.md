# Deploying ClauseGuard

Production runs as one Docker Compose stack on Dokploy:

| Service | Role | Exposure |
| --- | --- | --- |
| `web` | Next.js standalone server, rewrites `/backend/*` to the API | public, port 3000 |
| `runner` | Rust API, Laya ONNX inference, DOCX/PDF export | internal, port 8080 |
| `model-init` | Downloads the ONNX checkpoint into the shared volume once | none |

The browser keeps contracts and decisions in IndexedDB. The server keeps no
document state. Analysis runs as a short-lived job so an HTTP proxy never holds
a multi-minute model call open.

## Dokploy settings

- Project: `ClauseGuard`
- Compose service: `web`
- Repository: `DeathSurfing/clauseguard`
- Branch: the branch you deploy
- Compose path: `./docker-compose.dokploy.yml`
- Domain: `redline.lexcontra.com`, service `web`, container port `3000`,
  HTTPS with Let's Encrypt

Environment (Compose reads these through `${...}` defaults):

```text
ENGINE_THREADS=4
MODEL_LABEL=Laya base (not legal-tuned)
MODEL_REPO=DeathSurfing/clauseguard-laya-base-onnx
RUST_LOG=info
```

The model repository is public. `model-init` downloads `model.onnx`,
`model.onnx.data`, `rl_agent_config.json`, and the tokenizer into the
`models` volume, then exits. `runner` starts only after that finishes.

## First deploy

```bash
git push origin <branch>
```

Then deploy the compose service in Dokploy. The first build compiles the Rust
API and downloads Linux Pdfium; later deploys reuse the cache.

Check the stack:

```bash
curl -fsS https://redline.lexcontra.com/
curl -fsS https://redline.lexcontra.com/backend/v1/health
```

`model_loaded` must be `true` and `pdfium` must be present in the runner log.

## Upload a contract

The browser starts a job and polls it. To exercise the same path without the
UI:

```bash
curl -fsS -X POST https://redline.lexcontra.com/backend/v1/analyze/jobs \
  -F "file=@contract.docx;filename=contract.docx"
# {"job_id":"..."}

curl -fsS https://redline.lexcontra.com/backend/v1/analyze/jobs/<job_id>
```

Poll until `status` is `succeeded`; `result` is the analyze response. Jobs are
independent and ephemeral. A job whose browser stops polling is cancelled
after two minutes, and a finished job expires after thirty minutes.

## Browser inference

The web image is built with `NEXT_PUBLIC_LOCAL_INFERENCE=true`. When the
browser has WebGPU and the document fits the on-device batch limit (2,400
model rows, about 100 clauses), the int4 model runs on the visitor's GPU:

1. The server extracts and tokenizes the document, then returns the model
   batch. It does not run the model.
2. The browser downloads `/models/int4/model.onnx` from the web origin once,
   caches it in Cache Storage, and runs WebGPU inference in 24-row chunks.
   The model is baked into the web image, so the runtime never depends on
   Hugging Face.
3. The server decodes the logits and applies the playbook.

If WebGPU is unavailable, the model download fails, or the document exceeds
2,400 rows, the client falls back to the server job API automatically. The
int4 model is 186 MB, so the first on-device analysis is slower than later
ones. A clause that reaches the 1,024-token limit costs roughly 12 seconds per
clause on an RTX 4080 with the 24-row chunk, so an 80-clause PDF takes several
minutes. fp16 is about three times faster at that length but downloads 646 MB.

The server's `MODEL_DIR` must contain the same tokenizer and
`rl_agent_config.json` used by the browser model. Set
`NEXT_PUBLIC_LOCAL_MODEL_URL` at web build time to change the model location.

## Swap in the legal checkpoint

1. Export the new Laya-format checkpoint to ONNX with
   `laya-rust/tools/export_onnx.py`.
2. Upload the export to a Hugging Face model repo (public, or add a token).
3. Set `MODEL_REPO` to that repo, `MODEL_LABEL` to its display name, and
   `MODEL_CHECKPOINT` to `multilingual`, `english`, or `typed-decisions`.
4. Change the volume name (for example `models_v2`) or remove the old volume,
   otherwise `model-init` keeps the previous files.
5. Deploy.

The UI reads `model` from the analyze response, so the new label appears
without a code change.

## Timeouts

The Next rewrite proxy defaults to 30s. `next.config.ts` raises it as a
backstop, but the web client does not rely on it: `POST /v1/analyze/jobs`
returns in under a second and every poll is short. This keeps analysis under
Cloudflare's 100s origin limit even when the model takes minutes.

## Local production check

```bash
docker compose -f docker-compose.dokploy.yml up --build
```

The local compose file mounts `./models` instead and is intended for
development.
