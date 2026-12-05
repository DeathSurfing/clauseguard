# Security policy

## Reporting a vulnerability

Use GitHub Security Advisories to report a vulnerability privately:

https://github.com/DeathSurfing/clauseguard/security/advisories/new

Do not open a public issue for a vulnerability.

## Scope

ClauseGuard processes untrusted contract text with a local ONNX model. Reports
about these areas are in scope:

- Prompt injection in a clause that changes a decision, risk score, or review
  route.
- A malicious document that crashes the clause splitter, exhausts memory, or
  bypasses the request limits.
- A model or tokenizer artifact that executes code or reads files outside
  `MODEL_DIR`.
- Contract text leaking into logs, error messages, or an unintended destination.
- A dependency with a known vulnerability.

## Data handling

Inference is local. The runner makes no outbound network request at request
time. The operator supplies the model directory and playbook; the container
mounts both read-only. Request bodies are not logged. The service does not
include telemetry.

If an operator places a reverse proxy or gateway in front of the runner, that
component is outside this project's data-handling boundary.

## Supported versions

No release exists yet. This policy will list supported versions with the first
release.
