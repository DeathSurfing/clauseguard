# Security policy

## Reporting a vulnerability

Use GitHub Security Advisories to report a vulnerability privately:

https://github.com/DeathSurfing/clauseguard/security/advisories/new

Do not open a public issue for a vulnerability.

## Scope

The project will process untrusted documents and send selected text to a model
provider. Reports about these areas are in scope:

- Prompt injection that changes a finding or makes the tool run an unintended
  action.
- Contract text that leaks to a destination the operator did not configure.
- A parser crash or code execution caused by a malicious document.
- A dependency with a known vulnerability.

## Data handling

ClauseGuard will send contract text only to the provider endpoint the operator
configures. The offline mode will make no network requests. The project will not
add telemetry.

## Supported versions

No release exists yet. This policy will list supported versions with the first
release.
