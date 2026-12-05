# Contributing to ClauseGuard

ClauseGuard is an early-stage model runner. Open an issue before you start a
large change so the API and playbook schema can settle first.

## Ways to contribute

- Propose a rule for the playbook.
- Add a synthetic contract fixture that exposes a missed clause.
- Improve the runner, prompt contract, or API.
- Report a bug with a minimal request and the expected result.

## Rule proposals

A rule needs:

1. The obligation it checks, in one sentence.
2. Whether it is statute-grounded or a playbook position.
3. A bilingual requirement (`en` and `hi`).
4. A fallback clause for every supported language.
5. A risk mapping for `accept`, `redline`, and `escalate`.
6. At least one citation with an instrument and provision.

Include a short contract excerpt that should pass and one that should fail. Do
not paste a real contract. Remove names, amounts, and anything confidential.

## Pull requests

Keep each pull request to one change. Write the commit subject in the
Conventional Commits form, such as `docs: clarify the rule schema`.

Before opening a pull request, run:

```bash
cargo fmt --check
cargo test
cargo clippy --all-targets -- -D warnings
```

Do not commit model weights, ONNX exports, or real contract text. Use the
synthetic fixtures described above.

## License

By contributing, you agree that your contribution is licensed under
Apache-2.0.
