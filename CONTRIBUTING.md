# Contributing to ClauseGuard

ClauseGuard is at the design stage. Open an issue before you start a large
change so the design can settle first.

## Ways to contribute

- Propose a rule for the baseline ruleset.
- Add a contract fixture that exposes a missed clause.
- Improve the design in an issue.
- Report a bug once code lands.

## Rule proposals

A rule needs four things:

1. The obligation it checks, in one sentence.
2. The severity and the reason for it.
3. A phrase check, a semantic question, or both.
4. A remediation a reviewer can act on.

Include a short contract excerpt that should pass and one that should fail. Do
not paste a real contract. Remove names, amounts, and anything confidential.

## Pull requests

Keep each pull request to one change. Write the commit subject in the
Conventional Commits form, such as `docs: clarify the rule schema`.

## License

By contributing, you agree that your contribution is licensed under
Apache-2.0.
