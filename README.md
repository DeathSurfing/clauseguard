# ClauseGuard

An open-source AI contract compliance auditor.

Status: early. This repository holds the project scope and design. It does not
contain a working auditor yet.

## Why

Contracts carry obligations that a company has to check against its policy, the
law, and its own playbook. Reviewers do this by hand, often under time pressure.
The same clauses recur, and the same checks get skipped.

A ruleset can encode those checks once. A model can read the clauses that need
judgment. The result is a report a reviewer can check line by line.

## What it will do

ClauseGuard will take a contract and a ruleset, then report three outcomes for
each rule: pass, fail, or review. Every finding will quote the contract so the
reviewer can verify it.

The first release targets a command-line tool that reads plain text, Markdown,
PDF, and DOCX. It will write Markdown for humans and JSON for pipelines. It will
exit with a non-zero status when a finding crosses a configured severity, so it
can run in CI.

Checks will come in two kinds:

- Phrase checks run on the full contract and need no model. They catch missing
  or prohibited clauses and cost nothing.
- Semantic checks send selected passages to a model. They answer questions a
  phrase check cannot, such as whether a liability cap covers the right claims.

## What it will not do

ClauseGuard will not give legal advice, replace a lawyer, or decide whether a
contract is enforceable. A finding is a prompt for review, not a legal opinion.

It will not send contract text anywhere without an explicit provider
configuration. It will not run with hidden telemetry.

## Design

The planned pipeline:

1. Extract text from the contract.
2. Split the text into paragraphs and sections.
3. Run phrase checks on the full text.
4. Select the passages that matter for each semantic rule.
5. Ask an OpenAI-compatible model for a verdict, a rationale, and exact quotes.
6. Keep only quotes that appear in the contract.
7. Write a report with pass, fail, and review findings.

Provider choice stays open. Any endpoint that implements the OpenAI chat
completions API can serve the semantic checks. An offline mode will run the
phrase checks with no network access.

## Rules

Rules will be YAML. A rule names the obligation, its severity, the checks, and
the remediation a reviewer should apply.

```yaml
rules:
  - id: liability-cap
    title: Limitation of liability
    category: risk
    severity: high
    description: The contract must cap aggregate liability.
    remediation: Add a cap and state which claims it covers.
    checks:
      - kind: phrases
        any: ["limitation of liability", "aggregate liability", "liability cap"]
      - kind: llm
        question: Does the contract cap aggregate liability, and which claims does the cap exclude?
```

The exact schema will settle with the first implementation. Rule files will carry
a version so a report can record the ruleset that produced it.

## Roadmap

- [x] Define the scope and create the repository
- [ ] Text extraction for plain text, Markdown, PDF, and DOCX
- [ ] Ruleset loader and validation
- [ ] Phrase checks with quoted evidence
- [ ] Passage selection for semantic checks
- [ ] OpenAI-compatible provider adapter
- [ ] Markdown and JSON reports
- [ ] Baseline commercial contract ruleset
- [ ] CLI with CI exit codes
- [ ] Offline test suite

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request. The
project is at the design stage, so open an issue before a large change.

## Security

Report vulnerabilities through GitHub Security Advisories. See
[SECURITY.md](SECURITY.md).

## License

Apache-2.0. See [LICENSE](LICENSE).

ClauseGuard is not a law firm and does not provide legal advice.
