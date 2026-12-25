# Training data

```bash
cd training
pip install -r requirements-data.txt
python -m cgtrain.data            # writes training/build/data/
python -m pytest tests/test_data.py tests/test_playbook.py
```

The build downloads four public datasets at pinned revisions and always writes the
same bytes. `build/data/manifest.json` records counts, hashes, revisions, dropped
rows and gaps. The output holds third-party contract text, so git ignores it.

## Files

| File | Use |
| --- | --- |
| `<arm>/train.jsonl`, `<arm>/val.jsonl` | Training, and tuning or calibration |
| `eval/val.jsonl` | Validation rows shared by every arm |
| `eval/test.jsonl` | The redline dataset's test split. Run once, at the end |
| `eval/heldout_synthetic.jsonl` | Our own wordings, never trained on. Report separately |
| `eval/external_type_test.jsonl` | US contract clauses from the external datasets, clause type only. Report separately |
| `distill/transfer.jsonl` | Unlabelled clauses for a teacher model to answer, to train a smaller one |

Arms: `core` (redline and synthetic), `core_cuad`, `core_cuad_alea` and
`core_cuad_alea_ledgar`. Each row is one Laya training case plus where it came from.
A clause gives one `clause_type` row, and one `rule` row when it can teach a decision.
`clause_types` lists its topics. A two-topic clause has no `expected`; it uses Laya's
`gold` form with half the probability on each type.

The transfer set has a `clause_type` row and one `rule` row per clause, with no
`expected` or `gold`. It holds our training clauses and more clauses from CUAD and ALEA
training contracts. LEDGAR is left out. The rule follows the source label; a clause
without a mapped label gets a fixed pseudo-random rule. `clause_type` there is only a
hint from the source and may be null. The leakage check below covers it too.

## Sources

| Source | Licence | Used for |
| --- | --- | --- |
| [indian-law-triage-redline](https://huggingface.co/datasets/DeathSurfing/indian-law-triage-redline), `redline` | CC BY 4.0 | Clause type and decisions |
| [CUAD v1](https://huggingface.co/datasets/dvgodoy/CUAD_v1_Contract_Understanding_clause_classification), The Atticus Project | CC BY 4.0 | Clause type |
| [alea-clause-type](https://huggingface.co/datasets/alea-institute/alea-clause-type), ALEA Institute | CC BY 4.0 | Clause type |
| [LEDGAR](https://huggingface.co/datasets/coastalcph/lex_glue) (Tuggener et al., 2020) via LexGLUE (Chalkidis et al., 2022) | Unclear | Clause type, last arm and part of `external_type_test` |
| `cgtrain/synthetic.py` and the playbook's fallback wording | This repository | Decisions with no usable real example |

LexGLUE's card says CC BY 4.0, but we found no licence on the original LEDGAR release.
Only `core_cuad_alea_ledgar` trains on it. Check the licence before publishing or
selling a model trained on that arm, or one distilled from it (`small-ledgar-*`,
`small-mixed-*`).

## Labels

[`mapping.yaml`](mapping.yaml) maps all 61 dataset issues to a clause type and, where
it applies, a rule and decision. `needs_lawyer_review: true` marks a judgement no
lawyer has confirmed.

- Risk is the rule's own risk for the decision.
- The dataset has no review label. Review is true when the decision is `escalate` or
  the risk is high or critical. Both follow from the decision, so scoring them adds no
  independent evidence.
- Every synthetic label is ours and marked for review.
- Synthetic two-topic clauses teach the clause-type step only, in every arm. Without them
  a model would learn that exactly one type is always right.

## Keeping the test honest

- The dataset's own splits are kept. Its agreements reuse wordings from other splits,
  so an agreement clause is used only when its wording belongs to the same split.
- Repeated text counts once, ignoring numbers.
- A training or validation clause sharing 60% of its word trigrams with a test or
  held-out clause is dropped. The test rows are never changed.
- Bracketed notes in the source, such as "[No clause requires…]", are removed because
  they give the answer away.
- The same 60% check keeps the benchmark contract in `bench/contract40.py` out of training.
- Each external contract stays in one split. External rows are capped per source and type.

## Known gaps

- The test split has 17 clause rows but only 10 different wordings, and 5 of them test a
  decision. It has no liability, indemnity, termination, payment or IP clause, and no
  `accept`. It cannot show how good the decisions are.
- Every wording in `heldout_synthetic` was written by the same author as the training
  wordings, so it is easier than a real contract.
- All dataset text is English. Hindi and Hinglish appear only in synthetic clauses and
  fallbacks, never for `other` or `work_restraint`.
- The external datasets have no data-protection clause and are US law. Their payment and
  IP labels are noisy.
- Several rule and decision pairs have fewer than five training clauses. See the manifest.
- Two-topic clauses are all synthetic. Clauses from the datasets keep one type even when
  they touch a second topic, such as an indemnity that also sets a liability cap.
