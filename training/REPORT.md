# ClauseGuard Training & Evaluation Report

This report compares the untuned multilingual Laya base checkpoint against the
first contract-specific Laya checkpoints trained from `playbooks/indic_legal.yaml`
(playbook version 2), together with compression, looped-transformer, and
DoRy-style depth-distillation experiments.

> **Not ready for real contracts.** Every decision test split (`test` and
> `heldout_synthetic`) consists of synthetic clauses, `test` has only 10 unique
> clauses (5 with rule decisions and zero `accept` clauses), and real Indian
> contracts in Hindi, Hinglish, and English were never tested. These numbers show
> whether training and routing improved over the untuned base on our synthetic
> and US-clause benchmarks — nothing more.

---

## 1. Verdict

- **Is the trained model better than the untuned base?** **Yes, substantially on
  clause typing and on refusing to blindly accept problem clauses, with real
  caveats.**
  - On the untuned `base` checkpoint, clause-type accuracy is `3/10 (30%)` on
    `test` and `182/446 (41%)` on `external_type_test`, and it accepts **every
    problem clause** (`5/5` on `test`, `15/15` on `heldout_synthetic`).
  - The chosen full-size checkpoint (`std-core_cuad_alea-s2`, 1,263 MiB) raises
    clause-type accuracy to `8/10 (80%)` on `test` and `407/446 (91%)` on
    `external_type_test`, and drops problem clauses wrongly accepted to `1/5` on
    `test` and `5/15` on `heldout_synthetic`.
  - The winning compact checkpoint (`small-plain-s0-48k-int8`: 10 encoder layers,
    48k trimmed vocabulary, int8 weight-only quantisation with float32
    activations, **110 MiB** on disk) matches or beats the 22-layer teacher on
    most metrics: `9/10 (90%)` clause-type accuracy on `test` (macro F1 `0.94`,
    ECE `0.038`), `420/446 (94%)` on `external_type_test`, `1/5` problem clauses
    accepted on `test` (`0/3` false redlines), `2/15` problem clauses accepted on
    `heldout_synthetic`, and reviews the 40-clause benchmark contract in
    **14.39 s on 8 CPU cores** (`10.9×` faster than `base` before clause-type
    routing at `157.11 s`).
- **What did not work or remains weak:**
  - **Looped transformer & DoRy-style depth distillation:** Across two seeds, a
    plain 10-layer distilled model (`small-plain`, mean val loss `0.666`) beat
    both the 1–3 loop elastic model (`small-loop`, `0.689`) and DoRy-style depth
    distillation (`small-depth`, `0.709`, `improved_on_validation: false` on both
    seeds). On short clause classification, 1 loop already matched 3 loops
    (`val_loss` gap about `0.002`), leaving no depth advantage to distill down.
    A follow-up with five unique layers made the loops do more work, but the
    looped model still scored worse than the plain five-layer model on labelled
    validation rows (Section 9). No looped model is recommended.
  - **Adding LEDGAR to the small model:** it improves clause typing on validation,
    but a teacher trained with LEDGAR made the small model redline ordinary
    clauses. Using that teacher for clause types only fixed most of it (Section 10).
  - **Hindi clause typing:** On the 10 Hindi clauses in `heldout_synthetic`,
    typing dropped from `7/10` (`base`) to `4/10` (`std-core_cuad_alea-s2`) and
    `5/10` (`small-plain-s0-48k-int8`). Training has only 19 Hindi clauses, all
    synthetic. The added US English clauses do not explain the drop: `std-core-s2`
    has none and also scored `4/10`, while the LEDGAR arm has the most and scored
    `9/10`. Ten clauses and one seed per arm cannot settle the cause.
  - **Two-topic clauses:** On 13 synthetic two-topic clauses, shipped thresholds
    (`0.25 / 0.60`) ran both rules on only `1/13` to `3/13` clauses and silently
    ran one or neither on most of the rest. Validation-tuned thresholds
    (`min_confidence: 0.90–0.95`) eliminated silent misses by flagging `62%–100%`
    of them for a lawyer, at the cost of flagging `43%–73%` of ordinary clauses.
  - **Decisions remain noisy:** Decision accuracy on `test` is `3/5` (`60%`, 95%
    CI `23%–88%`), and false redlines on `heldout_synthetic` are `3/35–5/35`
    (`9%–14%`). Far more labelled Indian contract decisions reviewed by Indian
    lawyers are required before production use.
  - **Skipped / excluded methods:** N-gram hashed embeddings (38–42 of 103
    answers changed before retraining), tensor-train / low-rank factorisation
    from arXiv 2306.01076 (70–84 of 103 answers changed before retraining), 4-bit
    quantisation (degraded Hindi answers), QAT in full training runs (implemented
    and unit-tested in `cgtrain/compress.py`, not run at full scale because
    post-training 8-bit weights with 10 layers already hit 110 MiB with ≤1/446
    accuracy delta), and `CLM-v0.1-8B` (requires Qwen3-8B on a 24 GB GPU, violating
    both the Laya-only constraint and commercial-CPU sizing).

---

## 2. Reproducibility & Pinned Versions

- **Laya source:** `NandhaKishorM/laya@a105ae3e720666d8b75907ce2e77576344829718`
  (same commit pinned in `Cargo.lock`).
- **Base checkpoint:** `convaiinnovations/laya` (`multilingual` subfolder,
  revision `ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`).
- **Hardware:** NVIDIA GeForce RTX 4080 SUPER (16 GB VRAM) for training; 8-core /
  16-thread CPU for ONNX export verification, serving parity, and benchmarks.
- **Prompt parity:** `crates/api/tests/prompt_parity.rs` and
  `training/tests/test_playbook.py` verify that Rust serving and Python training
  produce byte-identical prompts and questions from `playbooks/indic_legal.yaml`.
- **Single test read:** `training/build/reports/final_reads.jsonl` records the
  single `--final` read of `eval/test.jsonl`, `eval/heldout_synthetic.jsonl`, and
  `eval/external_type_test.jsonl`, after all model and seed choices were locked
  on validation.

---

## 3. Data, Mapping & Licences

Built reproducibly with one command (`python -m cgtrain.data`); see
[`DATA.md`](DATA.md) and [`mapping.yaml`](mapping.yaml) for complete details.

| Source | Pinned revision | Licence | Attribution | Used for |
| --- | --- | --- | --- | --- |
| `DeathSurfing/indian-law-triage-redline` (`redline`) | `8f9cf16a8f98` | CC BY 4.0 | DeathSurfing | Clause type & decisions |
| `dvgodoy/CUAD_v1_Contract_Understanding_clause_classification` | `2647c92f6345` | CC BY 4.0 | CUAD v1, The Atticus Project | Clause type only |
| `alea-institute/alea-clause-type` | `59660584fe9a` | CC BY 4.0 | ALEA Institute | Clause type only |
| `coastalcph/lex_glue` (`ledgar`) | `c23fdff1a6bf` | **Unclear** (LexGLUE card says CC BY 4.0; original LEDGAR states no licence) | LEDGAR (Tuggener et al., 2020) via LexGLUE (Chalkidis et al., 2022) | Clause type only (4th arm; also the small models in Section 10) |
| `cgtrain/synthetic.py` + playbook fallbacks | This repo | Repo licence | ClauseGuard | Missing rule×decision pairs, two-topic clauses, Hindi/Hinglish |

- **External dataset coverage gaps:** Neither CUAD, ALEA, nor LEDGAR covers
  `data_protection`. CUAD also has minimal coverage of `indemnity` and
  `work_restraint` (ALEA supplies both). All three are US-law English contracts.
- **Review-label rule:** The `redline` dataset has no `review` label. We derive
  `review = true` whenever `decision == "escalate"` or the playbook risk for that
  `(rule, decision)` is `high` or `critical`. Because `risk` and `review` follow
  deterministically from `decision`, their accuracy is reported for completeness
  but is not independent evidence.
- **Split hygiene:** Original `redline` splits are preserved. Whole-agreement
  clauses were kept only when their template belonged to the same split (311
  leaked test-agreement clauses and 54 leaked train-agreement clauses were
  dropped). Deduplication (ignoring numbers) and a 60% word-trigram overlap
  filter removed near-copies of test, held-out, validation, and benchmark
  clauses from training.
- **Items marked `needs_lawyer_review`:** 28 of the 61 mapped issues in
  [`mapping.yaml`](mapping.yaml) (and all synthetic rows) are flagged
  `needs_lawyer_review: true` for lawyer verification — notably `foreign_seat_domestic_parties`
  and `cross_border_unrestricted` (mapped `escalate` per default, though playbook
  fallbacks may fix them), partial-requirement `accept` clauses kept as type-only,
  boundary types (`auto_renewal_evergreen`, `lock_in_period`, deposits, delay
  damages, shortened limitation), and party-name mismatches on non-compete/IP
  fallbacks.

---

## 4. Model Selection on Validation (Before Touching Test)

### 4.1 Full-size data-arm comparison (3 seeds each, 4 epochs, enc LR `2.5e-5`, head LR `1e-4`)

Selection rule fixed before reading results (`cgtrain/choose.py`): score all 12
runs on `core_cuad_alea/val.jsonl` (233 clauses, 20 decisions) using macro
cross-entropy over `(question, source)` groups; choose the lowest-mean arm,
requiring LEDGAR to beat the best clear-licence arm by at least one seed standard
deviation.

| Data arm | Seed 0 | Seed 1 | Seed 2 | Mean val loss | Mean val type (of 225) | Mean val decision (of 20) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `core` (redline + synthetic) | 1.0064 | 0.7317 | 0.6574 | 0.7985 | 154.0 | 14.7 |
| `core_cuad` (+ CUAD) | 0.8675 | 0.8548 | 0.6927 | 0.8050 | 197.3 | 13.3 |
| **`core_cuad_alea` (+ CUAD + ALEA)** | 0.7351 | 0.8285 | **0.7050** | **0.7562** | **205.7** | 13.3 |
| `core_cuad_alea_ledgar` (+ LEDGAR) | 0.7797 | 0.6061 | 0.7252 | 0.7037 | 211.3 | 13.3 |

`core_cuad_alea_ledgar` beat `core_cuad_alea` by `0.0525`, which was smaller than
the seed standard deviation (`0.0884`), so **`std-core_cuad_alea-s2`** was
selected as the clear-licence teacher.

### 4.2 Compact 10-layer models: plain vs looped vs DoRy depth distillation (2 seeds each)

Distilled from `std-core_cuad_alea-s2` onto 10 encoder layers (layout `3/6/1`,
copied from teacher layers `[0,1,2,3,7,10,12,17,20,21]`) using `core_cuad_alea/train.jsonl`
plus 9,858 unlabelled transfer rows (`distill/transfer.jsonl`, 5% clause holdout
for teacher agreement).

| Variant (10 layers) | Seed 0 val loss | Seed 1 val loss | Mean val loss | Mean teacher KL | Val type (s0 / s1, of 225) | Val decision (s0 / s1, of 20) | Train time (s0 / s1) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| **`small-plain` (10L, no loops)** | **0.6554** | **0.6770** | **0.6662** | **0.5725** | 209 / 214 | 13 / 16 | 426 s / 402 s |
| `small-loop` (10L, k=1..3) | 0.6710–0.6731 | 0.7066–0.7086 | 0.689 | 0.663 | 213 / 211–212 | 14 / 15 | 796 s / 716 s |
| `small-depth` (DoRy 2 rounds, k=1..3) | 0.6755–0.6767 | 0.7389–0.7429 | 0.709 | 0.764 | 214 / 213 | 13 / 15 | 1,273 s / 1,075 s |
| *Teacher: `std-core_cuad_alea-s2` (22L)* | *0.7050* | — | *0.7050* | — | *202* | *16* | — |

- **Looping & depth-distillation finding:** Before depth distillation, 3 loops
  scored `0.002` *worse* in validation loss than 1 loop on both seeds (`gap_before:
  -0.0020` / `-0.0021`), with identical accuracy across `k = 1, 2, 3`. Two rounds
  of DoRy-style depth distillation (exact option-averaged KL `KL(p_k || p_{k+1})`
  with frozen deepest loop and deepest-loop refresh) turned the gap slightly
  positive (`+0.0012` / `+0.0039`), but worsened overall validation loss and
  teacher KL on **both** seeds (`improved_on_validation: false`).
- **Selected compact checkpoint:** **`small-plain-s0`** (lowest validation loss
  `0.6554`), trimmed to 48k vocabulary and int8 weight-only quantised (`accuracy_level=1`)
  to **`small-plain-s0-48k-int8`** (**109.6 MiB**).

---

## 5. Final Evaluation (One-Time Read)

All 10 models were scored on the exact same rows in one pass (`python -m cgtrain.evaluate --final`).
Ranges are 95% confidence intervals (Wilson intervals for rates; template-clustered
bootstrap for *by template* estimates).

### 5.1 `test` split (`DeathSurfing/indian-law-triage-redline`, 10 unique clauses / 9 templates, 5 decisions, English only)

`test` contains only `data_protection` (1), `dispute_resolution` (4), `other` (4),
and `work_restraint` (1), and zero `accept` clauses (`3 escalate`, `2 redline`).

| Metric | `base` | `std-core-s2` | `std-core_cuad-s2` | `std-core_cuad_alea-s2` | `std-core_cuad_alea-s2-48k-int8` | `std-core_cuad_alea_ledgar-s1` | `small-plain-s0` | `small-plain-s0-48k-int8` | `small-loop-s0@2` | `small-depth-s0@2` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Type accuracy** | 3/10 = 30% (11–60%) | 8/10 = 80% (49–94%) | 9/10 = 90% (60–98%) | 8/10 = 80% (49–94%) | 8/10 = 80% (49–94%) | 9/10 = 90% (60–98%) | 9/10 = 90% (60–98%) | **9/10 = 90% (60–98%)** | 9/10 = 90% (60–98%) | 9/10 = 90% (60–98%) |
| **Type macro F1 (by template)** | 0.38 (0.00–0.60) | 0.81 (0.47–1.00) | 0.94 (0.70–1.00) | 0.88 (0.56–1.00) | 0.88 (0.56–1.00) | 0.94 (0.70–1.00) | 0.94 (0.70–1.00) | **0.94 (0.70–1.00)** | 0.94 (0.70–1.00) | 0.94 (0.70–1.00) |
| **Type ECE (cal / raw)** | 0.209 / 0.480 | 0.149 / 0.137 | 0.122 / 0.051 | 0.166 / 0.200 | 0.166 / 0.200 | 0.129 / 0.100 | 0.040 / 0.097 | **0.038 / 0.098** | 0.157 / 0.108 | 0.176 / 0.111 |
| **Routing exact (shipped 0.25/0.6)** | 2/10 (20%) | 8/10 (80%) | 9/10 (90%) | 8/10 (80%) | 8/10 (80%) | 9/10 (90%) | 9/10 (90%) | **9/10 (90%)** | 9/10 (90%) | 9/10 (90%) |
| **Decision accuracy** | 0/5 = 0% (0–43%) | 3/5 = 60% (23–88%) | 1/5 = 20% (4–62%) | 3/5 = 60% (23–88%) | 3/5 = 60% (23–88%) | 2/5 = 40% (12–77%) | 3/5 = 60% (23–88%) | **3/5 = 60% (23–88%)** | 4/5 = 80% (38–96%) | 4/5 = 80% (38–96%) |
| **Problems wrongly accepted** | 5/5 = 100% (57–100%) | 1/5 = 20% (4–62%) | 2/5 = 40% (12–77%) | 1/5 = 20% (4–62%) | 1/5 = 20% (4–62%) | 1/5 = 20% (4–62%) | 1/5 = 20% (4–62%) | **1/5 = 20% (4–62%)** | 1/5 = 20% (4–62%) | 1/5 = 20% (4–62%) |
| **False redlines (of 3 non-redline)** | 0/3 = 0% (0–56%) | 1/3 = 33% (6–79%) | 2/3 = 67% (21–94%) | 1/3 = 33% (6–79%) | 1/3 = 33% (6–79%) | 1/3 = 33% (6–79%) | 0/3 = 0% (0–56%) | **0/3 = 0% (0–56%)** | 0/3 = 0% (0–56%) | 0/3 = 0% (0–56%) |
| **Decision ECE (cal / raw)** | 0.512 / 0.925 | 0.402 / 0.437 | 0.331 / 0.574 | 0.392 / 0.420 | 0.175 / 0.353 | 0.473 / 0.598 | 0.337 / 0.282 | **0.335 / 0.280** | 0.297 / 0.267 | 0.456 / 0.377 |
| **End-to-end: problem silent (shipped / tuned)** | 1/5 / 0/5 | 2/5 / 0/5 | 1/5 / 1/5 | 2/5 / 1/5 | 2/5 / 1/5 | 1/5 / 1/5 | 1/5 / 0/5 | **1/5 / 0/5** | 1/5 / 1/5 | 1/5 / 1/5 |

**`test` decision confusion matrices (true \ predicted):**

| `base` | accept | redline | escalate | | `std-core_cuad_alea-s2` | accept | redline | escalate | | `small-plain-s0-48k-int8` | accept | redline | escalate |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| accept | 0 | 0 | 0 | | accept | 0 | 0 | 0 | | accept | 0 | 0 | 0 |
| redline | 2 | 0 | 0 | | redline | 1 | 1 | 0 | | redline | 1 | 0 | 1 |
| escalate | 3 | 0 | 0 | | escalate | 0 | 1 | 2 | | escalate | 0 | 0 | 3 |

### 5.2 `heldout_synthetic` (58 held-out templates: 45 single-topic + 13 two-topic, English + Hindi + Hinglish)

Written by the same author as the synthetic training templates, so absolute
scores are optimistic compared to real contracts; report separately.

| Metric | `base` | `std-core-s2` | `std-core_cuad-s2` | `std-core_cuad_alea-s2` | `std-core_cuad_alea-s2-48k-int8` | `std-core_cuad_alea_ledgar-s1` | `small-plain-s0` | `small-plain-s0-48k-int8` | `small-loop-s0@2` | `small-depth-s0@2` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Type accuracy** | 26/45 = 58% (43–71%) | 28/45 = 62% (48–75%) | 33/45 = 73% (59–84%) | 30/45 = 67% (52–79%) | 30/45 = 67% (52–79%) | 41/45 = 91% (79–96%) | 33/45 = 73% (59–84%) | **33/45 = 73% (59–84%)** | 33/45 = 73% (59–84%) | 34/45 = 76% (61–86%) |
| **Type macro F1 (by template)** | 0.61 (0.41–0.74) | 0.78 (0.61–0.88) | 0.75 (0.57–0.87) | 0.77 (0.60–0.88) | 0.77 (0.60–0.88) | 0.91 (0.80–0.98) | 0.77 (0.59–0.88) | **0.77 (0.59–0.88)** | 0.82 (0.63–0.92) | 0.84 (0.67–0.93) |
| **Type ECE (cal / raw)** | 0.259 / 0.186 | 0.116 / 0.359 | 0.134 / 0.217 | 0.223 / 0.326 | 0.220 / 0.323 | 0.086 / 0.096 | 0.146 / 0.222 | **0.147 / 0.207** | 0.141 / 0.234 | 0.164 / 0.181 |
| **Two-topic: both ran (shipped)** | 0/13 (0%) | 0/13 (0%) | 0/13 (0%) | 1/13 (8%) | 2/13 (15%) | 3/13 (23%) | 1/13 (8%) | **1/13 (8%)** | 0/13 (0%) | 2/13 (15%) |
| **Two-topic: flagged (shipped / tuned)** | 12/13 / 13/13 | 4/13 / 12/13 | 1/13 / 9/13 | 0/13 / 12/13 | 0/13 / 13/13 | 1/13 / 10/13 | 1/13 / 10/13 | **1/13 / 8/13** | 5/13 / 11/13 | 2/13 / 11/13 |
| **Decision accuracy** | 29/45 = 64% (50–77%) | 35/45 = 78% (64–87%) | 37/45 = 82% (69–91%) | 31/45 = 69% (54–80%) | 32/45 = 71% (57–82%) | 39/45 = 87% (74–94%) | 31/45 = 69% (54–80%) | **31/45 = 69% (54–80%)** | 34/45 = 76% (61–86%) | 34/45 = 76% (61–86%) |
| **Decision macro F1** | 0.26 | 0.70 | 0.72 | 0.55 | 0.56 | 0.80 | 0.62 | **0.62** | 0.70 | 0.67 |
| **Problems wrongly accepted** | 15/15 = 100% (80–100%) | 1/15 = 7% (1–30%) | 5/15 = 33% (15–58%) | 5/15 = 33% (15–58%) | 5/15 = 33% (15–58%) | 2/15 = 13% (4–38%) | 2/15 = 13% (4–38%) | **2/15 = 13% (4–38%)** | 2/15 = 13% (4–38%) | 2/15 = 13% (4–38%) |
| **False redlines (of 35 non-redline)** | 1/35 = 3% (1–15%) | 6/35 = 17% (8–33%) | 2/35 = 6% (2–19%) | 3/35 = 9% (3–22%) | 3/35 = 9% (3–22%) | 4/35 = 11% (5–26%) | 5/35 = 14% (6–29%) | **5/35 = 14% (6–29%)** | 5/35 = 14% (6–29%) | 6/35 = 17% (8–33%) |
| **Decision ECE (cal / raw)** | 0.130 / 0.296 | 0.153 / 0.180 | 0.129 / 0.188 | 0.188 / 0.273 | 0.085 / 0.239 | 0.096 / 0.123 | 0.116 / 0.157 | **0.143 / 0.176** | 0.146 / 0.195 | 0.075 / 0.161 |
| **End-to-end: problem silent (shipped / tuned)** | 2/15 / 2/15 | 4/15 / 0/15 | 7/15 / 2/15 | 6/15 / 1/15 | 5/15 / 1/15 | 2/15 / 1/15 | 3/15 / 0/15 | **3/15 / 0/15** | 3/15 / 0/15 | 3/15 / 1/15 |

*Note on `base` decision accuracy:* 30/45 rows are `accept`; `base` predicted
`accept` on 44/45 rows (macro F1 `0.26`, accepting `15/15` problem clauses).

**`heldout_synthetic` decision confusion matrices (true \ predicted):**

| `base` | accept | redline | escalate | | `std-core_cuad_alea-s2` | accept | redline | escalate | | `small-plain-s0-48k-int8` | accept | redline | escalate |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| accept | 29 | 1 | 0 | | accept | 25 | 3 | 2 | | accept | 21 | 5 | 4 |
| redline | 10 | 0 | 0 | | redline | 3 | 3 | 4 | | redline | 1 | 6 | 3 |
| escalate | 5 | 0 | 0 | | escalate | 2 | 0 | 3 | | escalate | 1 | 0 | 4 |

**Language breakdown on `heldout_synthetic` (English 25, Hindi 10, Hinglish 10):**

| Model | Clause type (`en` / `hi` / `hi-en`) | Decision (`en` / `hi` / `hi-en`) |
| --- | --- | --- |
| `base` | 13/25 / 7/10 / 6/10 | 16/25 / 7/10 / 6/10 |
| `std-core-s2` | 18/25 / 4/10 / 6/10 | 18/25 / 9/10 / 8/10 |
| `std-core_cuad-s2` | 19/25 / 7/10 / 7/10 | 21/25 / 8/10 / 8/10 |
| `std-core_cuad_alea-s2` | 18/25 / 4/10 / 8/10 | 17/25 / 7/10 / 7/10 |
| `std-core_cuad_alea-s2-48k-int8` | 18/25 / 4/10 / 8/10 | 17/25 / 8/10 / 7/10 |
| `std-core_cuad_alea_ledgar-s1` | 23/25 / 9/10 / 9/10 | 22/25 / 9/10 / 8/10 |
| `small-plain-s0` | 20/25 / 5/10 / 8/10 | 19/25 / 7/10 / 5/10 |
| `small-plain-s0-48k-int8` | 20/25 / 5/10 / 8/10 | 19/25 / 7/10 / 5/10 |

48k vocabulary trimming + 8-bit weight quantisation caused **zero** Hindi or
Hinglish degradation relative to the untrimmed checkpoints, but Hindi clause
typing itself remains weak (`4–5/10`); training had only 19 Hindi clauses.

### 5.3 `external_type_test` (446 US contract clauses: ALEA 172, CUAD 135, LEDGAR 139; clause type only)

Clearly demonstrates the effect of training **with and without CUAD / ALEA / LEDGAR**
(no `data_protection` clauses exist in any of these three sources):

| Model | Overall accuracy (of 446) | Macro F1 (by template) | Paired gain vs `base` | ALEA (172) | CUAD (135) | LEDGAR (139) | ECE (cal / raw) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `base` | 182/446 = 41% (36–45%) | 0.40 (0.31–0.45) | — | 38% | 27% | 57% | 0.091 / 0.294 |
| `std-core-s2` (no CUAD/ALEA) | 252/446 = 57% (52–61%) | 0.54 (0.45–0.60) | +0.16 (+0.02 to +0.30) | 56% | 56% | 57% | 0.169 / 0.356 |
| `std-core_cuad-s2` (+ CUAD) | 376/446 = 84% (81–87%) | 0.85 (0.77–0.90) | +0.43 (+0.32 to +0.56) | 84% | 84% | 85% | 0.051 / 0.109 |
| `std-core_cuad_alea-s2` (+ CUAD + ALEA) | 407/446 = 91% (88–94%) | 0.92 (0.85–0.95) | +0.50 (+0.40 to +0.61) | 96% | 81% | 96% | 0.044 / 0.076 |
| `std-core_cuad_alea-s2-48k-int8` (175 MiB) | 407/446 = 91% (88–94%) | 0.92 (0.85–0.95) | +0.50 (+0.40 to +0.61) | 96% | 81% | 96% | 0.043 / 0.074 |
| `std-core_cuad_alea_ledgar-s1` (+ LEDGAR) | 411/446 = 92% (89–94%) | 0.92 (0.87–0.95) | +0.51 (+0.42 to +0.62) | 92% | 85% | 99% | 0.038 / 0.074 |
| `small-plain-s0` (10L distilled) | 421/446 = 94% (92–96%) | 0.95 (0.90–0.96) | +0.54 (+0.43 to +0.64) | 96% | 90% | 97% | 0.102 / 0.043 |
| **`small-plain-s0-48k-int8` (110 MiB)** | **420/446 = 94% (92–96%)** | **0.94 (0.90–0.96)** | **+0.53 (+0.43 to +0.64)** | **95%** | **90%** | **97%** | **0.097 / 0.046** |
| `small-loop-s0@2` (10L, 2 loops) | 412/446 = 92% (90–94%) | 0.93 (0.87–0.95) | +0.52 (+0.41 to +0.62) | 96% | 85% | 95% | 0.078 / 0.060 |
| `small-depth-s0@2` (10L, DoRy, 2 loops) | 408/446 = 91% (89–94%) | 0.92 (0.87–0.94) | +0.51 (+0.40 to +0.62) | 93% | 86% | 95% | 0.068 / 0.065 |

---

## 6. Export, Serving Parity & Critical Bugs Found

Every exported ONNX directory was verified with the pinned
`laya-rust/tools/export_onnx.py --verify` (36-shape sweep + 40 real prompts),
loaded through `MODEL_DIR` in `clauseguard-runner`, compared against Python
`cgtrain.predict` on `eval/val.jsonl` (43 clause types + 20 rules), and checked
for server vs on-device parity (`training/bench/parity.py`) on the 40-clause
contract:

| Exported `MODEL_DIR` | Size | PyTorch vs ONNX (`export_onnx.py --verify`) | Rust `MODEL_DIR` vs Python (`val.jsonl`, 63 checks) | Server vs on-device parity (`contract40`) |
| --- | ---: | --- | --- | --- |
| `models/multilingual` (`base`) | 1,263 MiB | upstream | — | 0 diffs (263 numbers, max `0.0`) |
| `std-core_cuad_alea-s2` | 1,263 MiB | 40/40 same, max logit `5.7e-5` | 0 mismatches, max prob diff `0.0` | 0 discrete diffs, max numeric `0.0001` |
| `std-core_cuad_alea-s2-48k-int8` | 175 MiB | 40/40 same on 48k base (`4.4e-5`) | 0 mismatches, max prob diff `0.0` | 0 diffs (187 numbers, max `0.0`) |
| `small-plain-s0-48k-int8` | **110 MiB** | 40/40 same on 48k base (`1.5e-5`) | **0 mismatches, max prob diff `0.0`** | **0 diffs (195 numbers, max `0.0`)** |
| `small-loop-s0-k2` (unrolled 2-loop) | 1,015 MiB | 40/40 same, max logit `1.5e-5` | — | 0 diffs (211 numbers, max `0.0`) |

### Two serving bugs caught and fixed by these checks

1. **Silent 48-token truncation in `tokenizer.json`:** Upstream
   `laya/common.py` calls the fast tokenizer with `truncation=True, max_length=48`
   when encoding option descriptions, mutating the underlying Rust tokenizer
   state. When `save_checkpoint` calls `tok.save_pretrained()`, it writes
   `"truncation": {"max_length": 48, ...}` into `tokenizer.json`. Python's
   `AutoTokenizer` ignores this on non-truncating calls, so training and Python
   ONNX verification were unaffected, but `laya-rust`'s `HfTokenizer` honored it
   and silently truncated every rule prompt before the clause text. Fixed in both
   `cgtrain` (stripping `truncation`/`padding` on save and export, with unit
   tests) and `crates/api` (refusing to load any `MODEL_DIR` whose
   `tokenizer.json` has non-null `truncation` or `padding`).
2. **Dynamic int8 activation drift (`MatMulNBits` `accuracy_level=4` vs `1`):**
   With `accuracy_level=4` (dynamic 8-bit activations), batched server inference
   and single-row on-device inference disagreed on 1 decision (`escalate` vs
   `redline`) and 1 risk level (`low` vs `medium`) on the 40-clause contract
   (max numeric diff `0.1174`). Switching `cgtrain.shrink quantise` to default to
   `accuracy_level=1` (float32 activations, int8 weights) kept the exact same
   file size and reduced server/on-device drift to **0.0**.

---

## 7. Benchmark: 40-Clause Synthetic Contract (Before vs After)

Measured on an idle 8-core CPU (`--device cpu --threads 8`, 3 alternating runs
per model) comparing `main@799fd97` (all 8 rules on every clause: 320 calls, 960
rows) against this branch (clause-type step first, then only matched rules).
`contract40.docx` has 23 single-topic covered clauses, 4 two-topic clauses, and
13 uncovered clauses.

| Checkpoint | Disk | Load | Model peak RAM | Before (median, min–max) | After (median, min–max) | After / Before | Calls (before → after) | Rows (before → after) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` (`models/multilingual`) | 1,263 MiB | — | — | `157.11 s` (157.11–157.20) | `27.25 s` (27.11–27.35) | `0.173×` (**5.8× faster**) | 320 → 85 | 960 → 175 |
| `std-core_cuad_alea-s2` | 1,263 MiB | `0.48 s` | `691 MiB` | `157.01 s` (156.86–157.10) | `18.73 s` (18.63–18.83) | `0.119×` (**8.4× faster**) | 320 → 67 | 960 → 121 |
| `std-core_cuad_alea-s2-48k-int8` | 175 MiB | `0.52 s` | `281 MiB` | `196.05 s` (196.03–196.49) | `25.83 s` (25.76–25.83) | `0.132×` (**7.6× faster**) | 320 → 66 | 960 → 118 |
| **`small-plain-s0-48k-int8`** | **110 MiB** | **`0.17 s`** | **`211 MiB`** | `103.53 s` (103.50–103.65) | **`14.39 s`** (14.29–14.54) | `0.139×` (**7.2× faster**; **10.9× vs base before**) | **320 → 68** | **960 → 124** |

- Running all 8 rules on the trained 22-layer model produced 31 redlines and 59
  escalations (many from irrelevant rules fired on the wrong clause type); with
  clause-type routing it produced 27 findings (`16 accept, 6 escalate, 5 redline`;
  `25 covered, 15 not_covered`).
- Weight-only int8 (`accuracy_level=1`) dequantises on the fly on CPU, so the
  22-layer int8 model (`25.83 s`) is slower than 22-layer fp32 (`18.73 s`) while
  using 7.2× less disk and 2.5× less RAM. Cutting the encoder from 22 layers to
  10 (`small-plain-s0-48k-int8`) recovers all of that speed (`14.39 s`) while
  cutting disk **11.5×** and RAM **3.3×**.

---

## 8. Compression Ablations (Preliminary Validation Screening)

Tested on `eval/val.jsonl` (103 answers) before selecting the final shrinking
recipe:

| Method | Disk size | Changed answers (of 103) | Notes |
| --- | ---: | ---: | --- |
| Full fp32 baseline | 1,263 MiB | 0 (ref) | 197M of 322M params are the 256k token table |
| **48k trimmed vocab + int8 weights (`accuracy_level=1`)** | **175 MiB** (22L) / **110 MiB** (10L) | **0–1 on final test** | **Chosen.** Zero Hindi/Hinglish loss; exact server/on-device parity |
| 48k trimmed vocab + int4 weights | 104–118 MiB | 17–19 | Degraded Hindi answers; not used |
| Hashed n-gram embedding table (32k–64k) | ~180 MiB | 38–42 | Far worse than vocabulary trimming before retraining |
| Tensor-train / low-rank factorisation (arXiv 2306.01076) | 639–1,052 MiB | 70–84 | Severe accuracy collapse before retraining; left off |
| Memory-mapped external data (`model.onnx.data`) | 1,263 MiB | 0 | Saves RAM on desktop CPU, not download size for browsers |

---

## 9. Follow-up: Making the Loops Do More Work (ELR Eq. 4 + Trajectory Distillation)

**Result: the loops became active and moved the model closer to its teacher, but
the looped model was worse than the plain five-layer model on labelled validation
rows. This does not change the recommendation of `small-plain-s0-48k-int8`.**

The first looped checkpoints (`small-loop-s0/s1`, `small-depth-s0/s1`) gained
nothing from extra loops. Four likely reasons, none tested on its own:

1. **Loop-collapsing loss:** `--depth-weight 0.5` and a full final-layer
   `hidden_loss` on every loop push the shared block to behave as an identity map.
2. **No per-layer loop conditioning (ELR Eq. 4):** `LoopStep` only modulated the
   entry and exit of the block, and loop 1 was never conditioned on `k`.
3. **No intermediate teacher-layer alignment:** every loop targeted the teacher's
   final layer instead of the layer at depth `i/k`.
4. **Enough unique layers already (`3/6/1` = 10):** they matched the 22-layer
   teacher in one pass, leaving little for loops 2–3 to add.

The follow-up adds per-layer AdaLN with loop-gated rank-32 adapters
(`--per-layer`), teacher-layer trajectory alignment (`--trajectory-weight 1.0`),
`--depth-weight 0`, `--hidden-weight 0.5`, and a five-layer layout (`1/3/1`:
25.1M layer parameters + 1.0M loop adapters).

It also changed how loop counts are drawn in training (`2..K` beside the one-loop
rows, before `1..K`), so rerunning the `small-loop` commands on this version will
not reproduce Section 4.2 exactly.

### 9.1 Five-layer validation comparison (one seed each; test splits NOT re-read)

Validation loss and the counts use labelled rows. `mean_kl` and agreement measure
only how closely a model copies the teacher on 1,036 held-out transfer questions,
and the teacher itself makes mistakes.

| Model | Unique Layers | Effective Depth | Val loss (↓) | Val type (of 225) | Val decision (of 20) | Val review (of 20) | Teacher `mean_kl` (↓) | Teacher type / decision agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`tiny5-plain-s0`** | 5 | 5L | **0.5998** | **208** | **14** | **18** | 0.6780 | 82.2% / 71.0% |
| `tiny5-elr-s0` (`k=1`) | 5 | 5L | 0.7483 | 201 | 13 | 15 | 0.6185 | 84.2% / 75.3% |
| `tiny5-elr-s0` (`k=2`) | 5 | 8L | 0.7460 | 203 | 12 | 15 | 0.5975 | 85.3% / 76.8% |
| `tiny5-elr-s0` (`k=3`) | 5 | 11L | 0.7250 | 200 | 12 | 15 | 0.5762 | 84.9% / 76.1% |
| `tiny5-elr-s0` (`k=4`) | 5 | 14L | 0.7492 | 203 | 13 | 15 | 0.5907 | 84.6% / 76.1% |
| `tiny5-elr-graft-s0` (`k=1` / `k=4`) | 5 | 5L / 14L | 0.7095 / 0.7116 | 208 / 207 | 13 / 11 | 15 / 15 | 0.8421 / 0.8476 | 84.6% / 69.9% and 83.4% / 72.2% |
| `tiny5-depth-s0` (`k=1` / `k=4`) | 5 | 5L / 14L | 0.7742 / 0.7497 | 205 / 204 | 13 / 13 | 15 / 16 | 0.7941 / 0.7442 | 86.9% / 70.7% and 86.9% / 71.4% |
| *Ref: `small-plain-s0`* | *10* | *10L* | *0.6554* | *209* | *13* | *16* | *0.5884* | *87.6% / 74.5%* |
| *Ref: `small-plain-s1`* | *10* | *10L* | *0.6770* | *214* | *16* | *18* | *0.5565* | *84.2% / 75.3%* |

- **What improved:** within `tiny5-elr-s0`, three loops beat one on both
  validation loss (`0.7483 → 0.7250`) and teacher KL (`0.6185 → 0.5762`). A fourth
  loop made both worse. The number of correct answers barely
  moved (clause type `200–203`, decision `12–13`).
- **What did not:** at every loop count, `tiny5-elr-s0` had a worse validation
  loss and fewer correct clause types, decisions and reviews than
  `tiny5-plain-s0`. Its teacher KL at `k=3` is lower than `small-plain-s0` but not
  `small-plain-s1`, so it is within the seed spread of the plain 10-layer model.
- **Not a clean test of looping:** `tiny5-plain-s0` was trained without
  trajectory alignment and with a different `--hidden-weight`. The better teacher
  KL at one loop (`0.6185` against `0.6780`) therefore cannot come from extra
  loops. A plain five-layer run with the same loss, and more seeds, are missing.
- **Adding loops to the trained plain model (`tiny5-elr-graft-s0`):** made
  validation loss worse than its starting point (`0.5998 → 0.7051` at best).
- **DoRy depth distillation (`tiny5-depth-s0`):** deeper loops scored better than
  shallower ones (`0.7742 → 0.7497`), but mostly because the shallow loops got
  worse. Every loop count ended with a higher validation loss than before the
  distillation (`k=4`: `0.7492 → 0.7497`). The run is recorded as
  `improved_on_validation: false`, as on both 10-layer seeds.
- **Worth another look:** `tiny5-plain-s0` had a lower validation loss than either
  plain 10-layer seed with half the layers. It is one seed, and it was not
  exported, benchmarked or scored on the test splits.

### 9.2 Compact ONNX export, parity & 40-clause benchmark (`tiny5-elr-s0-48k-k3-int8`)

| Metric | `tiny5-elr-s0-48k-k3-int8` (5L × 3 loops = 11L, 48k vocab, int8 L1) |
| --- | --- |
| Disk size | **`84.1 MiB`** (`15.0×` smaller than `base`) |
| Total parameters | `77.9 M` (`25.1M` layers + `1.0M` loop adapters + `36.9M` emb + `15.0M` head) |
| Load time / Model peak RAM (8 cores) | `0.33 s` / `197 MiB` |
| PyTorch vs ONNX (`export_onnx.py --verify`) | 36/36 shapes OK; 40/40 same answer, max logit diff `3.34e-5` |
| Server vs on-device parity (`contract40`) | **0 diffs** across 211 numbers, 40 clauses, 32 findings |
| Rust `MODEL_DIR` vs Python (`val.jsonl`, 63 checks) | **0 mismatches**, max probability diff **`0.0`** |
| 40-clause CPU benchmark (8 cores, 3 runs) | `115.23 s` → **`17.66 s`** (`6.5×` faster; `8.9×` vs `base` before; `72` calls, `136` rows) |

It is 26 MiB smaller than `small-plain-s0-48k-int8`, but slower (`17.66 s` against
`14.39 s`) because it runs 11 layers per call instead of 10 and made more calls.

*The test splits were read once, before these runs, so no five-layer model has a
test score.*

---

## 10. Follow-up: Including LEDGAR in the Small Model

**Result: the best way we found to include LEDGAR is `small-mixed-s0-48k-int8`. It
has a lower validation loss than the current small model, but it missed one of the
two conditions set before training it, by one clause. It has no test score, and
LEDGAR's licence is unclear.**

Three recipes, three seeds each, same 10-layer layout and settings:

- `small-plain`: the current recipe, without LEDGAR (seed 2 is new).
- `small-ledgar`: LEDGAR in the training rows, and `std-core_cuad_alea_ledgar-s1`
  (the best LEDGAR seed on validation) as the only teacher.
- `small-mixed`: LEDGAR in the training rows. `std-core_cuad_alea_ledgar-s1`
  teaches clause types only (`--type-teacher`) and `std-core_cuad_alea-s2` teaches
  decision, risk and review. LEDGAR has no decision labels.

All are scored on `core_cuad_alea/val.jsonl`, which has no LEDGAR rows.

| Recipe | Val loss (s0 / s1 / s2) | Mean | Val type (of 225) | Val decision (of 20) | Val risk (of 20) |
| --- | --- | ---: | --- | --- | --- |
| `small-plain` | 0.6554 / 0.6770 / 0.6591 | 0.6638 | 209 / 214 / 213 | 13 / 16 / 14 | 13 / 12 / 15 |
| `small-ledgar` | 0.6288 / 0.5624 / 0.5777 | **0.5896** | 214 / 217 / 216 | 12 / 15 / 14 | 9 / 9 / 9 |
| `small-mixed` | 0.5746 / 0.6087 / 0.6495 | 0.6109 | 215 / 218 / 216 | 16 / 14 / 14 | 15 / 14 / 14 |

Validation has only 16 clauses that should not be redlined, so `bench/redlines.py`
also asks for a decision on 20 clauses of the synthetic 40-clause contract: ten that
read as ordinary and ten that read as a problem. The split is the author's reading,
not a lawyer's. Counts are over three seeds:

| Recipe | Ordinary clauses redlined | Problem clauses accepted | Validation: false redlines | Validation: problems accepted |
| --- | ---: | ---: | ---: | ---: |
| `small-plain` | 1/30 | 6/30 | 9/48 | 4/33 |
| `small-ledgar` | **14/30** | 3/30 | 17/48 | 2/33 |
| `small-mixed` | 2/30 | 9/30 | 9/48 | 4/33 |

- **`small-ledgar` is rejected** despite the lowest loss. On the whole contract,
  `small-ledgar-s1` gave 18 redlines against 5 from `small-plain-s0`. Its teacher
  redlines 5 of the 10 ordinary clauses itself; the other two LEDGAR seeds redline
  none, so this comes from that teacher and not from LEDGAR's labels as such.
- **`small-mixed` was trained to fix this.** The conditions, set before training it,
  were a lower mean validation loss than `small-plain` (met: 0.6109 against 0.6638)
  and no more redlines on ordinary clauses (missed: 2/30 against 1/30). It also
  accepted more of the problem clauses (9/30 against 6/30). These counts are small,
  and single seeds of one recipe differ by as much.
- **Hindi was not measured.** Validation has no Hindi clauses, so nothing here shows
  whether LEDGAR helps Hindi. The LEDGAR teacher's 9/10 in Section 5.2 is ten clauses.
- The contract clauses helped find and fix this problem, so they are no longer an
  independent check.

`small-mixed-s0` has the lowest validation loss of its recipe. As
`small-mixed-s0-48k-int8`:

| Check | Result |
| --- | --- |
| Disk size | 110 MiB |
| PyTorch vs ONNX, before int8 | 40/40 same answer, max logit difference `1.7e-5` |
| Server vs on-device (`contract40`) | 0 differences across 203 numbers, 30 findings |
| Rust vs Python token ids (`contract40`, clause type) | 40/40 identical |
| 40-clause contract, 8 CPU cores, two alternating runs | 15.48 s and 15.61 s, against 15.61 s and 14.80 s for `small-plain-s0-48k-int8` |
| Findings on that contract | 20 accept, 7 escalate, 3 redline |

*The test splits were not read again, so no model in this section has a test score.*
