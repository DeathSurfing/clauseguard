# Training and evaluation

Scripts that build the training data, train a contract-specific Laya checkpoint,
and measure it against the untuned base model. The runner in `crates/api` does
not depend on anything here.

Nothing in this directory shows that a checkpoint is ready for real contracts.
The evaluation clauses are synthetic.

## Rules

- Never commit weights, ONNX files, downloaded dataset text or real contract
  text. Datasets are downloaded at pinned revisions when the data is built.
- Prompts and questions come from `playbooks/indic_legal.yaml`, the same file the
  runner reads. A test fails if the two sides produce different text.
- Tune and calibrate on the training and validation splits only. Run the test
  split once, at the end.

## Data, training and evaluation

```bash
cd training
pip install -r requirements-data.txt -r requirements-train.txt -r requirements-shrink.txt

# 1. Build all splits and arms reproducibly (downloads pinned datasets)
python -m cgtrain.data

# 2. Train standard Laya on an arm (4 epochs, encoder LR 2.5e-5, head LR 1e-4)
python -m cgtrain.train --arm core_cuad_alea --name std-core_cuad_alea-s2 --seed 2

# 3. Distill a compact 10-layer model (add --loops 3 for looped, then cgtrain.depth)
python -m cgtrain.looped --teacher std-core_cuad_alea-s2 --arm core_cuad_alea \
  --loops 1 --name small-plain-s0 --seed 0

# Optional: include LEDGAR (REPORT.md section 10; its licence is unclear)
python -m cgtrain.looped --teacher std-core_cuad_alea-s2 \
  --type-teacher std-core_cuad_alea_ledgar-s1 --arm core_cuad_alea_ledgar \
  --loops 1 --name small-mixed-s0 --seed 0
python bench/redlines.py small-plain-s0 small-mixed-s0  # redlines on ordinary clauses

# Optional: the five-layer experiments in REPORT.md section 9 (not recommended for use)
python -m cgtrain.looped --teacher std-core_cuad_alea-s2 --arm core_cuad_alea \
  --layout 1/3/1 --loops 1 --epochs 4 --depth-weight 0 --name tiny5-plain-s0 --seed 0
python -m cgtrain.looped --teacher std-core_cuad_alea-s2 --arm core_cuad_alea \
  --layout 1/3/1 --loops 4 --epochs 4 --depth-weight 0 --hidden-weight 0.5 --loop-start 0.5 \
  --per-layer --trajectory-weight 1.0 --name tiny5-elr-s0 --seed 0

# 4. Trim vocabulary to 48k, export with --verify, and int8-quantise (float activations)
python -m cgtrain.shrink vocab small-plain-s0 build/shrink/small-plain-s0-48k
python -m cgtrain.export build/shrink/small-plain-s0-48k
python -m cgtrain.shrink quantise build/onnx/small-plain-s0-48k \
  build/onnx/small-plain-s0-48k-int8 --bits 8 --accuracy-level 1

# 5. Evaluate on validation (add --final once, at the end, for test splits)
python -m cgtrain.evaluate --models base std-core_cuad_alea-s2 build/onnx/small-plain-s0-48k-int8
```

See [`DATA.md`](DATA.md) for dataset details and [`REPORT.md`](REPORT.md) for the
full evaluation report.

## Benchmark: one contract, before and after

`bench/contract40.py` writes one synthetic 40-clause services contract, the same
bytes every time: 23 clauses on a single covered topic (all eight appear), 4 on
two topics, and 13 the playbook has no rule for. All the text was written for
this repository. Build it on its own to look at it:

```bash
python training/bench/contract40.py contract40.docx
```

`bench/benchmark.py` times that contract on two runner builds through the job
API, and counts model calls and model rows. A rule call is three rows (decision,
risk, review) and a clause-type call is one. The runs alternate between the two
builds. It needs only Python 3.11 or later.

Build the version from before the clause-type step in its own directory:

```bash
git worktree add --detach ../clauseguard-before 799fd97
(cd ../clauseguard-before && cargo build --release -p clauseguard-runner)
cargo build --release -p clauseguard-runner

python training/bench/benchmark.py --model-dir models/multilingual \
  --before ../clauseguard-before/target/release/clauseguard-runner \
  --before-playbook ../clauseguard-before/playbooks/indic_legal.yaml \
  --after target/release/clauseguard-runner --runs 5 --out benchmark.json
```

On Windows, add `.exe` to the binary names. Close other heavy programs first.
`--device cuda` and `--threads N` are passed to the runner.

The number of calls after the change depends on the checkpoint, because its
answers decide which rules run. Compare checkpoints with that in mind: fewer
calls can also mean that clauses were wrongly typed as `other`.

Measured on an idle 8-core CPU (3 alternating runs):

| Checkpoint | Before (320 calls / 960 rows) | After | Calls / rows |
| --- | ---: | ---: | ---: |
| `base` (`models/multilingual`) | `157.11 s` | `27.25 s` (`5.8×`) | `85` / `175` |
| `std-core_cuad_alea-s2` (1,263 MiB) | `157.01 s` | `18.73 s` (`8.4×`) | `67` / `121` |
| `std-core_cuad_alea-s2-48k-int8` (175 MiB) | `196.05 s` | `25.83 s` (`7.6×`) | `66` / `118` |
| `small-plain-s0-48k-int8` (110 MiB) | `103.53 s` | `14.39 s` (`7.2×`) | `68` / `124` |

## Parity: server and on-device paths

`bench/parity.py` sends the same contract through `/v1/analyze` and through the
three `/v1/analyze/local/` endpoints, with Python ONNX Runtime doing the browser
worker's job. It compares the two reviews apart from random ids and the model
label. It needs `numpy` and `onnxruntime`.

```bash
python training/bench/parity.py --runner target/release/clauseguard-runner \
  --model-dir models/multilingual
```

It exits with 1 if a decision, risk, review flag, clause type, status or text
differs, or if a number differs by more than `--tolerance` (0.001). Production
sends browsers a smaller fp16 file; use `--browser-model` to compare that file
with the full model on the server. Those are two different sets of weights, so
small numeric differences are expected there.

It does not cover WebGPU itself, which has its own rounding.

All checked exports passed with 0 discrete differences: `base` (0 numeric diff),
`std-core_cuad_alea-s2` (max numeric diff `0.0001`), `std-core_cuad_alea-s2-48k-int8`
(`accuracy_level=1`, 0 diff), `small-plain-s0-48k-int8` (`accuracy_level=1`, 0 diff),
and unrolled 2-loop `small-loop-s0-k2` (0 diff). See [`REPORT.md`](REPORT.md).
