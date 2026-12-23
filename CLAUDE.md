# CLAUDE.md

Guidance for Claude Code in this repository. Only what matters in every session goes here; details live
in the documents of section 9.

## 1. Project

`coilgen`: learning-based generation of stellarator coilsets for the **CoilStellaration** benchmark
(Proxima Fusion, arXiv:2611.12689, NeurIPS 2026 Evaluations & Datasets).

- **Owner:** Miguel Becerra. Talk to them in Spanish and explain the reasoning: the goal is a professional
  fusion + AI portfolio and learning along the way.
- **Question we answer (D-018):** can a network replace coil optimization? Main line = **Track A**: one
  forward pass, no physics evaluated and no training data embedded in the inference graph.
- **Status:** phases 0-3 closed; Phase 4 done, it closes when Miguel reads its report. Active: **Phase 5**,
  comparison of architectures, starting at stage 0. Plan and open tasks: `docs/ROADMAP.md`.

## 2. Rules

**Scope**
- Leaderboard rank is not a goal. Refinement, retrieval and hybrids are future work.
- Always label results pure or hybrid, and never mix them in one table.
- Phase order and go/no-go gates rule, not dates. Miguel has no weekly-hours commitment.

**Data**
- Physics correctness comes first (D-037): no invented or transformed input enters a training run before its
  physical validity is checked, and Miguel is told about it explicitly.
- Only the official Proxima dataset for now (D-037): no unused ConStellaration boundaries, no blends.
- Train only on rows that pass the four checks (D-039, D-040): target not degenerate, no reference coil
  inside the plasma, no self-crossing plasma section, every reference coil encircles the plasma.
- Phase 5 trains every architecture on `variable_shape`; only the ResMLP control is also trained on
  `fixed_shape` alone (D-038).
- The official `eval` split and the public leaderboard results are for analysis only, never for training or
  tuning. Always cite their origin.

**Training**
- Measure coil geometry independently of the curve's parameter origin: dense sampling or a random offset
  per step. Never train against the evaluator's fixed grid (D-026). A quantity that compares two coils needs
  one offset per coil (D-045).
- The training d_CP is signed, negative inside the plasma (D-027). The unsigned one is only for parity and
  evaluation.
- Phase 5 trains every network with `configs/fase5/loss.yaml` (D-045 to D-048). Margins: 4 % d_CC, 3 % d_CP,
  3 % curvature, 15 % field error.
- Never select a model by MSE.

**Evaluation**
- Decide on `val-full`. `test` never selects a model, and every use is logged in the journal.
- Report strict and S on all targets and on healthy ones (`is_degenerate` in `coilgen.training.data`).
- Report training rows next to validation rows, to separate fit from generalisation.
- Compare with the circle baseline, and use intervals that include seeds: 3 seeds resolve ~3 points of
  strict, not 1-2.
- Official numbers come only from the leaderboard Space.

**Safety and repository**
- Never print a token or send one to a Colab or Kaggle machine: public data and code only.
- Delete only the remote runtimes we created. Never enable billing.
- Never edit `external/` in place. Moving its pin is a deliberate, logged decision.
- Never commit data, checkpoints, ONNX files or paper PDFs.

## 3. The challenge

Given a plasma boundary and requirements, output the coils in **one forward pass**.

- **Input:** boundary Fourier coefficients (`r_cos`, `z_sin`), number of field periods N_FP, coils per half
  period N_C, and four requirements: d_CC/a (min coil-coil distance), d_CP/a (min coil-plasma distance),
  a·κ (max curvature), ε (max |B·n|/|B| on the boundary). `a` is the minor radius.
- **Output:** the N_C unique coils of one half period. Each is a closed 3D Fourier curve of order 7 plus a
  current: 46 numbers. Symmetry gives the rest.
- **Tracks**, scored separately: `fixed_shape` (N_FP = 3, N_C = 5) and `variable_shape` (N_FP 2-5, N_C 4-8).
- **Strata:** tertiles of the reference's mean field error: `tight` (< 0.31 %, hardest), `medium`, `loose`
  (> 1.25 %). The headline view pools all three.
- **Requirements = metrics the reference DESC coilset achieved**, so every instance is feasible.

**Score** (g = achieved, t = target):
- Violation v = max(0, (g − t)/|t|) for κ and ε; max(0, (t − g)/|t|) for the distances.
- s = exp(−v/α), with α = 0.10 for d_CC, d_CP and κ, and 0.25 for ε.
- **S** = geometric mean of the four s. A wrong coil count gives S = 0.
- **strict** = share of instances with every v ≤ 1e-3. The score table ranks by strict, then mean S.

ONNX contract, paper baselines, warm-start results, leaderboard and upstream modules: `docs/BENCHMARK.md`.

## 4. Data

- Hugging Face `proxima-fusion/coilstellaration` (MIT): 266,549 samples on 14,496 boundaries, 177,341 with a
  DESC coilset. Boundaries come from `proxima-fusion/constellaration`. Revisions pinned in `configs/data.yaml`.
- Splits never share a boundary. Our validation split is 5 % of the official train boundaries
  (`configs/splits/val_boundaries_v1.txt`).

| Rows | `variable_shape` | `fixed_shape` (a subset of it) |
|---|---|---|
| Our train | 147,742 | 50,451 |
| **Our train, passing the four checks (use these)** | **125,125** (11,620 boundaries) | **41,464** (4,859) |
| Our validation: all / passing | 8,108 / 6,881 | 2,755 / 2,267 |
| Test (official `eval`, never filtered) | 8,058 | 2,771 |

- Load with `coilgen.data`: `load_results`, `load_boundaries`, `load_coilset_cache`, `benchmark_mask`,
  `assign_own_split`.
- Checks, counts per cell and definitions: `docs/reports/03c_datos_entrenamiento.md`. EDA:
  `docs/reports/01_eda.md`.

## 5. Findings

At most 10, one line each, only those that affect current decisions. When one enters, another moves to its
report.

1. **Generalisation limits the pure recipe:** same checkpoint, healthy targets, strict 66 % on training rows
   vs. 32 % on validation; `tight` 49 vs. 8 % (`03_fase3_informe.md`).
2. **Field error is what fails:** it is violated in 96-97 % of the recipe's failures on healthy targets
   (`02_fase2_informe.md`).
3. **Precision needed:** S ≈ 0.9 tolerates ~1.5 mm RMS of coil error at R = 1 m; strict is lost with
   0.05-0.5 mm, because the reference sits exactly on its four limits (`01_eda.md`, A7).
4. **Degenerate targets inflate strict:** they are 18 % of the fixed test and the recipe solves 99.5 % of them
   (`02_fase2_informe.md`).
5. **The benchmark accepts coils that cut the plasma**, because its d_CP is unsigned: 61 % of the circle
   baseline's strict hits on fixed do (`01b_public_results.md`, B3).
6. **Our reference recipe** (fixed test, 3 seeds): strict 44.4 %, S 0.687; healthy 32.3 %, 0.619. It was
   trained with 50 % unchecked blended boundaries and with degenerate rows: Phase 5 retrains the control
   without them (`02_fase2_informe.md`).
7. **Lower MSE does not mean a better score:** training the MLP longer lowered S (`02_fase2_informe.md`, 4.2).
8. **θ runs the other way round in 35 % of the fixed training boundaries** (same surface, other coefficients).
   Detect it by the signed area of the section, not by the sign of `z_sin[1,0]` (`03c`, section 8).
9. **Shifting a coil's parameter origin** changes the evaluator's κ_max by up to 0.8 %, enough to lose strict
   (`01_eda.md`, A3).
10. **The Phase 2 loss was blind to most d_CC violations:** it saw 11 of 16 as met, because all coils shared
    one offset. Fixed in the Phase 5 loss (`04_fase4_informe.md`, 3.3).

## 6. Commands

```bash
uv sync                                                        # Python 3.12
uv run pytest tests/                                           # ~8 min here; pass a folder to go faster
uv run pytest external/coilstellaration/src/coilstellaration/benchmark/scoring_test.py
uv run ruff check . && uv run ruff format .
uv run python scripts/train.py CONFIG.yaml --debug             # smoke run; without --debug, the real one
uv run python scripts/evaluate.py --checkpoint X.npz --track fixed_shape --set val-full
bash scripts/fase2/run_desc_eval.sh --checkpoint X.npz --track fixed_shape --set dev-300   # official DESC
uv run python scripts/export_onnx.py X.npz X.onnx --verify 300
uv run python scripts/leaderboard_snapshot.py                  # writes docs/reports/leaderboard_snapshots/
```

Tests marked `network` and `desc` are skipped by default (`-m network` runs them). Commands that regenerate a
report are at the end of that report.

## 7. Known traps

- **This PC** (Ryzen 5 3500U, 5.7 GB RAM, no GPU) is for development, tests and small checks. Real training
  goes to Kaggle or Colab.
- **DESC needs ~4 GB:** one process at a time, chunks of ≤ 25 in fresh processes (D-025;
  `run_desc_eval.sh` does it). If output stops without an error: `journalctl -k | grep -i oom`.
- **Upstream `examples/run_benchmark_scoring.py` is broken:** every instance silently scores 0. Use
  `scripts/quickcheck_score.py`.
- **Upstream column `benchmark/variable_shape_track` is not the track:** it also marks 13,433 coilsets
  without metrics. Use `benchmark_mask`.
- **`configs/recipes/` is the Phase 2 recipe:** `fixed_shape`, 50 % blends (`fresh: 0.5`) and degenerate rows.
  Do not launch Phase 5 runs from it unchanged.
- **Never download the `metrics` subset** (213 GB), and do not load `coilsets` whole into RAM.
- **Colab cuts calls at ~300 s** and loses the runtime if the PC sleeps. Read `docs/COLAB.md` before using it.
- `gh`, Docker and `regcoil` are not installed, and `sudo` asks for a password.

## 8. Conventions

- **Languages:** code, comments, commits, README and this file in English; ROADMAP, journal and reports in
  Spanish (D-001).
- **Session start:** read ROADMAP section 10 and the last journal entries, not the whole files.
- **Commits:** Conventional Commits, explicit paths in `git add`, and every commit gets a journal entry.
  Miguel is always the author; Claude only as `Co-Authored-By` (D-012).
- **Decisions** are numbered `D-NNN` in the journal. Log a new one there first, then cite its number.
- **Code:** ours goes in `src/coilgen/`; `uv` only, no pip; Ruff with 100-character lines. Training is
  config-driven (`configs/`), so it runs unchanged on any machine.
- **Subagents (D-034):** no Fable. Opus for research, design and hard code; Sonnet for routine code and docs;
  Haiku for bulk tasks.
- **Keeping this file short:** a rule says what to do, a finding what we learned, a trap which tool fails.
  Each fact goes in one place; status goes to the ROADMAP and history to the journal.

## 9. Where to look

| You need | Read |
|---|---|
| Plan, open tasks, active phase | `docs/ROADMAP.md` |
| What was done, when and why | `docs/BITACORA.md` |
| ONNX contract, baselines, warm start, leaderboard, upstream modules | `docs/BENCHMARK.md` |
| This PC, Kaggle, university cluster | `docs/COMPUTE.md` |
| Colab | `docs/COLAB.md` |
| Training data: checks and counts | `docs/reports/03c_datos_entrenamiento.md` |
| Phase 5 protocol, stages and criteria | `docs/reports/03_literature_review.md`, section 5 |
| Candidate architectures (variable number of coils) | `docs/reports/03b_catalogo_arquitecturas_v2.md` |
| LÁMINA: our FNO + specialised modules design (D-043), arguments and pilot | `docs/reports/03d_arquitectura_lamina.md` |
| Loss of Phase 5: meshes, margins, collapse guard, speed | `docs/reports/04_fase4_informe.md` |
| Recipe and baseline results | `docs/reports/02_fase2_informe.md` |
| Physics and maths of our metrics | `docs/reports/02b_coilgen_physics.pdf` |
| Diagnostics E1-E7 | `docs/reports/03_fase3_informe.md` |
| Public submissions, pure vs. hybrid | `docs/reports/01b_public_results.md` |
| Paper notes and bibliography | `docs/literature/` |

| Code | What it holds |
|---|---|
| `src/coilgen/data` | pinned revisions, loaders, tracks, own split |
| `src/coilgen/physics` | the four metrics in JAX, in parity with DESC |
| `src/coilgen/training`, `models` | losses, recipes, networks; `models/catalog_variable.py` = Phase 5 skeletons, `models/lamina.py` = LÁMINA |
| `src/coilgen/eval`, `export` | evaluation sets `dev-300`, `val-full`, `test`; ONNX |
| `src/coilgen/analysis` | score, diagnostics, mesh convergence, public results, ONNX inspection |
| `scripts/` | entry points; `fase1/`-`fase5/` regenerate each report's numbers; `colab/`, `kaggle/` |
| `external/coilstellaration` | upstream, pinned git submodule |
