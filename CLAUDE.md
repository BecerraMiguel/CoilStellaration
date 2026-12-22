# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`coilgen`: learning-based generation of stellarator coilsets for the **CoilStellaration** benchmark
(Proxima Fusion; paper arXiv:2611.12689, NeurIPS 2026 Evaluations & Datasets; released 2026-11-11).
Owner: Miguel Becerra (Spanish-speaking; goal: professional fusion+AI portfolio, learn along the way).
Phases 0-3 are done (data, EDA, JAX metrics, evaluation harness, baselines, pure recipe; literature,
diagnostics, architecture catalogue, training-data audit; M3 closed 2026-12-22). Active: Phase 5
(comparison of architectures on `variable_shape`), starting with stage 0.
Status and plan live in `docs/ROADMAP.md`; the running journal in `docs/BITACORA.md` (both Spanish).

**Strategy since 2026-12-01 (D-018):** the leaderboard is saturated by hybrids (in-graph optimizers reach
~100% strict), so rank is NOT a goal. Main line = **Track A**: a pure single-forward-pass model with
physical grounding (answers the paper's question: can a network replace the optimization?). Refinement/
retrieval/hybrids are future work. Phase 1 (EDA) also studies the 71+ public leaderboard results
(per-instance scores, violations, predicted coilsets in `proxima-fusion/coilstellaration-bench-results`):
use them ONLY for analysis, never as training data (they are eval-split instances: leakage) and always
cite their origin. No weekly-hours commitment from Miguel: work as time allows; phase order and gates rule.

## What CoilStellaration is

Second step after ConStellaration (NeurIPS 2025: ~158k quasi-isodynamic (QI) plasma boundaries +
equilibria, no coils). Stellarator design = stage 1 (plasma boundary / MHD equilibrium, via
VMEC++/DESC) + stage 2 (coils reproducing the field: boundary must be a flux surface, B.n ~ 0).
Coils <- field is nonlinear and non-unique. Vision: generative models for each component, then
joint optimization.

Coils are **filamentary**: each a closed 3D Fourier curve (x,y,z)(t) up to order 7 plus a current
(46 DOF/coil). Only the unique coils of one half period are stored (field-period + stellarator
symmetry). Constraints (normalized by minor radius a): min coil-plasma distance d_CP/a, min
coil-coil distance d_CC/a, max curvature a*kappa_max; physics metric: normalized field error
eps = |B.n|/|B| on the boundary (<~1% good).

### Dataset (HF `proxima-fusion/coilstellaration`, MIT)
- Pipeline: filtered ConStellaration QI boundaries -> sampled requirements (N_C in [4,8],
  d_CP/a in [0.5,1.0], d_CC/a in [0.1,0.7] (data; paper says 0.3-0.7), a*kappa in [1.5,5.0]) -> REGCOIL
  warm start (~0.1 CPUh) -> DESC augmented-Lagrangian optimization (~1.3 CPUh) -> normalize R=1 m,
  currents rescaled to B0=1 T -> metrics.
- Scale: 14,496 boundaries; 266,549 samples; 177,341 DESC coilsets (66.5%); 138,711 after quality
  filter. Multiple coilsets per boundary under different requirements (~12 DESC / boundary).
  13,433 DESC coilsets have NO DESC metrics -> no stratum, not in the benchmark (why
  `benchmark/variable_shape_track` counts 168,576/8,765 rows but the track is 155,850/8,058); they
  fill the "empty" cells (3,7) and (5,8); (3,8) has no DESC coilset at all.
- Benchmark targets = metrics the reference ACHIEVED, not the sampled `reqs/*` (DESC meets the
  sampled d_CC/d_CP/kappa only 35/55/14 % of the time). The `loose` stratum is full of degenerate
  targets (eval fixed loose: 48 % have eps_max >= 0.5). Details: `docs/reports/01_eda.md`.
- Split disjoint by boundary hash 95/5: 253,250 train / 13,299 eval. N_FP in {2,3,4,5}, NFP=3
  oversampled; retention drops with N_FP; combos (NFP,NC) = (3,7),(3,8),(5,8) empty.
- Subsets: `results` (default, 266,549 rows, 0.3 GB, start here), `coilsets` (2.3 GB),
  `requirements` (0.08 GB), `metrics` (213 GB, NEVER download wholesale). Boundaries join from
  `proxima-fusion/constellaration` via `constellaration_boundary_id`.

## The challenge (most important section)

**Task**: given boundary b + requirements r = (d_CC_min, d_CP_min, kappa_max, eps_max) + N_C
(+ N_FP), output coilset c = f(b, r) in ONE forward pass (amortize the optimization). Targets are the
metrics the reference DESC coilset achieved, so every instance is feasible by construction.

**Tracks**: `fixed_shape` (NFP=3, 5 coils/half-period; 53,206 train / 2,771 eval) and
`variable_shape` (NFP 2-5, 4-8 coils; 155,850 train / 8,058 eval). Scored independently.

**Strata**: tertiles of reference mean field error (`desc_metrics/normalized_field_error/mean`):
`tight` (<0.31%, hardest), `medium`, `loose` (>1.25%, easiest). Headline view is `All` (pooled).

**Scoring** (`benchmark/scoring.py`, `ScoringSettings`):
- violation v_i = max(0, (g_i - t_i)/max(|t_i|,1e-6)) for upper-bound metrics (curvature, field
  error); (t_i - g_i)/... for lower-bound (distances). g = achieved, t = target.
- soft score s_i = exp(-v_i/alpha_i); alpha = 0.10 (d_CC, d_CP, curvature), 0.25 (field error).
- instance score S = geometric mean of the 4 s_i (one failure kills it). Wrong coil count -> S=0;
  non-finite metric -> v=inf.
- aggregates: `mean` (paper headline), `median`, `p10`, `feasibility_rate_0p9` (S>=0.9), and
  `strict_feasibility` (all v_i <= 1e-3).
- **Ranking**: the score-only table ranks by strict_feasibility THEN mean (the paper ranks by
  mean). Since upstream `c60811b` (2026-11-16, newer than our pin) the leaderboard FRONT PAGE ranks
  by **Pareto front of score (strict by default, or mean) vs. cost (mean inference time per
  instance, or parameter count)**; the score-only table moved to a "Score ranking" tab. Slow
  in-graph optimizers no longer top the front page automatically. Achieved metrics
  are recomputed by DESC on the instance's own DESC equilibrium (`EvalData.desc_equilibrium`).

**ONNX submission contract** (public HF model repo, `model.onnx` <= 50 MiB):
- inputs: `boundary_r_cos`, `boundary_z_sin` float32 [n_pol,n_tor] (+`boundary_r_sin`,
  `boundary_z_cos` if non-symmetric); `requirement_metrics` float32 [4] in `RequirementMetrics`
  field order; `n_field_periods`, `n_coils_per_half_period` int64 scalars. Unscaled.
- outputs: `coil_x_n`, `coil_y_n`, `coil_z_n` [n_coils, 2N+1] in DESC `FourierXYZCoil` layout
  [sin N..sin 1, const, cos 1..cos N]; `currents` [n_coils]. n_coils must equal
  `n_coils_per_half_period`. Use dynamic axes.
- metadata_props `supported_tracks` = `fixed_shape` or `fixed_shape,variable_shape`.
- Leaderboard Space: `proxima-fusion/coilstellaration-bench` (+ evaluator Space, requests/results
  datasets). Source in `external/coilstellaration/leaderboard/`. ONNX export tooling:
  `leaderboard/scripts/export_coilstellaration_onnx.py` (needs onnx<1.23 + jax2onnx).

**Baselines** (paper): MLP family with bidirectional exponential spectral scaling
(coeff / 1.2^-q), d_h=512, L=4, AdamW, ~0.5 h on 32 CPUs, trained with supervised MSE on reference
coil coefficients (NO physics loss). Mean S / strict feasibility:
- fixed: EnsembleResMLP 0.133/4.4%; EnsembleMLP 0.111/2.7%; ResMLP 0.076/3.8%; MLP 0.067/2.6%.
- variable: EnsemblePerCoilMLP 0.137/3.1%; EnsembleMaskedMLP 0.128/2.9%; PerCoil 0.082/2.5%;
  Masked 0.081/2.2%.
- Tight stratum: 0% strict for all; medium <0.3%.

**Dominant failure mode: field error** (median violation 2.1-2.9, s_eps ~1e-5..1e-4). Ensembles
nail coil-plasma distance and curvature; coil-coil spacing often violated. Supervised coefficient
regression does not control B.n; physics-aware loss / refinement is the obvious gap.

**Warm-start result** (1,289 tight instances, 308 boundaries): learned start beats REGCOIL start for
up to 300 DESC iterations (100 learned its > 200 REGCOIL its; strict 22% at 200 vs REGCOIL 18% at
500); at 500 its REGCOIL mean 0.83 vs 0.76 but strict 18 vs 27%; at 1000 no gap (26 vs 25%).
Complementary weaknesses: REGCOIL coils well separated but too close to plasma; learned coils clear
plasma but too close to each other.

**Limitations** of the benchmark: filamentary coils (no finite build, forces, torsion, HTS strain,
ports, length bound); vacuum field on a fixed target boundary (not free-boundary); QI only; strata
defined only by field error.

### Live leaderboard findings (2026-11-11/12, our analysis)
- Proxima's best baseline on the live board: fixed mean ~0.177, strict ~5.1% (per_coil_ensemble).
- `phanerozoic/coilstellaration-circle-baseline`: planar circles of radius 0.3*R0, NO learning:
  fixed mean 0.117, strict 6.6% (beats every Proxima baseline on strict!); variable mean 0.089,
  strict 5.2%. The loose stratum contains trivially satisfiable instances and strict-first ranking
  rewards it. Always report any model against this circle baseline.
- `phanerozoic/coilstellaration-coil-optimizer`: single ONNX graph = (1) retrieval of nearest
  training coilsets (53k fixed_shape coilsets, fp16), (2) Proxima per-coil ensemble as seed,
  (3) Levenberg-Marquardt written with ONNX Loop ops, analytic Jacobians, ~150 steps, ~1.5-2.7 s per
  instance on one CPU. fixed mean 0.961, strict 78.8% (tight 65%).
- **Rules ambiguity**: "single forward pass" is only enforced via the ONNX contract, so an
  in-graph optimizer is allowed today; rules are likely to be clarified. A hybrid learned +
  in-graph refinement is clearly powerful; keep pure-learned and hybrid results separate and
  disclose which is which.

### Leaderboard on 2026-11-26 (snapshot: `docs/reports/leaderboard_snapshots/2026-11-26.md`)
The board moved fast; the 2026-11-12 numbers above are history. Regenerate with
`uv run python scripts/leaderboard_snapshot.py` (reads `proxima-fusion/coilstellaration-bench-results`).
- fixed_shape: top strict **1.000** / mean 1.000 (`wolfoftizirane/...-resmlp-lm-repair-fixed`,
  1.6 M params, ~1.6 s/instance: learned net + in-graph LM). Several entries >0.95 strict.
- variable_shape: top strict 0.947 / mean 0.971 (`wolfoftizirane/...-screened-projection`, ~0.46 s).
- **Fast entries (~0-1 ms, likely no in-graph optimizer)**: `phanerozoic/coilstellaration-direct`
  fixed strict 0.44-0.49 / mean 0.68-0.74; `petro-popov/...-direct-phys-resmlp` 0.22 / 0.38. The
  old ROADMAP L3 targets (S>=0.30, strict>=10%) were already beaten by others; resolved by the G6 review (D-018, ROADMAP v1.4).
- Results do not record pure vs. hybrid; Proxima's paper baselines ARE in the results dataset (24
  submissions of `proxima-fusion/coilstellaration-models@6bafa33`). Per-instance study of all 71
  submissions with an approach classification (model cards + ONNX inspection):
  `docs/reports/01b_public_results.md`. Pure single-pass models fail on the same instances (best
  pure 0.487 strict fixed; union of all pure models also 0.487).

## Repository layout

- `src/coilgen/` our package. `coilgen.data`: pinned revisions (`configs/data.yaml`), column-wise
  loaders (`load_results`, `load_boundaries`, memory-mapped coilset caches `load_coilset_cache`),
  exact tracks/strata (`benchmark_mask`), own validation split (`assign_own_split`; versioned ids in
  `configs/splits/val_boundaries_v1.txt`). `coilgen.analysis`: vectorised score (parity-tested with
  upstream), NumPy Fourier-coil geometry, public leaderboard results, ONNX inspection, resumable DESC
  runner (`desc_runner`). Own code goes here, not in upstream.
- Phase 2 packages: `coilgen.physics` (the 4 metrics in JAX, parity with DESC; maths and code explained in
  `docs/reports/02b_coilgen_physics.pdf`), `coilgen.eval`
  (harness: sets `dev-300`, `val-full`, `test`; backends `physics`/`desc`; boundary bootstrap),
  `coilgen.models` + `coilgen.training` (paper baselines, physics-informed recipe), `coilgen.export`
  (ONNX). `scripts/fase2/results.py` writes every number and figure of `docs/reports/02_fase2_informe.md`.
- `docs/literature/`: Phase 3 notes (58 papers in 8 blocks plus L9, `_sintesis.md` per block, verified
  `references.bib`). `docs/reports/03_literature_review.md` holds the decision matrix and the Phase 5
  protocol (comparison of architectures, D-036); `03_fase3_informe.pdf` is the version for Miguel.
  `docs/reports/03b_catalogo_arquitecturas.pdf`: 17 candidate networks with diagrams (v1, fixed_shape;
  skeletons in `coilgen.models.catalog`). **v2 for a variable number of coils, the one Phase 5 follows:**
  `03b_catalogo_arquitecturas_v2.pdf`, skeletons in `coilgen.models.catalog_variable` (94 inputs, 8 slots
  x 46 outputs with a mask). Training data reference: `03c_datos_entrenamiento.md`.
- `scripts/fase3/`: citation checker and diagnostics E1-E7 (`coilgen.analysis.diagnostics`).
- `scripts/fase1/`: Phase 1 analysis scripts (every report number/figure); `configs/fase1/`:
  approach classification of public submissions. Reports in `docs/reports/` (figures in
  `docs/reports/figures/fase1/`, numbers in its `numbers_*.json`).
- `external/coilstellaration/` upstream as a pinned git submodule (see `.gitmodules`), installed as
  an editable path dependency via `[tool.uv.sources]`. Never edit it in place; bump the pin
  deliberately and log it. Clone with `--recurse-submodules`.
- `tests/`, `scripts/`, `configs/`, `notebooks/`, `docs/` (`ROADMAP.md`, `BITACORA.md`, `papers/`).
- `data/` local-only (only `data/README.md` is tracked). `outputs/` and HF cache are gitignored.
  Upstream examples write to `~/tmp/outputs/coilstellaration/` (`paths.OUTPUTS_PATH`).

## Commands

```bash
uv sync                                   # Python 3.12; first sync is heavy (JAX, DESC, vmecpp)
uv run pytest tests/                      # our tests
uv run pytest tests/test_smoke.py::test_imports        # single test
uv run pytest external/coilstellaration/src/coilstellaration/benchmark/scoring_test.py   # cheap upstream test
uv run ruff check . && uv run ruff format .            # line length 100
uv run pre-commit run --all-files
JAX_PLATFORMS=cpu WANDB_MODE=offline uv run python external/coilstellaration/examples/run_model_training.py
uv run python scripts/check_env.py --n 1              # reference coilset reproduces its targets (S=1)
uv run python scripts/quickcheck_score.py --n 4       # score the bundled MLP checkpoint, in-process
```
Phase 1 data/analysis:
```bash
uv run python scripts/fase1/build_caches.py --regcoil   # data/ caches (boundaries, decoded coilsets)
uv run python scripts/fase1/eda_dataset.py              # block A (no DESC)
uv run python scripts/fase1/public_results.py           # block B (leaderboard results, ~3 GB 1st run)
bash scripts/fase1/run_desc_chunks.sh 25               # DESC experiments on own val split, chunks
                                                        # of 25 in fresh processes (D-025, ~1.5-2 h)
uv run python scripts/fase1/desc_summary.py && uv run python scripts/fase1/build_report_pdf.py
uv run pytest -m network tests/                         # paper counts (needs the HF data)
```
Phase 3 (needs the local Phase 2 checkpoints in `outputs/`):
```bash
python3 scripts/fase3/check_references.py                  # arXiv/Crossref check of every .bib
uv run python scripts/fase3/diagnostics.py e6 summary      # e1a e1b e2 e3 e4 e5 e6 e7; hours on CPU
uv run python scripts/fase3/architecture_diagrams.py       # catalogue: sizes and diagrams (JAX on CPU)
uv run python scripts/fase3/official_data_audit.py --n 200 # physics of the official training data
JAX_PLATFORMS=cpu uv run python scripts/fase3/count_training_data.py fixed_shape variable_shape  # D-039/D-040 counts
```
Phase 2 training/evaluation (`make test`, `make reproduce-baseline`, `make report`):
```bash
uv run python scripts/train.py configs/baselines/res_mlp_fixed.yaml          # --debug = smoke run
uv run python scripts/evaluate.py --checkpoint X.npz --track fixed_shape --set val-full
bash scripts/fase2/run_desc_eval.sh --checkpoint X.npz --track fixed_shape --set dev-300  # DESC
uv run python scripts/export_onnx.py X.npz X.onnx --verify 300
cd docs/reports && tectonic 02b_coilgen_physics.tex   # LaTeX reports; Tectonic is in ~/.local/bin (PC Ryzen only)
```
Evaluation rules: always report strict/S on ALL and on HEALTHY targets (`is_degenerate` in
`coilgen.training.data`; 18 % of fixed test targets are degenerate and nearly free for a physics-trained
model). Decide on `val-full`; every use of `test` is logged in BITACORA and never selects a model. Compare
with seed-aware intervals: 3 seeds resolve ~3 points of strict, not 1-2. Never select by MSE (longer MSE
training lowered the MLP's S). Reference numbers (test, fixed, 3 seeds): faithful `direct` recipe strict 44.0 % / S 0.670
(healthy 31.7 % / 0.598); with D-026/D-027 44.4 % / 0.687 (healthy 32.3 % / 0.619); ResMLP 3.7 % / 0.075.
Tests marked `network`/`desc` are skipped by default (`addopts` in `pyproject.toml`).
**Data rules (Miguel, 2026-12-19, D-037): physics correctness comes first.** No invented or transformed
input enters a training run before its physical validity is checked, and only the official Proxima
dataset is used for now (no unused ConStellaration boundaries, no blends). The Phase 2 recipe numbers
above were obtained WITH 50 % blended boundaries, never checked: the Phase 5 control retrains without.
Full count of the official training rows (`scripts/fase3/count_training_data.py`,
`numbers_training_data.json`): fixed train 50,451 rows, 8,520 degenerate, 7,977 with reference coils inside
the plasma (7,878 of them degenerate, 99 healthy), 38 boundaries / 173 rows with a self-crossing tip (97 cuts);
dropping all three leaves 41,825 rows / 4,900 boundaries. Variable train: 147,742 rows, 21,050 degenerate,
19,553 inside (233 healthy), 490 tip rows (70 boundaries); 126,434 pass. A 4th check (independent review,
2026-12-22): 1,257 of those variable rows (345 fixed) have a coil that does not encircle the plasma
(winding 0 about an inner curve: saddle-like loop, short or a long detour; their field error is ~3x the
rest), plus 52 (16) rows of 8 boundaries that cannot be checked. Targets reproduce to 4e-5. **D-039 +
D-040: train only on the rows that pass all four checks: variable 125,125 rows / 11,620 boundaries, fixed
41,464 / 4,859; validation 6,881 / 2,267.** **D-038: Phase 5 trains every architecture on `variable_shape`**
(fixed_shape rows are a subset of it); only the ResMLP control is also trained on fixed_shape alone.
Data reference: `docs/reports/03c_datos_entrenamiento.md`.
**What limits the pure recipe (Phase 3):** generalisation. Same checkpoint, healthy targets: strict 66 %
on training rows vs. 32 % on validation (tight 49 vs. 8 %). Always report both, plus fresh boundaries.
The recipe has no weight decay (the original's AdamW uses 0). 35 % of the fixed training boundaries run
theta the other way round (signed area > 0, in fixed shape the same as `z_sin[1,0] > 0`; same surface under
`r_cos[m,n] -> r_cos[m,-n]`, `z_sin[m,n] -> -z_sin[m,-n]` for m >= 1): unifying it was approved by Miguel
(2026-12-20) for Phase 5 stage 0, not implemented yet; in variable_shape decide by the signed area
(the `z_sin[1,0]` sign disagrees on 118 boundaries). 24 % of the old blends had self-crossing sections.
75,514 N_FP = 3 ConStellaration boundaries have no coils and are unused; no rule allows or forbids
training on them (parked, D-037).
The evaluator samples each coil at 401 fixed points of t (`LinearGrid(N=200)` = 2N+1 nodes; surface 161x161): shifting a curve's parameter origin
changes kappa_max/d_CC by up to ~0.8 % (not a scoring-invariant gauge; D-021). D-026: TRAINING
losses measure geometry origin-independently (dense sampling or a random t-offset per step: the
sampled max kappa <= true max and sampled min distance >= true min, so meeting targets on the true
curve passes any grid); the evaluator's fixed 401-point grid is only for parity/eval; the
gap (<~0.8 %) is covered by the ~2 % margin. Never train against the fixed grid (Goodhart).
D-027: the evaluator's d_CP is UNSIGNED and grid-sampled, so coils crossing the plasma can pass
(61 % of the circle baseline's strict fixed hits cut the plasma section). Our training d_CP must
be SIGNED (negative inside the plasma); keep the unsigned version only for parity/eval.
Precision target (Phase 1, DESC on our val split): S ~0.9 tolerates ~1.5 mm RMS coil error at R=1 m,
but strict feasibility is lost with 0.05-0.5 mm (the reference sits exactly on all 4 constraint
boundaries), so a model must aim inside the feasible set with ~2 % margin per metric.
Upstream `examples/run_benchmark_scoring.py` is BROKEN at our pin (and on upstream main as of
2026-11-26): its per-instance worker imports `coilstellaration.examples`, which is not in the
package, so every instance silently scores 0. Use `scripts/quickcheck_score.py` instead.
`regcoil` (Fortran binary) is only needed to GENERATE data (`run_regcoil.py`); it is not built here.
Upstream's own `pytest` config (`testpaths=["src","leaderboard/tests"]`) does not apply from this
root; pass paths explicitly.

## Upstream key modules (`external/coilstellaration/src/coilstellaration/`)

- `data_utils.py`: `load_benchmark_dataset(track, stratum, split, n)` (n=0 = all) returns `EvalData`
  rows; `load_ml_baseline_dataframe(track, split)` for training rows; `metrics_to_requirement_metrics`.
- `types.py`: `Coilset` (unique pre-symmetry coils, DESC `FourierXYZCoil`), `RequirementMetrics`,
  `EvalData`. `coilset_utils.coilstellaration_to_desc` converts to a DESC coilset.
- `metrics_utils_v2.evaluate_coilset_metrics(eq, coilset)`: the costly DESC evaluation used by scoring;
  `desc_utils.desc_equilibrium_to_desc_object` rebuilds the equilibrium.
- `benchmark/{scoring,scoring_types}.py`: exact scoring (`score_eval_data`, `score_benchmark`).
- `machine_learning/{model_definition,train}.py`: JAX/Flax NNX models; `TrainConfig.model_kind` in
  mlp, res_mlp, mlp_ensemble, res_mlp_ensemble (fixed) and per_coil, masked, per_coil_ensemble,
  masked_ensemble (variable); `predict_coilsets`, checkpoints via `read_checkpoint_from_id`.
  Bundled checkpoint: `mlp_DHmCARHZ4ay9rsMDPdjVCu3` (fixed_shape).
- `data_generation_tasks.optimize_coilset_using_desc`, `regcoil_utils`: data generation pipeline.
- `examples/`: run_regcoil, run_desc, run_model_training, run_model_prediction,
  run_benchmark_scoring (`--desc-maxiters` for warm-start experiments; official numbers only from
  the Space).

## Compute resources

Miguel works from **two local PCs**, kept in sync only through GitHub (D-013). Identify the
current one with `grep -m1 'model name' /proc/cpuinfo` (or `grep -c avx /proc/cpuinfo`).

- **PC Celeron** (Intel Celeron N2840; 2 cores, 3 GB RAM, often <1 GB free; no GPU, no Docker, no
  `gh`, no sudo/apt, ~145 GB disk). **No AVX**: jaxlib wheels require it (`RuntimeError: ... built
  using AVX`; bypassing the guard gives SIGILL), so JAX, DESC and `import coilstellaration` do NOT
  work there. Use it for docs, journal, code writing, light EDA on the `results` subset
  (pyarrow/pandas/polars, lazy loading), HF downloads, `import coilgen`. `tests/test_smoke.py`
  skips the upstream import when AVX is missing.
- **PC Ryzen** (AMD Ryzen 5 3500U; 4 cores / 8 threads, 5.7 GB RAM, no GPU, Ubuntu 26.04, sudo with
  password, ~430 GB free disk). **Has AVX/AVX2**: JAX (CPU), DESC and `import coilstellaration`
  work; all our tests and upstream `scoring_test.py` pass. **Memory is the limit**: one DESC
  metric evaluation peaks at ~3.7 GB RSS (first instance ~100 s incl. JIT, then ~10 s each in the
  same process); with the desktop open only ~3.6 GB are free; with the stock 512 MB swap this got the
  process OOM-killed (silently: output just stops; check `journalctl -k | grep -i oom`). Run one
  DESC job at a time; free models/JAX caches before DESC. Swap enlarged to 8 GB on 2026-11-26:
  `quickcheck_score.py --n 4` now runs without OOM (peak ~3.5 GB). A long DESC process keeps growing
  (~35 MB per evaluation; 2.7-5.1 GB peaks in Phase 1): evaluate in chunks of <=25 in fresh processes
  (`scripts/fase1/run_desc_chunks.sh`, D-025). If progress seems to stall for hours, check laptop
  suspends first (`journalctl | grep "PM: suspend"`). Use it for JAX/DESC development, upstream
  tests, scoring a handful of instances, tiny training smoke runs. Still not for real training or
  full-eval DESC scoring (RAM). uv is in `~/.local/bin`. `booz-xform` (via `constellaration`) has no
  wheel and builds from source: needs apt `build-essential cmake ninja-build libnetcdf-dev`; if the
  build fails with a stale `ninja` path, run `uv cache clean booz-xform` and re-sync.
- **Sync workflow between PCs**: start every session with `git pull` (`pull.rebase=true`), then
  `uv sync` if `pyproject.toml`/`uv.lock` changed and `git submodule update --init` if the pin
  changed; end with commit + `git push`. Unfinished work is committed (`wip:` or a branch) and pushed
  before switching PCs. `.venv/`, `data/`, HF cache, `outputs/` and Claude's auto-memory are
  per-machine and NOT synced: shared context must live in the repo (CLAUDE.md, ROADMAP, BITACORA).
  Each PC has its own SSH key registered on GitHub (never copy private keys between machines).
- **Google Colab GPUs** (free tier: T4 15 GB, ONE runtime at a time): driven autonomously through
  Google's hosted MCP (`mcp__colab__*` tools; auth = gcloud ADC + Claude Code `headersHelper`,
  quota project `coilgen-colab`, no billing; D-019). Read `docs/COLAB.md` before using it: calls
  are cut at ~300 s (re-attach by `executionId`, run long jobs detached with checkpoints), Colab
  Secrets do not work via the API (never send tokens to a runtime; public data only), delete only
  runtimes we created, keep the PC from suspending during long jobs. Helper:
  `python3 scripts/colab/colab_mcp.py` (`status`, `create`, `exec`, `put`/`get`, `job ...`).
- **Kaggle** (one account, `~/.kaggle/access_token`; never print it or send it to a kernel): 30 GPU h per
  week with 2x T4 per session, plus CPU machines without quota (used for DESC). DESC on a T4:
  0.76 s per instance (64 s the first), ~11x faster than PC Ryzen, same scores. Private script kernels
  through `scripts/kaggle/launch.sh`; CLI = `uvx --with six kaggle ...`. Do not use a second Google account
  to get around Colab limits (its FAQ forbids it).
- **University research-group GPUs** (no access yet): meant as the MAIN resource for training, sweeps and
  large DESC evaluations. Keep training scripts config-driven (`configs/`) so they run unchanged off-machine.
- Never download the `metrics` subset; avoid loading `coilsets` fully into RAM on either PC.

## Conventions

- Code, comments, commit messages, README, CLAUDE.md in English; `docs/ROADMAP.md` and
  `docs/BITACORA.md` in Spanish.
- Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:` ...). Every commit gets an entry
  in `docs/BITACORA.md`. Add explicit paths to `git add` (no `-A` / `.`). Miguel is always the
  commit author; Claude goes only as co-author via the footer
  `Co-Authored-By: <model> <noreply@anthropic.com>` (D-012).
- At session start read the latest `docs/BITACORA.md` entries; log each commit and decision (`D-NNN`) there.
- Data, checkpoints and ONNX files are never committed (`.gitignore`); paper PDFs stay local in
  `docs/papers/`.
- Ruff line length 100, Python 3.12, uv only (no pip installs).
- Model-selection policy for Claude subagents (`model` param: haiku|sonnet|opus): **no Fable**
  (Miguel, 2026-12-18, D-034); Opus is the strongest model in use. Defaults: Opus for deep research,
  novel reasoning, hard coding/design; Sonnet for routine coding/docs/EDA; Haiku for bulk/simple tasks.
