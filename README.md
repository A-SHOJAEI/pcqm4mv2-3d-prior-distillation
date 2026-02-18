# Distilling 3D Quantum Priors into 2D Graph Transformers for Large-Scale Molecular Property Prediction

## Problem Statement
Predict molecular HOMO-LUMO gap on PCQM4Mv2 while minimizing dependence on 3D coordinates at inference. The implemented approach trains a 3D teacher and distills its signal into a 2D graph student, then compares against a strong 2D baseline.

## Dataset Provenance
- Intended benchmark: OGB-LSC PCQM4Mv2 via `ogb.lsc.PCQM4Mv2Dataset` (`pcqm4m_prior/data/ogb_data.py`), with download sources configured in `configs/default.yaml`:
  - `http://ogb-data.stanford.edu/data/lsc/pcqm4m-v2.zip`
  - `http://ogb-data.stanford.edu/data/lsc/pcqm4m-v2-train.sdf.tar.gz`
- Split handling: official OGB split keys (`train`, `valid`, `test-dev`, `test-challenge`) with optional train subsampling (`data.subset.*`), persisted to `data/processed/split_manifest.json`.
- Geometry provenance in code:
  - `teacher.geometry_source: dft|rdkit`
  - DFT coordinates loaded from extracted SDF cache when present (`data/processed/coords_dft`), else RDKit ETKDGv3+UFF conformers are generated and cached (`data/processed/coords_rdkit`).
- Actual run represented by artifacts in this repo: `configs/smoke.yaml` (`data.mode: synthetic`), recorded in `artifacts/data_manifest.json` as:
  - `mode = synthetic`
  - cache file `data/processed/synthetic_splits.pt`

## Methodology (Implemented)
- Baseline: `GINVirtualNodeRegressor` (`pcqm4m_prior/models/gin_virtualnode.py`).
- Teacher: `EGNNTeacherRegressor` over `(x, edge_index, pos)` (`pcqm4m_prior/models/egnn_teacher.py`).
- Student: `GraphTransformerStudent` over 2D graph features only (`pcqm4m_prior/models/student_distill.py`).
- Distillation loss (`pcqm4m_prior/train.py`):
  - supervised: `L_sup = L1(y_hat_student, y)`
  - KD logit term: `L_kd = MSE(y_hat_student/T, y_hat_teacher/T) * T^2`
  - feature term: `L_feat = MSE(P(h_student), h_teacher)` with linear projector `P`
  - total: `L = L_sup + alpha_kd*L_kd + alpha_feature*L_feat`
- Evaluation: validation MAE + paired bootstrap CI over per-example absolute errors (`pcqm4m_prior/eval.py`, `pcqm4m_prior/utils/metrics.py`).

## Baselines and Ablations
- Executed in this artifact set (`configs/smoke.yaml`):
  - `baseline_gin_virtualnode`
  - `distilled_student` (`alpha_kd=0.7`, `alpha_feature=0.3`, `T=1.5`)
  - `ablation_no_distillation` (`alpha_kd=0`, `alpha_feature=0`)
- Implemented extra ablation configs (not executed in `artifacts/results.json`):
  - `configs/ablation_geometry_rdkit.yaml` (teacher geometry source switch)
  - `configs/ablation_loss_soft_target_only.yaml` (`alpha_kd=1.0`, `alpha_feature=0.0`)

## Results (Exact Artifact Values)
Source of truth: `artifacts/results.json` and `artifacts/report.md` (generated `2026-02-17 10:50:26 UTC`, config `smoke`).

| Experiment | Runs | MAE mean | Throughput (mol/s) |
|---|---:|---:|---:|
| baseline_gin_virtualnode | 1 | 0.882684 | 8476.565201 |
| distilled_student | 1 | 1.036029 | 6491.115126 |
| ablation_no_distillation | 1 | 1.035819 | 7587.728344 |

| Baseline | Candidate | Delta MAE | 95% CI | Paired samples |
|---|---|---:|---:|---:|
| baseline_gin_virtualnode | distilled_student | 0.153345 | [0.065025, 0.248129] | 64 |
| baseline_gin_virtualnode | ablation_no_distillation | 0.153135 | [0.084303, 0.245022] | 64 |

Interpretation for this run: distillation did not beat the baseline under the smoke setting; both student variants are worse than `GINVirtualNode`.

Table/figure references:
- Validation table: `artifacts/report.md` -> `## Validation Summary`
- CI table: `artifacts/report.md` -> `## Paired Bootstrap CI (MAE Delta vs Baseline)`
- No separate figure files are produced by the current pipeline; per-epoch traces are in each run `metrics.json` under `history`.

## Reproducibility
```bash
make all CONFIG=configs/smoke.yaml
```

Outputs:
- `artifacts/data_manifest.json`
- `artifacts/train_summary.json`
- `artifacts/results.json`
- `artifacts/report.md`
- `artifacts/runs/<experiment>/seed_<seed>/{metrics.json,valid_predictions.npz,best.pt}`

Full OGB workflow (long-running):
```bash
make all CONFIG=configs/default.yaml
```

Repro controls in code:
- seeds from `repro.seeds`
- deterministic toggle `repro.deterministic`
- runtime metadata captured per run (Python, Torch, CUDA, git commit)

## Limitations
- Reported artifact is a smoke experiment on synthetic data, not a full PCQM4Mv2 leaderboard run.
- Only 1 seed is present in `artifacts/results.json`; uncertainty estimates are therefore limited.
- Teacher checkpoint is trained in the same short smoke regime (2 epochs), constraining distillation quality.
- No held-out `test-dev`/`test-challenge` prediction export pipeline is implemented in current scripts.

## Next Research Steps
1. Run `configs/default.yaml` with all configured seeds `[0,1,2]` and publish seed-aggregated stats.
2. Execute geometry and loss ablations (`ablation_geometry_rdkit`, `ablation_loss_soft_target_only`) and add direct comparisons into `artifacts/results.json`.
3. Improve teacher quality (longer schedule, DFT-precompute on train subset) before re-running distillation.
4. Add explicit test submission artifact generation for OGB `test-dev`/`test-challenge`.
