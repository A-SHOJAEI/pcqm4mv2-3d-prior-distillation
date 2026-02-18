from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from pcqm4m_prior.report import render_report_markdown
from pcqm4m_prior.utils.config import load_yaml
from pcqm4m_prior.utils.io import write_json
from pcqm4m_prior.utils.metrics import paired_bootstrap_ci, summarize


def _load_run_metrics(artifacts_dir: Path, experiment: str) -> list[dict[str, Any]]:
    runs_dir = artifacts_dir / "runs" / experiment
    if not runs_dir.exists():
        return []
    metrics: list[dict[str, Any]] = []
    for seed_dir in sorted(runs_dir.glob("seed_*")):
        mpath = seed_dir / "metrics.json"
        if not mpath.exists():
            continue
        import json

        with mpath.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["run_dir"] = str(seed_dir)
        metrics.append(payload)
    return metrics


def _seed_to_error(artifacts_dir: Path, experiment: str) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    runs_dir = artifacts_dir / "runs" / experiment
    if not runs_dir.exists():
        return out
    for seed_dir in sorted(runs_dir.glob("seed_*")):
        npz_path = seed_dir / "valid_predictions.npz"
        if not npz_path.exists():
            continue
        seed = int(seed_dir.name.split("_")[-1])
        payload = np.load(npz_path)
        err = np.abs(payload["y_true"] - payload["y_pred"])
        out[seed] = err
    return out


def aggregate_results(cfg: dict[str, Any]) -> dict[str, Any]:
    artifacts_dir = Path(cfg["artifacts"]["dir"])
    experiments = cfg["experiments"]

    runs: dict[str, Any] = {}
    for exp in experiments:
        metrics = _load_run_metrics(artifacts_dir, exp)
        maes = [float(m["valid_mae"]) for m in metrics]
        throughputs = [float(m["valid_throughput_mol_s"]) for m in metrics]
        mems = [float(m["valid_peak_gpu_mem_mb"]) for m in metrics]

        runs[exp] = {
            "num_runs": len(metrics),
            "seed_metrics": metrics,
            "mae": summarize(maes).__dict__,
            "throughput_mol_s": summarize(throughputs).__dict__,
            "peak_gpu_mem_mb": summarize(mems).__dict__,
        }

    comparisons = []
    baseline_exp = "baseline_gin_virtualnode"
    baseline_errors = _seed_to_error(artifacts_dir, baseline_exp)
    for candidate in ["distilled_student", "ablation_no_distillation"]:
        if candidate not in runs or baseline_exp not in runs:
            continue

        candidate_errors = _seed_to_error(artifacts_dir, candidate)
        common_seeds = sorted(set(baseline_errors) & set(candidate_errors))
        if not common_seeds:
            continue

        base_concat = np.concatenate([baseline_errors[s] for s in common_seeds])
        cand_concat = np.concatenate([candidate_errors[s] for s in common_seeds])
        observed, low, high = paired_bootstrap_ci(
            base_concat,
            cand_concat,
            n_bootstrap=int(cfg["evaluation"]["bootstrap_samples"]),
            alpha=float(cfg["evaluation"]["bootstrap_alpha"]),
            rng_seed=int(cfg["evaluation"]["bootstrap_seed"]),
        )
        comparisons.append(
            {
                "baseline": baseline_exp,
                "candidate": candidate,
                "delta_mae": observed,
                "ci_low": low,
                "ci_high": high,
                "n_paired_samples": int(base_concat.shape[0]),
                "n_seeds": len(common_seeds),
            }
        )

    results = {
        "title": cfg["project"]["title"],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "config": cfg.get("name", "unknown"),
        "experiments": runs,
        "comparisons": comparisons,
    }
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate experiment metrics and write reports")
    p.add_argument("--config", required=True, help="Path to YAML config")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    artifacts_dir = Path(cfg["artifacts"]["dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    results = aggregate_results(cfg)
    results_path = artifacts_dir / "results.json"
    report_path = artifacts_dir / "report.md"
    write_json(results_path, results)
    report_path.write_text(render_report_markdown(results), encoding="utf-8")


if __name__ == "__main__":
    main()
