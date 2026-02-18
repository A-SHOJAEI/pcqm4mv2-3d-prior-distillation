from __future__ import annotations

from typing import Any


def _fmt(value: float) -> str:
    if value != value:
        return "nan"
    return f"{value:.6f}"


def render_report_markdown(results: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# {results['title']}")
    lines.append("")
    lines.append(f"Generated: {results['generated_at_utc']}")
    lines.append(f"Config: `{results['config']}`")
    lines.append("")

    lines.append("## Validation Summary")
    lines.append("")
    lines.append("| Experiment | Runs | MAE mean | MAE std | Throughput (mol/s) | Peak GPU mem (MB) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for exp_name, payload in results["experiments"].items():
        mae = payload["mae"]
        th = payload["throughput_mol_s"]
        mem = payload["peak_gpu_mem_mb"]
        lines.append(
            "| {exp} | {n} | {mae_mean} | {mae_std} | {th_mean} | {mem_mean} |".format(
                exp=exp_name,
                n=payload["num_runs"],
                mae_mean=_fmt(float(mae["mean"])),
                mae_std=_fmt(float(mae["std"])),
                th_mean=_fmt(float(th["mean"])),
                mem_mean=_fmt(float(mem["mean"])),
            )
        )

    lines.append("")
    lines.append("## Paired Bootstrap CI (MAE Delta vs Baseline)")
    lines.append("")
    if results["comparisons"]:
        lines.append("| Baseline | Candidate | Delta MAE | 95% CI | Paired samples | Seeds |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for c in results["comparisons"]:
            ci = f"[{_fmt(float(c['ci_low']))}, {_fmt(float(c['ci_high']))}]"
            lines.append(
                "| {b} | {cand} | {d} | {ci} | {n} | {seeds} |".format(
                    b=c["baseline"],
                    cand=c["candidate"],
                    d=_fmt(float(c["delta_mae"])),
                    ci=ci,
                    n=c["n_paired_samples"],
                    seeds=c["n_seeds"],
                )
            )
    else:
        lines.append("No eligible paired runs found.")

    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("- Fixed seeds per run are recorded in each run-level `metrics.json`.")
    lines.append("- Deterministic settings are controlled via the training config (`repro.deterministic`).")
    lines.append("- Raw prediction files for bootstrap are stored under `artifacts/runs/*/seed_*/valid_predictions.npz`.")
    lines.append("")

    return "\n".join(lines)
