from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SummaryStats:
    mean: float
    std: float
    n: int


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def summarize(values: list[float]) -> SummaryStats:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return SummaryStats(mean=float("nan"), std=float("nan"), n=0)
    return SummaryStats(mean=float(arr.mean()), std=float(arr.std(ddof=0)), n=int(arr.size))


def paired_bootstrap_ci(
    baseline_errors: np.ndarray,
    candidate_errors: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    rng_seed: int = 0,
) -> tuple[float, float, float]:
    if baseline_errors.shape != candidate_errors.shape:
        raise ValueError("Bootstrap inputs must have equal shape")

    rng = np.random.default_rng(rng_seed)
    diff = candidate_errors - baseline_errors
    observed = float(diff.mean())
    n = diff.shape[0]
    if n == 0:
        return observed, float("nan"), float("nan")

    samples = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        samples[i] = diff[idx].mean()

    low = float(np.quantile(samples, alpha / 2))
    high = float(np.quantile(samples, 1 - alpha / 2))
    return observed, low, high
