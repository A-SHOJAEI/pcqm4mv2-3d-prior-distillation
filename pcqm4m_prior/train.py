from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm

from pcqm4m_prior.data.pipeline import build_loaders
from pcqm4m_prior.models import EGNNTeacherRegressor, GINVirtualNodeRegressor, GraphTransformerStudent
from pcqm4m_prior.utils.config import load_yaml
from pcqm4m_prior.utils.io import ensure_dir, write_json
from pcqm4m_prior.utils.metrics import mae
from pcqm4m_prior.utils.repro import set_reproducibility


@dataclass
class EvalResult:
    mae: float
    y_true: np.ndarray
    y_pred: np.ndarray
    throughput_mol_s: float
    peak_gpu_mem_mb: float


def _runtime_metadata() -> dict[str, Any]:
    commit = "unknown"
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        pass

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "git_commit": commit,
    }


def _device(cfg: dict[str, Any]) -> torch.device:
    requested = cfg["training"].get("device", "cuda")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _to_device(batch, device: torch.device):
    return batch.to(device)


def _make_optimizer(model: nn.Module, cfg: dict[str, Any]) -> tuple[torch.optim.Optimizer, Any]:
    tcfg = cfg["training"]
    opt = AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=float(tcfg["lr_decay_factor"]),
        patience=int(tcfg["lr_patience"]),
        min_lr=float(tcfg["min_lr"]),
    )
    return opt, sched


def _supervised_loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, y)


def _make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler(device="cuda", enabled=enabled)
    except (TypeError, AttributeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast_context(enabled: bool):
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type="cuda", enabled=True)
    except (TypeError, AttributeError):
        return torch.cuda.amp.autocast(enabled=True)


def _distillation_loss(
    pred_student: torch.Tensor,
    pred_teacher: torch.Tensor,
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    projector: nn.Module,
    *,
    temperature: float,
    alpha_kd: float,
    alpha_feature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    kd = F.mse_loss(pred_student / temperature, pred_teacher / temperature) * (temperature**2)
    feat = F.mse_loss(projector(h_student), h_teacher)
    total = alpha_kd * kd + alpha_feature * feat
    return total, {"kd": float(kd.item()), "feature": float(feat.item())}


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> EvalResult:
    model.eval()
    ys: list[np.ndarray] = []
    preds: list[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    total = 0
    for batch in loader:
        batch = _to_device(batch, device)
        pred, _ = model(batch)
        y = batch.y.view(-1)
        has_y = getattr(batch, "has_y", torch.ones_like(y, dtype=torch.uint8)).view(-1)
        mask = has_y.bool()
        if mask.any():
            ys.append(y[mask].detach().cpu().numpy())
            preds.append(pred[mask].detach().cpu().numpy())
            total += int(mask.sum().item())

    elapsed = max(time.perf_counter() - started, 1e-8)
    throughput = float(total / elapsed)

    peak_mem = 0.0
    if device.type == "cuda":
        peak_mem = float(torch.cuda.max_memory_allocated(device) / (1024**2))

    if ys:
        y_true = np.concatenate(ys)
        y_pred = np.concatenate(preds)
        metric = mae(y_true, y_pred)
    else:
        y_true = np.array([], dtype=np.float64)
        y_pred = np.array([], dtype=np.float64)
        metric = float("nan")

    return EvalResult(
        mae=metric,
        y_true=y_true,
        y_pred=y_pred,
        throughput_mol_s=throughput,
        peak_gpu_mem_mb=peak_mem,
    )


def _train_supervised(
    *,
    model: nn.Module,
    train_loader,
    valid_loader,
    cfg: dict[str, Any],
    device: torch.device,
    run_dir: Path,
) -> dict[str, Any]:
    tcfg = cfg["training"]
    epochs = int(tcfg["epochs"])
    patience = int(tcfg["early_stop_patience"])
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"

    opt, sched = _make_optimizer(model, cfg)
    scaler = _make_grad_scaler(use_amp)

    best = {"epoch": -1, "valid_mae": float("inf"), "state": None}
    no_improve = 0
    train_history: list[dict[str, float]] = []

    model.to(device)
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"train:epoch{epoch}", leave=False):
            batch = _to_device(batch, device)
            y = batch.y.view(-1)

            opt.zero_grad(set_to_none=True)
            with _autocast_context(use_amp):
                pred, _ = model(batch)
                loss = _supervised_loss(pred, y)

            scaler.scale(loss).backward()
            if float(tcfg["grad_clip_norm"]) > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip_norm"]))
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))

        valid = evaluate(model, valid_loader, device)
        sched.step(valid.mae)
        train_history.append({"epoch": epoch, "loss": float(np.mean(losses)), "valid_mae": valid.mae})

        if valid.mae < best["valid_mae"]:
            best = {"epoch": epoch, "valid_mae": valid.mae, "state": model.state_dict()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best["state"] is None:
        raise RuntimeError("Training failed to produce a checkpoint")

    ckpt = {
        "epoch": best["epoch"],
        "valid_mae": best["valid_mae"],
        "state_dict": best["state"],
        "history": train_history,
    }
    ckpt_path = run_dir / "best.pt"
    torch.save(ckpt, ckpt_path)
    model.load_state_dict(best["state"])

    final_valid = evaluate(model, valid_loader, device)
    pred_path = run_dir / "valid_predictions.npz"
    np.savez(pred_path, y_true=final_valid.y_true, y_pred=final_valid.y_pred)

    return {
        "checkpoint": str(ckpt_path),
        "best_epoch": int(best["epoch"]),
        "best_valid_mae": float(best["valid_mae"]),
        "valid_mae": float(final_valid.mae),
        "valid_throughput_mol_s": final_valid.throughput_mol_s,
        "valid_peak_gpu_mem_mb": final_valid.peak_gpu_mem_mb,
        "prediction_file": str(pred_path),
        "history": train_history,
    }


def _train_student_with_distillation(
    *,
    student: nn.Module,
    teacher: nn.Module,
    train_loader,
    valid_loader,
    cfg: dict[str, Any],
    device: torch.device,
    run_dir: Path,
    alpha_kd: float,
    alpha_feature: float,
) -> dict[str, Any]:
    tcfg = cfg["training"]
    dcfg = cfg["distillation"]
    epochs = int(tcfg["epochs"])
    patience = int(tcfg["early_stop_patience"])
    use_amp = bool(tcfg["amp"]) and device.type == "cuda"

    projector = nn.Linear(int(cfg["model"]["student"]["hidden_dim"]), int(cfg["model"]["teacher"]["hidden_dim"])).to(device)
    opt, sched = _make_optimizer(student, cfg)
    opt.add_param_group({"params": projector.parameters()})
    scaler = _make_grad_scaler(use_amp)

    teacher.eval()
    teacher.to(device)
    student.to(device)

    best = {"epoch": -1, "valid_mae": float("inf"), "state": None, "proj": None}
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        student.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"distill:epoch{epoch}", leave=False):
            batch = _to_device(batch, device)
            y = batch.y.view(-1)

            opt.zero_grad(set_to_none=True)
            with _autocast_context(use_amp):
                pred_s, h_s = student(batch)
                sup = _supervised_loss(pred_s, y)
                if alpha_kd == 0.0 and alpha_feature == 0.0:
                    distill = pred_s.new_tensor(0.0)
                else:
                    with torch.no_grad():
                        pred_t, h_t = teacher(batch)
                    distill, _ = _distillation_loss(
                        pred_s,
                        pred_t.detach(),
                        h_s,
                        h_t.detach(),
                        projector,
                        temperature=float(dcfg["temperature"]),
                        alpha_kd=alpha_kd,
                        alpha_feature=alpha_feature,
                    )
                loss = sup + distill

            scaler.scale(loss).backward()
            if float(tcfg["grad_clip_norm"]) > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), float(tcfg["grad_clip_norm"]))
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))

        valid = evaluate(student, valid_loader, device)
        sched.step(valid.mae)

        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)) if losses else float("nan"),
                "valid_mae": valid.mae,
                "alpha_kd": alpha_kd,
                "alpha_feature": alpha_feature,
            }
        )

        if valid.mae < best["valid_mae"]:
            best = {
                "epoch": epoch,
                "valid_mae": valid.mae,
                "state": student.state_dict(),
                "proj": projector.state_dict(),
            }
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best["state"] is None:
        raise RuntimeError("Distillation failed to produce a checkpoint")

    ckpt = {
        "epoch": best["epoch"],
        "valid_mae": best["valid_mae"],
        "state_dict": best["state"],
        "projector": best["proj"],
        "history": history,
        "distillation": {
            "alpha_kd": alpha_kd,
            "alpha_feature": alpha_feature,
            "temperature": float(cfg["distillation"]["temperature"]),
        },
    }
    ckpt_path = run_dir / "best.pt"
    torch.save(ckpt, ckpt_path)
    student.load_state_dict(best["state"])

    final_valid = evaluate(student, valid_loader, device)
    pred_path = run_dir / "valid_predictions.npz"
    np.savez(pred_path, y_true=final_valid.y_true, y_pred=final_valid.y_pred)

    return {
        "checkpoint": str(ckpt_path),
        "best_epoch": int(best["epoch"]),
        "best_valid_mae": float(best["valid_mae"]),
        "valid_mae": float(final_valid.mae),
        "valid_throughput_mol_s": final_valid.throughput_mol_s,
        "valid_peak_gpu_mem_mb": final_valid.peak_gpu_mem_mb,
        "prediction_file": str(pred_path),
        "history": history,
        "distillation": {
            "alpha_kd": alpha_kd,
            "alpha_feature": alpha_feature,
            "temperature": float(cfg["distillation"]["temperature"]),
        },
    }


def _build_baseline(cfg: dict[str, Any]) -> nn.Module:
    mcfg = cfg["model"]["baseline"]
    return GINVirtualNodeRegressor(
        node_feature_dim=int(mcfg["node_feature_dim"]),
        edge_feature_dim=int(mcfg["edge_feature_dim"]),
        node_vocab_size=int(mcfg["node_vocab_size"]),
        edge_vocab_size=int(mcfg["edge_vocab_size"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        num_layers=int(mcfg["num_layers"]),
        dropout=float(mcfg["dropout"]),
    )


def _build_teacher(cfg: dict[str, Any]) -> nn.Module:
    mcfg = cfg["model"]["teacher"]
    return EGNNTeacherRegressor(
        node_feature_dim=int(mcfg["node_feature_dim"]),
        node_vocab_size=int(mcfg["node_vocab_size"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        num_layers=int(mcfg["num_layers"]),
        dropout=float(mcfg["dropout"]),
    )


def _build_student(cfg: dict[str, Any]) -> nn.Module:
    mcfg = cfg["model"]["student"]
    return GraphTransformerStudent(
        node_feature_dim=int(mcfg["node_feature_dim"]),
        edge_feature_dim=int(mcfg["edge_feature_dim"]),
        node_vocab_size=int(mcfg["node_vocab_size"]),
        edge_vocab_size=int(mcfg["edge_vocab_size"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        num_layers=int(mcfg["num_layers"]),
        heads=int(mcfg["heads"]),
        dropout=float(mcfg["dropout"]),
    )


def _run_teacher(
    *,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    artifacts_root: Path,
) -> dict[str, Any]:
    run_dir = ensure_dir(artifacts_root / "runs" / "teacher_3d" / f"seed_{seed}")
    if (run_dir / "metrics.json").exists() and cfg["training"].get("reuse_checkpoints", True):
        with (run_dir / "metrics.json").open("r", encoding="utf-8") as f:
            return json.load(f)

    train_loader, valid_loader, _ = build_loaders(
        cfg=cfg,
        seed=seed,
        coords_source=cfg["teacher"]["geometry_source"],
    )

    model = _build_teacher(cfg)
    metrics = _train_supervised(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        cfg=cfg,
        device=device,
        run_dir=run_dir,
    )
    metrics["experiment"] = "teacher_3d"
    metrics["seed"] = seed
    metrics["geometry_source"] = cfg["teacher"]["geometry_source"]
    metrics["runtime"] = _runtime_metadata()

    write_json(run_dir / "metrics.json", metrics)
    return metrics


def _run_baseline(
    *,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    artifacts_root: Path,
) -> dict[str, Any]:
    run_dir = ensure_dir(artifacts_root / "runs" / "baseline_gin_virtualnode" / f"seed_{seed}")
    train_loader, valid_loader, _ = build_loaders(cfg=cfg, seed=seed, coords_source="none")

    model = _build_baseline(cfg)
    metrics = _train_supervised(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        cfg=cfg,
        device=device,
        run_dir=run_dir,
    )
    metrics["experiment"] = "baseline_gin_virtualnode"
    metrics["seed"] = seed
    metrics["runtime"] = _runtime_metadata()
    write_json(run_dir / "metrics.json", metrics)
    return metrics


def _run_student(
    *,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
    artifacts_root: Path,
    with_distillation: bool,
    teacher_metrics: dict[str, Any],
) -> dict[str, Any]:
    name = "distilled_student" if with_distillation else "ablation_no_distillation"
    run_dir = ensure_dir(artifacts_root / "runs" / name / f"seed_{seed}")
    train_loader, valid_loader, _ = build_loaders(cfg=cfg, seed=seed, coords_source="none")

    teacher = _build_teacher(cfg)
    ckpt = torch.load(teacher_metrics["checkpoint"], map_location="cpu", weights_only=False)
    teacher.load_state_dict(ckpt["state_dict"])

    student = _build_student(cfg)

    alpha_kd = float(cfg["distillation"]["alpha_kd"]) if with_distillation else 0.0
    alpha_feature = float(cfg["distillation"]["alpha_feature"]) if with_distillation else 0.0

    metrics = _train_student_with_distillation(
        student=student,
        teacher=teacher,
        train_loader=train_loader,
        valid_loader=valid_loader,
        cfg=cfg,
        device=device,
        run_dir=run_dir,
        alpha_kd=alpha_kd,
        alpha_feature=alpha_feature,
    )
    metrics["experiment"] = name
    metrics["seed"] = seed
    metrics["teacher_checkpoint"] = teacher_metrics["checkpoint"]
    metrics["teacher_geometry_source"] = cfg["teacher"]["geometry_source"]
    metrics["runtime"] = _runtime_metadata()
    write_json(run_dir / "metrics.json", metrics)
    return metrics


def train_all(cfg: dict[str, Any]) -> dict[str, Any]:
    artifacts_root = ensure_dir(Path(cfg["artifacts"]["dir"]))
    device = _device(cfg)

    experiments = cfg["experiments"]
    seeds = [int(s) for s in cfg["repro"]["seeds"]]

    all_metrics: dict[str, list[dict[str, Any]]] = {}
    for seed in seeds:
        set_reproducibility(seed, deterministic=bool(cfg["repro"]["deterministic"]))
        teacher_metrics = None

        if "distilled_student" in experiments or "ablation_no_distillation" in experiments:
            teacher_metrics = _run_teacher(cfg=cfg, seed=seed, device=device, artifacts_root=artifacts_root)
            all_metrics.setdefault("teacher_3d", []).append(teacher_metrics)

        if "baseline_gin_virtualnode" in experiments:
            baseline = _run_baseline(cfg=cfg, seed=seed, device=device, artifacts_root=artifacts_root)
            all_metrics.setdefault("baseline_gin_virtualnode", []).append(baseline)

        if "distilled_student" in experiments:
            if teacher_metrics is None:
                raise RuntimeError("Teacher run is required for distillation")
            proposed = _run_student(
                cfg=cfg,
                seed=seed,
                device=device,
                artifacts_root=artifacts_root,
                with_distillation=True,
                teacher_metrics=teacher_metrics,
            )
            all_metrics.setdefault("distilled_student", []).append(proposed)

        if "ablation_no_distillation" in experiments:
            if teacher_metrics is None:
                raise RuntimeError("Teacher run is required for ablation comparison")
            ablation = _run_student(
                cfg=cfg,
                seed=seed,
                device=device,
                artifacts_root=artifacts_root,
                with_distillation=False,
                teacher_metrics=teacher_metrics,
            )
            all_metrics.setdefault("ablation_no_distillation", []).append(ablation)

    payload = {
        "config_name": cfg.get("name", "unknown"),
        "experiments": all_metrics,
    }
    write_json(artifacts_root / "train_summary.json", payload)
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train baseline/teacher/student experiments")
    p.add_argument("--config", required=True, help="Path to YAML config")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    train_all(cfg)


if __name__ == "__main__":
    main()
