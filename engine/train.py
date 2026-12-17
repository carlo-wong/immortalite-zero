"""Self-play training loop with checkpointing.

Run:  python -m engine.train --iterations 50 --device cpu
On Colab use --device cuda. Checkpoints are written every iteration so runs
survive disconnects (point --checkpoint-dir at a Google Drive folder).
"""

from __future__ import annotations

import argparse
import csv
import errno
import math
import os
import random
import subprocess
import tempfile
import time
import zipfile
from copy import deepcopy
from collections import Counter, deque
from dataclasses import asdict
from typing import Any, Callable

import chess
import chess.pgn
import chess.syzygy
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .config import Config, MCTSConfig, NetConfig
from .encoding import ENCODING_VERSION, legal_move_indices
from .first_move_stats import (
    CSV_COLUMNS as FIRST_MOVE_CSV_COLUMNS,
    summarize_first_moves,
)
from .openings import diversity_move_uci
from .network import ChessNet, CudaBatchExecutor, NetEvaluator
from .inference import InferenceSettings
from .sprt import (
    ALPHA,
    BETA,
    ELO0,
    ELO1,
    match_sprt_elo,
    match_sprt_llr,
    pentanomial_counts,
    sprt_bounds,
    sprt_decision,
    sprt_elo,
    sprt_llr,
)
from .selfplay import (
    EvalRequest,
    GATE_OPENING_PLIES,
    GameResult,
    Sample,
    SelfplayWorkerPool,
    WDL_UNLABELED,
    _native_match_actors_ready,
    _opening_row,
    _pingpong_enabled,
    expand_samples_by_policy_surprise,
    play_game_gen,
    play_games_batched,
    play_match_batched_native_actors,
    play_match_parallel,
)

_SAMPLE_SHARD_PREFIX = "samples_iter_"
_SAMPLE_SHARD_SUFFIX = ".npz"
_WDL_SCHEMA = "stm_wdl_v1"
_WDL_PROB_SCHEMA = "stm_wdl_prob_v2"

TRAINING_METRICS_COLUMNS = (
    "iter",
    "games",
    "sims",
    "samples",
    "policy_loss",
    "value_loss",
    "policy_entropy",
    "value_sign_acc",
    "policy_top1_agree",
    "grad_norm",
    "mean_game_len",
    "decisive_rate",
    "white_win_rate",
    "draw_rate",
    "max_moves_trunc_rate",
    "value_mean",
    "value_std",
    "winrate_vs_prev",
    "winrate_quick",
    "learning_rate",
    "buffer_size",
    "buffer_min_iter",
    "buffer_max_iter",
    "terminations",
    "value_target",
    "value_q_ratio",
    "value_coef",
    "policy_surprise_data_weight",
    "c_puct",
    "dirichlet_alpha",
    "dirichlet_epsilon",
    "move_temperature",
    "move_temperature_plies",
    "random_opening_plies",
    "random_opening_probability",
    "wdl_coef",
    "wdl_loss",
    "wdl_accuracy",
    "wdl_labeled_fraction",
)

# Columns appended after the historical tip header; upgrades fill defaults.
_TRAINING_METRICS_WDL_COLUMNS = (
    "wdl_coef",
    "wdl_loss",
    "wdl_accuracy",
    "wdl_labeled_fraction",
)

PERFORMANCE_METRICS_COLUMNS = (
    "iter",
    "games",
    "sims",
    "samples",
    "seconds",
    "selfplay_seconds",
    "train_seconds",
    "overhead_seconds",
    "train_steps",
    "batch_size",
    "buffer_size",
    "selfplay_concurrency",
    "selfplay_workers",
    "central_inference",
    "device",
    "net_blocks",
    "net_filters",
    "games_per_hour",
    "samples_per_second",
    "selfplay_games_per_hour",
    "selfplay_samples_per_second",
    "train_steps_per_second",
    "gpu_util_pct",
)

TRAINING_METRICS_HEADER = ",".join(TRAINING_METRICS_COLUMNS)
PERFORMANCE_METRICS_HEADER = ",".join(PERFORMANCE_METRICS_COLUMNS)


def _tqdm_sync_progress(bar: tqdm, completed: int) -> None:
    """Advance a tqdm bar to `completed` (safe for multi-worker polling in notebooks)."""
    delta = int(completed) - int(bar.n)
    if delta > 0:
        bar.update(delta)


def _unwrap_module(module: torch.nn.Module) -> torch.nn.Module:
    return getattr(module, "_orig_mod", module)


def _module_has_wdl_head(net: torch.nn.Module) -> bool:
    return bool(getattr(_unwrap_module(net), "wdl_head", False))


def _net_cfg_from_module(net: ChessNet) -> NetConfig:
    model = _unwrap_module(net)
    return NetConfig(
        blocks=len(model.tower),
        filters=int(model.stem[0].out_channels),
        value_bins=int(model.value_bins),
        wdl_head=_module_has_wdl_head(model),
        se_channels=int(getattr(model, "se_channels", 0)),
        policy_head=str(getattr(model, "policy_head", "fc")),
        value_head=str(getattr(model, "value_head", "fc")),
    )


def _checkpoint_wdl_head(state: object) -> bool:
    """Return stamped ``wdl_head``; missing ``net`` stamp means legacy (False)."""
    if not isinstance(state, dict) or "net" not in state:
        return False
    return bool(NetConfig(**state["net"]).wdl_head)


def _require_wdl_upgrade_reset(
    *,
    cli_wdl_head: bool,
    checkpoint_wdl_head: bool,
    reset_optimizer: bool,
    resuming: bool,
) -> None:
    """Refuse legacy→WDL architecture upgrades without a fresh optimizer."""
    if resuming and cli_wdl_head and not checkpoint_wdl_head and not reset_optimizer:
        raise ValueError(
            "Enabling --wdl-head on a legacy (non-WDL) checkpoint changes the "
            "network architecture; pass --reset-optimizer to continue with a "
            "fresh Adam state (or resume a WDL-stamped checkpoint)."
        )


def _lr_for_iteration(cfg: Config, it: int) -> float:
    peak_lr = float(cfg.train.learning_rate)
    min_lr = float(cfg.train.lr_min)
    if peak_lr <= 0.0:
        return peak_lr
    if min_lr < 0.0:
        min_lr = 0.0
    if min_lr > peak_lr:
        min_lr = peak_lr

    warmup_iters = max(0, int(cfg.train.lr_warmup_iters))
    total_iters = max(1, int(cfg.train.lr_total_iters))

    if warmup_iters > 0 and it < warmup_iters:
        warmup_frac = (it + 1) / warmup_iters
        return min_lr + (peak_lr - min_lr) * warmup_frac

    if total_iters <= warmup_iters:
        return min_lr

    decay_span = total_iters - warmup_iters
    decay_step = min(max(it - warmup_iters, 0), decay_span)
    decay_frac = decay_step / decay_span
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_frac))
    return min_lr + (peak_lr - min_lr) * cosine


def _effective_train_steps(
    configured_steps: int,
    buffer_size: int,
    target_buffer_size: int,
) -> int:
    """Scale train steps proportionally while a fresh/cold replay buffer fills.

    Keeps expected presentations per buffered sample constant (``steps*B/M``)
    during warm-up instead of hammering early iterations 7-30x on a few games.
    Returns ``configured_steps`` unchanged once the buffer reaches target fill.
    """
    steps = max(0, int(configured_steps))
    if steps == 0 or buffer_size <= 0:
        return 0
    if target_buffer_size <= 0 or buffer_size >= target_buffer_size:
        return steps
    fill_ratio = float(buffer_size) / float(target_buffer_size)
    return max(1, min(steps, int(round(steps * fill_ratio))))


def _positive_dirichlet_alpha(value: str) -> float:
    alpha = float(value)
    if alpha <= 0.0:
        raise argparse.ArgumentTypeError("--dirichlet-alpha must be > 0")
    return alpha


def _finite_median(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return float("nan")
    finite.sort()
    mid = len(finite) // 2
    if len(finite) % 2 == 1:
        return finite[mid]
    return (finite[mid - 1] + finite[mid]) / 2.0


def _gaussian_value_targets(target_v: torch.Tensor, support: torch.Tensor,
                            sigma: float) -> torch.Tensor:
    diff = support.unsqueeze(0) - target_v.unsqueeze(1)
    dist = torch.exp(-0.5 * (diff / sigma) ** 2)
    return dist / dist.sum(dim=1, keepdim=True).clamp_min(1e-12)


def _load_matching_state_dict(module: torch.nn.Module, state_dict: dict,
                              *, label: str, verbose: bool = True) -> None:
    module_state = module.state_dict()
    matched: dict[str, torch.Tensor] = {}
    skipped = 0
    for key, value in state_dict.items():
        if key in module_state and module_state[key].shape == value.shape:
            matched[key] = value
        else:
            skipped += 1
    result = module.load_state_dict(matched, strict=False)
    if verbose:
        reinitialized = len(result.missing_keys)
        print(f"{label}: loaded {len(matched)} tensors, "
              f"reinitialized {reinitialized}, skipped {skipped}")


def build_adamw(
    net: torch.nn.Module, *, lr: float, weight_decay: float
) -> torch.optim.AdamW:
    """AdamW with weight decay restricted to >=2D weight tensors (excludes BN/biases)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for param in net.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    groups: list[dict[str, object]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=float(lr))


def _load_optimizer_state_compat(
    optimizer: torch.optim.Optimizer, saved_state: dict
) -> bool:
    """Load optimizer state when param group count matches; warn and reset otherwise."""
    saved_groups = saved_state.get("param_groups") if isinstance(saved_state, dict) else None
    if isinstance(saved_groups, list) and len(saved_groups) != len(optimizer.param_groups):
        print(
            f"warning: checkpoint optimizer has {len(saved_groups)} param group(s) vs "
            f"{len(optimizer.param_groups)} current; using fresh AdamW state"
        )
        return False
    optimizer.load_state_dict(saved_state)
    return True


def train_step(net: ChessNet, optimizer, batch: list[Sample], device: str,
               scaler: torch.cuda.amp.GradScaler | None = None,
               grad_clip: float = 10.0,
               value_coef: float = 1.0,
               wdl_coef: float = 0.0) -> dict[str, float]:
    use_cuda = device.startswith("cuda")
    wdl_coef_f = float(wdl_coef)
    has_wdl_head = _module_has_wdl_head(net)
    use_wdl_primary = has_wdl_head and bool(batch) and all(
        s.wdl_probs is not None for s in batch
    )
    if wdl_coef_f > 0.0 and not has_wdl_head:
        raise ValueError(
            "wdl_coef > 0 requires a network with wdl_head enabled "
            "(resume a WDL checkpoint or pass --wdl-head with --reset-optimizer)"
        )

    model = _unwrap_module(net)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
        planes = torch.from_numpy(np.stack([s.planes for s in batch])).to(device).float()
        if use_cuda:
            planes = planes.to(memory_format=torch.channels_last)
        target_pi = torch.from_numpy(np.stack([s.policy for s in batch])).to(device).float()
        target_v = torch.tensor([s.value for s in batch], dtype=torch.float32, device=device)

        # Always enter through module __call__ so torch.compile can capture the
        # active WDL path. A zero coefficient leaves the auxiliary head idle.
        use_wdl_aux = (not use_wdl_primary) and has_wdl_head and wdl_coef_f > 0.0
        if use_wdl_primary or use_wdl_aux:
            logits, value_logits, wdl_logits = net(planes, include_wdl=True)
        else:
            logits, value_logits = net(planes)
            wdl_logits = None

        log_probs = F.log_softmax(logits, dim=1)
        policy_loss = -(target_pi * log_probs).sum(dim=1).mean()

        wdl_loss_t = torch.zeros((), device=device, dtype=policy_loss.dtype)
        target_wdl: torch.Tensor | None = None
        valid_wdl: torch.Tensor | None = None
        target_wdl_probs: torch.Tensor | None = None

        if use_wdl_primary:
            assert wdl_logits is not None
            target_wdl_probs = torch.tensor(
                [s.wdl_probs for s in batch], dtype=torch.float32, device=device
            )
            wdl_log_probs = F.log_softmax(wdl_logits, dim=1)
            value_loss = -(target_wdl_probs * wdl_log_probs).sum(dim=1).mean()
            wdl_loss_t = value_loss
            wdl_pred = F.softmax(wdl_logits.float(), dim=1)
            value = wdl_pred[:, 0] - wdl_pred[:, 2]
            loss = policy_loss + float(value_coef) * value_loss
        else:
            value = model.value_from_logits(value_logits)
            value_log_probs = F.log_softmax(value_logits, dim=1)
            bins = max(2, int(model.value_support.numel()))
            bin_width = 2.0 / (bins - 1)
            sigma = 0.75 * bin_width
            target_v_dist = _gaussian_value_targets(target_v, model.value_support, sigma)
            value_loss = -(target_v_dist * value_log_probs).sum(dim=1).mean()

            if wdl_logits is not None:
                target_wdl = torch.tensor(
                    [int(s.wdl) for s in batch], dtype=torch.long, device=device
                )
                valid_wdl = target_wdl >= 0
                if bool(valid_wdl.any()):
                    wdl_loss_t = F.cross_entropy(wdl_logits[valid_wdl], target_wdl[valid_wdl])

            loss = policy_loss + float(value_coef) * value_loss + wdl_coef_f * wdl_loss_t

    optimizer.zero_grad()
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
        optimizer.step()

    with torch.no_grad():
        probs = log_probs.float().exp()
        log_probs_f = log_probs.float()
        value_f = value.float()
        policy_entropy = -(probs * log_probs_f).sum(dim=1).mean()
        target_entropy = -(target_pi * target_pi.clamp_min(1e-12).log()).sum(dim=1).mean()
        policy_kl = (policy_loss.float() - target_entropy).clamp_min(0.0)
        value_sign_acc = (torch.sign(value_f) == torch.sign(target_v)).float().mean()
        policy_top1_agree = (torch.argmax(logits, dim=1) == torch.argmax(target_pi, dim=1)).float().mean()

        wdl_loss_val = 0.0
        wdl_accuracy = 0.0
        wdl_labeled_fraction = 0.0
        if use_wdl_primary and wdl_logits is not None and target_wdl_probs is not None:
            wdl_labeled_fraction = 1.0
            wdl_loss_val = float(wdl_loss_t.float().item())
            pred = torch.argmax(wdl_logits, dim=1)
            tgt_cls = torch.argmax(target_wdl_probs, dim=1)
            wdl_accuracy = float((pred == tgt_cls).float().mean().item())
        elif wdl_logits is not None and target_wdl is not None and valid_wdl is not None:
            wdl_labeled_fraction = float(valid_wdl.float().mean().item())
            if bool(valid_wdl.any()):
                wdl_loss_val = float(wdl_loss_t.float().item())
                pred = torch.argmax(wdl_logits, dim=1)
                wdl_accuracy = float(
                    (pred[valid_wdl] == target_wdl[valid_wdl]).float().mean().item()
                )

    return {
        "policy_loss": float(policy_loss.item()),
        "policy_kl": float(policy_kl.item()),
        "value_loss": float(value_loss.item()),
        "policy_entropy": float(policy_entropy.item()),
        "value_sign_acc": float(value_sign_acc.item()),
        "policy_top1_agree": float(policy_top1_agree.item()),
        "grad_norm": float(grad_norm),
        "wdl_loss": wdl_loss_val,
        "wdl_accuracy": wdl_accuracy,
        "wdl_labeled_fraction": wdl_labeled_fraction,
    }


def save_checkpoint(net: torch.nn.Module, cfg: Config, path: str, iteration: int = 0,
                    optimizer: torch.optim.Optimizer | None = None) -> None:
    ckpt_dir = os.path.dirname(path) or "."
    os.makedirs(ckpt_dir, exist_ok=True)
    # Store the net architecture so the loader can rebuild a matching model,
    # and the iteration so training resumes with a continuous step count.
    model_module = getattr(net, "_orig_mod", net)
    payload = {
        "model": model_module.state_dict(),
        "net": asdict(cfg.net),
        "iteration": iteration,
        "encoding_version": ENCODING_VERSION,
        "value_target": cfg.train.value_target,
        "wdl_coef": float(cfg.train.wdl_coef),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    fd, tmp_path = tempfile.mkstemp(dir=ckpt_dir, suffix=".pt.tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _is_transport_disconnect(exc: BaseException) -> bool:
    """True for dead FUSE mounts (Colab Drive errno 107 / ENOTCONN)."""
    if not isinstance(exc, OSError):
        return False
    if getattr(exc, "errno", None) in (errno.ENOTCONN, 107):
        return True
    return "transport endpoint is not connected" in str(exc).lower()


def _finite_csv_number(value: object) -> float | None:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _derived_rate(
    row: dict[str, str],
    numerator: str,
    denominator: str,
    *,
    scale: float = 1.0,
) -> str:
    num = _finite_csv_number(row.get(numerator, ""))
    den = _finite_csv_number(row.get(denominator, ""))
    if num is None or den is None or den <= 0.0:
        return ""
    return f"{num * scale / den:.6f}"


def _legacy_split_rows(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    training_rows: list[dict[str, str]] = []
    performance_rows: list[dict[str, str]] = []
    for legacy in rows:
        training_rows.append({
            column: legacy.get(column, "") or "" for column in TRAINING_METRICS_COLUMNS
        })
        performance = {
            column: legacy.get(column, "") or "" for column in PERFORMANCE_METRICS_COLUMNS
        }
        total = _finite_csv_number(legacy.get("seconds", ""))
        selfplay = _finite_csv_number(legacy.get("selfplay_seconds", ""))
        train = _finite_csv_number(legacy.get("train_seconds", ""))
        performance["overhead_seconds"] = (
            f"{total - selfplay - train:.1f}"
            if total is not None and selfplay is not None and train is not None
            else ""
        )
        performance["games_per_hour"] = _derived_rate(
            legacy, "games", "seconds", scale=3600.0
        )
        performance["samples_per_second"] = _derived_rate(
            legacy, "samples", "seconds"
        )
        performance["selfplay_games_per_hour"] = _derived_rate(
            legacy, "games", "selfplay_seconds", scale=3600.0
        )
        performance["selfplay_samples_per_second"] = _derived_rate(
            legacy, "samples", "selfplay_seconds"
        )
        performance["train_steps_per_second"] = _derived_rate(
            legacy, "train_steps", "train_seconds"
        )
        performance_rows.append(performance)
    return training_rows, performance_rows


def _stage_csv(
    ckpt_dir: str,
    columns: tuple[str, ...],
    rows: list[dict[str, str]],
) -> str:
    fd, temp_path = tempfile.mkstemp(dir=ckpt_dir, suffix=".csv.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    return temp_path


def _unique_legacy_metrics_path(ckpt_dir: str) -> str:
    candidate = os.path.join(ckpt_dir, "metrics_legacy.csv")
    suffix = 1
    while os.path.exists(candidate):
        candidate = os.path.join(ckpt_dir, f"metrics_legacy_{suffix}.csv")
        suffix += 1
    return candidate


def migrate_legacy_metrics(ckpt_dir: str, *, keep_source: bool = False) -> str | None:
    """Atomically split a legacy metrics.csv, returning its retained source path."""
    ckpt_dir = ckpt_dir or "."
    source = os.path.join(ckpt_dir, "metrics.csv")
    training_path = os.path.join(ckpt_dir, "metrics_training.csv")
    performance_path = os.path.join(ckpt_dir, "metrics_performance.csv")
    split_exists = (os.path.exists(training_path), os.path.exists(performance_path))
    if all(split_exists):
        return None
    if any(split_exists):
        raise RuntimeError(
            "incomplete metrics split: metrics_training.csv and "
            "metrics_performance.csv must either both exist or both be absent"
        )
    if not os.path.exists(source):
        return None

    os.makedirs(ckpt_dir, exist_ok=True)
    with open(source, encoding="utf-8", newline="") as f:
        legacy_rows = list(csv.DictReader(f))
    training_rows, performance_rows = _legacy_split_rows(legacy_rows)
    training_temp = _stage_csv(ckpt_dir, TRAINING_METRICS_COLUMNS, training_rows)
    try:
        performance_temp = _stage_csv(
            ckpt_dir, PERFORMANCE_METRICS_COLUMNS, performance_rows
        )
    except BaseException:
        os.remove(training_temp)
        raise
    retained_source = source if keep_source else _unique_legacy_metrics_path(ckpt_dir)
    installed: list[str] = []
    try:
        os.replace(training_temp, training_path)
        installed.append(training_path)
        os.replace(performance_temp, performance_path)
        installed.append(performance_path)
        if not keep_source:
            os.replace(source, retained_source)
    except BaseException:
        for path in installed:
            if os.path.exists(path):
                os.remove(path)
        raise
    finally:
        for path in (training_temp, performance_temp):
            if os.path.exists(path):
                os.remove(path)
    return retained_source


def _upgrade_training_metrics_rows(
    existing_header: list[str],
    existing_rows: list[dict[str, str]],
    columns: tuple[str, ...],
) -> list[dict[str, str]] | None:
    """Return upgraded rows when ``existing_header`` is a known prior tip header."""
    target = list(columns)
    if existing_header == target:
        return None

    without_wdl = [c for c in columns if c not in _TRAINING_METRICS_WDL_COLUMNS]
    without_rop = [c for c in without_wdl if c != "random_opening_probability"]

    if existing_header == without_rop:
        for existing in existing_rows:
            try:
                has_prefix = float(existing.get("random_opening_plies", "") or 0) > 0
            except ValueError:
                has_prefix = False
            existing["random_opening_probability"] = (
                "1.000000" if has_prefix else "0.000000"
            )
            for column in _TRAINING_METRICS_WDL_COLUMNS:
                existing.setdefault(column, "")
        return existing_rows

    if existing_header == without_wdl:
        for existing in existing_rows:
            for column in _TRAINING_METRICS_WDL_COLUMNS:
                existing.setdefault(column, "")
        return existing_rows

    return None


def _append_metrics_csv(
    path: str,
    columns: tuple[str, ...],
    row: dict[str, object],
) -> None:
    new = not os.path.exists(path)
    if not new:
        with open(path, encoding="utf-8", newline="") as f:
            existing_header = next(csv.reader(f), [])
        if (
            os.path.basename(path) == "metrics_training.csv"
            and existing_header != list(columns)
        ):
            with open(path, encoding="utf-8", newline="") as f:
                existing_rows = list(csv.DictReader(f))
            upgraded = _upgrade_training_metrics_rows(
                existing_header, existing_rows, columns
            )
            if upgraded is not None:
                staged = _stage_csv(os.path.dirname(path) or ".", columns, upgraded)
                os.replace(staged, path)
                existing_header = list(columns)
        if existing_header != list(columns):
            raise RuntimeError(f"unexpected metrics header in {path}")
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def _safe_rate(numerator: float, denominator: float, *, scale: float = 1.0) -> str:
    if (
        not math.isfinite(numerator)
        or not math.isfinite(denominator)
        or denominator <= 0.0
    ):
        return ""
    return f"{numerator * scale / denominator:.6f}"


def _log_metrics(ckpt_dir: str, it: int, sims: int, samples: int, dt: float, *,
                 selfplay_seconds: float = float("nan"),
                 train_seconds: float = float("nan"),
                 policy_loss: float, value_loss: float,
                 policy_entropy: float, value_sign_acc: float,
                 policy_top1_agree: float, grad_norm: float,
                 mean_game_len: float, decisive_rate: float,
                 white_win_rate: float, draw_rate: float,
                 max_moves_trunc_rate: float, value_mean: float,
                 value_std: float, winrate_vs_prev: float,
                 learning_rate: float, games: int, train_steps: int,
                 batch_size: int, buffer_size: int,
                 termination_counts: dict[str, int],
                 value_target: str, value_q_ratio: float, value_coef: float,
                 policy_surprise_data_weight: float, c_puct: float,
                 dirichlet_alpha: float, dirichlet_epsilon: float,
                 move_temperature: float, move_temperature_plies: int,
                 random_opening_plies: int, random_opening_probability: float,
                 selfplay_concurrency: int,
                 selfplay_workers: int, central_inference: bool, device: str,
                 net_blocks: int, net_filters: int,
                 winrate_quick: float = float("nan"),
                 gpu_util_pct: float = float("nan"),
                 buffer_min_iter: int = 0,
                 buffer_max_iter: int = 0,
                 wdl_coef: float = 0.0,
                 wdl_loss: float = float("nan"),
                 wdl_accuracy: float = float("nan"),
                 wdl_labeled_fraction: float = float("nan")) -> None:
    ckpt_dir = ckpt_dir or "."
    os.makedirs(ckpt_dir, exist_ok=True)
    migrate_legacy_metrics(ckpt_dir)
    terminations = ";".join(f"{k}:{v}" for k, v in sorted(termination_counts.items()))
    training_row: dict[str, object] = {
        "iter": it,
        "games": games,
        "sims": sims,
        "samples": samples,
        "policy_loss": f"{policy_loss:.6f}",
        "value_loss": f"{value_loss:.6f}",
        "policy_entropy": f"{policy_entropy:.6f}",
        "value_sign_acc": f"{value_sign_acc:.6f}",
        "policy_top1_agree": f"{policy_top1_agree:.6f}",
        "grad_norm": f"{grad_norm:.6f}",
        "mean_game_len": f"{mean_game_len:.6f}",
        "decisive_rate": f"{decisive_rate:.6f}",
        "white_win_rate": f"{white_win_rate:.6f}",
        "draw_rate": f"{draw_rate:.6f}",
        "max_moves_trunc_rate": f"{max_moves_trunc_rate:.6f}",
        "value_mean": f"{value_mean:.6f}",
        "value_std": f"{value_std:.6f}",
        "winrate_vs_prev": f"{winrate_vs_prev:.6f}",
        "winrate_quick": f"{winrate_quick:.6f}",
        "learning_rate": f"{learning_rate:.6e}",
        "buffer_size": buffer_size,
        "buffer_min_iter": buffer_min_iter,
        "buffer_max_iter": buffer_max_iter,
        "terminations": terminations,
        "value_target": value_target,
        "value_q_ratio": f"{value_q_ratio:.6f}",
        "value_coef": f"{value_coef:.6f}",
        "policy_surprise_data_weight": f"{policy_surprise_data_weight:.6f}",
        "c_puct": f"{c_puct:.6f}",
        "dirichlet_alpha": f"{dirichlet_alpha:.6f}",
        "dirichlet_epsilon": f"{dirichlet_epsilon:.6f}",
        "move_temperature": f"{move_temperature:.6f}",
        "move_temperature_plies": move_temperature_plies,
        "random_opening_plies": random_opening_plies,
        "random_opening_probability": f"{random_opening_probability:.6f}",
        "wdl_coef": f"{wdl_coef:.6f}",
        "wdl_loss": f"{wdl_loss:.6f}",
        "wdl_accuracy": f"{wdl_accuracy:.6f}",
        "wdl_labeled_fraction": f"{wdl_labeled_fraction:.6f}",
    }
    overhead = (
        f"{dt - selfplay_seconds - train_seconds:.1f}"
        if all(math.isfinite(value) for value in (dt, selfplay_seconds, train_seconds))
        else ""
    )
    performance_row: dict[str, object] = {
        "iter": it,
        "games": games,
        "sims": sims,
        "samples": samples,
        "seconds": f"{dt:.1f}",
        "selfplay_seconds": f"{selfplay_seconds:.1f}",
        "train_seconds": f"{train_seconds:.1f}",
        "overhead_seconds": overhead,
        "train_steps": train_steps,
        "batch_size": batch_size,
        "buffer_size": buffer_size,
        "selfplay_concurrency": selfplay_concurrency,
        "selfplay_workers": selfplay_workers,
        "central_inference": str(central_inference).lower(),
        "device": device,
        "net_blocks": net_blocks,
        "net_filters": net_filters,
        "games_per_hour": _safe_rate(float(games), dt, scale=3600.0),
        "samples_per_second": _safe_rate(float(samples), dt),
        "selfplay_games_per_hour": _safe_rate(
            float(games), selfplay_seconds, scale=3600.0
        ),
        "selfplay_samples_per_second": _safe_rate(
            float(samples), selfplay_seconds
        ),
        "train_steps_per_second": _safe_rate(float(train_steps), train_seconds),
        "gpu_util_pct": f"{gpu_util_pct:.6f}",
    }
    _append_metrics_csv(
        os.path.join(ckpt_dir, "metrics_training.csv"),
        TRAINING_METRICS_COLUMNS,
        training_row,
    )
    _append_metrics_csv(
        os.path.join(ckpt_dir, "metrics_performance.csv"),
        PERFORMANCE_METRICS_COLUMNS,
        performance_row,
    )


def _update_metrics_winrate_vs_prev(ckpt_dir: str, it: int, winrate: float) -> None:
    """Patch winrate_vs_prev on the most recent metrics row for *it*."""
    path = os.path.join(ckpt_dir, "metrics_training.csv")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    if len(lines) < 2:
        return
    header = lines[0].strip().split(",")
    try:
        winrate_idx = header.index("winrate_vs_prev")
    except ValueError:
        return
    for i in range(len(lines) - 1, 0, -1):
        parts = lines[i].rstrip("\n").split(",")
        if parts and parts[0] == str(it):
            parts[winrate_idx] = f"{winrate:.6f}"
            lines[i] = ",".join(parts) + "\n"
            break
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def _log_step_metrics(ckpt_dir: str, it: int, step: int, metrics: dict[str, float]) -> None:
    os.makedirs(ckpt_dir or ".", exist_ok=True)
    path = os.path.join(ckpt_dir, "metrics_steps.csv")
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(
                "iter,step,policy_loss,value_loss,policy_entropy,value_sign_acc,"
                "policy_top1_agree,grad_norm\n"
            )
        f.write(
            f"{it},{step},"
            f"{metrics['policy_loss']:.6f},{metrics['value_loss']:.6f},"
            f"{metrics['policy_entropy']:.6f},{metrics['value_sign_acc']:.6f},"
            f"{metrics['policy_top1_agree']:.6f},{metrics['grad_norm']:.6f}\n"
        )


def _log_first_move_metrics(
    ckpt_dir: str,
    it: int,
    stats: dict,
    *,
    filename: str = "metrics_first_moves.csv",
    label: str = "first-moves",
) -> None:
    """Append a move-diversity row (top-5 + main/flank) and print a one-liner.

    If an older CSV header is present, rename it to ``*_legacy.csv`` and start fresh.
    """
    os.makedirs(ckpt_dir or ".", exist_ok=True)
    path = os.path.join(ckpt_dir, filename)
    header = ",".join(FIRST_MOVE_CSV_COLUMNS)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            existing = f.readline().strip()
        if existing and existing != header:
            stem, ext = os.path.splitext(filename)
            legacy = os.path.join(ckpt_dir, f"{stem}_legacy{ext}")
            os.replace(path, legacy)
            print(f"{label}: rotated old CSV → {legacy}", flush=True)

    n = int(stats.get("n", 0) or 0)
    entropy = float(stats.get("entropy", float("nan")))
    main = float(stats.get("main_share", float("nan")))
    flank = float(stats.get("flank_share", float("nan")))
    tops: list[tuple[str, float]] = []
    for i in range(1, 6):
        tops.append((
            str(stats.get(f"top{i}_uci", "") or ""),
            float(stats.get(f"top{i}_share", float("nan"))),
        ))

    def _fmt(x: float) -> str:
        return f"{x:.6f}" if math.isfinite(x) else "nan"

    def _top_note(uci: str, share: float) -> str:
        if uci and math.isfinite(share):
            return f"{uci}:{share:.2f}"
        return "none"

    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(header + "\n")
        parts = [str(it), str(n), _fmt(entropy)]
        for uci, share in tops:
            parts.extend([uci, _fmt(share)])
        parts.extend([_fmt(main), _fmt(flank)])
        f.write(",".join(parts) + "\n")
    top_bits = " ".join(
        f"top{i}={_top_note(uci, share)}" for i, (uci, share) in enumerate(tops, start=1)
    )
    print(
        f"{label}: H={_fmt(entropy)} {top_bits} "
        f"main={_fmt(main)} flank={_fmt(flank)} (n={n})",
        flush=True,
    )


def _flush_step_metrics(ckpt_dir: str, it: int, rows: list[tuple[int, dict[str, float]]]) -> None:
    if not rows:
        return
    os.makedirs(ckpt_dir or ".", exist_ok=True)
    path = os.path.join(ckpt_dir, "metrics_steps.csv")
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(
                "iter,step,policy_loss,value_loss,policy_entropy,value_sign_acc,"
                "policy_top1_agree,grad_norm\n"
            )
        for step, metrics in rows:
            f.write(
                f"{it},{step},"
                f"{metrics['policy_loss']:.6f},{metrics['value_loss']:.6f},"
                f"{metrics['policy_entropy']:.6f},{metrics['value_sign_acc']:.6f},"
                f"{metrics['policy_top1_agree']:.6f},{metrics['grad_norm']:.6f}\n"
            )


# Identity → game WDL → color splits → opening pairings → Elo/verdict → diagnostics.
GATE_CSV_COLUMNS = (
    "iter",
    "prev_iter",
    "games",
    "games_played",
    "wins",
    "draws",
    "losses",
    "winrate",
    "wins_as_white",
    "wins_as_black",
    "losses_as_white",
    "losses_as_black",
    "draws_as_white",
    "draws_as_black",
    "pairings",
    "pair_wins",
    "pair_draws",
    "pair_losses",
    "pair_winrate",
    "elo",
    "elo_lower",
    "elo_upper",
    "los",
    "verdict",
    "mean_game_len",
    "terminations",
)
GATE_CSV_HEADER = ",".join(GATE_CSV_COLUMNS) + "\n"

GATE_OPENINGS_CSV_HEADER = (
    "iter,prev_iter,game_idx,a_is_white,opening_uci,result,termination,plies\n"
)

_PAIR_POINTS = {"W": 1.0, "D": 0.5, "L": 0.0}


def _elo_ci_verdict(elo_lower: float, elo_upper: float) -> str:
    """Gate label from the Elo 95% CI (no SPRT H0/H1 band)."""
    if elo_upper < 0:
        return "FAIL"
    if elo_lower > 0:
        return "PASS"
    return "INCONCLUSIVE"


def _pairing_stats(openings: list[dict]) -> dict[str, float | int]:
    """Color-paired opening outcomes for masters-book gates.

    Games are scheduled as ``opening_idx = game_idx // 2`` with
    ``a_is_white = (game_idx % 2 == 0)``. Each complete pair (candidate as
    White + as Black on the same line) scores W=1 / D=0.5 / L=0 per game.
    Pairing WIN if total > 1.0 (e.g. win as White + draw as Black = 1.5),
    DRAW if == 1.0, LOSS if < 1.0. Incomplete pairs (SPRT early stop) are
    skipped. ``pair_winrate`` uses ``(W + 0.5 D) / N``.
    """
    by_pair: dict[int, dict[int, str]] = {}
    for row in openings:
        idx = int(row["game_idx"])
        color = int(row["a_is_white"])
        result = str(row["result"])
        if result not in _PAIR_POINTS:
            continue
        by_pair.setdefault(idx // 2, {})[color] = result

    pair_wins = 0
    pair_draws = 0
    pair_losses = 0
    for colors in by_pair.values():
        if 0 not in colors or 1 not in colors:
            continue
        score = _PAIR_POINTS[colors[1]] + _PAIR_POINTS[colors[0]]
        if score > 1.0:
            pair_wins += 1
        elif score < 1.0:
            pair_losses += 1
        else:
            pair_draws += 1

    pairings = pair_wins + pair_draws + pair_losses
    pair_winrate = (
        (pair_wins + 0.5 * pair_draws) / pairings if pairings else float("nan")
    )
    return {
        "pairings": pairings,
        "pair_wins": pair_wins,
        "pair_draws": pair_draws,
        "pair_losses": pair_losses,
        "pair_winrate": pair_winrate,
    }


def _atomic_append_csv_text(path: str, text: str, *, header: str) -> None:
    """Append CSV text via temp+replace.

    Plain ``open(path, "a")`` is unreliable on Colab Google Drive FUSE mounts —
    later gate rows can appear written then disappear after sync. Read/rewrite
    plus ``os.replace`` matches the metrics split path.
    """
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    existing = ""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            existing = f.read()
    if not existing:
        existing = header
    elif not existing.endswith("\n"):
        existing += "\n"
    payload = existing + text
    if not text.endswith("\n"):
        payload += "\n"
    fd, temp_path = tempfile.mkstemp(dir=directory, suffix=".csv.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

ANCHOR_CSV_HEADER = (
    "iter,anchor_iter,games,winrate,elo,elo_lower,elo_upper,los\n"
)


def _read_gpu_util_pct() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return float(out.strip().split("\n")[0])
    except (FileNotFoundError, subprocess.SubprocessError, ValueError, IndexError, OSError):
        return float("nan")


def _buffer_iter_range(buffer: deque[Sample]) -> tuple[int, int]:
    if not buffer:
        return 0, 0
    iters = [s.source_iter for s in buffer]
    return min(iters), max(iters)


def _load_net_from_snapshot(snapshot_path: str, cfg: Config, device: str) -> ChessNet | None:
    state = torch.load(snapshot_path, map_location=device)
    if not isinstance(state, dict) or "model" not in state:
        return None
    prev_encoding_version = int(state.get("encoding_version", 1))
    if prev_encoding_version != ENCODING_VERSION:
        return None
    prev_net_cfg = cfg.net
    if "net" in state:
        prev_net_cfg = NetConfig(**state["net"])
    prev_net = ChessNet(prev_net_cfg).to(device)
    _load_matching_state_dict(prev_net, state["model"], label="snapshot load", verbose=False)
    prev_net.eval()
    return prev_net


def _log_anchor_metrics(ckpt_dir: str, it: int, anchor_iter: int,
                        metrics: dict, games: int) -> None:
    os.makedirs(ckpt_dir or ".", exist_ok=True)
    path = os.path.join(ckpt_dir, "metrics_anchors.csv")
    new = not os.path.exists(path)
    wins = metrics["wins_as_white"] + metrics["wins_as_black"]
    losses = metrics["losses_as_white"] + metrics["losses_as_black"]
    draws = metrics["draws_as_white"] + metrics["draws_as_black"]
    elo, elo_lower, elo_upper, los = sprt_elo(wins, draws, losses)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(ANCHOR_CSV_HEADER)
        f.write(
            f"{it},{anchor_iter},{games},"
            f"{metrics['winrate']:.6f},"
            f"{elo:.2f},{elo_lower:.2f},{elo_upper:.2f},{los:.6f}\n"
        )


def _pairing_field_values(openings: list[dict]) -> dict[str, str]:
    """Pairing columns as CSV strings; empty when openings are unavailable."""
    empty = {
        "pairings": "",
        "pair_wins": "",
        "pair_draws": "",
        "pair_losses": "",
        "pair_winrate": "",
    }
    if not openings:
        return empty
    stats = _pairing_stats(openings)
    pairings = int(stats["pairings"])
    if pairings <= 0:
        return {
            "pairings": "0",
            "pair_wins": "0",
            "pair_draws": "0",
            "pair_losses": "0",
            "pair_winrate": "",
        }
    return {
        "pairings": str(pairings),
        "pair_wins": str(int(stats["pair_wins"])),
        "pair_draws": str(int(stats["pair_draws"])),
        "pair_losses": str(int(stats["pair_losses"])),
        "pair_winrate": f"{float(stats['pair_winrate']):.6f}",
    }


def _format_gate_csv_line(row: dict[str, object]) -> str:
    return ",".join(str(row.get(col, "")) for col in GATE_CSV_COLUMNS) + "\n"


def _openings_for_gate_backfill(
    openings_rows: list[dict[str, str]],
    iter_: str,
    prev_iter: str,
    games_played: int,
) -> list[dict]:
    """Openings for one gate row; trailing ``games_played`` rows if re-run."""
    matched = [
        r
        for r in openings_rows
        if r["iter"] == iter_ and r["prev_iter"] == prev_iter
    ]
    if not matched or games_played <= 0:
        return []
    if len(matched) > games_played:
        matched = matched[-games_played:]
    return [
        {
            "game_idx": int(r["game_idx"]),
            "a_is_white": int(r["a_is_white"]),
            "result": r["result"],
        }
        for r in matched
    ]


def backfill_gate_pairings(ckpt_dir: str) -> tuple[int, int]:
    """Rewrite metrics_gates.csv with pairing columns / current column order.

    Returns ``(filled, empty)`` row counts. Empty when no openings log exists
    for that gate (early pre-book rows).
    """
    ckpt_dir = ckpt_dir or "."
    gates_path = os.path.join(ckpt_dir, "metrics_gates.csv")
    openings_path = os.path.join(ckpt_dir, "metrics_gates_openings.csv")
    if not os.path.exists(gates_path):
        raise FileNotFoundError(gates_path)

    with open(gates_path, encoding="utf-8", newline="") as f:
        gate_rows = list(csv.DictReader(f))
    openings_rows: list[dict[str, str]] = []
    if os.path.exists(openings_path):
        with open(openings_path, encoding="utf-8", newline="") as f:
            openings_rows = list(csv.DictReader(f))

    filled = 0
    empty = 0
    out_lines = [GATE_CSV_HEADER]
    for row in gate_rows:
        games_played = int(float(row.get("games_played") or 0))
        openings = _openings_for_gate_backfill(
            openings_rows,
            row["iter"],
            row["prev_iter"],
            games_played,
        )
        out_row = {col: row.get(col, "") for col in GATE_CSV_COLUMNS}
        # Recompute pairings from openings when available; otherwise keep
        # existing pairing cells (or blanks for pre-book gates).
        if openings:
            out_row.update(_pairing_field_values(openings))
            filled += 1
        elif not str(out_row.get("pairings") or "").strip():
            out_row.update(_pairing_field_values([]))
            empty += 1
        else:
            filled += 1
        out_lines.append(_format_gate_csv_line(out_row))

    directory = os.path.dirname(gates_path) or "."
    fd, temp_path = tempfile.mkstemp(dir=directory, suffix=".csv.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.writelines(out_lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, gates_path)
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    return filled, empty


def save_gate_pgn(
    path: str,
    openings: list[dict[str, Any]],
    *,
    label_a: str,
    label_b: str,
    event: str | None = None,
) -> int:
    """Write gate-match games to a PGN file. Returns the number of games written."""
    rows = sorted(openings, key=lambda row: int(row.get("game_idx", 0)))
    if not rows or not any("moves_uci" in row for row in rows):
        return 0

    games: list[chess.pgn.Game] = []
    event_name = event or f"Gate {label_a} vs {label_b}"
    for row in rows:
        if "moves_uci" not in row:
            continue
        moves = str(row.get("moves_uci", "")).split()
        a_is_white = bool(int(row.get("a_is_white", 0)))
        result_letter = str(row.get("result", "D"))
        if result_letter == "W":
            pgn_result = "1-0" if a_is_white else "0-1"
        elif result_letter == "L":
            pgn_result = "0-1" if a_is_white else "1-0"
        else:
            pgn_result = "1/2-1/2"

        game = chess.pgn.Game()
        board = chess.Board()
        node: chess.pgn.GameNode = game
        for uci in moves:
            if not uci:
                break
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                break
            if move not in board.legal_moves:
                break
            board.push(move)
            node = node.add_variation(move)

        game.headers["Event"] = event_name
        game.headers["Site"] = "Immortalite Zero"
        game.headers["Round"] = str(int(row.get("game_idx", 0)) + 1)
        game.headers["White"] = label_a if a_is_white else label_b
        game.headers["Black"] = label_b if a_is_white else label_a
        game.headers["Result"] = pgn_result
        game.headers["Termination"] = str(row.get("termination", ""))
        game.headers["PlyCount"] = str(len(board.move_stack))
        game.headers["GameIdx"] = str(int(row.get("game_idx", 0)))
        game.headers["OpeningUCI"] = str(row.get("opening_uci", ""))
        games.append(game)

    if not games:
        return 0

    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=parent, suffix=".pgn.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for game in games:
                print(game, file=f, end="\n\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return len(games)


def _log_gate_metrics(ckpt_dir: str, it: int, prev_it: int, metrics: dict, games: int) -> None:
    os.makedirs(ckpt_dir or ".", exist_ok=True)
    path = os.path.join(ckpt_dir, "metrics_gates.csv")

    wins = metrics["wins_as_white"] + metrics["wins_as_black"]
    losses = metrics["losses_as_white"] + metrics["losses_as_black"]
    draws = metrics["draws_as_white"] + metrics["draws_as_black"]
    games_played = int(metrics.get("games_played", wins + draws + losses))

    openings = list(metrics.get("openings") or [])
    openings.sort(key=lambda row: int(row.get("game_idx", 0)))
    elo, elo_lower, elo_upper, los = match_sprt_elo(wins, draws, losses, openings=openings)
    verdict = _elo_ci_verdict(elo_lower, elo_upper)
    gate_row = {
        "iter": it,
        "prev_iter": prev_it,
        "games": games,
        "games_played": games_played,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "winrate": f"{metrics['winrate']:.6f}",
        "wins_as_white": metrics["wins_as_white"],
        "wins_as_black": metrics["wins_as_black"],
        "losses_as_white": metrics["losses_as_white"],
        "losses_as_black": metrics["losses_as_black"],
        "draws_as_white": metrics["draws_as_white"],
        "draws_as_black": metrics["draws_as_black"],
        "elo": f"{elo:.2f}",
        "elo_lower": f"{elo_lower:.2f}",
        "elo_upper": f"{elo_upper:.2f}",
        "los": f"{los:.6f}",
        "verdict": verdict,
        "mean_game_len": f"{metrics['mean_game_len']:.2f}",
        "terminations": metrics["terminations"],
    }
    gate_row.update(_pairing_field_values(openings))
    gate_line = _format_gate_csv_line(gate_row)
    _atomic_append_csv_text(path, gate_line, header=GATE_CSV_HEADER)

    with open(path, encoding="utf-8") as f:
        last = [ln for ln in f.read().splitlines() if ln.strip()][-1]
    if not last.startswith(f"{it},{prev_it},"):
        raise RuntimeError(
            f"gate metrics verify failed for {it} vs {prev_it}: last row is {last!r} ({path})"
        )
    print(f"gate metrics logged: {it} vs {prev_it} -> {path}", flush=True)
    print(f"gate metrics last row: {last}", flush=True)

    if openings:
        openings_path = os.path.join(ckpt_dir, "metrics_gates_openings.csv")
        opening_lines = "".join(
            f"{it},{prev_it},{row['game_idx']},{row['a_is_white']},"
            f"{row['opening_uci']},{row['result']},{row['termination']},"
            f"{row['plies']}\n"
            for row in openings
        )
        _atomic_append_csv_text(
            openings_path, opening_lines, header=GATE_OPENINGS_CSV_HEADER
        )
    pgn_path = os.path.join(ckpt_dir, "gate_games", f"gate_{it:04d}_vs_{prev_it:04d}.pgn")
    n_pgn = save_gate_pgn(
        pgn_path,
        openings,
        label_a=f"iter_{it}",
        label_b=f"iter_{prev_it}",
    )
    if n_pgn > 0:
        print(f"gate pgn saved: {n_pgn} games -> {pgn_path}", flush=True)
    book_lines = metrics.get("book_lines")
    print(
        _opening_summary(
            openings,
            book_lines=int(book_lines) if book_lines is not None else None,
        ),
        flush=True,
    )
    if openings:
        pstats = _pairing_stats(openings)
        penta = pentanomial_counts(openings)
        print(
            f"gate pairings: n={int(pstats['pairings'])} "
            f"WDL={int(pstats['pair_wins'])}/{int(pstats['pair_draws'])}/"
            f"{int(pstats['pair_losses'])} "
            f"pair_winrate={float(pstats['pair_winrate']):.4f} "
            f"pentanomial[LL/LD/WL+DD/WD/WW]={penta[0]}/{penta[1]}/{penta[2]}/{penta[3]}/{penta[4]}",
            flush=True,
        )


def _opening_summary(openings: list[dict], *, book_lines: int | None = None) -> str:
    if not openings:
        return "gate openings: none"
    prefixes = [str(o.get("opening_uci", "")) for o in openings]
    counts = Counter(prefixes)
    unique = len(counts)
    top_prefix, top_n = counts.most_common(1)[0]
    top_share = top_n / len(openings)
    first_moves = Counter(
        (p.split()[0] if p else "") for p in prefixes
    )
    first_hist = ",".join(f"{m}:{c}" for m, c in first_moves.most_common())
    book_note = f" book_lines={book_lines}" if book_lines is not None else ""
    return (
        f"gate openings: n={len(openings)} unique={unique} "
        f"top_share={top_share:.2f} top={top_prefix!r} "
        f"first=[{first_hist}] (plies={GATE_OPENING_PLIES}){book_note}"
    )


def _winner_of(game: GameResult) -> int:
    """Return +1 for white win, -1 for black win, 0 for non-decisive result."""
    if game.termination not in {"checkmate", "resign", "tablebase_win"}:
        return 0
    if game.winner is None:
        return 0
    return 1 if game.winner == chess.WHITE else -1


def _snapshot_at_iter(ckpt_dir: str, iteration: int) -> str | None:
    if iteration < 0:
        return None
    path = os.path.join(ckpt_dir, f"ckpt_iter_{iteration:04d}.pt")
    return path if os.path.exists(path) else None


def _slice_openings_for_wave(
    openings: list[list[str]] | None,
    game_offset: int,
) -> list[list[str]] | None:
    """Rotate opening book by ``game_offset // 2`` pairs for chunked native waves.

    Requires an even ``game_offset`` so ``opening_for_game(rotated, local_idx)``
    matches ``opening_for_game(openings, game_offset + local_idx)`` identically.
    """
    if not openings:
        return None
    n = len(openings)
    start = (game_offset // 2) % n
    if start == 0:
        return openings
    return openings[start:] + openings[:start]


def play_match(net_a: ChessNet, net_b: ChessNet, cfg: Config,
               n_games: int, sims: int, device: str,
               exploration_moves: int = 10,
               tablebase: chess.syzygy.Tablebase | None = None,
               sprt: bool = False,
               sprt_elo0: float = ELO0,
               sprt_elo1: float = ELO1,
               sprt_alpha: float = ALPHA,
               sprt_beta: float = BETA,
               workers: int = 1,
               on_progress: Callable[[int], None] | None = None,
               concurrency: int | None = None,
               openings: list[list[str]] | None = None,
               ) -> dict:
    if n_games <= 0:
        return {
            "winrate": float("nan"),
            "wins_as_white": 0,
            "wins_as_black": 0,
            "losses_as_white": 0,
            "losses_as_black": 0,
            "draws_as_white": 0,
            "draws_as_black": 0,
            "mean_game_len": 0.0,
            "terminations": "",
            "llr": float("nan"),
            "sprt_decision": "continue",
            "sprt_lower": float("nan"),
            "sprt_upper": float("nan"),
            "games_played": 0,
            "elo0": sprt_elo0,
            "elo1": sprt_elo1,
            "openings": [],
            "book_lines": len(openings) if openings else None,
            "pentanomial": [0, 0, 0, 0, 0],
        }

    match_cfg = deepcopy(cfg)
    match_cfg.beauty.enabled = False
    # Strength gates use normal chess: draws score 0.5, search treats draws as 0.
    match_cfg.mcts.draw_contempt = 0.0
    match_cfg.mcts.football_contempt = False
    match_cfg.mcts.root_policy_temp = 1.0
    # Pin claim_draw so gates always match self-play search (Config default True).
    match_cfg.mcts.claim_draw = True
    # Never inherit self-play Playout Cap Randomization or visit-sampling into gates.
    match_cfg.train.fast_sims = 0
    match_cfg.train.full_search_prob = 1.0
    match_cfg.train.reuse_tree = False
    match_cfg.train.sample_from_visits = False
    match_cfg.train.opening_root_policy_temp = 1.0
    match_cfg.train.opening_root_policy_plies = 0
    # No artificial ply cap — Syzygy, 50-move, threefold, etc. end games naturally.
    match_cfg.train.max_game_moves = 10_000
    # Disable resignation during strength evaluation matches
    match_cfg.train.resign_threshold = -1.1
    match_cfg.train.resign_plies = 0
    # Never inherit self-play move temperature into strength gates.
    match_cfg.train.move_temperature = 1.0
    match_cfg.train.move_temperature_plies = 0
    # Gates use their own opening book; never inherit SP random prefixes.
    match_cfg.train.random_opening_plies = 0
    match_cfg.train.random_opening_probability = 0.0
    if concurrency is not None:
        match_cfg.train.selfplay_concurrency = concurrency

    gate_bar = tqdm(total=n_games, desc=f"gate ({n_games} games)", unit="game", leave=False)

    # Fast path: native GameActorBatch + dual NetEvaluator in one process (self-play stack).
    # Avoids per-worker dual CUDA nets. gate_workers>1 is ignored — concurrency packs the GPU.
    if _native_match_actors_ready():
        eval_a = NetEvaluator(net_a, device=device)
        eval_b = NetEvaluator(net_b, device=device)

        def _gate_progress_native(completed: int) -> None:
            _tqdm_sync_progress(gate_bar, completed)
            if on_progress is not None:
                on_progress(completed)

        if workers > 1:
            print(
                f"gate: native dual-net path keeps both nets on one CUDA process "
                f"(avoids 2×VRAM × workers); ignoring workers={workers}, "
                f"parallelizing via concurrency="
                f"{match_cfg.train.selfplay_concurrency}"
            )
        max_conc = max(1, min(n_games, match_cfg.train.selfplay_concurrency))
        # When SPRT is enabled and the match spans multiple concurrency waves
        # (e.g. 512 games @ concurrency 256), run in even-sized paired waves so
        # clear PASS/FAIL verdicts can early-stop on complete opening pairs.
        if sprt and n_games > max_conc and max_conc >= 2:
            wave_size = (max_conc // 2) * 2
        else:
            wave_size = n_games

        sprt_lower, sprt_upper = (
            sprt_bounds(sprt_alpha, sprt_beta) if sprt else (float("nan"), float("nan"))
        )
        wins_w = 0
        wins_b = 0
        losses_w = 0
        losses_b = 0
        draws_w = 0
        draws_b = 0
        score = 0.0
        game_lengths: list[int] = []
        termination_counts: Counter[str] = Counter()
        opening_rows: list[dict] = []
        current_llr = float("nan")
        current_sprt_decision = "continue"
        played_offset = 0

        while played_offset < n_games:
            chunk = min(wave_size, n_games - played_offset)
            wave_offset = played_offset

            def _wave_progress(completed: int, *, _off: int = wave_offset) -> None:
                _gate_progress_native(_off + completed)

            wave = play_match_batched_native_actors(
                eval_a,
                eval_b,
                match_cfg,
                sims,
                chunk,
                concurrency=max(1, min(chunk, match_cfg.train.selfplay_concurrency)),
                exploration_moves=exploration_moves,
                tablebase=tablebase,
                openings=_slice_openings_for_wave(openings, wave_offset),
                on_progress=_wave_progress,
            )
            wins_w += wave.wins_w
            wins_b += wave.wins_b
            losses_w += wave.losses_w
            losses_b += wave.losses_b
            draws_w += wave.draws_w
            draws_b += wave.draws_b
            score += wave.score
            game_lengths.extend(wave.game_lengths or [])
            termination_counts.update(wave.termination_counts or {})
            for row in wave.openings or []:
                row_copy = dict(row)
                row_copy["game_idx"] = int(row_copy["game_idx"]) + wave_offset
                opening_rows.append(row_copy)
            played_offset += len(wave.game_lengths or [])
            _gate_progress_native(played_offset)

            if sprt:
                total_wins = wins_w + wins_b
                total_losses = losses_w + losses_b
                total_draws = draws_w + draws_b
                current_llr = match_sprt_llr(
                    total_wins,
                    total_draws,
                    total_losses,
                    openings=opening_rows,
                    elo0=sprt_elo0,
                    elo1=sprt_elo1,
                )
                current_sprt_decision = sprt_decision(current_llr, sprt_lower, sprt_upper)
                if current_sprt_decision != "continue":
                    break
            if len(wave.game_lengths or []) == 0:
                break

        _tqdm_sync_progress(gate_bar, played_offset)
        gate_bar.close()

        games_played = len(game_lengths)
        winrate = score / games_played if games_played > 0 else float("nan")
        total_wins = wins_w + wins_b
        total_losses = losses_w + losses_b
        total_draws = draws_w + draws_b
        if sprt and math.isnan(current_llr):
            current_llr = match_sprt_llr(
                total_wins,
                total_draws,
                total_losses,
                openings=opening_rows,
                elo0=sprt_elo0,
                elo1=sprt_elo1,
            )
            current_sprt_decision = sprt_decision(current_llr, sprt_lower, sprt_upper)
        terminations_str = ";".join(f"{k}:{v}" for k, v in sorted(termination_counts.items()))
        elo, elo_lower, elo_upper, los = match_sprt_elo(
            total_wins, total_draws, total_losses, openings=opening_rows
        )
        penta = pentanomial_counts(opening_rows)
        return {
            "winrate": winrate,
            "wins_as_white": wins_w,
            "wins_as_black": wins_b,
            "losses_as_white": losses_w,
            "losses_as_black": losses_b,
            "draws_as_white": draws_w,
            "draws_as_black": draws_b,
            "mean_game_len": float(np.mean(game_lengths)) if game_lengths else 0.0,
            "terminations": terminations_str,
            "llr": current_llr,
            "sprt_decision": current_sprt_decision,
            "sprt_lower": sprt_lower,
            "sprt_upper": sprt_upper,
            "elo": elo,
            "elo_lower": elo_lower,
            "elo_upper": elo_upper,
            "los": los,
            "games_played": games_played,
            "elo0": sprt_elo0 if sprt else float("nan"),
            "elo1": sprt_elo1 if sprt else float("nan"),
            "openings": opening_rows,
            "book_lines": len(openings) if openings else None,
            "pentanomial": list(penta),
        }

    if workers > 1:
        ckpt_dir = match_cfg.train.checkpoint_dir or "."
        os.makedirs(ckpt_dir, exist_ok=True)
        weights_path_a = os.path.join(ckpt_dir, "_gate_net_a.pt")
        weights_path_b = os.path.join(ckpt_dir, "_gate_net_b.pt")
        net_a_module = getattr(net_a, "_orig_mod", net_a)
        net_b_module = getattr(net_b, "_orig_mod", net_b)
        torch.save({"model": net_a_module.state_dict()}, weights_path_a)
        torch.save({"model": net_b_module.state_dict()}, weights_path_b)

        def _gate_progress(completed: int) -> None:
            _tqdm_sync_progress(gate_bar, completed)
            if on_progress is not None:
                on_progress(completed)

        merged = play_match_parallel(
            match_cfg,
            _net_cfg_from_module(net_a),
            _net_cfg_from_module(net_b),
            weights_path_a,
            weights_path_b,
            n_games,
            sims,
            workers,
            device,
            exploration_moves,
            syzygy_path=match_cfg.train.syzygy_path,
            on_progress=_gate_progress,
            openings=openings,
        )
        _tqdm_sync_progress(gate_bar, n_games)
        gate_bar.close()

        wins_w = merged.wins_w
        wins_b = merged.wins_b
        losses_w = merged.losses_w
        losses_b = merged.losses_b
        draws_w = merged.draws_w
        draws_b = merged.draws_b
        game_lengths = merged.game_lengths
        termination_counts = merged.termination_counts
        score = merged.score
        games_played = len(game_lengths)
        winrate = score / games_played if games_played > 0 else float("nan")
        total_wins = wins_w + wins_b
        total_losses = losses_w + losses_b
        total_draws = draws_w + draws_b
        opening_rows_p = list(merged.openings or [])
        sprt_lower, sprt_upper = sprt_bounds(sprt_alpha, sprt_beta) if sprt else (float("nan"), float("nan"))
        current_llr = (
            match_sprt_llr(
                total_wins,
                total_draws,
                total_losses,
                openings=opening_rows_p,
                elo0=sprt_elo0,
                elo1=sprt_elo1,
            )
            if sprt else float("nan")
        )
        current_sprt_decision = (
            sprt_decision(current_llr, sprt_lower, sprt_upper) if sprt else "continue"
        )
        terminations_str = ";".join(f"{k}:{v}" for k, v in sorted(termination_counts.items()))
        elo, elo_lower, elo_upper, los = match_sprt_elo(
            total_wins, total_draws, total_losses, openings=opening_rows_p
        )
        penta_p = pentanomial_counts(opening_rows_p)
        return {
            "winrate": winrate,
            "wins_as_white": wins_w,
            "wins_as_black": wins_b,
            "losses_as_white": losses_w,
            "losses_as_black": losses_b,
            "draws_as_white": draws_w,
            "draws_as_black": draws_b,
            "mean_game_len": float(np.mean(game_lengths)) if game_lengths else 0.0,
            "terminations": terminations_str,
            "llr": current_llr,
            "sprt_decision": current_sprt_decision,
            "sprt_lower": sprt_lower,
            "sprt_upper": sprt_upper,
            "elo": elo,
            "elo_lower": elo_lower,
            "elo_upper": elo_upper,
            "los": los,
            "games_played": games_played,
            "elo0": sprt_elo0 if sprt else float("nan"),
            "elo1": sprt_elo1 if sprt else float("nan"),
            "openings": opening_rows_p,
            "book_lines": len(openings) if openings else None,
            "pentanomial": list(penta_p),
        }

    eval_a = NetEvaluator(net_a, device=device)
    eval_b = NetEvaluator(net_b, device=device)
    score = 0.0
    wins_w = 0
    wins_b = 0
    losses_w = 0
    losses_b = 0
    draws_w = 0
    draws_b = 0
    game_lengths = []
    termination_counts: Counter[str] = Counter()
    opening_rows: list[dict] = []

    def _record_game_result(game: GameResult, a_is_white: bool, game_idx: int) -> None:
        nonlocal score, wins_w, wins_b, losses_w, losses_b, draws_w, draws_b
        winner = _winner_of(game)
        game_lengths.append(len(game.samples))
        termination_counts[game.termination] += 1
        opening_rows.append(_opening_row(game_idx, a_is_white, game, winner))

        if winner == 0:
            score += 0.5
            if a_is_white:
                draws_w += 1
            else:
                draws_b += 1
        elif (winner == 1 and a_is_white) or (winner == -1 and not a_is_white):
            score += 1.0
            if a_is_white:
                wins_w += 1
            else:
                wins_b += 1
        else:
            if a_is_white:
                losses_w += 1
            else:
                losses_b += 1

    from engine.openings import opening_for_game

    concurrency = max(1, min(n_games, cfg.train.selfplay_concurrency))
    active: list[tuple[object, EvalRequest, bool, int]] = []
    launched = 0
    completed = 0
    sprt_lower, sprt_upper = sprt_bounds(sprt_alpha, sprt_beta) if sprt else (float("nan"), float("nan"))
    sprt_decided = False
    current_llr = 0.0
    current_sprt_decision = "continue"

    while active or (launched < n_games and not sprt_decided):
        while launched < n_games and len(active) < concurrency and not sprt_decided:
            a_is_white = (launched % 2 == 0)
            gen = play_game_gen(
                match_cfg,
                sims,
                add_noise=False,
                exploration_moves=exploration_moves,
                tablebase=tablebase,
                start_moves=opening_for_game(openings, launched),
            )
            active.append((gen, next(gen), a_is_white, launched))
            launched += 1

        if not active:
            break

        a_indices: list[int] = []
        a_boards: list[chess.Board] = []
        b_indices: list[int] = []
        b_boards: list[chess.Board] = []
        for idx, (_, pending, a_is_white, _) in enumerate(active):
            search_uses_a = (pending.search_turn == a_is_white)
            if search_uses_a:
                a_indices.append(idx)
                a_boards.append(pending.board)
            else:
                b_indices.append(idx)
                b_boards.append(pending.board)

        pending_eval: dict[int, tuple[np.ndarray, float]] = {}
        if a_boards:
            a_logits_batch, a_values_batch = eval_a.evaluate_batch(a_boards)
            for idx, logits, value in zip(a_indices, a_logits_batch, a_values_batch):
                pending_eval[idx] = (logits, float(value))
        if b_boards:
            b_logits_batch, b_values_batch = eval_b.evaluate_batch(b_boards)
            for idx, logits, value in zip(b_indices, b_logits_batch, b_values_batch):
                pending_eval[idx] = (logits, float(value))

        next_active: list[tuple[object, EvalRequest, bool, int]] = []
        for idx, (gen, _, a_is_white, game_idx) in enumerate(active):
            logits, value = pending_eval[idx]
            try:
                pending = gen.send((logits, value))
                next_active.append((gen, pending, a_is_white, game_idx))
            except StopIteration as stop:
                _record_game_result(stop.value, a_is_white, game_idx)
                completed += 1
                gate_bar.update(1)
                gate_bar.set_postfix(score=f"{score / completed:.3f}")
                if sprt and (openings is None or completed % 2 == 0):
                    total_wins = wins_w + wins_b
                    total_losses = losses_w + losses_b
                    total_draws = draws_w + draws_b
                    current_llr = match_sprt_llr(
                        total_wins,
                        total_draws,
                        total_losses,
                        openings=opening_rows,
                        elo0=sprt_elo0,
                        elo1=sprt_elo1,
                    )
                    current_sprt_decision = sprt_decision(current_llr, sprt_lower, sprt_upper)
                    if current_sprt_decision != "continue":
                        sprt_decided = True
        active = next_active
    gate_bar.close()

    total_wins = wins_w + wins_b
    total_losses = losses_w + losses_b
    total_draws = draws_w + draws_b
    if sprt:
        current_llr = match_sprt_llr(
            total_wins,
            total_draws,
            total_losses,
            openings=opening_rows,
            elo0=sprt_elo0,
            elo1=sprt_elo1,
        )
        current_sprt_decision = sprt_decision(current_llr, sprt_lower, sprt_upper)
    terminations_str = ";".join(f"{k}:{v}" for k, v in sorted(termination_counts.items()))
    games_played = completed if completed > 0 else 0
    winrate = score / games_played if games_played > 0 else float("nan")
    elo, elo_lower, elo_upper, los = match_sprt_elo(
        total_wins, total_draws, total_losses, openings=opening_rows
    )
    penta = pentanomial_counts(opening_rows)

    return {
        "winrate": winrate,
        "wins_as_white": wins_w,
        "wins_as_black": wins_b,
        "losses_as_white": losses_w,
        "losses_as_black": losses_b,
        "draws_as_white": draws_w,
        "draws_as_black": draws_b,
        "mean_game_len": float(np.mean(game_lengths)) if game_lengths else 0.0,
        "terminations": terminations_str,
        "llr": current_llr if sprt else float("nan"),
        "sprt_decision": current_sprt_decision if sprt else "continue",
        "sprt_lower": sprt_lower,
        "sprt_upper": sprt_upper,
        "elo": elo,
        "elo_lower": elo_lower,
        "elo_upper": elo_upper,
        "los": los,
        "games_played": games_played,
        "elo0": sprt_elo0 if sprt else float("nan"),
        "elo1": sprt_elo1 if sprt else float("nan"),
        "openings": opening_rows,
        "book_lines": len(openings) if openings else None,
        "pentanomial": list(penta),
    }


def _sample_shard_path(ckpt_dir: str, iteration: int) -> str:
    return os.path.join(ckpt_dir, f"{_SAMPLE_SHARD_PREFIX}{iteration:04d}{_SAMPLE_SHARD_SUFFIX}")


def _list_sample_shards(ckpt_dir: str) -> list[str]:
    if not os.path.isdir(ckpt_dir):
        return []
    names = [
        name for name in os.listdir(ckpt_dir)
        if name.startswith(_SAMPLE_SHARD_PREFIX) and name.endswith(_SAMPLE_SHARD_SUFFIX)
    ]
    names.sort()
    return [os.path.join(ckpt_dir, name) for name in names]


def _save_sample_shard(
    ckpt_dir: str,
    iteration: int,
    samples: list[Sample],
    *,
    value_target: str,
) -> None:
    if not samples:
        return
    os.makedirs(ckpt_dir or ".", exist_ok=True)
    path = _sample_shard_path(ckpt_dir, iteration)
    planes = np.stack([s.planes for s in samples]).astype(np.float16)
    policies = np.stack([s.policy for s in samples]).astype(np.float16)
    players = np.array([bool(s.player) for s in samples], dtype=np.bool_)
    values = np.array([s.value for s in samples], dtype=np.float32)
    source_iters = np.array([s.source_iter for s in samples], dtype=np.int32)
    wdl = np.array([int(s.wdl) for s in samples], dtype=np.int8)
    payload: dict[str, np.ndarray] = {
        "planes": planes,
        "policies": policies,
        "players": players,
        "values": values,
        "source_iters": source_iters,
        "encoding_version": np.array([ENCODING_VERSION], dtype=np.int16),
        "value_target": np.array([value_target], dtype=np.str_),
    }
    # Persist WDL labels only when at least one labeled row exists (legacy shards omit).
    if bool(np.any(wdl >= 0)):
        payload["wdl"] = wdl
        payload["wdl_schema"] = np.array([_WDL_SCHEMA], dtype=np.str_)
    if value_target == "wdl_q_z" and all(s.wdl_probs is not None for s in samples):
        payload["wdl_probs"] = np.array(
            [s.wdl_probs for s in samples], dtype=np.float16
        )
        payload["wdl_probs_schema"] = np.array([_WDL_PROB_SCHEMA], dtype=np.str_)
    fd, tmp_path = tempfile.mkstemp(dir=ckpt_dir, suffix=".npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp_path, **payload)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _shard_encoding_version(data: np.lib.npyio.NpzFile) -> int:
    if "encoding_version" not in data:
        return 1
    version_raw = np.asarray(data["encoding_version"]).reshape(-1)
    if version_raw.size == 0:
        return 1
    return int(version_raw[0])


def _shard_value_target(data: np.lib.npyio.NpzFile) -> str | None:
    if "value_target" not in data:
        return None
    raw = np.asarray(data["value_target"]).reshape(-1)
    if raw.size == 0:
        return None
    return str(raw[0])


def _shard_wdl_schema(data: np.lib.npyio.NpzFile) -> str | None:
    if "wdl_schema" not in data:
        return None
    raw = np.asarray(data["wdl_schema"]).reshape(-1)
    if raw.size == 0:
        return None
    return str(raw[0])


def _shard_wdl_probs_schema(data: np.lib.npyio.NpzFile) -> str | None:
    if "wdl_probs_schema" not in data:
        return None
    raw = np.asarray(data["wdl_probs_schema"]).reshape(-1)
    if raw.size == 0:
        return None
    return str(raw[0])


def _require_value_target_compat(
    expected: str,
    found: str | None,
    *,
    source: str,
    require_explicit_for_legacy: bool = False,
    explicit_cli: bool = False,
) -> None:
    """Reject silent value-target mixing between checkpoints/shards and cfg.

    Stamped artifacts must match ``expected``. Legacy artifacts (no stamp) are
    allowed only when ``require_explicit_for_legacy`` is False, or when the
    caller already supplied ``--value-target`` explicitly.
    """
    if found is None:
        if require_explicit_for_legacy and not explicit_cli:
            raise ValueError(
                f"{source} has no value_target metadata; pass --value-target "
                f"explicitly (expected recipe uses '{expected}') to avoid "
                f"silently mixing outcome / root_q / q_z labels"
            )
        return
    if found != expected:
        # Intentional recipe cutover (e.g. root_q -> q_z): allow when the
        # caller passed --value-target explicitly. Mismatched shards are skipped.
        if explicit_cli:
            print(
                f"warning: {source} value_target '{found}' -> '{expected}' "
                f"(explicit --value-target; mismatched shards will be skipped)"
            )
            return
        raise ValueError(
            f"{source} value_target '{found}' does not match current "
            f"value_target '{expected}'"
        )


def _load_sample_shard(
    path: str,
    *,
    expected_value_target: str | None = None,
) -> list[Sample]:
    try:
        with np.load(path) as data:
            if _shard_encoding_version(data) != ENCODING_VERSION:
                return []
            shard_vt = _shard_value_target(data)
            if expected_value_target is not None and shard_vt is not None:
                if shard_vt != expected_value_target:
                    print(
                        f"warning: skipping shard {os.path.basename(path)} "
                        f"(value_target={shard_vt} != {expected_value_target})"
                    )
                    return []
            planes = data["planes"]
            policies = data["policies"] if "policies" in data else data["policy"]
            players = data["players"] if "players" in data else data["player"]
            values = data["values"] if "values" in data else data["value"]
            source_iters = data["source_iters"] if "source_iters" in data else None
            wdls = data["wdl"] if "wdl" in data else None
            if wdls is not None:
                shard_schema = _shard_wdl_schema(data)
                if shard_schema != _WDL_SCHEMA:
                    schema_label = shard_schema if shard_schema is not None else "missing"
                    print(
                        f"warning: skipping shard {os.path.basename(path)} "
                        f"(wdl_schema={schema_label} != {_WDL_SCHEMA})"
                    )
                    return []
            wdl_probs = data["wdl_probs"] if "wdl_probs" in data else None
            if wdl_probs is not None:
                prob_schema = _shard_wdl_probs_schema(data)
                if prob_schema != _WDL_PROB_SCHEMA:
                    schema_label = prob_schema if prob_schema is not None else "missing"
                    print(
                        f"warning: skipping shard {os.path.basename(path)} "
                        f"(wdl_probs_schema={schema_label} != {_WDL_PROB_SCHEMA})"
                    )
                    return []
            elif expected_value_target == "wdl_q_z":
                print(
                    f"warning: skipping shard {os.path.basename(path)} "
                    "(missing wdl_probs for value_target=wdl_q_z)"
                )
                return []
            samples: list[Sample] = []
            for i in range(values.shape[0]):
                source_iter = int(source_iters[i]) if source_iters is not None else 0
                wdl = int(wdls[i]) if wdls is not None else WDL_UNLABELED
                row_wdl_probs = (
                    (
                        float(wdl_probs[i, 0]),
                        float(wdl_probs[i, 1]),
                        float(wdl_probs[i, 2]),
                    )
                    if wdl_probs is not None
                    else None
                )
                samples.append(
                    Sample(
                        planes=planes[i],
                        policy=policies[i],
                        player=bool(players[i]),
                        value=float(values[i]),
                        source_iter=source_iter,
                        wdl=wdl,
                        wdl_probs=row_wdl_probs,
                    )
                )
            return samples
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, KeyError) as exc:
        if _is_transport_disconnect(exc):
            raise
        print(f"warning: skipping unreadable shard {os.path.basename(path)} ({exc})")
        return []


# 0 = no shard cap: keep opening newest→oldest until the buffer target is full.
# A positive cap is only for tests / explicit overrides. The old default of 20
# (plus abort-on-Drive-disconnect) could leave a cold buffer after a partial
# remount and then silently train on it — that mode is what collapsed tip 621.
_REPLAY_WARM_MAX_SHARDS = 0
_REPLAY_WARM_MIN_FILL_RATIO = 0.85
_REPLAY_WARM_LIST_ATTEMPTS = 2
_REPLAY_WARM_SHARD_RETRIES = 2
# After Drive dies, FUSE often still listdir()'s ghost names that then ENOENT.
# Bail after this many consecutive missing/unreadable shards once we have begun.
_REPLAY_WARM_MAX_CONSECUTIVE_EMPTY = 8


class DriveDisconnectedError(RuntimeError):
    """Colab/Drive FUSE transport died while reading replay shards."""


def _is_incompatible_shard(
    path: str,
    *,
    expected_value_target: str | None = None,
) -> bool:
    """True iff *path* is readable but intentionally skipped for schema/recipe cutover."""
    try:
        with np.load(path) as data:
            if _shard_encoding_version(data) != ENCODING_VERSION:
                return True
            shard_vt = _shard_value_target(data)
            if (
                expected_value_target is not None
                and shard_vt is not None
                and shard_vt != expected_value_target
            ):
                return True
            if "wdl" in data and _shard_wdl_schema(data) != _WDL_SCHEMA:
                return True
            if "wdl_probs" in data and _shard_wdl_probs_schema(data) != _WDL_PROB_SCHEMA:
                return True
            if expected_value_target == "wdl_q_z" and "wdl_probs" not in data:
                return True
            return False
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, KeyError):
        return False


def _load_sample_shard_with_retry(
    path: str,
    *,
    expected_value_target: str | None = None,
    retries: int = _REPLAY_WARM_SHARD_RETRIES,
) -> list[Sample]:
    """Load one shard; retry brief FUSE blips, then fail closed on disconnect."""
    attempts = max(1, int(retries) + 1)
    last_exc: OSError | None = None
    for attempt in range(attempts):
        try:
            return _load_sample_shard(
                path, expected_value_target=expected_value_target
            )
        except OSError as exc:
            if not _is_transport_disconnect(exc):
                raise
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(0.05 * (attempt + 1))
    assert last_exc is not None
    raise DriveDisconnectedError(
        f"Drive disconnected while reading {os.path.basename(path)} ({last_exc}). "
        f"Remount Drive (Colab cell 5 / force remount) and re-run training. "
        f"Do not pass --allow-cold-buffer — that recreates the tip-621 cold-buffer dud."
    ) from last_exc


def _warm_replay_buffer(
    buffer: deque[Sample],
    ckpt_dir: str,
    replay_window: int,
    *,
    expected_value_target: str | None = None,
    max_shards: int = _REPLAY_WARM_MAX_SHARDS,
    max_source_iter: int | None = None,
) -> int:
    """Fill ``buffer`` from newest ``samples_iter_*.npz`` shards until full.

    Loads newest→oldest until ``min(maxlen, replay_window)`` samples are in hand
    (or shards are exhausted). A Drive/FUSE disconnect fails fast with
    ``DriveDisconnectedError`` instead of walking hundreds of ghost paths.
    """
    if replay_window <= 0:
        return 0
    maxlen = buffer.maxlen if buffer.maxlen is not None else replay_window
    target = min(maxlen, replay_window)
    if target <= 0:
        return 0

    chosen_chunks: list[list[Sample]] = []
    remaining = target
    tried: set[str] = set()
    opened = 0
    skipped_empty = 0
    consecutive_empty = 0

    for list_attempt in range(_REPLAY_WARM_LIST_ATTEMPTS):
        if remaining <= 0:
            break
        shards = _list_sample_shards(ckpt_dir)
        if max_source_iter is not None:
            shards = [
                path
                for path in shards
                if int(
                    os.path.basename(path)[
                        len(_SAMPLE_SHARD_PREFIX) : -len(_SAMPLE_SHARD_SUFFIX)
                    ]
                )
                <= max_source_iter
            ]
        recent = list(reversed(shards))
        if max_shards > 0:
            recent = recent[:max_shards]
        progress = False
        for path in recent:
            if remaining <= 0:
                break
            if path in tried:
                continue
            tried.add(path)
            try:
                shard_samples = _load_sample_shard_with_retry(
                    path, expected_value_target=expected_value_target
                )
            except DriveDisconnectedError as exc:
                loaded_so_far = target - remaining
                raise DriveDisconnectedError(
                    f"{exc} Already loaded {loaded_so_far}/{target} samples "
                    f"from {len(chosen_chunks)} shard(s) before disconnect."
                ) from exc
            opened += 1
            if not shard_samples:
                skipped_empty += 1
                if _is_incompatible_shard(
                    path, expected_value_target=expected_value_target
                ):
                    continue
                consecutive_empty += 1
                # After a partial FUSE death, listdir still returns names that
                # ENOENT — stop instead of spamming hundreds of warnings.
                if (
                    consecutive_empty >= _REPLAY_WARM_MAX_CONSECUTIVE_EMPTY
                    and chosen_chunks
                    and remaining > 0
                ):
                    newest = chosen_chunks[0][0].source_iter
                    oldest = chosen_chunks[-1][0].source_iter
                    raise RuntimeError(
                        f"replay warm-up hit {consecutive_empty} consecutive "
                        f"unreadable shards under {ckpt_dir} after loading "
                        f"{target - remaining}/{target} samples "
                        f"(source_iter {oldest}..{newest}). "
                        f"Drive mount is likely stale — remount and re-run; "
                        f"do not use --allow-cold-buffer."
                    )
                continue
            consecutive_empty = 0
            if len(shard_samples) > remaining:
                shard_samples = shard_samples[-remaining:]
            chosen_chunks.append(shard_samples)
            remaining -= len(shard_samples)
            progress = True
        if remaining <= 0:
            break
        if list_attempt + 1 < _REPLAY_WARM_LIST_ATTEMPTS and (
            progress or not tried
        ):
            # Cold FUSE mounts sometimes list only a subset on the first pass.
            print(
                f"warning: replay warm-up underfilled "
                f"({target - remaining}/{target}); re-listing shards "
                f"in {ckpt_dir}",
                flush=True,
            )
            time.sleep(0.1)

    loaded = 0
    for chunk in reversed(chosen_chunks):
        for sample in chunk:
            buffer.append(sample)
            loaded += 1
    if loaded:
        src_min = min(s.source_iter for s in buffer)
        src_max = max(s.source_iter for s in buffer)
        print(
            f"replay warm-up: loaded {loaded}/{target} samples from "
            f"{len(chosen_chunks)} shards "
            f"(opened={opened}, skipped_empty={skipped_empty}, "
            f"source_iter={src_min}..{src_max})",
            flush=True,
        )
    return loaded


def _require_warm_buffer_fill(
    loaded: int,
    *,
    replay_buffer_size: int,
    replay_window: int,
    start_iter: int,
    allow_cold: bool,
    ckpt_dir: str,
    min_fill_ratio: float = _REPLAY_WARM_MIN_FILL_RATIO,
) -> None:
    """On resume, refuse to train if shard warm-up left the buffer cold."""
    if allow_cold or start_iter <= 0:
        return
    target = min(int(replay_buffer_size), int(replay_window))
    if target <= 0:
        return
    need = int(math.ceil(float(min_fill_ratio) * target))
    if loaded >= need:
        return
    n_shards = len(_list_sample_shards(ckpt_dir))
    raise RuntimeError(
        f"resume warm-up loaded {loaded}/{target} samples "
        f"(need >={need}, {min_fill_ratio:.0%} of target) from {ckpt_dir} "
        f"({n_shards} shard file(s) visible). Refusing to train on a cold "
        f"replay buffer. If you saw Drive disconnect / ENOENT spam, remount "
        f"Drive and re-run — do not pass --allow-cold-buffer."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--reset-optimizer", action="store_true",
                        help="do not restore Adam state from checkpoint (fresh optimizer on resume)")
    parser.add_argument("--checkpoint-dir", default=None)
    # Per-iteration workload overrides (lower these for faster CPU iterations).
    parser.add_argument("--games", type=int, default=None, help="self-play games per iteration")
    parser.add_argument("--sims", type=int, default=None, help="MCTS sims/move")
    parser.add_argument(
        "--fast-sims", type=int, default=None,
        help="KataGo Playout Cap Randomization fast-ply sims (0=off; gates always disable)",
    )
    parser.add_argument(
        "--full-search-prob", type=float, default=None,
        help="KataGo PCR probability of full --sims search per ply in (0, 1] (default 1.0)",
    )
    parser.add_argument(
        "--fpu-reduction", type=float, default=None,
        help="MCTS FPU reduction for unvisited children (<0=legacy 0.0; >=0=parent_eval-r)",
    )
    parser.add_argument("--blocks", type=int, default=None, help="override ResNet tower blocks")
    parser.add_argument("--filters", type=int, default=None, help="override ResNet trunk filters")
    parser.add_argument(
        "--se-channels", type=int, default=None,
        help="Squeeze-and-Excitation bottleneck channels inside each ResBlock (0=off)",
    )
    parser.add_argument(
        "--policy-head", choices=("fc", "conv"), default=None,
        help="policy head type: legacy 'fc' or AlphaZero spatial 8x8x73 'conv'",
    )
    parser.add_argument(
        "--value-head", choices=("fc", "gap"), default=None,
        help="value head type: legacy 'fc' or spatial + global-average-pool 'gap'",
    )
    parser.add_argument(
        "--c-puct", type=float, default=None,
        help="MCTS PUCT exploration constant for self-play (gates keep Config default)",
    )
    parser.add_argument(
        "--dirichlet-epsilon", type=float, default=None,
        help="root Dirichlet noise mix for self-play (0=off noise mix; gates use add_noise=False)",
    )
    parser.add_argument(
        "--dirichlet-alpha", type=_positive_dirichlet_alpha, default=None,
        help="root Dirichlet concentration for self-play (>0; lower is sparser)",
    )
    parser.add_argument("--train-steps", type=int, default=None, help="optimizer steps per iteration")
    parser.add_argument("--max-game-moves", type=int, default=None,
                        help="self-play ply safety ceiling (default 10000; not a soft target)")
    parser.add_argument("--draw-penalty", type=float, default=None,
                        help="target for draw outcomes (C2 shaping)")
    parser.add_argument(
        "--value-target", choices=("outcome", "root_q", "q_z", "wdl_q_z"), default=None,
        help="self-play value labels: outcome, per-ply MCTS root Q, soft Q+Z, or soft WDL Q+Z blend",
    )
    parser.add_argument(
        "--policy-target", choices=("gumbel", "visits"), default=None,
        help="self-play policy targets: gumbel (min-max improved_policy) or visits (AlphaZero N / sum N)",
    )
    parser.add_argument(
        "--football-contempt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="exact Football 3-1-0 MaxN search contempt (both sides score W-L-c*D)",
    )
    parser.add_argument(
        "--sticky-checkmates",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Lc0-style rule-pure sticky mates: proven M1 children capture all PUCT traffic",
    )
    parser.add_argument(
        "--root-policy-temp", type=float, default=None,
        help="root prior softmax temperature during noisy self-play (>1 softens priors; default 1.0)",
    )
    parser.add_argument(
        "--opening-root-policy-temp", type=float, default=None,
        help="early-ply root prior softmax temperature override during noisy self-play (default 1.0)",
    )
    parser.add_argument(
        "--opening-root-policy-plies", type=int, default=None,
        help="number of opening plies (move_count < this) using --opening-root-policy-temp (0 = disabled)",
    )
    parser.add_argument(
        "--sample-from-visits",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="blunder-free opening exploration: sample moves strictly from root visit counts",
    )
    parser.add_argument(
        "--exploration-moves", type=int, default=None,
        help="sample moves during first N plies in self-play, then argmax (default 20)",
    )
    parser.add_argument(
        "--value-q-ratio", type=float, default=None,
        help="weight on root_q when --value-target q_z (1=pure Q, 0=pure Z; default 0.5)",
    )
    parser.add_argument(
        "--value-coef", type=float, default=None,
        help="multiply value_loss in total loss (default 1.0; e.g. 1.5 up-weights value)",
    )
    parser.add_argument(
        "--wdl-head",
        action="store_true",
        help="enable optional terminal WDL aux head (legacy upgrade requires --reset-optimizer)",
    )
    parser.add_argument(
        "--wdl-coef", type=float, default=None,
        help="WDL cross-entropy weight in total loss (default 0; requires wdl_head)",
    )
    parser.add_argument(
        "--policy-surprise-data-weight", type=float, default=None,
        help="KataGo-style self-play write weight α in [0,1] (0=off, 0.5=half∝KL)",
    )
    parser.add_argument("--resign-threshold", type=float, default=None,
                        help="enable resignation when root value <= threshold")
    parser.add_argument("--resign-plies", type=int, default=None,
                        help="consecutive plies below threshold before resignation")
    parser.add_argument("--resign-min-moves", type=int, default=None,
                        help="minimum plies before resignation can trigger")
    parser.add_argument("--light", action="store_true",
                        help="CPU-friendly preset: small net, few games/sims")
    parser.add_argument("--gpu", action="store_true",
                        help="GPU preset: larger net, more games/sims per iteration")
    parser.add_argument("--save-every", type=int, default=5,
                        help="also save a numbered checkpoint every N iterations (0 = off)")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="concurrent self-play games to batch on GPU")
    parser.add_argument("--selfplay-workers", type=int, default=1,
                        help="parallel self-play worker processes (spawn); 1 = single process")
    parser.add_argument(
        "--central-inference", action=argparse.BooleanOptionalAction, default=None,
        help="route multi-worker CUDA self-play through one parent-owned CUDA evaluator",
    )
    parser.add_argument("--replay-window", type=int, default=None,
                        help="max persisted replay samples kept on disk")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="override training minibatch size")
    parser.add_argument("--replay-buffer", type=int, default=None,
                        help="override in-memory replay buffer size")
    parser.add_argument(
        "--allow-cold-buffer",
        action="store_true",
        help="on resume, allow training even if shard warm-up filled <85% of "
             "min(replay_buffer, replay_window); default is to abort",
    )
    parser.add_argument("--gate-every", type=int, default=0,
                        help="run strength gate every N iterations (0 = off)")
    parser.add_argument("--gate-games", type=int, default=30,
                        help="games per strength gate (current net vs checkpoint N iters ago)")
    parser.add_argument("--gate-sims", type=int, default=None,
                        help="override sims/move for gate matches (defaults to self-play sims)")
    parser.add_argument("--gate-exploration-moves", type=int, default=10,
                        help="sample moves for first N plies in gate games "
                             "(counts from start, including book plies; use 0 with masters book)")
    parser.add_argument(
        "--gate-openings",
        type=str,
        default="masters",
        help="gate opening book: 'masters' (default prefix-free top-128), 'none', or TSV path",
    )
    parser.add_argument("--gate-anchor-iter", type=int, default=60,
                        help="also gate vs this frozen checkpoint iter (0 = off)")
    parser.add_argument("--gate-anchor-games", type=int, default=30,
                        help="games for anchor checkpoint gate")
    parser.add_argument("--quick-eval-games", type=int, default=0,
                        help="lightweight eval games each iter vs iter-lag snapshot (0 = off)")
    parser.add_argument("--quick-eval-lag", type=int, default=10,
                        help="compare current net to checkpoint at iter minus this lag")
    parser.add_argument("--lr", type=float, default=None,
                        help="override learning rate")
    parser.add_argument("--lr-min", type=float, default=None,
                        help="minimum learning rate for cosine schedule")
    parser.add_argument("--lr-total-iters", type=int, default=None,
                        help="iterations spanned by cosine decay")
    parser.add_argument("--lr-warmup-iters", type=int, default=None,
                        help="iterations before cosine decay begins (also short warmup ramp if small)")
    parser.add_argument("--grad-clip", type=float, default=None,
                        help="gradient clip norm (default: cfg.train.grad_clip_norm)")
    parser.add_argument("--syzygy-path", type=str, default=None,
                        help="path to Syzygy WDL tablebase directory for self-play adjudication")
    parser.add_argument("--move-temperature", type=float, default=1.0,
                        help="early-ply move sampling temperature (1.0 = off)")
    parser.add_argument("--move-temperature-plies", type=int, default=0,
                        help="apply move temperature for first N plies (0 = disabled)")
    parser.add_argument(
        "--random-opening-plies", type=int, default=None,
        help="self-play only: force first N plies with uniform-random legal moves "
             "(0=off; prefix writes no training samples; gates keep their own book)",
    )
    parser.add_argument(
        "--random-opening-probability",
        type=float,
        default=None,
        help="fraction of self-play games receiving the uniform-legal prefix "
             "(default 1.0 preserves all-games behavior)",
    )
    parser.add_argument(
        "--reuse-tree",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="reuse chosen child's MCTS subtree across consecutive self-play plies "
             "(default: off; dual-net gates always disable)",
    )
    args = parser.parse_args()

    # Fall back to CPU if CUDA was requested but isn't available in this runtime.
    # This also lets torch.load map CUDA-saved checkpoints onto the CPU.
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("warning: CUDA requested but not available; falling back to --device cpu")
        args.device = "cpu"
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    if args.gate_sims is not None and args.gate_sims <= 0:
        raise ValueError("--gate-sims must be >= 1")
    if args.selfplay_workers < 1:
        raise ValueError("--selfplay-workers must be >= 1")
    central_inference = (
        args.central_inference
        if args.central_inference is not None
        else args.device.startswith("cuda") and args.selfplay_workers > 1
    )
    if central_inference and (
        not args.device.startswith("cuda") or args.selfplay_workers <= 1
    ):
        print("warning: central inference requires CUDA and multiple workers; using direct batching")
        central_inference = False

    cfg = Config()
    if args.checkpoint_dir:
        cfg.train.checkpoint_dir = args.checkpoint_dir
    if args.light:
        cfg.net.blocks, cfg.net.filters = 4, 48
        cfg.train.games_per_iteration = 6
        cfg.train.selfplay_concurrency = 4
        cfg.train.train_steps_per_iteration = 80
        cfg.train.sims_per_move = 48
    if args.gpu:
        cfg.net.blocks, cfg.net.filters = 8, 96
        cfg.train.games_per_iteration = 64
        cfg.train.selfplay_concurrency = 64
        cfg.train.train_steps_per_iteration = 400
        cfg.train.sims_per_move = 100
    if args.blocks is not None:
        if args.blocks <= 0:
            raise ValueError("--blocks must be >= 1")
        cfg.net.blocks = int(args.blocks)
    if args.filters is not None:
        if args.filters <= 0:
            raise ValueError("--filters must be >= 1")
        cfg.net.filters = int(args.filters)
    if args.se_channels is not None:
        if args.se_channels < 0:
            raise ValueError("--se-channels must be >= 0")
        cfg.net.se_channels = int(args.se_channels)
    if args.policy_head is not None:
        cfg.net.policy_head = str(args.policy_head)
    if args.value_head is not None:
        cfg.net.value_head = str(args.value_head)
    if args.games is not None:
        cfg.train.games_per_iteration = args.games
    if args.train_steps is not None:
        cfg.train.train_steps_per_iteration = args.train_steps
    if args.sims is not None:
        cfg.train.sims_per_move = args.sims
        # Keep analyze/UCI default aligned with training sims (gates pass sims= explicitly).
        cfg.mcts.simulations = args.sims
    if args.fast_sims is not None:
        if args.fast_sims < 0:
            raise ValueError("--fast-sims must be >= 0")
        cfg.train.fast_sims = int(args.fast_sims)
    if args.full_search_prob is not None:
        prob = float(args.full_search_prob)
        if not 0.0 <= prob <= 1.0:
            raise ValueError("--full-search-prob must be in [0, 1]")
        cfg.train.full_search_prob = prob
    if cfg.train.fast_sims > 0 and cfg.train.full_search_prob <= 0.0:
        raise ValueError("--full-search-prob must be > 0 when --fast-sims > 0")
    if args.fpu_reduction is not None:
        cfg.mcts.fpu_reduction = float(args.fpu_reduction)
    if args.reuse_tree is not None:
        cfg.train.reuse_tree = bool(args.reuse_tree)
    if args.c_puct is not None:
        if float(args.c_puct) <= 0.0:
            raise ValueError("--c-puct must be > 0")
        cfg.mcts.c_puct = float(args.c_puct)
    if args.dirichlet_epsilon is not None:
        eps = float(args.dirichlet_epsilon)
        if not 0.0 <= eps <= 1.0:
            raise ValueError("--dirichlet-epsilon must be in [0, 1]")
        cfg.mcts.dirichlet_epsilon = eps
    if args.dirichlet_alpha is not None:
        cfg.mcts.dirichlet_alpha = args.dirichlet_alpha
    if args.concurrency is not None:
        cfg.train.selfplay_concurrency = args.concurrency
    if args.replay_window is not None:
        cfg.train.replay_window = args.replay_window
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    if args.replay_buffer is not None:
        cfg.train.replay_buffer_size = args.replay_buffer
    if args.lr is not None:
        cfg.train.learning_rate = args.lr
    if args.lr_min is not None:
        cfg.train.lr_min = args.lr_min
    if args.lr_total_iters is not None:
        cfg.train.lr_total_iters = args.lr_total_iters
    if args.lr_warmup_iters is not None:
        cfg.train.lr_warmup_iters = args.lr_warmup_iters
    if args.grad_clip is not None:
        cfg.train.grad_clip_norm = args.grad_clip
    if args.syzygy_path:
        cfg.train.syzygy_path = args.syzygy_path
    if args.max_game_moves is not None:
        cfg.train.max_game_moves = args.max_game_moves
    if args.draw_penalty is not None:
        cfg.train.draw_penalty = args.draw_penalty
    if args.value_target is not None:
        cfg.train.value_target = args.value_target
    if args.policy_target is not None:
        cfg.train.policy_target = args.policy_target
    if args.football_contempt is not None:
        cfg.mcts.football_contempt = bool(args.football_contempt)
    if args.sticky_checkmates is not None:
        cfg.mcts.sticky_checkmates = bool(args.sticky_checkmates)
    if args.root_policy_temp is not None:
        if float(args.root_policy_temp) <= 0.0:
            raise ValueError("--root-policy-temp must be > 0")
        cfg.mcts.root_policy_temp = float(args.root_policy_temp)
    if args.opening_root_policy_temp is not None:
        if float(args.opening_root_policy_temp) <= 0.0:
            raise ValueError("--opening-root-policy-temp must be > 0")
        cfg.train.opening_root_policy_temp = float(args.opening_root_policy_temp)
    if args.opening_root_policy_plies is not None:
        if int(args.opening_root_policy_plies) < 0:
            raise ValueError("--opening-root-policy-plies must be >= 0")
        cfg.train.opening_root_policy_plies = int(args.opening_root_policy_plies)
    if args.sample_from_visits is not None:
        cfg.train.sample_from_visits = bool(args.sample_from_visits)
    if args.exploration_moves is not None:
        if int(args.exploration_moves) < 0:
            raise ValueError("--exploration-moves must be >= 0")
        cfg.train.exploration_moves = int(args.exploration_moves)
    if args.value_q_ratio is not None:
        cfg.train.value_q_ratio = float(args.value_q_ratio)
    if not 0.0 <= cfg.train.value_q_ratio <= 1.0:
        raise ValueError("--value-q-ratio must be in [0, 1]")
    if args.value_coef is not None:
        cfg.train.value_coef = float(args.value_coef)
    if cfg.train.value_coef < 0.0:
        raise ValueError("--value-coef must be >= 0")
    if args.wdl_head:
        cfg.net.wdl_head = True
    if args.wdl_coef is not None:
        cfg.train.wdl_coef = float(args.wdl_coef)
    if cfg.train.wdl_coef < 0.0:
        raise ValueError("--wdl-coef must be >= 0")
    if args.policy_surprise_data_weight is not None:
        cfg.train.policy_surprise_data_weight = float(args.policy_surprise_data_weight)
    if not 0.0 <= cfg.train.policy_surprise_data_weight <= 1.0:
        raise ValueError("--policy-surprise-data-weight must be in [0, 1]")
    if args.resign_threshold is not None:
        cfg.train.resign_threshold = args.resign_threshold
    if args.resign_plies is not None:
        cfg.train.resign_plies = args.resign_plies
    if args.resign_min_moves is not None:
        cfg.train.resign_min_moves = args.resign_min_moves
    cfg.train.move_temperature = float(args.move_temperature)
    cfg.train.move_temperature_plies = max(0, int(args.move_temperature_plies))
    if args.random_opening_plies is not None:
        cfg.train.random_opening_plies = max(0, int(args.random_opening_plies))
    if args.random_opening_probability is not None:
        cfg.train.random_opening_probability = float(args.random_opening_probability)
    if not 0.0 <= cfg.train.random_opening_probability <= 1.0:
        raise ValueError("--random-opening-probability must be in [0, 1]")
    args.gate_exploration_moves = max(0, int(args.gate_exploration_moves))
    from engine.openings import load_default_gate_openings, load_opening_book

    gate_openings_spec = str(args.gate_openings or "none").strip()
    if gate_openings_spec.lower() in {"", "none", "off"}:
        gate_openings: list[list[str]] | None = None
    elif gate_openings_spec.lower() == "masters":
        gate_openings = load_default_gate_openings()
    else:
        gate_openings = load_opening_book(gate_openings_spec)
    # Keep self-play search contempt aligned with the draw target shaping.
    cfg.mcts.draw_contempt = cfg.train.draw_penalty

    # When resuming, the checkpoint's own architecture wins over the CLI preset
    # (you cannot change net size mid-training). To train a fresh net of a
    # different size, resume from an empty folder instead.
    start_iter = 0
    state = None
    if args.resume and os.path.exists(args.resume):
        state = torch.load(args.resume, map_location=args.device)
        ckpt_encoding_version = 1
        ckpt_value_target: str | None = None
        if isinstance(state, dict):
            ckpt_encoding_version = int(state.get("encoding_version", 1))
            raw_vt = state.get("value_target")
            if raw_vt is not None:
                ckpt_value_target = str(raw_vt)
        if ckpt_encoding_version != ENCODING_VERSION:
            raise ValueError(
                f"checkpoint encoding version {ckpt_encoding_version} does not match "
                f"current encoding version {ENCODING_VERSION}; start with a fresh "
                f"--checkpoint-dir for this encoding"
            )
        _require_value_target_compat(
            cfg.train.value_target,
            ckpt_value_target,
            source=f"checkpoint {args.resume}",
            require_explicit_for_legacy=True,
            explicit_cli=args.value_target is not None,
        )
        # Missing net stamp ⇒ legacy (False) for the WDL upgrade guard.
        checkpoint_wdl_head = _checkpoint_wdl_head(state)
        _require_wdl_upgrade_reset(
            cli_wdl_head=bool(args.wdl_head),
            checkpoint_wdl_head=checkpoint_wdl_head,
            reset_optimizer=bool(args.reset_optimizer),
            resuming=True,
        )
        if isinstance(state, dict) and "net" in state:
            ckpt_net = NetConfig(**state["net"])
            if args.wdl_head and not ckpt_net.wdl_head:
                ckpt_net.wdl_head = True
            # Stamped WDL architecture wins over a missing CLI flag (no silent downgrade).
            cfg.net = ckpt_net
        if (
            isinstance(state, dict)
            and "wdl_coef" in state
            and args.wdl_coef is None
        ):
            cfg.train.wdl_coef = float(state["wdl_coef"])
    if cfg.train.wdl_coef > 0.0 and not cfg.net.wdl_head:
        raise ValueError(
            "--wdl-coef > 0 requires --wdl-head or a WDL-stamped checkpoint"
        )
    if cfg.train.value_target == "wdl_q_z" and not cfg.net.wdl_head:
        raise ValueError(
            "--value-target wdl_q_z requires --wdl-head or a WDL-stamped checkpoint"
        )
    # Banner after resume restore so wdl_head/wdl_coef/net match actual training.
    print(
        "config: "
        f"net={cfg.net.blocks}x{cfg.net.filters}"
        f"(se={cfg.net.se_channels},p={cfg.net.policy_head},v={cfg.net.value_head}) "
        f"games={cfg.train.games_per_iteration} "
        f"steps={cfg.train.train_steps_per_iteration} "
        f"sims={cfg.mcts.simulations} "
        f"fast_sims={cfg.train.fast_sims}@{cfg.train.full_search_prob:.2f} "
        f"reuse_tree={int(cfg.train.reuse_tree)} "
        f"c_puct={cfg.mcts.c_puct:.3f} "
        f"fpu_reduction={cfg.mcts.fpu_reduction:.2f} "
        f"dirichlet_alpha={cfg.mcts.dirichlet_alpha:.3f} "
        f"dirichlet_epsilon={cfg.mcts.dirichlet_epsilon:.3f} "
        f"concurrency={cfg.train.selfplay_concurrency} "
        f"selfplay_workers={args.selfplay_workers} "
        f"central_inference={'on' if central_inference else 'off'} "
        f"max_moves={cfg.train.max_game_moves} "
        f"lr={cfg.train.learning_rate:.6f} "
        f"lr_min={cfg.train.lr_min:.6f} "
        f"lr_warmup_iters={cfg.train.lr_warmup_iters} "
        f"lr_total_iters={cfg.train.lr_total_iters} "
        f"tb_max_pieces={cfg.train.tb_max_pieces} "
        f"syzygy_path={cfg.train.syzygy_path or 'off'} "
        f"draw_penalty={cfg.train.draw_penalty:.3f} "
        f"football_contempt={int(cfg.mcts.football_contempt)} "
        f"sticky_checkmates={int(cfg.mcts.sticky_checkmates)} "
        f"root_policy_temp={cfg.mcts.root_policy_temp:.2f} "
        f"opening_root_policy_temp={cfg.train.opening_root_policy_temp:.2f}@{cfg.train.opening_root_policy_plies} "
        f"sample_from_visits={int(cfg.train.sample_from_visits)} "
        f"exploration_moves={cfg.train.exploration_moves} "
        f"value_target={cfg.train.value_target} "
        f"policy_target={cfg.train.policy_target} "
        f"value_q_ratio={cfg.train.value_q_ratio:.3f} "
        f"value_coef={cfg.train.value_coef:.3f} "
        f"wdl_head={int(cfg.net.wdl_head)} "
        f"wdl_coef={cfg.train.wdl_coef:.3f} "
        f"policy_surprise_data_weight={cfg.train.policy_surprise_data_weight:.3f} "
        f"resign_threshold={cfg.train.resign_threshold:.3f} "
        f"resign_plies={cfg.train.resign_plies} "
        f"resign_min_moves={cfg.train.resign_min_moves} "
        f"move_temperature={cfg.train.move_temperature:.3f} "
        f"move_temperature_plies={cfg.train.move_temperature_plies} "
        f"random_opening_plies={cfg.train.random_opening_plies} "
        f"random_opening_probability={cfg.train.random_opening_probability:.3f} "
        f"gate_games={args.gate_games} "
        f"gate_sims={args.gate_sims if args.gate_sims is not None else 'match-selfplay'} "
        f"gate_exploration_moves={args.gate_exploration_moves} "
        f"gate_openings={gate_openings_spec}"
        f"{f'({len(gate_openings)} lines)' if gate_openings else ''} "
        f"gate_anchor_iter={args.gate_anchor_iter} "
        f"quick_eval_games={args.quick_eval_games} "
        f"quick_eval_lag={args.quick_eval_lag}"
    )
    step_metrics_path = os.path.join(cfg.train.checkpoint_dir, "metrics_steps.csv")
    print(f"step metrics: {step_metrics_path}")
    net = ChessNet(cfg.net).to(args.device)
    if state is not None:
        model_state = state["model"] if isinstance(state, dict) and "model" in state else state
        _load_matching_state_dict(net, model_state, label="resume load")
        start_iter = int(state.get("iteration", -1)) + 1
        print(f"resumed from {args.resume} at iteration {start_iter} "
              f"(net: {cfg.net.blocks}x{cfg.net.filters} "
              f"wdl_head={int(cfg.net.wdl_head)})")
    if args.device.startswith("cuda"):
        net = net.to(memory_format=torch.channels_last)
        if hasattr(torch, "compile"):
            net = torch.compile(net, dynamic=True)
        else:
            print("warning: torch.compile is unavailable in this runtime; continuing without compile")

    optimizer = build_adamw(
        net, lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay
    )
    if (state is not None and isinstance(state, dict) and "optimizer" in state
            and not args.reset_optimizer):
        if _load_optimizer_state_compat(optimizer, state["optimizer"]):
            print("resumed optimizer state")
    elif args.reset_optimizer:
        print("reset optimizer state (fresh Adam)")
    scaler: torch.cuda.amp.GradScaler | None = None
    if args.device.startswith("cuda"):
        scaler = torch.cuda.amp.GradScaler()
    buffer: deque[Sample] = deque(maxlen=cfg.train.replay_buffer_size)
    loaded = _warm_replay_buffer(
        buffer,
        cfg.train.checkpoint_dir,
        cfg.train.replay_window,
        expected_value_target=cfg.train.value_target,
        max_source_iter=start_iter - 1 if start_iter > 0 else None,
    )
    _require_warm_buffer_fill(
        loaded,
        replay_buffer_size=cfg.train.replay_buffer_size,
        replay_window=cfg.train.replay_window,
        start_iter=start_iter,
        allow_cold=bool(args.allow_cold_buffer),
        ckpt_dir=cfg.train.checkpoint_dir,
    )
    if loaded:
        print(f"warmed replay buffer with {loaded} samples from shard files")
    elif start_iter > 0:
        print(
            "warning: resume warm-up loaded 0 samples "
            f"(checkpoint_dir={cfg.train.checkpoint_dir})",
            flush=True,
        )

    tablebase = None
    if cfg.train.syzygy_path:
        if not os.path.isdir(cfg.train.syzygy_path):
            raise ValueError(f"Syzygy path does not exist or is not a directory: {cfg.train.syzygy_path}")
        tablebase = chess.syzygy.open_tablebase(cfg.train.syzygy_path)
        print(f"syzygy: enabled ({cfg.train.syzygy_path})")

    if args.selfplay_workers == 1:
        stale_worker_weights = os.path.join(cfg.train.checkpoint_dir, "_worker_net.pt")
        if os.path.isfile(stale_worker_weights):
            os.remove(stale_worker_weights)

    # Hoist: NetEvaluator holds a live reference to net (no weight snapshot), so
    # in-place updates from training are always visible; construct once to avoid
    # pinned-memory re-allocation on every iteration.
    evaluator = NetEvaluator(net, device=args.device)
    selfplay_pool: SelfplayWorkerPool | None = None
    if args.selfplay_workers > 1:
        selfplay_pool = SelfplayWorkerPool(
            workers=args.selfplay_workers,
            net_cfg=cfg.net,
            device=args.device,
            syzygy_path=cfg.train.syzygy_path,
            inference=InferenceSettings(
                enabled=central_inference,
                max_batch_size=max(160, cfg.train.selfplay_concurrency),
                graph_buckets=CudaBatchExecutor.BUCKETS,
            ),
        )

    try:
        for local_it in range(args.iterations):
            it = start_iter + local_it
            current_lr = _lr_for_iteration(cfg, it)
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr
            sims = cfg.train.sims_per_move

            t0 = time.time()
            new_samples = 0
            iteration_samples: list[Sample] = []
            termination_counts: Counter[str] = Counter()
            game_lengths: list[int] = []
            game_outcomes: list[int] = []
            first_moves: list[str] = []
            free_moves: list[str] = []
            prefix_plies = int(cfg.train.random_opening_plies)
            n_games = cfg.train.games_per_iteration
            game_bar = tqdm(total=n_games, desc=f"iter {it} self-play", unit="game", leave=False)

            def _tag_source_iter(samples: list[Sample]) -> None:
                for s in samples:
                    s.source_iter = it

            pcr_active = (
                int(cfg.train.fast_sims) > 0
                and float(cfg.train.full_search_prob) < 1.0
            )

            def _on_game(game: GameResult) -> None:
                nonlocal new_samples
                _tag_source_iter(game.samples)
                # Keep ply-length metrics on played plies (PCR only records full-search plies).
                game_len = (
                    max(0, len(game.moves) - game.opening_prefix_plies)
                    if pcr_active
                    else len(game.samples)
                )
                game_lengths.append(game_len)
                train_samples = expand_samples_by_policy_surprise(
                    game.samples, cfg.train.policy_surprise_data_weight,
                )
                buffer.extend(train_samples)
                iteration_samples.extend(train_samples)
                new_samples += len(train_samples)
                termination_counts[game.termination] += 1
                game_outcomes.append(_winner_of(game))
                if game.moves:
                    first_moves.append(game.moves[0])  # White first ply
                if prefix_plies > 0:
                    free = diversity_move_uci(game.moves, game.opening_prefix_plies)
                    if free is not None:
                        free_moves.append(free)
                game_bar.set_postfix(moves=len(game.samples), buffer=len(buffer))
                game_bar.update(1)

            if selfplay_pool is not None:
                worker_weights_path: str | None = None
                if not central_inference:
                    worker_weights_path = os.path.join(cfg.train.checkpoint_dir, "_worker_net.pt")
                    os.makedirs(cfg.train.checkpoint_dir or ".", exist_ok=True)
                    model_module = getattr(net, "_orig_mod", net)
                    torch.save({"model": model_module.state_dict()}, worker_weights_path)

                def _parallel_selfplay_progress(completed: int) -> None:
                    _tqdm_sync_progress(game_bar, completed)

                (
                    parallel_samples,
                    parallel_terms,
                    parallel_lengths,
                    parallel_outcomes,
                    parallel_first,
                    parallel_free,
                ) = selfplay_pool.run(
                    cfg,
                    worker_weights_path,
                    simulations=sims,
                    num_games=n_games,
                    on_progress=_parallel_selfplay_progress,
                    evaluator=evaluator if central_inference else None,
                )
                buffer.extend(parallel_samples)
                iteration_samples = parallel_samples
                new_samples = len(parallel_samples)
                _tag_source_iter(parallel_samples)
                termination_counts = Counter(parallel_terms)
                game_lengths = parallel_lengths
                game_outcomes = parallel_outcomes
                first_moves = list(parallel_first)
                free_moves = list(parallel_free)
                _tqdm_sync_progress(game_bar, n_games)
            else:
                play_games_batched(
                    evaluator,
                    cfg,
                    simulations=sims,
                    num_games=n_games,
                    concurrency=cfg.train.selfplay_concurrency,
                    on_game_finished=_on_game,
                    tablebase=tablebase,
                )
            game_bar.close()
            selfplay_dt = time.time() - t0
            if local_it == 0 and args.device.startswith("cuda"):
                pp = int(
                    selfplay_pool is None
                    and _pingpong_enabled()
                    and n_games >= 2
                    and cfg.train.selfplay_concurrency >= 2
                    and evaluator.supports_async_legal_eval
                )
                print(
                    f"inference: {evaluator.inference_backend_summary()} pingpong={pp}",
                    flush=True,
                )
            gpu_util_pct = _read_gpu_util_pct() if args.device.startswith("cuda") else float("nan")
            buffer_min_iter, buffer_max_iter = _buffer_iter_range(buffer)

            _save_sample_shard(
                cfg.train.checkpoint_dir,
                it,
                iteration_samples,
                value_target=cfg.train.value_target,
            )
            # Always log White's first ply (forced-random when prefix is on — expect high H).
            _log_first_move_metrics(
                cfg.train.checkpoint_dir, it, summarize_first_moves(first_moves),
            )
            # With a forced prefix, also log the first MCTS-chosen reply (often Black).
            if prefix_plies > 0:
                _log_first_move_metrics(
                    cfg.train.checkpoint_dir,
                    it,
                    summarize_first_moves(free_moves),
                    filename="metrics_first_free_moves.csv",
                    label="first-free-moves",
                )

            net.train()
            step_metrics: dict[str, list[float]] = {}
            step_rows: list[tuple[int, dict[str, float]]] = []
            t_train = time.time()
            target_fill = min(cfg.train.replay_buffer_size, cfg.train.replay_window)
            effective_train_steps = 0
            if len(buffer) >= cfg.train.batch_size:
                # Snapshot buffer once; random.sample on a deque is O(N) per call.
                sample_pool = list(buffer)
                effective_train_steps = _effective_train_steps(
                    cfg.train.train_steps_per_iteration,
                    len(sample_pool),
                    target_fill,
                )
                train_bar = tqdm(range(effective_train_steps),
                                 desc=f"iter {it} train", unit="step", leave=False)
                for step in train_bar:
                    batch = random.sample(sample_pool, cfg.train.batch_size)
                    step_result = train_step(
                        net, optimizer, batch, args.device, scaler=scaler,
                        grad_clip=cfg.train.grad_clip_norm,
                        value_coef=cfg.train.value_coef,
                        wdl_coef=cfg.train.wdl_coef,
                    )
                    for name, value in step_result.items():
                        step_metrics.setdefault(name, []).append(value)
                    step_rows.append((int(step), step_result))
                    postfix = {
                        "p": f"{step_result['policy_loss']:.3f}",
                        "v": f"{step_result['value_loss']:.3f}",
                        "g": f"{step_result['grad_norm']:.2f}",
                    }
                    if cfg.net.wdl_head and cfg.train.wdl_coef > 0.0:
                        postfix["wdl"] = f"{step_result['wdl_loss']:.3f}"
                        postfix["wdl_acc"] = f"{step_result['wdl_accuracy']:.2f}"
                    train_bar.set_postfix(**postfix)
            train_dt = time.time() - t_train
            _flush_step_metrics(cfg.train.checkpoint_dir, it, step_rows)
            net.eval()
            evaluator.invalidate_graphs()

            save_checkpoint(net, cfg, os.path.join(cfg.train.checkpoint_dir, "latest.pt"), it,
                            optimizer=optimizer)
            if args.save_every and it % args.save_every == 0:
                snap = os.path.join(cfg.train.checkpoint_dir, f"ckpt_iter_{it:04d}.pt")
                save_checkpoint(net, cfg, snap, it, optimizer=optimizer)

            def _mean_metric(name: str) -> float:
                values = step_metrics.get(name)
                return float(np.mean(values)) if values else float("nan")

            dt = time.time() - t0
            pl = _mean_metric("policy_loss")
            policy_kl = _mean_metric("policy_kl")
            vl = _mean_metric("value_loss")
            policy_entropy = _mean_metric("policy_entropy")
            value_sign_acc = _mean_metric("value_sign_acc")
            policy_top1_agree = _mean_metric("policy_top1_agree")
            grad_norm = _finite_median(step_metrics.get("grad_norm", []))
            wdl_loss_mean = _mean_metric("wdl_loss")
            wdl_accuracy_mean = _mean_metric("wdl_accuracy")
            wdl_labeled_fraction_mean = _mean_metric("wdl_labeled_fraction")

            total_games = len(game_lengths)
            white_wins = sum(1 for o in game_outcomes if o == 1)
            black_wins = sum(1 for o in game_outcomes if o == -1)
            draws_or_other = total_games - white_wins - black_wins
            mean_game_len = float(np.mean(game_lengths)) if game_lengths else float("nan")
            decisive_games = (
                termination_counts.get("checkmate", 0)
                + termination_counts.get("resign", 0)
                + termination_counts.get("tablebase_win", 0)
            )
            decisive_rate = decisive_games / total_games if total_games else float("nan")
            white_win_rate = white_wins / total_games if total_games else float("nan")
            draw_rate = draws_or_other / total_games if total_games else float("nan")
            max_moves_trunc_rate = (
                termination_counts.get("max_moves", 0) / total_games if total_games else float("nan")
            )
            value_targets = np.array([s.value for s in iteration_samples], dtype=np.float32)
            value_mean = float(value_targets.mean()) if value_targets.size else float("nan")
            value_std = float(value_targets.std()) if value_targets.size else float("nan")

            winrate_quick = float("nan")
            if args.quick_eval_games > 0 and it > args.quick_eval_lag:
                quick_it = it - args.quick_eval_lag
                quick_snapshot = _snapshot_at_iter(cfg.train.checkpoint_dir, quick_it)
                if quick_snapshot is not None:
                    try:
                        quick_net = _load_net_from_snapshot(quick_snapshot, cfg, args.device)
                        if quick_net is not None:
                            quick_sims = args.gate_sims if args.gate_sims is not None else sims
                            quick_metrics = play_match(
                                net,
                                quick_net,
                                cfg,
                                n_games=args.quick_eval_games,
                                sims=quick_sims,
                                device=args.device,
                                exploration_moves=args.gate_exploration_moves,
                                tablebase=tablebase,
                                sprt=False,
                                openings=gate_openings,
                            )
                            winrate_quick = float(quick_metrics["winrate"])
                    except Exception as exc:
                        print(f"quick eval iter {it}: failed ({exc})", flush=True)

            term_summary = ", ".join(f"{k}:{v}" for k, v in sorted(termination_counts.items()))
            wdl_progress = ""
            if cfg.net.wdl_head:
                wdl_progress = (
                    f" | wdl_coef {cfg.train.wdl_coef:.3f}"
                    f" | wdl_loss {wdl_loss_mean:.3f}"
                    f" | wdl_acc {wdl_accuracy_mean:.3f}"
                    f" | wdl_lbl {wdl_labeled_fraction_mean:.3f}"
                )
            print(f"iter {it:3d} | sims {sims:3d} | games {cfg.train.games_per_iteration} "
                  f"| samples {new_samples:4d} | buffer {len(buffer):6d} "
                  f"| policy_loss {pl:.3f} | kl {policy_kl:.3f} | value_loss {vl:.3f} "
                  f"| ent {policy_entropy:.3f} | sign_acc {value_sign_acc:.3f} "
                  f"| lr {current_lr:.3e} "
                  f"| decisive {decisive_rate:.3f} "
                  f"| ends {term_summary}"
                  f"{wdl_progress} "
                  f"| selfplay {selfplay_dt:.1f}s train {train_dt:.1f}s"
                  f"| {dt:.1f}s", flush=True)
            try:
                _sp_board = chess.Board()
                _sp_legal = legal_move_indices(_sp_board)
                if evaluator.has_wdl:
                    _sp_logits, _sp_wdl = evaluator.evaluate_wdl(_sp_board)
                    _sp_wdl_txt = (
                        f" wdl={float(_sp_wdl[0]):.2f}/{float(_sp_wdl[1]):.2f}/{float(_sp_wdl[2]):.2f}"
                    )
                else:
                    _sp_logits, _sp_v = evaluator.evaluate(_sp_board)
                    _sp_wdl_txt = f" v={float(_sp_v):+.2f}"
                _sp_idxs = list(_sp_legal.keys())
                _sp_raw = np.take(_sp_logits, _sp_idxs).astype(np.float64)
                _sp_raw -= _sp_raw.max()
                _sp_p = np.exp(_sp_raw)
                _sp_p /= _sp_p.sum()
                _sp_h = float(-np.sum(_sp_p * np.log(np.clip(_sp_p, 1e-12, None))))
                _sp_top = sorted(
                    zip(_sp_p, (_sp_legal[i].uci() for i in _sp_idxs)),
                    reverse=True,
                )[:4]
                _sp_top_txt = " ".join(f"{mv}:{pr:.2f}" for pr, mv in _sp_top)
                print(
                    f"  startpos prior: H={_sp_h:.2f} top=[{_sp_top_txt}]{_sp_wdl_txt}",
                    flush=True,
                )
            except Exception:
                pass

            # Log training metrics before the gate so OOM during gating still
            # preserves this iteration's row (winrate_vs_prev patched after gate).
            _log_metrics(
                cfg.train.checkpoint_dir,
                it,
                sims,
                new_samples,
                dt,
                selfplay_seconds=selfplay_dt,
                train_seconds=train_dt,
                policy_loss=pl,
                value_loss=vl,
                policy_entropy=policy_entropy,
                value_sign_acc=value_sign_acc,
                policy_top1_agree=policy_top1_agree,
                grad_norm=grad_norm,
                mean_game_len=mean_game_len,
                decisive_rate=decisive_rate,
                white_win_rate=white_win_rate,
                draw_rate=draw_rate,
                max_moves_trunc_rate=max_moves_trunc_rate,
                value_mean=value_mean,
                value_std=value_std,
                winrate_vs_prev=float("nan"),
                learning_rate=current_lr,
                games=cfg.train.games_per_iteration,
                train_steps=effective_train_steps,
                batch_size=cfg.train.batch_size,
                buffer_size=len(buffer),
                termination_counts=dict(termination_counts),
                value_target=cfg.train.value_target,
                value_q_ratio=cfg.train.value_q_ratio,
                value_coef=cfg.train.value_coef,
                policy_surprise_data_weight=cfg.train.policy_surprise_data_weight,
                c_puct=cfg.mcts.c_puct,
                dirichlet_alpha=cfg.mcts.dirichlet_alpha,
                dirichlet_epsilon=cfg.mcts.dirichlet_epsilon,
                move_temperature=cfg.train.move_temperature,
                move_temperature_plies=cfg.train.move_temperature_plies,
                random_opening_plies=cfg.train.random_opening_plies,
                random_opening_probability=cfg.train.random_opening_probability,
                selfplay_concurrency=cfg.train.selfplay_concurrency,
                selfplay_workers=args.selfplay_workers,
                central_inference=central_inference,
                device=args.device,
                net_blocks=cfg.net.blocks,
                net_filters=cfg.net.filters,
                winrate_quick=winrate_quick,
                gpu_util_pct=gpu_util_pct,
                buffer_min_iter=buffer_min_iter,
                buffer_max_iter=buffer_max_iter,
                wdl_coef=cfg.train.wdl_coef,
                wdl_loss=wdl_loss_mean,
                wdl_accuracy=wdl_accuracy_mean,
                wdl_labeled_fraction=wdl_labeled_fraction_mean,
            )

            if args.gate_every > 0 and it > 0 and it % args.gate_every == 0:
                gate_sims = args.gate_sims if args.gate_sims is not None else sims
                try:
                    prev_it = it - args.gate_every
                    previous_snapshot = _snapshot_at_iter(cfg.train.checkpoint_dir, prev_it)
                    if previous_snapshot is None:
                        print(f"gate iter {it}: skipped (no snapshot at iter {prev_it})")
                    else:
                        prev_state = torch.load(previous_snapshot, map_location=args.device)
                        if isinstance(prev_state, dict) and "model" in prev_state:
                            prev_encoding_version = int(prev_state.get("encoding_version", 1))
                            if prev_encoding_version != ENCODING_VERSION:
                                print(
                                    f"gate iter {it}: skipped ({os.path.basename(previous_snapshot)} "
                                    f"encoding {prev_encoding_version} != {ENCODING_VERSION})"
                                )
                            else:
                                prev_net_cfg = cfg.net
                                if "net" in prev_state:
                                    prev_net_cfg = NetConfig(**prev_state["net"])
                                prev_net = ChessNet(prev_net_cfg).to(args.device)
                                prev_model = (
                                    prev_state["model"]
                                    if isinstance(prev_state, dict) and "model" in prev_state
                                    else prev_state
                                )
                                _load_matching_state_dict(prev_net, prev_model, label="gate load", verbose=False)
                                gate_metrics = play_match(
                                    net,
                                    prev_net,
                                    cfg,
                                    n_games=args.gate_games,
                                    sims=gate_sims,
                                    device=args.device,
                                    exploration_moves=args.gate_exploration_moves,
                                    tablebase=tablebase,
                                    sprt=True,
                                    sprt_elo0=ELO0,
                                    sprt_elo1=ELO1,
                                    sprt_alpha=ALPHA,
                                    sprt_beta=BETA,
                                    openings=gate_openings,
                                )
                                winrate_vs_prev = float(gate_metrics["winrate"])
                                total_wins = gate_metrics["wins_as_white"] + gate_metrics["wins_as_black"]
                                total_losses = gate_metrics["losses_as_white"] + gate_metrics["losses_as_black"]
                                total_draws = gate_metrics["draws_as_white"] + gate_metrics["draws_as_black"]
                                games_played = int(gate_metrics["games_played"])
                                ci_verdict = _elo_ci_verdict(
                                    float(gate_metrics["elo_lower"]),
                                    float(gate_metrics["elo_upper"]),
                                )
                                print(
                                    f"gate iter {it}: current vs {os.path.basename(previous_snapshot)} "
                                    f"-> {gate_metrics['winrate']:.3f} (Wins: {total_wins}, Losses: {total_losses}, "
                                    f"Draws: {total_draws}, games: {games_played}) "
                                    f"{ci_verdict} "
                                    f"Elo {gate_metrics['elo']:+.1f} "
                                    f"[95% {gate_metrics['elo_lower']:+.1f}, {gate_metrics['elo_upper']:+.1f}] "
                                    f"LOS {gate_metrics['los'] * 100:.1f}%"
                                )
                                _log_gate_metrics(
                                    cfg.train.checkpoint_dir,
                                    it,
                                    prev_it,
                                    gate_metrics,
                                    args.gate_games,
                                )
                                _update_metrics_winrate_vs_prev(
                                    cfg.train.checkpoint_dir, it, winrate_vs_prev,
                                )
                                if args.gate_anchor_iter > 0:
                                    anchor_snapshot = _snapshot_at_iter(
                                        cfg.train.checkpoint_dir, args.gate_anchor_iter,
                                    )
                                    if anchor_snapshot is None:
                                        print(
                                            f"anchor gate iter {it}: skipped "
                                            f"(no snapshot at iter {args.gate_anchor_iter})"
                                        )
                                    else:
                                        try:
                                            anchor_net = _load_net_from_snapshot(
                                                anchor_snapshot, cfg, args.device,
                                            )
                                            if anchor_net is None:
                                                print(
                                                    f"anchor gate iter {it}: skipped "
                                                    f"(invalid snapshot {anchor_snapshot})"
                                                )
                                            else:
                                                anchor_metrics = play_match(
                                                    net,
                                                    anchor_net,
                                                    cfg,
                                                    n_games=args.gate_anchor_games,
                                                    sims=gate_sims,
                                                    device=args.device,
                                                    exploration_moves=args.gate_exploration_moves,
                                                    openings=gate_openings,
                                                    tablebase=tablebase,
                                                    sprt=False,
                                                )
                                                _log_anchor_metrics(
                                                    cfg.train.checkpoint_dir,
                                                    it,
                                                    args.gate_anchor_iter,
                                                    anchor_metrics,
                                                    args.gate_anchor_games,
                                                )
                                                print(
                                                    f"anchor gate iter {it}: vs iter "
                                                    f"{args.gate_anchor_iter} -> "
                                                    f"{anchor_metrics['winrate']:.3f} "
                                                    f"Elo {anchor_metrics['elo']:+.1f}"
                                                )
                                        except Exception as exc:
                                            print(
                                                f"anchor gate iter {it}: failed ({exc}); continuing",
                                                flush=True,
                                            )
                        else:
                            print(f"gate iter {it}: skipped (invalid snapshot {previous_snapshot})")
                except Exception as exc:
                    print(f"gate iter {it}: failed ({exc}); continuing", flush=True)
    finally:
        if selfplay_pool is not None:
            selfplay_pool.close()
        if tablebase is not None:
            tablebase.close()


if __name__ == "__main__":
    main()
