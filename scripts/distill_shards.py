#!/usr/bin/env python3
"""Warm-start a new ChessNet architecture by distilling from existing .npz shards.

Streams ``samples_iter_*.npz`` shards in memory-bounded chunks so large Drive
histories (e.g. 60-80 shards = 1M-1.5M positions) train comfortably inside a
12 GB Colab free-tier VM without OOM, then writes ``ckpt_iter_0000.pt`` and
``latest.pt`` stamped with ``ENCODING_VERSION = 2`` ready for gating and
self-play continuation.

Example:
  python scripts/distill_shards.py \
      --shards-dir /content/drive/MyDrive/immortalite_zero_checkpoints/v1 \
      --out-dir /content/drive/MyDrive/immortalite_zero_checkpoints/v2 \
      --blocks 10 --filters 128 --se-channels 32 \
      --policy-head conv --value-head gap \
      --max-iter 660 --max-shards 60 --epochs 2 --device cuda
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.config import Config, NetConfig
from engine.encoding import ENCODING_VERSION, NUM_INPUT_PLANES, POLICY_SIZE
from engine.network import ChessNet
from engine.train import (
    DriveDisconnectedError,
    _gaussian_value_targets,
    _is_transport_disconnect,
    build_adamw,
    save_checkpoint,
)

_SHARD_RE = re.compile(r"^samples_iter_(\d+)\.npz$")


def scalar_to_soft_wdl(values: torch.Tensor, *, draw_peak: float = 0.20) -> torch.Tensor:
    """Map scalar v in [-1, 1] onto a calibrated WDL simplex (W, D, L).

    Exact expectation identity: W - L == v for every v in [-1, 1], with smooth
    draw mass peaking at ``draw_peak`` around v=0 and vanishing at |v|=1.
    """
    v = values.float().clamp(-1.0, 1.0)
    d = float(draw_peak) * (1.0 - v * v)
    w = 0.5 * (1.0 + v - d)
    l = 0.5 * (1.0 - v - d)
    return torch.stack((w, d, l), dim=-1)


def discover_shards(
    shards_dir: str,
    *,
    min_iter: int | None = None,
    max_iter: int | None = None,
    max_shards: int = 60,
) -> list[tuple[int, str]]:
    """Return newest compatible shard paths sorted ascending by iteration."""
    if not os.path.isdir(shards_dir):
        raise FileNotFoundError(f"shards directory not found: {shards_dir}")
    found: list[tuple[int, str]] = []
    for name in os.listdir(shards_dir):
        match = _SHARD_RE.match(name)
        if not match:
            continue
        it = int(match.group(1))
        if min_iter is not None and it < min_iter:
            continue
        if max_iter is not None and it > max_iter:
            continue
        found.append((it, os.path.join(shards_dir, name)))
    found.sort(key=lambda pair: pair[0])
    if max_shards > 0 and len(found) > max_shards:
        found = found[-max_shards:]
    return found


def _load_shard_arrays(path: str, retries: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load raw float16 planes/policies and float32 values from one shard.

    Retries brief Drive FUSE blips and fails closed with DriveDisconnectedError
    on Errno 107 / ENOTCONN instead of silently skipping shards.
    """
    attempts = max(1, int(retries) + 1)
    for attempt in range(attempts):
        try:
            with np.load(path) as data:
                enc = int(np.asarray(data["encoding_version"]).reshape(-1)[0]) if "encoding_version" in data else 1
                if enc != ENCODING_VERSION:
                    return None
                planes = np.asarray(data["planes"], dtype=np.float16)
                policies = np.asarray(data["policies"], dtype=np.float16)
                values = np.asarray(data["values"], dtype=np.float32)
                if (
                    planes.ndim != 4
                    or planes.shape[1:] != (NUM_INPUT_PLANES, 8, 8)
                    or policies.ndim != 2
                    or policies.shape[1] != POLICY_SIZE
                    or values.ndim != 1
                    or not (planes.shape[0] == policies.shape[0] == values.shape[0])
                    or planes.shape[0] == 0
                ):
                    return None
                return planes, policies, values
        except OSError as exc:
            if _is_transport_disconnect(exc):
                if attempt + 1 < attempts:
                    time.sleep(0.1 * (attempt + 1))
                    continue
                raise DriveDisconnectedError(
                    f"Drive disconnected while reading {os.path.basename(path)} ({exc}). "
                    "Disconnect and delete runtime in Colab, remount Drive, and re-run."
                ) from exc
            print(f"warning: skipping unreadable shard {os.path.basename(path)}: {exc}")
            return None
        except Exception as exc:
            print(f"warning: skipping unreadable shard {os.path.basename(path)}: {exc}")
            return None
    return None


def _cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return min_lr + (peak_lr - min_lr) * ((step + 1) / warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def distill_from_shards(
    *,
    shards_dir: str,
    out_dir: str,
    net_cfg: NetConfig,
    device: str = "cuda",
    min_iter: int | None = None,
    max_iter: int | None = None,
    max_shards: int = 60,
    chunk_shards: int = 8,
    epochs: int = 2,
    batch_size: int = 256,
    lr: float = 1e-3,
    lr_min: float = 1e-4,
    weight_decay: float = 1e-4,
    value_coef: float = 1.0,
    grad_clip: float = 10.0,
    stamp_value_target: str = "q_z",
    seed: int = 42,
    max_steps: int = 0,
) -> dict[str, Any]:
    """Train a fresh ChessNet from archived .npz shards and save ckpt_iter_0000.pt + latest.pt."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("warning: CUDA unavailable; falling back to CPU for distillation")
        device = "cpu"
    use_cuda = device.startswith("cuda")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    shards = discover_shards(
        shards_dir, min_iter=min_iter, max_iter=max_iter, max_shards=max_shards
    )
    if not shards:
        raise RuntimeError(
            f"No matching samples_iter_*.npz shards found in {shards_dir} "
            f"(min_iter={min_iter}, max_iter={max_iter})"
        )

    net = ChessNet(net_cfg).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"distill: net={net_cfg.blocks}x{net_cfg.filters} "
        f"(se={net_cfg.se_channels}, policy={net_cfg.policy_head}, value={net_cfg.value_head}, "
        f"wdl_head={int(net_cfg.wdl_head)}) "
        f"params={n_params:,} device={device}"
    )
    print(
        f"distill: {len(shards)} shards (iters {shards[0][0]}..{shards[-1][0]}), "
        f"chunk_shards={chunk_shards}, epochs={epochs}, batch_size={batch_size}"
    )

    optimizer = build_adamw(net, lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None

    bins = max(2, int(net.value_support.numel()))
    sigma = 0.75 * (2.0 / (bins - 1))

    # Estimate total steps for cosine LR using the first shard size as proxy.
    first_chunk = _load_shard_arrays(shards[-1][1])
    est_per_shard = int(first_chunk[0].shape[0]) if first_chunk is not None else 18_000
    del first_chunk
    est_total_steps = max(1, (len(shards) * est_per_shard * max(1, epochs)) // max(1, batch_size))
    if max_steps > 0:
        est_total_steps = min(est_total_steps, max_steps)
    warmup_steps = max(1, min(200, est_total_steps // 20))

    rng = np.random.default_rng(seed)
    global_step = 0
    total_samples = 0
    t0 = time.perf_counter()

    last_pl = float("nan")
    last_vl = float("nan")
    last_top1 = float("nan")
    last_vsign = float("nan")

    net.train()
    stop_early = False
    for epoch in range(epochs):
        if stop_early:
            break
        epoch_shards = list(shards)
        random.shuffle(epoch_shards)
        epoch_pl: list[float] = []
        epoch_vl: list[float] = []
        epoch_top1: list[float] = []
        epoch_vsign: list[float] = []

        for chunk_start in range(0, len(epoch_shards), max(1, chunk_shards)):
            if stop_early:
                break
            chunk_paths = epoch_shards[chunk_start : chunk_start + max(1, chunk_shards)]
            planes_list: list[np.ndarray] = []
            policies_list: list[np.ndarray] = []
            values_list: list[np.ndarray] = []
            for _, shard_path in chunk_paths:
                loaded = _load_shard_arrays(shard_path)
                if loaded is None:
                    continue
                planes_list.append(loaded[0])
                policies_list.append(loaded[1])
                values_list.append(loaded[2])
            if not planes_list:
                continue

            chunk_planes = np.concatenate(planes_list, axis=0)
            chunk_policies = np.concatenate(policies_list, axis=0)
            chunk_values = np.concatenate(values_list, axis=0)
            del planes_list, policies_list, values_list

            n = int(chunk_planes.shape[0])
            order = rng.permutation(n)

            for offset in range(0, n, batch_size):
                idx = order[offset : offset + batch_size]
                if idx.size < 2:
                    continue
                step_lr = _cosine_lr(global_step, est_total_steps, lr, lr_min, warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = step_lr

                bx = torch.from_numpy(chunk_planes[idx]).to(device, non_blocking=use_cuda).float()
                bpi = torch.from_numpy(chunk_policies[idx]).to(device, non_blocking=use_cuda).float()
                bv = torch.from_numpy(chunk_values[idx]).to(device, non_blocking=use_cuda).float()
                bv = bv.clamp(-1.0, 1.0)

                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
                    if net_cfg.wdl_head:
                        logits, _value_logits, wdl_logits = net(bx, include_wdl=True)
                        log_probs = F.log_softmax(logits, dim=1)
                        policy_loss = -(bpi * log_probs).sum(dim=1).mean()
                        wdl_log_probs = F.log_softmax(wdl_logits, dim=1)
                        target_wdl = scalar_to_soft_wdl(bv)
                        value_loss = -(target_wdl * wdl_log_probs).sum(dim=1).mean()
                        loss = policy_loss + float(value_coef) * value_loss
                    else:
                        logits, value_logits = net(bx)
                        log_probs = F.log_softmax(logits, dim=1)
                        policy_loss = -(bpi * log_probs).sum(dim=1).mean()
                        value_log_probs = F.log_softmax(value_logits, dim=1)
                        target_v_dist = _gaussian_value_targets(bv, net.value_support, sigma)
                        value_loss = -(target_v_dist * value_log_probs).sum(dim=1).mean()
                        loss = policy_loss + float(value_coef) * value_loss

                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=grad_clip)
                    optimizer.step()

                with torch.no_grad():
                    if net_cfg.wdl_head:
                        wdl_p = F.softmax(wdl_logits.float(), dim=1)
                        val_pred = wdl_p[:, 0] - wdl_p[:, 2]
                    else:
                        val_pred = net.value_from_logits(value_logits).float()
                    top1 = float((torch.argmax(logits, dim=1) == torch.argmax(bpi, dim=1)).float().mean().item())
                    vsign = float((torch.sign(val_pred) == torch.sign(bv)).float().mean().item())
                    pl_f = float(policy_loss.item())
                    vl_f = float(value_loss.item())

                epoch_pl.append(pl_f)
                epoch_vl.append(vl_f)
                epoch_top1.append(top1)
                epoch_vsign.append(vsign)
                last_pl, last_vl, last_top1, last_vsign = pl_f, vl_f, top1, vsign
                global_step += 1
                total_samples += int(idx.size)

                if max_steps > 0 and global_step >= max_steps:
                    stop_early = True
                    break

            del chunk_planes, chunk_policies, chunk_values

        if epoch_pl:
            elapsed = time.perf_counter() - t0
            print(
                f"epoch {epoch + 1}/{epochs} | steps={global_step} | "
                f"p_loss={np.mean(epoch_pl):.3f} v_loss={np.mean(epoch_vl):.3f} | "
                f"top1={np.mean(epoch_top1):.3f} v_sign={np.mean(epoch_vsign):.3f} | "
                f"{elapsed:.1f}s",
                flush=True,
            )

    net.eval()
    cfg = Config()
    cfg.net = net_cfg
    cfg.train.value_target = stamp_value_target
    cfg.train.wdl_coef = 0.0

    os.makedirs(out_dir, exist_ok=True)
    ckpt0 = os.path.join(out_dir, "ckpt_iter_0000.pt")
    latest = os.path.join(out_dir, "latest.pt")
    save_checkpoint(net, cfg, ckpt0, iteration=0, optimizer=None)
    save_checkpoint(net, cfg, latest, iteration=0, optimizer=None)
    elapsed = time.perf_counter() - t0
    print(f"distill: saved {ckpt0} and {latest} in {elapsed:.1f}s")

    return {
        "shards_used": len(shards),
        "samples_seen": total_samples,
        "steps": global_step,
        "params": n_params,
        "final_policy_loss": last_pl,
        "final_value_loss": last_vl,
        "final_top1_agree": last_top1,
        "final_value_sign_acc": last_vsign,
        "ckpt_path": ckpt0,
        "latest_path": latest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill a new ChessNet from archived .npz shards.")
    parser.add_argument("--shards-dir", required=True, help="source directory containing samples_iter_*.npz")
    parser.add_argument("--out-dir", required=True, help="output directory for ckpt_iter_0000.pt + latest.pt")
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--filters", type=int, default=128)
    parser.add_argument("--value-bins", type=int, default=51)
    parser.add_argument("--se-channels", type=int, default=32)
    parser.add_argument("--policy-head", choices=("fc", "conv"), default="conv")
    parser.add_argument("--value-head", choices=("fc", "gap"), default="gap")
    parser.add_argument("--wdl-head", action="store_true", help="enable primary 3-class WDL head")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-iter", type=int, default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--max-shards", type=int, default=60)
    parser.add_argument("--chunk-shards", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-min", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--stamp-value-target",
        choices=("outcome", "root_q", "q_z", "wdl_q_z"),
        default="q_z",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="optional step cap (0=full epochs)")
    args = parser.parse_args()

    net_cfg = NetConfig(
        blocks=args.blocks,
        filters=args.filters,
        value_bins=args.value_bins,
        wdl_head=bool(args.wdl_head),
        se_channels=args.se_channels,
        policy_head=args.policy_head,
        value_head=args.value_head,
    )
    distill_from_shards(
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        net_cfg=net_cfg,
        device=args.device,
        min_iter=args.min_iter,
        max_iter=args.max_iter,
        max_shards=args.max_shards,
        chunk_shards=args.chunk_shards,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_min=args.lr_min,
        weight_decay=args.weight_decay,
        value_coef=args.value_coef,
        grad_clip=args.grad_clip,
        stamp_value_target=args.stamp_value_target,
        seed=args.seed,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
