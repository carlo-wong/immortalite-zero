#!/usr/bin/env python3
"""Train to the next multiple of 20, then gate vs the checkpoint 20 iters ago.

Combines ``run_train.py`` + ``run_gate.py`` in one terminal job.

Example (latest at iter 360):
  train iters 361..380, then gate ckpt 380 vs 360.

  cd immortalite-zero
  nohup python lightning-ai/run_train_and_gate.py > ../results/train_and_gate.log 2>&1 &
  tail -f ../results/train_and_gate.log

Uses the same TRAIN dict / STOP_INTERVAL as ``run_train.py``.
Gate uses TRAIN gate_* knobs and ``gate_sims`` (not self-play ``sims``).
Stops the Lightning Studio afterward when ``SLEEP_STUDIO`` is True
(see ``studio_sleep.py``).
"""

from __future__ import annotations

import os
import subprocess
import sys

import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from paths import ensure_ckpt_dir, resolve_paths, validate_syzygy
from run_gate import run_gate_match
from run_train import (
    STOP_INTERVAL,
    TRAIN,
    _needs_wdl_optimizer_reset,
    _training_span,
    build_train_cmd,
    maybe_distill_bootstrap,
)
from studio_sleep import SLEEP_STUDIO, maybe_stop_studio


def main() -> None:
    try:
        paths = resolve_paths()
        ensure_ckpt_dir(paths)
        rtbw = validate_syzygy(paths.tb_dir)

        has_cuda = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if has_cuda else "CPU"
        preset = ["--device", "cuda", "--gpu"] if has_cuda else ["--device", "cpu", "--light"]

        maybe_distill_bootstrap(paths, TRAIN, device="cuda" if has_cuda else "cpu")

        resume_path = os.path.join(paths.ckpt_dir, "latest.pt")
        start_iter, end_iter, train_iterations = _training_span(
            resume_path, TRAIN["resume"], STOP_INTERVAL,
        )
        prev_iter = end_iter - STOP_INTERVAL
        if prev_iter < 0:
            raise SystemExit(
                f"Cannot gate: end_iter={end_iter} has no prev checkpoint "
                f"(need end_iter >= {STOP_INTERVAL})"
            )

        reset_optimizer = _needs_wdl_optimizer_reset(
            resume_path, resume=bool(TRAIN["resume"]), wdl_head=bool(TRAIN["wdl_head"]),
        )
        cmd = build_train_cmd(
            paths,
            TRAIN,
            preset=preset,
            resume_path=resume_path,
            train_iterations=train_iterations,
            reset_optimizer=reset_optimizer,
        )

        print("repo:       ", paths.repo_dir)
        print("checkpoints:", paths.ckpt_dir)
        print("syzygy:     ", paths.tb_dir, f"({rtbw} .rtbw)")
        print("CUDA:       ", has_cuda, device)
        print("TRAIN:      ", TRAIN)
        print("SLEEP_STUDIO:", SLEEP_STUDIO)
        print(
            f"training span: iters {start_iter}..{end_iter} "
            f"({train_iterations} iterations), stop_interval={STOP_INTERVAL}"
        )
        print(f"after train: gate {end_iter} vs {prev_iter} (gate_sims={TRAIN['gate_sims']})")
        print("command:    ", " ".join(cmd))
        print()

        os.chdir(paths.repo_dir)
        subprocess.run(cmd, check=True)

        end_ckpt = os.path.join(paths.ckpt_dir, f"ckpt_iter_{end_iter:04d}.pt")
        if not os.path.exists(end_ckpt):
            raise FileNotFoundError(
                f"Expected {end_ckpt} after training; check save_every={TRAIN['save_every']}"
            )

        print()
        print("=" * 40)
        print(f"TRAINING DONE — gating {end_iter} vs {prev_iter}")
        print("=" * 40)
        print()

        run_gate_match(
            end_iter,
            prev_iter,
            gate_games=int(TRAIN["gate_games"]),
            gate_sims=int(TRAIN["gate_sims"]),
            gate_workers=int(TRAIN.get("gate_workers", TRAIN["selfplay_workers"])),
            gate_concurrency=int(TRAIN.get("gate_concurrency", TRAIN["concurrency"])),
            gate_exploration_moves=int(TRAIN["gate_exploration_moves"]),
            gate_openings=str(TRAIN["gate_openings"]),
            draw_penalty=float(TRAIN["draw_penalty"]),
            c_puct=float(TRAIN["c_puct"]),
            fpu_reduction=float(TRAIN["fpu_reduction"]),
            sticky_checkmates=bool(TRAIN.get("sticky_checkmates", False)),
        )
    finally:
        maybe_stop_studio()


if __name__ == "__main__":
    main()
