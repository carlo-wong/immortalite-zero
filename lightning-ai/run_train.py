#!/usr/bin/env python3
"""Self-play training for Lightning AI (terminal / nohup).

Runs in the terminal so training continues after you close the browser.
Reuses Immortalite Zero's sibling folders: ../results and ../syzygy345.

Example (background, survives browser close):
  cd immortalite-zero
  nohup python lightning-ai/run_train.py > ../results/train.log 2>&1 &
  tail -f ../results/train.log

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
from studio_sleep import SLEEP_STUDIO, maybe_stop_studio

# --- edit training settings here ---
# CUDA with multiple self-play workers defaults to central inference: this
# training process owns CUDA while workers perform CPU/native search.
STOP_INTERVAL = 20  # stop after completing iters 160, 180, 200, …

TRAIN = {
    # v2.4.7-zk-temp-sticky-mate: 10x128 SE-ResNet + 8x8x73 conv policy + GAP + primary 3-class WDL head.
    "blocks": 10,
    "filters": 128,
    "se_channels": 32,
    "policy_head": "conv",
    "value_head": "gap",
    # Uniform 200-sim MCTS (PCR off -> every recorded ply + game outcome z has full tactical depth).
    "sims": 200,
    "fast_sims": 0,
    "full_search_prob": 1.0,
    "reuse_tree": False,  # off: reused N/Q corrupts Dirichlet + root visits
    "fpu_reduction": 0.25,  # relative FPU: clamp(parent_utility - 0.25, -1, 1)
    "c_puct": 1.25,  # matched in self-play and gates
    "root_policy_temp": 1.0,  # 1.0: pure AlphaZero/Lc0 root prior; 1.25 + visits caused policy-flattening loop
    "opening_root_policy_temp": 1.0,  # disabled (random_opening_probability=0.05 + move_temperature=1.5@6)
    "opening_root_policy_plies": 0,
    "dirichlet_alpha": 0.30,
    "dirichlet_epsilon": 0.25,
    "gate_sims": 100,  # manual gate (run_gate.py / run_train_and_gate.py) only
    "games": 160,
    "train_steps": 500,  # ~5.3x sample reuse on ~18k uniform-200-sim samples/iter
    "concurrency": 160,
    "selfplay_workers": 1,  # in-process 2-batch CUDA ping-pong (zero IPC, overlaps CPU MCTS + GPU)
    "replay_buffer": 200_000,  # ~11 iters (~1,760 games) prevents fast opening drift
    "replay_window": 200_000,
    # Pure zero-sum search & training (AlphaZero / Lc0 v0.30+ standard; draw contempt is inference-only).
    "draw_penalty": 0.0,
    "football_contempt": False,
    "sticky_checkmates": True,  # Lc0-style rule-pure M1: proven checkmate children capture all visits
    # AlphaZero normalized root visit counts N / sum(N) (no min-max Q stretch or 0-visit optimism leak).
    "policy_target": "visits",
    # Primary 3-class WDL head trained on 50/50 blend of searched root WDL and true outcome z_wdl.
    "value_target": "wdl_q_z",
    "value_q_ratio": 0.5,
    "value_coef": 1.5,  # calibrated trunk grad RMS (~1:1 policy vs 3-class WDL)
    "wdl_head": True,
    "wdl_coef": 0.0,  # 0.0: wdl_q_z trains WDL head as primary value_loss (no double-count)
    "policy_surprise_data_weight": 0.0,
    "gate_games": 512,  # 2x256 paired waves with Fishtest pentanomial SPRT early-stopping
    "gate_workers": 4,
    "gate_concurrency": 256,
    # Masters book (256 prefix-free lines × 2 colors); 0 temperature after forced start.
    "gate_exploration_moves": 0,
    "gate_openings": "masters",
    "save_every": 10,
    "resume": True,
    "resign": False,
    "lr": 6e-5,
    "lr_min": 2e-5,
    "lr_total_iters": 600,
    "lr_warmup_iters": 10,
    "grad_clip": 10.0,
    # Blunder-free opening diversity: sample strictly from root visit counts (0-visit = 0 prob).
    "sample_from_visits": True,
    "exploration_moves": 24,
    "move_temperature": 1.5,
    "move_temperature_plies": 6,
    "random_opening_plies": 1,
    "random_opening_probability": 0.05,  # rare uniform ply-1; early-temp 1.5@6 is the main diversity lever
}
RESIGN_THRESHOLD = -0.90
RESIGN_PLIES = 3
RESIGN_MIN_MOVES = 20

# Warm-start distillation settings (runs automatically once if v2 latest.pt is absent).
DISTILL_MAX_ITER = 660
DISTILL_MAX_SHARDS = 60
DISTILL_EPOCHS = 2
DISTILL_BATCH_SIZE = 256


def maybe_distill_bootstrap(paths, train_cfg, *, device: str = "cuda") -> bool:
    """Warm-start ckpt_iter_0000.pt + latest.pt from legacy shards if v2 dir is fresh."""
    import glob

    resume_path = os.path.join(paths.ckpt_dir, "latest.pt")
    legacy_dir = getattr(paths, "legacy_ckpt_dir", "")
    if os.path.exists(resume_path) or not legacy_dir or not os.path.isdir(legacy_dir):
        return False
    shards = glob.glob(os.path.join(legacy_dir, "samples_iter_*.npz"))
    if not shards:
        return False
    distill_cmd = [
        sys.executable, "scripts/distill_shards.py",
        "--shards-dir", legacy_dir,
        "--out-dir", paths.ckpt_dir,
        "--blocks", str(train_cfg["blocks"]),
        "--filters", str(train_cfg["filters"]),
        "--se-channels", str(train_cfg["se_channels"]),
        "--policy-head", str(train_cfg["policy_head"]),
        "--value-head", str(train_cfg["value_head"]),
        "--value-coef", str(train_cfg["value_coef"]),
        "--max-iter", str(DISTILL_MAX_ITER),
        "--max-shards", str(DISTILL_MAX_SHARDS),
        "--epochs", str(DISTILL_EPOCHS),
        "--batch-size", str(DISTILL_BATCH_SIZE),
        "--stamp-value-target", str(train_cfg["value_target"]),
        "--device", device,
    ]
    if train_cfg.get("wdl_head", False):
        distill_cmd.append("--wdl-head")
    print(f"Bootstrapping v2 net from {len(shards)} legacy shards in {legacy_dir}...")
    print("distill cmd:", " ".join(distill_cmd))
    os.chdir(paths.repo_dir)
    subprocess.run(distill_cmd, check=True)
    return True



def _training_span(resume_path: str, resume: bool, stop_interval: int) -> tuple[int, int, int]:
    """Return (start_iter, end_iter, num_iterations). Stops after completing end_iter."""
    start_iter = 0
    if resume and os.path.exists(resume_path):
        state = torch.load(resume_path, map_location="cpu")
        start_iter = int(state.get("iteration", -1)) + 1
    if start_iter % stop_interval == 0:
        end_iter = start_iter
    else:
        end_iter = ((start_iter // stop_interval) + 1) * stop_interval
    return start_iter, end_iter, end_iter - start_iter + 1


def _needs_wdl_optimizer_reset(
    resume_path: str, *, resume: bool, wdl_head: bool
) -> bool:
    """Return whether a resumed legacy checkpoint needs fresh Adam state."""
    if not resume or not wdl_head or not os.path.exists(resume_path):
        return False
    state = torch.load(resume_path, map_location="cpu")
    net_stamp = state.get("net") if isinstance(state, dict) else None
    return not (isinstance(net_stamp, dict) and bool(net_stamp.get("wdl_head", False)))


def build_train_cmd(
    paths,
    train_cfg,
    *,
    preset,
    resume_path,
    train_iterations,
    reset_optimizer,
) -> list[str]:
    """Build the full ``python -m engine.train ...`` command."""
    resume_args: list[str] = []
    if train_cfg["resume"]:
        if os.path.exists(resume_path):
            resume_args = ["--resume", resume_path]
        else:
            print("WARNING: resume=True but no latest.pt — starting at iter 0")

    wdl_args: list[str] = []
    if train_cfg["wdl_head"]:
        wdl_args = ["--wdl-head", "--wdl-coef", str(train_cfg["wdl_coef"])]
    else:
        wdl_args = ["--wdl-coef", "0"]

    resign_args: list[str] = []
    if train_cfg["resign"]:
        resign_args = [
            "--resign-threshold", str(RESIGN_THRESHOLD),
            "--resign-plies", str(RESIGN_PLIES),
            "--resign-min-moves", str(RESIGN_MIN_MOVES),
        ]

    cmd = [
        sys.executable, "-m", "engine.train",
        "--iterations", str(train_iterations),
        *preset,
        "--blocks", str(train_cfg["blocks"]),
        "--filters", str(train_cfg["filters"]),
        "--se-channels", str(train_cfg["se_channels"]),
        "--policy-head", str(train_cfg["policy_head"]),
        "--value-head", str(train_cfg["value_head"]),
        "--games", str(train_cfg["games"]),
        "--train-steps", str(train_cfg["train_steps"]),
        "--concurrency", str(train_cfg["concurrency"]),
        "--selfplay-workers", str(train_cfg["selfplay_workers"]),
        "--replay-buffer", str(train_cfg["replay_buffer"]),
        "--replay-window", str(train_cfg["replay_window"]),
        "--sims", str(train_cfg["sims"]),
        "--fast-sims", str(train_cfg["fast_sims"]),
        "--full-search-prob", str(train_cfg["full_search_prob"]),
        "--reuse-tree" if train_cfg.get("reuse_tree", False) else "--no-reuse-tree",
        "--fpu-reduction", str(train_cfg["fpu_reduction"]),
        "--c-puct", str(train_cfg["c_puct"]),
        "--root-policy-temp", str(train_cfg["root_policy_temp"]),
        "--opening-root-policy-temp", str(train_cfg["opening_root_policy_temp"]),
        "--opening-root-policy-plies", str(train_cfg["opening_root_policy_plies"]),
        "--dirichlet-alpha", str(train_cfg["dirichlet_alpha"]),
        "--dirichlet-epsilon", str(train_cfg["dirichlet_epsilon"]),
        "--draw-penalty", str(train_cfg["draw_penalty"]),
        "--football-contempt" if train_cfg.get("football_contempt", False) else "--no-football-contempt",
        "--sticky-checkmates" if train_cfg.get("sticky_checkmates", False) else "--no-sticky-checkmates",
        "--value-target", str(train_cfg["value_target"]),
        "--policy-target", str(train_cfg["policy_target"]),
        "--value-q-ratio", str(train_cfg["value_q_ratio"]),
        "--value-coef", str(train_cfg["value_coef"]),
        "--policy-surprise-data-weight", str(train_cfg["policy_surprise_data_weight"]),
        *wdl_args,
        *resign_args,
        "--syzygy-path", paths.tb_dir,
        "--save-every", str(train_cfg["save_every"]),
        "--gate-every", "0",
        "--quick-eval-games", "0",
        "--lr", str(train_cfg["lr"]),
        "--lr-min", str(train_cfg["lr_min"]),
        "--lr-total-iters", str(train_cfg["lr_total_iters"]),
        "--lr-warmup-iters", str(train_cfg["lr_warmup_iters"]),
        "--grad-clip", str(train_cfg["grad_clip"]),
        "--sample-from-visits" if train_cfg.get("sample_from_visits", False) else "--no-sample-from-visits",
        "--exploration-moves", str(train_cfg["exploration_moves"]),
        "--move-temperature", str(train_cfg["move_temperature"]),
        "--move-temperature-plies", str(train_cfg["move_temperature_plies"]),
        "--random-opening-plies", str(train_cfg["random_opening_plies"]),
        "--random-opening-probability", str(train_cfg["random_opening_probability"]),
        "--checkpoint-dir", paths.ckpt_dir,
        *resume_args,
    ]
    if reset_optimizer:
        cmd.append("--reset-optimizer")
    if train_cfg["resume"] and os.path.exists(resume_path):
        state = torch.load(resume_path, map_location="cpu")
        next_iter = int(state.get("iteration", -1)) + 1
        # Allow buffer fill-up during early v2 warm-up (<=25); strict 85% FUSE guard otherwise.
        if next_iter <= 25:
            cmd.append("--allow-cold-buffer")
    return cmd


def main() -> None:
    try:
        paths = resolve_paths()
        ensure_ckpt_dir(paths)
        rtbw = validate_syzygy(paths.tb_dir)

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable — Lightning training requires a GPU.")

        preset = ["--device", "cuda", "--gpu"]

        maybe_distill_bootstrap(paths, TRAIN, device="cuda")

        resume_path = os.path.join(paths.ckpt_dir, "latest.pt")
        start_iter, end_iter, train_iterations = _training_span(
            resume_path, TRAIN["resume"], STOP_INTERVAL,
        )
        reset_optimizer = _needs_wdl_optimizer_reset(
            resume_path,
            resume=bool(TRAIN["resume"]),
            wdl_head=bool(TRAIN["wdl_head"]),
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
        print("device:     ", torch.cuda.get_device_name(0))
        if TRAIN["selfplay_workers"] > 1:
            print("self-play:  central inference auto-enabled (one training-process CUDA owner)")
        else:
            print("self-play:  in-process 2-batch CUDA ping-pong (zero IPC, overlaps CPU MCTS + GPU)")
        print("TRAIN:      ", TRAIN)
        if reset_optimizer:
            print("optimizer:  reset once (legacy checkpoint has no WDL head stamp)")
        elif TRAIN["resume"] and os.path.exists(resume_path):
            print("optimizer:  resume saved Adam state")
        else:
            print("optimizer:  fresh training; no reset flag needed")
        print("SLEEP_STUDIO:", SLEEP_STUDIO)
        print(
            f"training span: iters {start_iter}..{end_iter} "
            f"({train_iterations} iterations), stop_interval={STOP_INTERVAL}"
        )
        print("command:    ", " ".join(cmd))
        print()

        os.chdir(paths.repo_dir)
        subprocess.run(cmd, check=True)
    finally:
        maybe_stop_studio()


if __name__ == "__main__":
    main()
