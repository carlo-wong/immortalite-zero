#!/usr/bin/env python3
"""Manual strength gate for Lightning AI (terminal).

Edit CHECKPOINT_A / CHECKPOINT_B below, then run from the terminal:
  cd immortalite-zero
  python lightning-ai/run_gate.py

Or call ``run_gate_match`` from ``run_train_and_gate.py``.

Note: with native actors (``engine._native``), ``gate_workers>1`` is ignored —
gates keep both nets on one CUDA process and parallelize via ``gate_concurrency``.
"""

from __future__ import annotations

import os
import sys
from typing import Any

# --- edit checkpoints and match settings here (matches run_train.py gate_* defaults) ---
# Use an int (iteration number), "latest", or an explicit path to a .pt file
# (e.g. "../results/ckpt_iter_0660.pt" to gate v2 against the legacy champion).
# Leave GATE_MATCHES empty to auto-gate latest vs (tip - 20) plus legacy ckpt_iter_0660 if present.
CHECKPOINT_A: int | str = "latest"
CHECKPOINT_B: int | str = 0
GATE_MATCHES: list[tuple[int | str, int | str]] = []

GATE_GAMES = 512
GATE_SIMS = 100
GATE_WORKERS = 4
GATE_CONCURRENCY = 256
# Masters book forces starts; no temperature after book (matches Colab TRAIN).
GATE_EXPLORATION_MOVES = 0
GATE_OPENINGS = "masters"  # "masters" | "none" | path to TSV
DRAW_PENALTY = 0.0
C_PUCT = 1.25
FPU_REDUCTION = 0.25
STICKY_CHECKMATES = True


def _resolve_checkpoint(ckpt_dir: str, ref: int | str) -> tuple[str, str]:
    if isinstance(ref, str):
        if ref == "latest":
            return os.path.join(ckpt_dir, "latest.pt"), "Latest"
        if ref.endswith(".pt") or os.path.sep in ref or "/" in ref:
            return os.path.abspath(ref), os.path.basename(ref)
    iteration = int(ref)
    return os.path.join(ckpt_dir, f"ckpt_iter_{iteration:04d}.pt"), f"Iter {iteration}"


def _checkpoint_iteration(checkpoint_ref: int | str, state: dict) -> int:
    if isinstance(checkpoint_ref, str):
        if checkpoint_ref == "latest" or checkpoint_ref.endswith(".pt") or os.path.sep in checkpoint_ref or "/" in checkpoint_ref:
            return int(state.get("iteration", -1)) if isinstance(state, dict) else -1
    return int(checkpoint_ref)


def run_gate_match(
    checkpoint_a: int | str,
    checkpoint_b: int | str,
    *,
    gate_games: int = GATE_GAMES,
    gate_sims: int = GATE_SIMS,
    gate_workers: int = GATE_WORKERS,
    gate_concurrency: int = GATE_CONCURRENCY,
    gate_exploration_moves: int = GATE_EXPLORATION_MOVES,
    gate_openings: str = GATE_OPENINGS,
    draw_penalty: float = DRAW_PENALTY,
    c_puct: float = C_PUCT,
    fpu_reduction: float = FPU_REDUCTION,
    sticky_checkmates: bool = STICKY_CHECKMATES,
) -> dict[str, Any]:
    """Run A vs B gate and append to metrics_gates.csv. Returns play_match metrics."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from paths import resolve_paths, validate_syzygy

    paths = resolve_paths()
    validate_syzygy(paths.tb_dir)
    os.chdir(paths.repo_dir)
    if paths.repo_dir not in sys.path:
        sys.path.insert(0, paths.repo_dir)

    import chess.syzygy
    import torch
    from engine.config import Config, NetConfig
    from engine.encoding import ENCODING_VERSION
    from engine.network import ChessNet
    from engine.sprt import ALPHA, BETA, ELO0, ELO1, sprt_verdict_label
    from engine.openings import load_default_gate_openings, load_opening_book
    from engine.train import _load_matching_state_dict, _log_gate_metrics, play_match

    device = "cuda" if torch.cuda.is_available() else "cpu"
    openings_spec = str(gate_openings or "none").strip()
    if openings_spec.lower() in {"", "none", "off"}:
        openings = None
    elif openings_spec.lower() == "masters":
        openings = load_default_gate_openings()
    else:
        openings = load_opening_book(openings_spec)
    cfg = Config()
    cfg.mcts.c_puct = c_puct
    cfg.mcts.fpu_reduction = fpu_reduction
    cfg.mcts.sticky_checkmates = bool(sticky_checkmates)
    cfg.train.draw_penalty = draw_penalty
    cfg.train.syzygy_path = paths.tb_dir
    cfg.train.checkpoint_dir = paths.ckpt_dir

    path_a, label_a = _resolve_checkpoint(paths.ckpt_dir, checkpoint_a)
    path_b, label_b = _resolve_checkpoint(paths.ckpt_dir, checkpoint_b)
    if not os.path.exists(path_a) or not os.path.exists(path_b):
        raise FileNotFoundError(
            f"Missing checkpoint(s):\n  A ({label_a}): {path_a}\n  B ({label_b}): {path_b}"
        )

    def load_gate_net(path: str) -> tuple[ChessNet, dict]:
        state = torch.load(path, map_location=device)
        enc = int(state.get("encoding_version", 1)) if isinstance(state, dict) else 1
        if enc != ENCODING_VERSION:
            raise ValueError(f"{os.path.basename(path)}: encoding {enc} != {ENCODING_VERSION}")
        net_cfg = Config().net
        if isinstance(state, dict) and "net" in state:
            net_cfg = NetConfig(**state["net"])
        net = ChessNet(net_cfg).to(device)
        model = state["model"] if isinstance(state, dict) and "model" in state else state
        _load_matching_state_dict(net, model, label=f"gate load {os.path.basename(path)}", verbose=False)
        net.eval()
        return net, state

    tablebase = chess.syzygy.open_tablebase(paths.tb_dir)
    try:
        print(f"Loading A ({label_a}): {path_a}")
        net_a, state_a = load_gate_net(path_a)
        print(f"Loading B ({label_b}): {path_b}")
        net_b, state_b = load_gate_net(path_b)
        book_note = (
            f", book={openings_spec} ({len(openings)} lines × 2 colors)"
            if openings
            else ", book=none"
        )
        print(
            f"\nMatch: {label_a} vs {label_b} "
            f"(SPRT cap {gate_games} games, {gate_sims} sims, workers={gate_workers}, "
            f"concurrency={gate_concurrency}, exploration={gate_exploration_moves}{book_note}, "
            f"elo0={ELO0}, elo1={ELO1})..."
        )

        metrics = play_match(
            net_a, net_b, cfg,
            n_games=gate_games,
            sims=gate_sims,
            device=device,
            exploration_moves=gate_exploration_moves,
            tablebase=tablebase,
            sprt=True,
            sprt_elo0=ELO0,
            sprt_elo1=ELO1,
            sprt_alpha=ALPHA,
            sprt_beta=BETA,
            workers=gate_workers,
            concurrency=gate_concurrency,
            openings=openings,
        )

        iter_a = _checkpoint_iteration(checkpoint_a, state_a)
        iter_b = _checkpoint_iteration(checkpoint_b, state_b)
        _log_gate_metrics(paths.ckpt_dir, iter_a, iter_b, metrics, gate_games)

        winrate = metrics["winrate"]
        wins = metrics["wins_as_white"] + metrics["wins_as_black"]
        losses = metrics["losses_as_white"] + metrics["losses_as_black"]
        draws = metrics["draws_as_white"] + metrics["draws_as_black"]
        wdl = f"+{wins} ={draws} -{losses}"

        print("\n" + "=" * 40)
        print("MATCH COMPLETED")
        print(f"{label_a} score vs {label_b}: {winrate:.3f} [{wdl}] ({metrics['games_played']} games)")
        print(f"  As White: Wins: {metrics['wins_as_white']}, Losses: {metrics['losses_as_white']}, Draws: {metrics['draws_as_white']}")
        print(f"  As Black: Wins: {metrics['wins_as_black']}, Losses: {metrics['losses_as_black']}, Draws: {metrics['draws_as_black']}")
        print(f"  Mean Game Length: {metrics['mean_game_len']:.1f} plies")
        print(f"  Terminations: {metrics['terminations']}")
        penta = metrics.get("pentanomial")
        if penta and sum(penta) > 0:
            print(f"  Pentanomial [LL/LD/WL+DD/WD/WW]: {penta[0]}/{penta[1]}/{penta[2]}/{penta[3]}/{penta[4]}")
        print(f"  Elo CI: {metrics['elo']:.2f} [{metrics['elo_lower']:.2f}, {metrics['elo_upper']:.2f}] LOS={metrics['los']:.4f}")
        print(f"  SPRT: {sprt_verdict_label(metrics['sprt_decision'])} (llr={metrics['llr']:.2f}, games={metrics['games_played']})")
        print(f"  Logged to: {os.path.join(paths.ckpt_dir, 'metrics_gates.csv')}")
        print(f"Result: {label_a} {sprt_verdict_label(metrics['sprt_decision'])} vs {label_b}")
        print("=" * 40)
        return metrics
    finally:
        tablebase.close()


def main() -> None:
    from paths import resolve_paths
    from studio_sleep import maybe_stop_studio

    if GATE_MATCHES:
        matches: list[tuple[int | str, int | str]] = list(GATE_MATCHES)
    else:
        import torch

        paths = resolve_paths()
        latest_path = os.path.join(paths.ckpt_dir, "latest.pt")
        matches = []
        if os.path.isfile(latest_path):
            tip = int(torch.load(latest_path, map_location="cpu").get("iteration", -1))
            if tip >= 20:
                matches.append((tip, tip - 20))
            if tip >= 40:
                matches.append((tip, tip - 40))
            legacy_champ = os.path.join(paths.legacy_ckpt_dir, "ckpt_iter_0660.pt")
            if os.path.isfile(legacy_champ):
                matches.append(("latest", legacy_champ))
        if not matches:
            matches = [(CHECKPOINT_A, CHECKPOINT_B)]
    try:
        for i, (ckpt_a, ckpt_b) in enumerate(matches, start=1):
            print(f"\n### Gate {i}/{len(matches)}: {ckpt_a} vs {ckpt_b}")
            run_gate_match(ckpt_a, ckpt_b)
    finally:
        maybe_stop_studio()


if __name__ == "__main__":
    main()
