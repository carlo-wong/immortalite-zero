"""High-level analysis API used by the UCI wrapper and the web server."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import chess
import numpy as np
import torch

from ._python_mcts import mcts_outcome
from .config import Config, NetConfig
from .encoding import ENCODING_VERSION, legal_move_indices
from .mcts import MCTS, SearchResult
from .network import ChessNet, NetEvaluator


def _is_v2_net_cfg(net_cfg: NetConfig) -> bool:
    return (
        net_cfg.policy_head == "conv"
        or int(net_cfg.se_channels) > 0
        or net_cfg.value_head == "gap"
    )


def _describe_net_cfg(net_cfg: NetConfig) -> str:
    parts = [f"{net_cfg.blocks}x{net_cfg.filters}"]
    tags: list[str] = []
    if int(net_cfg.se_channels) > 0:
        tags.append("SE")
    tags.append("Conv" if net_cfg.policy_head == "conv" else "FC")
    if net_cfg.value_head == "gap":
        tags.append("GAP")
    if net_cfg.wdl_head:
        tags.append("WDL")
    parts.append("-".join(tags))
    return " ".join(parts)


def value_to_cp(q: float) -> int:
    """Map a value in [-1, 1] to centipawns (Leela-style logistic)."""
    q = max(-0.999, min(0.999, q))
    return int(round(111.7 * math.tan(1.5620688421 * q)))


def _load_checkpoint(
    checkpoint_path: str | None, cfg: Config, device: str = "cpu"
) -> tuple[NetEvaluator, dict[str, Any]]:
    net_cfg = cfg.net
    state = None
    model_state = None
    strict_load = False
    iteration: int | None = None
    value_target: str | None = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location=device)
        if isinstance(state, Mapping) and "model" in state:
            ckpt_encoding_version = int(state.get("encoding_version", 1))
            if ckpt_encoding_version != ENCODING_VERSION:
                raise ValueError(
                    f"checkpoint encoding version {ckpt_encoding_version} does not match "
                    f"current encoding version {ENCODING_VERSION}; use a checkpoint "
                    f"trained with the current encoding"
                )
            if "net" in state:
                net_cfg = NetConfig(**state["net"])  # rebuild matching architecture
            if state.get("iteration") is not None:
                iteration = int(state["iteration"])
            if state.get("value_target") is not None:
                value_target = str(state["value_target"])
            model_state = state["model"]
        elif isinstance(state, Mapping) and all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in state.items()
        ):
            model_state = state
            strict_load = True
        else:
            raise TypeError(
                "checkpoint must be a wrapped checkpoint with a 'model' mapping "
                "or a raw PyTorch state_dict"
            )

        if not isinstance(model_state, Mapping) or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in model_state.items()
        ):
            raise TypeError("checkpoint model must be a PyTorch state_dict mapping")
    net = ChessNet(net_cfg)
    if model_state is not None:
        if strict_load:
            net.load_state_dict(model_state, strict=True)
        else:
            # Wrapped checkpoints retain their architecture-compatibility behavior.
            # Raw state_dicts above are intentionally exact to avoid random tensors.
            net_state = net.state_dict()
            matched = {
                k: v for k, v in model_state.items()
                if k in net_state and net_state[k].shape == v.shape
            }
            net.load_state_dict(matched, strict=False)
    meta: dict[str, Any] = {
        "iteration": iteration,
        "value_target": value_target,
        "generation": "v2" if _is_v2_net_cfg(net_cfg) else "v1",
        "arch": _describe_net_cfg(net_cfg),
        "net": asdict(net_cfg),
    }
    return NetEvaluator(net, device=device), meta


def load_evaluator(checkpoint_path: str | None, cfg: Config, device: str = "cpu") -> NetEvaluator:
    evaluator, _ = _load_checkpoint(checkpoint_path, cfg, device=device)
    return evaluator


@dataclass
class Line:
    move: str
    eval_cp: int
    win_prob: float
    pv: list[str]
    visits: int
    visit_pct: float


@dataclass
class Analysis:
    fen: str
    eval_cp: int               # from side-to-move perspective
    win_prob: float            # side-to-move perspective, [0, 1]
    best_move: str | None
    lines: list[dict]          # top-N candidate lines (MultiPV)


class Analyzer:
    def __init__(self, checkpoint_path: str | None = None, cfg: Config | None = None,
                 device: str = "cpu"):
        explicit_cfg = cfg is not None
        self.cfg = cfg or Config()
        self.evaluator, self.checkpoint_meta = _load_checkpoint(
            checkpoint_path, self.cfg, device
        )
        if not explicit_cfg and self.checkpoint_meta["generation"] == "v2":
            self.cfg.mcts.c_puct = 1.25
            self.cfg.mcts.fpu_reduction = 0.25
            self.cfg.mcts.draw_contempt = 0.0
            self.cfg.mcts.football_contempt = False
            self.cfg.mcts.sticky_checkmates = True
        self.mcts = MCTS(self.evaluator, self.cfg.mcts)

    def analyze(self, board: chess.Board, multipv: int = 5,
                simulations: int | None = None, pv_len: int = 8) -> Analysis:
        if mcts_outcome(board, claim_draw=self.cfg.mcts.claim_draw, in_search_tree=False) is not None:
            tv = self.mcts._terminal_value(board)
            return Analysis(board.fen(), value_to_cp(tv), (tv + 1.0) / 2.0, None, [])

        result = self.mcts.run(board, simulations=simulations, add_noise=False)
        order = np.argsort(-result.visits)  # most-visited first
        total_visits = float(result.visits.sum())

        lines: list[Line] = []
        child_wdl = result.child_wdl
        for rank in order[:multipv]:
            move = result.moves[rank]
            if child_wdl is not None and len(child_wdl) > rank:
                w, d, l = float(child_wdl[rank, 0]), float(child_wdl[rank, 1]), float(child_wdl[rank, 2])
                q_display = w - l
                win_prob = w + 0.5 * d
            else:
                q_display = float(result.q_values[rank])
                win_prob = (q_display + 1.0) / 2.0
            n = int(result.visits[rank])
            visit_pct = (n / total_visits * 100.0) if total_visits > 0 else 0.0
            pv = self._pv_for_move(board, result, move, max_len=pv_len)
            lines.append(Line(
                move.uci(), value_to_cp(q_display), win_prob,
                [m.uci() for m in pv], n, visit_pct,
            ))

        if len(order) and child_wdl is not None and len(child_wdl) > order[0]:
            bw, bd, bl = (
                float(child_wdl[order[0], 0]),
                float(child_wdl[order[0], 1]),
                float(child_wdl[order[0], 2]),
            )
            best_q = bw - bl
            best_wp = bw + 0.5 * bd
        elif len(order):
            best_q = float(result.q_values[order[0]])
            best_wp = (best_q + 1.0) / 2.0
        elif result.root_wdl is not None:
            rw, rd, rl = float(result.root_wdl[0]), float(result.root_wdl[1]), float(result.root_wdl[2])
            best_q = rw - rl
            best_wp = rw + 0.5 * rd
        else:
            best_q = float(result.root_value)
            best_wp = (best_q + 1.0) / 2.0
        best_move = result.best_move()

        return Analysis(
            fen=board.fen(),
            eval_cp=value_to_cp(best_q),
            win_prob=best_wp,
            best_move=best_move.uci(),
            lines=[asdict(line) for line in lines],
        )

    def _pv_for_move(self, board: chess.Board, result: SearchResult,
                     move: chess.Move, max_len: int = 8) -> list[chess.Move]:
        pv = result.principal_variation_from(move, max_len)
        if len(pv) >= max_len:
            return pv
        # Tree may be shallow for side lines; extend with greedy net policy.
        b = board.copy()
        for m in pv:
            b.push(m)
        claim_draw = self.cfg.mcts.claim_draw
        while len(pv) < max_len:
            if mcts_outcome(b, claim_draw=claim_draw, in_search_tree=False) is not None:
                break
            mapping = legal_move_indices(b)
            if not mapping:
                break
            logits, _ = self.evaluator.evaluate(b)
            best_idx = max(mapping, key=lambda i: float(logits[i]))
            next_move = mapping[best_idx]
            pv.append(next_move)
            b.push(next_move)
        return pv
