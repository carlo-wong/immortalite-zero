"""Self-play game generation for training."""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Generator

import chess
import chess.syzygy
import numpy as np
import torch

from ._python_mcts import mcts_outcome
from .config import BeautyConfig, Config, MCTSConfig, NetConfig, TrainConfig
from .encoding import NUM_INPUT_PLANES, POLICY_SIZE, board_to_planes, fill_planes_batch
from .inference import (
    CentralInferenceBroker,
    InferenceSettings,
    RemoteEvaluator,
    SharedInferenceArena,
)
from .mcts import (
    MCTS,
    SearchResult,
    _board_root_fen_and_moves,
    _load_native,
    _native_search_ready,
    _root_from_native_tree,
)
from .network import ChessNet, NetEvaluator
from .openings import diversity_move_uci, random_legal_opening_prefixes
from .profile import ProfileCounters

_EXPLORATION_MOVES = 20  # sample from the policy for this many plies, then argmax
GATE_OPENING_PLIES = 8

# Optional aux-head WDL labels (side-to-move POV). Independent of value_target / draw_penalty.
WDL_WIN = 0
WDL_DRAW = 1
WDL_LOSS = 2
WDL_UNLABELED = -1


def _selfplay_start_moves(
    cfg: Config,
    num_games: int,
    *,
    rng: np.random.Generator | None = None,
) -> list[list[str]] | None:
    """Build optional per-game uniform-legal prefixes for self-play."""
    plies = int(cfg.train.random_opening_plies)
    if plies <= 0 or num_games <= 0:
        return None
    probability = float(cfg.train.random_opening_probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("random_opening_probability must be in [0, 1]")
    if probability <= 0.0:
        return None
    if rng is None:
        rng = np.random.default_rng()
    selected = rng.random(num_games) < probability
    count = int(selected.sum())
    if count == 0:
        return [[] for _ in range(num_games)]
    prefixes = iter(random_legal_opening_prefixes(count, plies, rng=rng))
    return [next(prefixes) if enabled else [] for enabled in selected]


def _prefer_native_selfplay() -> bool:
    """True when native game actors are available and Python fallback is not forced."""
    from ._env import env_flag

    if env_flag(
        "IMMORTALITE_ZERO_FORCE_PYTHON",
        "IMMORTALITE_ONE_FORCE_PYTHON",
        default=False,
    ):
        return False
    native = _load_native()
    return native is not None and hasattr(native, "GameActorBatch")


def _color_from_native(value: int) -> chess.Color:
    """Convert native WHITE=0 / BLACK=1 to python-chess booleans."""
    if value == 0:
        return chess.WHITE
    if value == 1:
        return chess.BLACK
    raise ValueError(f"invalid native color: {value}")


def _native_match_actors_ready() -> bool:
    """True when the loaded extension supports dual-net native match actors."""
    if not _prefer_native_selfplay():
        return False
    native = _load_native()
    return hasattr(native.GameActorBatch, "pending_net_ids")


def _mcts_cfg_dict(cfg: Config) -> dict[str, Any]:
    return {
        "simulations": cfg.mcts.simulations,
        "c_puct": cfg.mcts.c_puct,
        "dirichlet_alpha": cfg.mcts.dirichlet_alpha,
        "dirichlet_epsilon": cfg.mcts.dirichlet_epsilon,
        "gumbel_c_visit": cfg.mcts.gumbel_c_visit,
        "gumbel_c_scale": cfg.mcts.gumbel_c_scale,
        "draw_contempt": cfg.mcts.draw_contempt,
        "football_contempt": bool(cfg.mcts.football_contempt),
        "root_policy_temp": float(cfg.mcts.root_policy_temp),
        "claim_draw": cfg.mcts.claim_draw,
        "fpu_reduction": cfg.mcts.fpu_reduction,
        "sticky_checkmates": bool(cfg.mcts.sticky_checkmates),
    }


def _coerce_native_result(raw: Any, board: chess.Board, cfg: Config) -> SearchResult:
    moves = list(raw["moves"] if isinstance(raw, dict) else raw.moves)
    if moves and isinstance(moves[0], str):
        moves = [chess.Move.from_uci(m) for m in moves]
    root_wdl = (
        np.asarray(raw["root_wdl"], dtype=np.float32)
        if isinstance(raw, dict) and "root_wdl" in raw
        else None
    )
    searched_root_wdl = (
        np.asarray(raw["searched_root_wdl"], dtype=np.float32)
        if isinstance(raw, dict) and "searched_root_wdl" in raw
        else None
    )
    child_wdl = (
        np.asarray(raw["child_wdl"], dtype=np.float64)
        if isinstance(raw, dict) and "child_wdl" in raw
        else None
    )
    return SearchResult(
        moves=moves,
        indices=list(raw["indices"] if isinstance(raw, dict) else raw.indices),
        visits=np.asarray(raw["visits"] if isinstance(raw, dict) else raw.visits, dtype=np.float64),
        q_values=np.asarray(
            raw["q_values"] if isinstance(raw, dict) else raw.q_values, dtype=np.float64
        ),
        priors=np.asarray(raw["priors"] if isinstance(raw, dict) else raw.priors, dtype=np.float64),
        clean_priors=np.asarray(
            raw["clean_priors"] if isinstance(raw, dict) else raw.clean_priors, dtype=np.float64
        ),
        root_value=float(raw["root_value"] if isinstance(raw, dict) else raw.root_value),
        _root=_root_from_native_tree(raw),
        _board=board,
        _cfg=cfg.mcts,
        root_wdl=root_wdl,
        searched_root_wdl=searched_root_wdl,
        child_wdl=child_wdl,
    )


@dataclass
class _NativeGameState:
    board: chess.Board
    samples: list[Sample]
    moves: list[str]
    move_count: int
    low_value_streak: dict[chess.Color, int]
    last_root_value: float
    session: Any | None = None
    finished: GameResult | None = None
    no_legal_moves: bool = False
    resigned_winner: chess.Color | None = None
    tablebase_winner: chess.Color | None = None
    tablebase_draw: bool = False
    source_iter: int = 0


@dataclass
class Sample:
    planes: np.ndarray      # (20, 8, 8)
    policy: np.ndarray      # (POLICY_SIZE,)
    player: chess.Color
    value: float = 0.0      # filled in once the game finishes
    source_iter: int = 0
    root_q: float = 0.0     # STM-POV searched_root_q (value_target root_q / q_z)
    # KL(π_target ‖ π_prior) at self-play write time; used only for surprise weighting.
    policy_surprise: float = 0.0
    # Terminal WDL class for optional aux head: 0=W, 1=D, 2=L, -1=unlabeled (STM POV).
    wdl: int = WDL_UNLABELED
    # Soft WDL target distribution (W, D, L) in STM POV when value_target == "wdl_q_z".
    wdl_probs: tuple[float, float, float] | None = None
    # Per-ply MCTS searched root WDL (W, D, L) in STM POV.
    root_wdl: tuple[float, float, float] | None = None


def _clone_sample(sample: Sample) -> Sample:
    return Sample(
        planes=np.asarray(sample.planes).copy(),
        policy=np.asarray(sample.policy).copy(),
        player=sample.player,
        value=float(sample.value),
        source_iter=int(sample.source_iter),
        root_q=float(sample.root_q),
        policy_surprise=float(sample.policy_surprise),
        wdl=int(sample.wdl),
        wdl_probs=tuple(sample.wdl_probs) if sample.wdl_probs is not None else None,
        root_wdl=tuple(sample.root_wdl) if sample.root_wdl is not None else None,
    )


def expand_samples_by_policy_surprise(
    samples: list[Sample],
    weight: float,
    *,
    rng: np.random.Generator | None = None,
) -> list[Sample]:
    """Replicate training samples by KataGo frequency weights. ``weight<=0`` is a no-op."""
    from .policy_surprise import (
        frequency_weights_from_surprises,
        replicate_counts_from_weights,
    )

    if weight <= 0.0 or not samples:
        return samples
    surprises = [float(s.policy_surprise) for s in samples]
    weights = frequency_weights_from_surprises(surprises, weight)
    if rng is None:
        rng = np.random.default_rng()
    counts = replicate_counts_from_weights(weights, rng)
    out: list[Sample] = []
    for sample, copies in zip(samples, counts):
        if copies <= 0:
            continue
        out.append(sample if copies == 1 else _clone_sample(sample))
        for _ in range(copies - 1):
            out.append(_clone_sample(sample))
    return out if out else list(samples)


def _validate_policy_target(policy_target: str) -> str:
    value = str(policy_target)
    if value not in ("gumbel", "visits"):
        raise ValueError(f"policy_target must be 'gumbel' or 'visits', got {policy_target!r}")
    return value


def _policy_target_from_result(
    result: SearchResult, improved: np.ndarray, policy_target: str
) -> np.ndarray:
    mode = _validate_policy_target(policy_target)
    if mode == "visits":
        visits = np.asarray(result.visits, dtype=np.float64)
        total = float(visits.sum())
        if total > 0.0:
            return visits / total
    return improved


def _policy_surprise_from_result(result: SearchResult, improved: np.ndarray) -> float:
    from .policy_surprise import policy_kl_target_from_prior

    return policy_kl_target_from_prior(result.clean_priors, improved)


@dataclass
class EvalRequest:
    board: chess.Board
    search_turn: chess.Color


@dataclass
class GameResult:
    samples: list[Sample]
    termination: str
    # Actual game winner (None for draws / truncations). Must not be inferred from
    # sample.value — that breaks when value_target=root_q (per-ply search Q).
    winner: chess.Color | None = None
    moves: list[str] = field(default_factory=list)  # UCI moves played
    opening_prefix_plies: int = 0


_DRAW_TERMINATION_NAMES = {
    chess.Termination.STALEMATE: "stalemate",
    chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
    chess.Termination.THREEFOLD_REPETITION: "threefold_repetition",
    chess.Termination.FIVEFOLD_REPETITION: "fivefold_repetition",
    chess.Termination.FIFTY_MOVES: "fifty_moves",
    chess.Termination.SEVENTYFIVE_MOVES: "seventyfive_moves",
}
_DRAW_TERMINATION_SET = set(_DRAW_TERMINATION_NAMES.values())
_DECISIVE_TERMINATION_SET = frozenset({"checkmate", "resign", "tablebase_win"})


def wdl_label_from_result(
    player: chess.Color,
    termination: str,
    winner: chess.Color | None,
) -> int:
    """STM-POV WDL class from game termination + winner. Ignores draw_penalty."""
    if termination in _DECISIVE_TERMINATION_SET and winner is not None:
        return WDL_WIN if player == winner else WDL_LOSS
    if termination in _DRAW_TERMINATION_SET or termination == "tablebase_draw":
        return WDL_DRAW
    # max_moves, no_legal_moves, unknown / nonterminal → unsupervised
    return WDL_UNLABELED


def assign_sample_wdl(
    samples: list[Sample],
    *,
    termination: str,
    winner: chess.Color | None,
    enabled: bool,
) -> None:
    """Fill Sample.wdl for Python completion and native GameActorBatch wrappers."""
    if not enabled:
        for sample in samples:
            sample.wdl = WDL_UNLABELED
        return
    for sample in samples:
        sample.wdl = wdl_label_from_result(sample.player, termination, winner)


@dataclass
class _ActiveGame:
    gen: Generator[EvalRequest, tuple[np.ndarray, float], GameResult]
    pending: EvalRequest


def _tablebase_adjudication(board: chess.Board, tablebase: Any | None, max_pieces: int
                            ) -> tuple[str | None, chess.Color | None]:
    if tablebase is None or chess.popcount(board.occupied) > max_pieces:
        return None, None
    try:
        wdl = int(tablebase.probe_wdl(board))
    except (KeyError, chess.syzygy.MissingTableError):
        return None, None
    if wdl == 2:
        return "tablebase_win", board.turn
    if wdl == -2:
        return "tablebase_win", not board.turn
    if wdl in {-1, 0, 1}:
        return "tablebase_draw", None
    return None, None


def tempered_policy(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Return p ∝ probs^(1/T), renormalized. For move sampling only — not stored targets."""
    p = np.asarray(probs, dtype=np.float64)
    total = float(p.sum())
    if total <= 0.0:
        raise ValueError("probs must sum to a positive value")
    p = p / total
    t = float(temperature)
    if abs(t - 1.0) <= 1e-12:
        return p
    logits = np.log(np.clip(p, 1e-12, None)) / t
    logits -= logits.max()
    out = np.exp(logits)
    out /= out.sum()
    return out


def play_game_gen(cfg: Config, simulations: int, *, add_noise: bool = True,
                  exploration_moves: int = _EXPLORATION_MOVES,
                  tablebase: Any | None = None,
                  source_iter: int = 0,
                  start_moves: list[str] | None = None,
                  allow_pcr: bool = True,
                  ) -> Generator[EvalRequest, tuple[np.ndarray, float], GameResult]:
    board = chess.Board()
    mcts = MCTS(None, cfg.mcts)
    opening_plies = max(0, int(cfg.train.opening_root_policy_plies))
    opening_temp = float(cfg.train.opening_root_policy_temp)
    opening_mcts: MCTS | None = None
    if (
        opening_plies > 0
        and opening_temp > 0.0
        and abs(opening_temp - float(cfg.mcts.root_policy_temp)) > 1e-6
    ):
        opening_mcts = MCTS(None, replace(cfg.mcts, root_policy_temp=opening_temp))
    samples: list[Sample] = []
    moves: list[str] = []
    move_count = 0
    no_legal_moves = False
    resigned_winner: chess.Color | None = None
    tablebase_winner: chess.Color | None = None
    tablebase_draw = False
    low_value_streak = {chess.WHITE: 0, chess.BLACK: 0}
    last_root_value = 0.0
    pcr_active = (
        allow_pcr
        and int(cfg.train.fast_sims) > 0
        and float(cfg.train.full_search_prob) < 1.0
    )

    if start_moves:
        for uci in start_moves:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError(f"illegal start move {uci!r} in position {board.fen()}")
            board.push(move)
            moves.append(uci)
            move_count += 1

    from ._python_mcts import mcts_outcome

    while (
        mcts_outcome(board, claim_draw=cfg.mcts.claim_draw, in_search_tree=False) is None
        and move_count < cfg.train.max_game_moves
    ):
        tb_termination, tb_winner = _tablebase_adjudication(board, tablebase, cfg.train.tb_max_pieces)
        if tb_termination == "tablebase_win":
            tablebase_winner = tb_winner
            break
        if tb_termination == "tablebase_draw":
            tablebase_draw = True
            break

        is_full = True
        if pcr_active:
            is_full = random.random() < float(cfg.train.full_search_prob)
        ply_sims = simulations if is_full else int(cfg.train.fast_sims)
        ply_noise = add_noise and is_full

        search_turn = board.turn
        ply_mcts = (
            opening_mcts
            if (ply_noise and opening_mcts is not None and move_count < opening_plies)
            else mcts
        )
        search = ply_mcts.search_gen(board, simulations=ply_sims, add_noise=ply_noise)
        req = next(search)
        while True:
            logits, value = yield EvalRequest(req, search_turn)
            try:
                req = search.send((logits, value))
            except StopIteration as stop:
                result = stop.value
                break
        if not result.moves:
            no_legal_moves = True
            break

        improved = result.improved_policy()
        target_policy = _policy_target_from_result(result, improved, cfg.train.policy_target)
        if is_full:
            if result.searched_root_wdl is not None:
                root_wdl_t = (
                    float(result.searched_root_wdl[0]),
                    float(result.searched_root_wdl[1]),
                    float(result.searched_root_wdl[2]),
                )
            else:
                v_clamped = max(-1.0, min(1.0, float(result.searched_root_q)))
                root_wdl_t = (0.5 * (1.0 + v_clamped), 0.0, 0.5 * (1.0 - v_clamped))
            if cfg.train.value_target == "wdl_q_z":
                last_root_value = root_wdl_t[0] - root_wdl_t[2]
            else:
                last_root_value = float(result.searched_root_q)
            policy = np.zeros(POLICY_SIZE, dtype=np.float32)
            for idx, p in zip(result.indices, target_policy):
                policy[idx] = p
            samples.append(Sample(
                board_to_planes(board).astype(np.float16),
                policy.astype(np.float16),
                board.turn,
                source_iter=source_iter,
                root_q=last_root_value,
                policy_surprise=_policy_surprise_from_result(result, target_policy),
                root_wdl=root_wdl_t,
            ))

            resign_enabled = cfg.train.resign_plies > 0 and cfg.train.resign_threshold >= -1.0
            if resign_enabled and move_count >= cfg.train.resign_min_moves:
                player = board.turn
                if last_root_value <= cfg.train.resign_threshold:
                    low_value_streak[player] += 1
                else:
                    low_value_streak[player] = 0
                if low_value_streak[player] >= cfg.train.resign_plies:
                    resigned_winner = not player
                    break

        if move_count < exploration_moves:
            if cfg.train.sample_from_visits:
                temp_plies = int(cfg.train.move_temperature_plies)
                T = (
                    max(float(cfg.train.move_temperature), 1e-3)
                    if (temp_plies > 0 and move_count < temp_plies)
                    else 0.5
                )
                visits = np.asarray(result.visits, dtype=np.float64)
                pos = visits > 0.0
                if bool(np.any(pos)):
                    probs = np.zeros_like(visits)
                    lv = np.log(visits[pos]) / T
                    lv -= np.max(lv)
                    w = np.exp(lv)
                    probs[pos] = w / np.sum(w)
                else:
                    probs = improved.astype(np.float64)
                    probs /= probs.sum()
            else:
                probs = improved.astype(np.float64)
                probs = probs / probs.sum()
                T = float(cfg.train.move_temperature)
                temp_plies = int(cfg.train.move_temperature_plies)
                if temp_plies > 0 and move_count < temp_plies and abs(T - 1.0) > 1e-12:
                    probs = tempered_policy(probs, T)
            choice = np.random.choice(len(result.moves), p=probs)
            move = result.moves[choice]
        else:
            move = result.best_move()

        board.push(move)
        moves.append(move.uci())
        move_count += 1

    outcome = mcts_outcome(board, claim_draw=cfg.mcts.claim_draw, in_search_tree=False)
    resigned = resigned_winner is not None
    tablebase_win = tablebase_winner is not None
    hit_max_moves = move_count >= cfg.train.max_game_moves and outcome is None and not resigned
    termination = _termination_reason(outcome, hit_max_moves=hit_max_moves,
                                      no_legal_moves=no_legal_moves, resigned=resigned,
                                      tablebase_win=tablebase_win, tablebase_draw=tablebase_draw)
    winner_override = tablebase_winner if tablebase_winner is not None else resigned_winner
    _assign_values(
        samples,
        outcome,
        termination,
        cfg,
        move_count,
        winner_override=winner_override,
        truncation_bootstrap=last_root_value,
    )
    if termination in {"checkmate", "resign", "tablebase_win"}:
        if winner_override is not None:
            winner = winner_override
        elif outcome is not None:
            winner = outcome.winner
        else:
            winner = None
    else:
        winner = None
    assign_sample_wdl(
        samples,
        termination=termination,
        winner=winner,
        enabled=bool(cfg.net.wdl_head),
    )
    return GameResult(
        samples=samples,
        termination=termination,
        winner=winner,
        moves=moves,
        opening_prefix_plies=len(start_moves or []),
    )


def _gate_result_letter(winner: int, a_is_white: bool) -> str:
    if winner == 0:
        return "D"
    if (winner == 1 and a_is_white) or (winner == -1 and not a_is_white):
        return "W"
    return "L"


def _opening_row(game_idx: int, a_is_white: bool, game: GameResult, winner: int) -> dict[str, Any]:
    return {
        "game_idx": game_idx,
        "a_is_white": int(a_is_white),
        "opening_uci": " ".join(game.moves[:GATE_OPENING_PLIES]),
        "moves_uci": " ".join(game.moves),
        "result": _gate_result_letter(winner, a_is_white),
        "termination": game.termination,
        "plies": len(game.samples),
    }


def play_game(evaluator: NetEvaluator, cfg: Config, simulations: int,
              tablebase: Any | None = None, source_iter: int = 0) -> GameResult:
    games = play_games_batched(
        evaluator, cfg, simulations, num_games=1, concurrency=1,
        tablebase=tablebase,
    )
    return games[0]


def _finalize_native_game(state: _NativeGameState, cfg: Config) -> GameResult:
    outcome = mcts_outcome(state.board, claim_draw=cfg.mcts.claim_draw, in_search_tree=False)
    resigned = state.resigned_winner is not None
    tablebase_win = state.tablebase_winner is not None
    hit_max_moves = (
        state.move_count >= cfg.train.max_game_moves and outcome is None and not resigned
    )
    termination = _termination_reason(
        outcome,
        hit_max_moves=hit_max_moves,
        no_legal_moves=state.no_legal_moves,
        resigned=resigned,
        tablebase_win=tablebase_win,
        tablebase_draw=state.tablebase_draw,
    )
    winner_override = (
        state.tablebase_winner if state.tablebase_winner is not None else state.resigned_winner
    )
    _assign_values(
        state.samples,
        outcome,
        termination,
        cfg,
        state.move_count,
        winner_override=winner_override,
        truncation_bootstrap=state.last_root_value,
    )
    if termination in {"checkmate", "resign", "tablebase_win"}:
        if winner_override is not None:
            winner = winner_override
        elif outcome is not None:
            winner = outcome.winner
        else:
            winner = None
    else:
        winner = None
    assign_sample_wdl(
        state.samples,
        termination=termination,
        winner=winner,
        enabled=bool(cfg.net.wdl_head),
    )
    return GameResult(
        samples=state.samples, termination=termination, winner=winner, moves=list(state.moves)
    )


def _native_start_session(
    native: Any, state: _NativeGameState, cfg: Config, simulations: int, add_noise: bool
) -> None:
    fen, history = _board_root_fen_and_moves(state.board)
    state.session = native.MctsSession(
        fen,
        simulations,
        _mcts_cfg_dict(cfg),
        add_noise,
        history if history else None,
    )


def _native_apply_search_result(
    state: _NativeGameState,
    result: SearchResult,
    cfg: Config,
    *,
    exploration_moves: int,
) -> None:
    if not result.moves:
        state.no_legal_moves = True
        state.finished = _finalize_native_game(state, cfg)
        state.session = None
        return

    improved = result.improved_policy()
    target_policy = _policy_target_from_result(result, improved, cfg.train.policy_target)
    if result.searched_root_wdl is not None:
        root_wdl_t = (
            float(result.searched_root_wdl[0]),
            float(result.searched_root_wdl[1]),
            float(result.searched_root_wdl[2]),
        )
    else:
        v_clamped = max(-1.0, min(1.0, float(result.searched_root_q)))
        root_wdl_t = (0.5 * (1.0 + v_clamped), 0.0, 0.5 * (1.0 - v_clamped))
    if cfg.train.value_target == "wdl_q_z":
        state.last_root_value = root_wdl_t[0] - root_wdl_t[2]
    else:
        state.last_root_value = float(result.searched_root_q)
    policy = np.zeros(POLICY_SIZE, dtype=np.float32)
    for idx, p in zip(result.indices, target_policy):
        policy[idx] = p
    state.samples.append(Sample(
        board_to_planes(state.board).astype(np.float16),
        policy.astype(np.float16),
        state.board.turn,
        source_iter=state.source_iter,
        root_q=state.last_root_value,
        policy_surprise=_policy_surprise_from_result(result, target_policy),
        root_wdl=root_wdl_t,
    ))

    resign_enabled = cfg.train.resign_plies > 0 and cfg.train.resign_threshold >= -1.0
    if resign_enabled and state.move_count >= cfg.train.resign_min_moves:
        player = state.board.turn
        if state.last_root_value <= cfg.train.resign_threshold:
            state.low_value_streak[player] += 1
        else:
            state.low_value_streak[player] = 0
        if state.low_value_streak[player] >= cfg.train.resign_plies:
            state.resigned_winner = not player
            state.finished = _finalize_native_game(state, cfg)
            state.session = None
            return

    if state.move_count < exploration_moves:
        if cfg.train.sample_from_visits:
            temp_plies = int(cfg.train.move_temperature_plies)
            T = (
                max(float(cfg.train.move_temperature), 1e-3)
                if (temp_plies > 0 and state.move_count < temp_plies)
                else 0.5
            )
            visits = np.asarray(result.visits, dtype=np.float64)
            pos = visits > 0.0
            if bool(np.any(pos)):
                probs = np.zeros_like(visits)
                lv = np.log(visits[pos]) / T
                lv -= np.max(lv)
                w = np.exp(lv)
                probs[pos] = w / np.sum(w)
            else:
                probs = improved.astype(np.float64)
                probs /= probs.sum()
        else:
            probs = improved.astype(np.float64)
            probs = probs / probs.sum()
            T = float(cfg.train.move_temperature)
            temp_plies = int(cfg.train.move_temperature_plies)
            if temp_plies > 0 and state.move_count < temp_plies and abs(T - 1.0) > 1e-12:
                probs = tempered_policy(probs, T)
        choice = np.random.choice(len(result.moves), p=probs)
        move = result.moves[choice]
    else:
        move = result.best_move()

    state.board.push(move)
    state.moves.append(move.uci())
    state.move_count += 1
    state.session = None


def _native_actor_config(cfg: Config, simulations: int, add_noise: bool,
                         exploration_moves: int, *, has_tablebase: bool = True,
                         allow_pcr: bool = True, allow_reuse_tree: bool = True,
                         allow_sample_from_visits: bool = True,
                         allow_opening_root_policy_temp: bool = True) -> dict[str, Any]:
    return {
        "simulations": simulations,
        "max_game_moves": cfg.train.max_game_moves,
        "claim_draw": cfg.mcts.claim_draw,
        "draw_contempt": cfg.mcts.draw_contempt,
        "draw_penalty": cfg.train.draw_penalty,
        "value_target": cfg.train.value_target,
        "policy_target": _validate_policy_target(cfg.train.policy_target),
        "value_q_ratio": cfg.train.value_q_ratio,
        "resign_threshold": cfg.train.resign_threshold,
        "resign_plies": cfg.train.resign_plies,
        "resign_min_moves": cfg.train.resign_min_moves,
        "move_temperature": cfg.train.move_temperature,
        "move_temperature_plies": cfg.train.move_temperature_plies,
        "exploration_moves": exploration_moves,
        "tb_max_pieces": cfg.train.tb_max_pieces if has_tablebase else 0,
        "fast_mate_bonus": cfg.train.fast_mate_bonus,
        "add_noise": add_noise,
        "fast_sims": int(cfg.train.fast_sims) if allow_pcr else 0,
        "full_search_prob": float(cfg.train.full_search_prob) if allow_pcr else 1.0,
        "reuse_tree": bool(cfg.train.reuse_tree) if allow_reuse_tree else False,
        "sample_from_visits": (
            bool(cfg.train.sample_from_visits) if allow_sample_from_visits else False
        ),
        "opening_root_policy_temp": (
            float(cfg.train.opening_root_policy_temp) if allow_opening_root_policy_temp else 1.0
        ),
        "opening_root_policy_plies": (
            int(cfg.train.opening_root_policy_plies) if allow_opening_root_policy_temp else 0
        ),
    }


def _pingpong_enabled() -> bool:
    from ._env import env_flag

    return env_flag("IMMORTALITE_ZERO_PINGPONG", default=True)


def _service_native_tablebase(batch: Any, tablebase: Any | None) -> None:
    requests = batch.tablebase_requests()
    if not requests:
        return
    ids = np.asarray([request["actor_id"] for request in requests], dtype=np.int32)
    outcomes = np.zeros(len(requests), dtype=np.int32)  # Unavailable
    for row, request in enumerate(requests):
        if tablebase is None:
            continue
        board = chess.Board(request["fen"])
        try:
            wdl = int(tablebase.probe_wdl(board))
        except (KeyError, chess.syzygy.MissingTableError):
            continue
        outcomes[row] = 1 if wdl == 2 else 2 if wdl == -2 else 3
    batch.apply_tablebase(ids, outcomes)


def _drain_native_completed(
    batch: Any,
    cfg: Config,
    start_moves: list[list[str]] | None,
    source_iter: int,
    completed: list[GameResult],
    on_game_finished: Callable[[GameResult], None] | None,
) -> int:
    raw = batch.take_completed()
    games = raw["games"]
    if not games:
        return 0
    raw_wdl = raw["wdl"] if ("wdl" in raw and cfg.train.value_target == "wdl_q_z") else None
    raw_root_wdl = raw["root_wdl"] if "root_wdl" in raw else None
    surprises = raw["policy_surprise"] if "policy_surprise" in raw else None
    for meta in games:
        start, end = int(meta["sample_start"]), int(meta["sample_end"])
        samples = [
            Sample(
                np.asarray(raw["planes"][row], dtype=np.float16),
                np.asarray(raw["policies"][row], dtype=np.float16),
                _color_from_native(int(raw["players"][row])),
                float(raw["values"][row]),
                source_iter=source_iter,
                root_q=float(raw["root_q"][row]),
                policy_surprise=(
                    float(surprises[row]) if surprises is not None else 0.0
                ),
                wdl_probs=(
                    (float(raw_wdl[row, 0]), float(raw_wdl[row, 1]), float(raw_wdl[row, 2]))
                    if raw_wdl is not None
                    else None
                ),
                root_wdl=(
                    (float(raw_root_wdl[row, 0]), float(raw_root_wdl[row, 1]), float(raw_root_wdl[row, 2]))
                    if raw_root_wdl is not None
                    else None
                ),
            )
            for row in range(start, end)
        ]
        winner_value = int(meta["winner"])
        termination = str(meta["termination"])
        winner = None if winner_value < 0 else _color_from_native(winner_value)
        assign_sample_wdl(
            samples,
            termination=termination,
            winner=winner,
            enabled=bool(cfg.net.wdl_head),
        )
        game = GameResult(
            samples=samples,
            termination=termination,
            winner=winner,
            moves=list(meta["moves"]),
            opening_prefix_plies=(
                len(start_moves[int(meta["actor_id"])]) if start_moves is not None else 0
            ),
        )
        completed.append(game)
        if on_game_finished is not None:
            on_game_finished(game)
    return len(games)


@dataclass
class _PingPongSlot:
    batch: Any
    out: np.ndarray
    num_games: int
    start_moves: list[list[str]] | None
    completed_count: int = 0
    ready: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool] | None = None
    inflight: tuple[np.ndarray, np.ndarray, Any] | None = None


def _prepare_pingpong_slot(
    slot: _PingPongSlot,
    cfg: Config,
    tablebase: Any | None,
    source_iter: int,
    completed: list[GameResult],
    on_game_finished: Callable[[GameResult], None] | None,
    use_linear_csr: bool,
) -> bool:
    """Advance tablebase/completions until slot needs an NN eval or has finished all games."""
    while slot.completed_count < slot.num_games:
        _service_native_tablebase(slot.batch, tablebase)
        actor_ids, planes = slot.batch.positions_needing_eval(slot.out)
        if len(actor_ids):
            if use_linear_csr:
                legal_indices, legal_offsets = slot.batch.pending_legal_linear_csr()
            else:
                legal_indices, legal_offsets = slot.batch.pending_legal_csr()
            slot.ready = (actor_ids, planes, legal_indices, legal_offsets, use_linear_csr)
            return True
        drained = _drain_native_completed(
            slot.batch, cfg, slot.start_moves, source_iter, completed, on_game_finished
        )
        slot.completed_count += drained
        if (
            drained == 0
            and slot.completed_count < slot.num_games
            and not slot.batch.tablebase_requests()
        ):
            raise RuntimeError("GameActorBatch stalled with no pending evals or completions")
    slot.ready = None
    return False


def _play_games_native_actors_pingpong(
    native: Any,
    evaluator: Any,
    cfg: Config,
    simulations: int,
    num_games: int,
    concurrency: int,
    on_game_finished: Callable[[GameResult], None] | None,
    on_step: Callable[[int], None] | None,
    tablebase: Any | None,
    *,
    add_noise: bool,
    exploration_moves: int,
    source_iter: int,
    profile: ProfileCounters | None,
    start_moves: list[list[str]] | None,
    slot_seeds: tuple[int, int],
) -> list[GameResult]:
    """Run two GameActorBatch pools in-process, overlapping C++ MCTS with async CUDA eval."""
    n0 = num_games // 2
    n1 = num_games - n0
    c0 = min(n0, max(1, concurrency // 2))
    c1 = min(n1, max(1, concurrency - c0))
    actor_cfg = _native_actor_config(
        cfg, simulations, add_noise, exploration_moves, has_tablebase=tablebase is not None
    )
    mcts_cfg = _mcts_cfg_dict(cfg)
    moves_0 = None if start_moves is None else start_moves[:n0]
    moves_1 = None if start_moves is None else start_moves[n0:]
    slots = [
        _PingPongSlot(
            batch=native.GameActorBatch(n0, actor_cfg, mcts_cfg, int(slot_seeds[0]), moves_0),
            out=np.empty((c0, 20, 8, 8), dtype=np.float32),
            num_games=n0,
            start_moves=moves_0,
        ),
        _PingPongSlot(
            batch=native.GameActorBatch(n1, actor_cfg, mcts_cfg, int(slot_seeds[1]), moves_1),
            out=np.empty((c1, 20, 8, 8), dtype=np.float32),
            num_games=n1,
            start_moves=moves_1,
        ),
    ]
    use_wdl = (
        bool(getattr(evaluator, "has_wdl", False))
        and hasattr(slots[0].batch, "apply_eval_legal_wdl")
    )
    use_linear_csr = (
        hasattr(slots[0].batch, "pending_legal_linear_csr")
        and bool(getattr(evaluator, "supports_linear_legal_indices", False))
    )

    def _submit(slot: _PingPongSlot) -> None:
        assert slot.ready is not None
        actor_ids, planes, legal_indices, legal_offsets, is_linear = slot.ready
        slot.ready = None
        if profile is not None:
            profile.add_count("selfplay.evaluated_positions", len(actor_ids))
            profile.observe("batch_width", len(actor_ids))
        pending = evaluator.submit_legal_eval(
            planes,
            legal_indices,
            legal_offsets,
            wdl=use_wdl,
            linear_indices=is_linear,
        )
        slot.inflight = (actor_ids, legal_offsets, pending)

    completed: list[GameResult] = []
    try:
        if _prepare_pingpong_slot(
            slots[0], cfg, tablebase, source_iter, completed, on_game_finished, use_linear_csr
        ):
            _submit(slots[0])
        _prepare_pingpong_slot(
            slots[1], cfg, tablebase, source_iter, completed, on_game_finished, use_linear_csr
        )

        cur = 0
        while slots[0].completed_count + slots[1].completed_count < num_games:
            other = 1 - cur
            # Enqueue the other slot BEFORE waiting on `cur` so the GPU transitions
            # back-to-back with zero idle bubble while CPU processes `cur`.
            if slots[other].inflight is None and slots[other].ready is not None:
                _submit(slots[other])

            if slots[cur].inflight is not None:
                actor_ids, legal_offsets, pending = slots[cur].inflight
                slots[cur].inflight = None
                legal_logits, out_val = evaluator.finish_legal_eval(pending)
                if use_wdl:
                    slots[cur].batch.apply_eval_legal_wdl(
                        actor_ids, legal_logits, legal_offsets, out_val
                    )
                else:
                    slots[cur].batch.apply_eval_legal(
                        actor_ids, legal_logits, legal_offsets, out_val
                    )
                if on_step is not None:
                    on_step(len(actor_ids))
                slots[cur].completed_count += _drain_native_completed(
                    slots[cur].batch, cfg, slots[cur].start_moves, source_iter,
                    completed, on_game_finished,
                )
                _prepare_pingpong_slot(
                    slots[cur], cfg, tablebase, source_iter, completed,
                    on_game_finished, use_linear_csr,
                )
            elif slots[cur].ready is not None:
                _submit(slots[cur])
                continue

            if slots[other].inflight is not None or slots[other].ready is not None:
                cur = other
            elif slots[cur].inflight is None and slots[cur].ready is None:
                break
    finally:
        for slot in slots:
            if slot.inflight is not None:
                _, _, pending = slot.inflight
                slot.inflight = None
                try:
                    evaluator.finish_legal_eval(pending)
                except BaseException:
                    pass
    return completed


def play_games_batched_native_actors(
    evaluator: NetEvaluator,
    cfg: Config,
    simulations: int,
    num_games: int,
    concurrency: int,
    on_game_finished: Callable[[GameResult], None] | None = None,
    on_step: Callable[[int], None] | None = None,
    tablebase: Any | None = None,
    *,
    add_noise: bool = True,
    exploration_moves: int = _EXPLORATION_MOVES,
    source_iter: int = 0,
    profile: ProfileCounters | None = None,
    base_seed: int | None = None,
    pingpong: bool | None = None,
) -> list[GameResult]:
    """Drive persistent native game actors while retaining Python NN and Syzygy ownership."""
    if num_games <= 0:
        return []
    if concurrency <= 0:
        raise ValueError("concurrency must be >= 1")
    native = _load_native()
    if native is None or not hasattr(native, "GameActorBatch"):
        raise RuntimeError("native GameActorBatch unavailable")
    if hasattr(evaluator, "profile"):
        evaluator.profile = profile

    total_started = time.perf_counter() if profile is not None else 0.0
    start_moves = _selfplay_start_moves(cfg, num_games)

    can_pingpong = (
        num_games >= 2
        and concurrency >= 2
        and hasattr(evaluator, "submit_legal_eval")
        and hasattr(evaluator, "finish_legal_eval")
    )
    use_pingpong = (
        bool(pingpong) and can_pingpong
        if pingpong is not None
        else (
            _pingpong_enabled()
            and can_pingpong
            and bool(getattr(evaluator, "supports_async_legal_eval", False))
        )
    )
    if use_pingpong:
        n0 = num_games // 2
        s0 = (
            int(base_seed)
            if base_seed is not None
            else int(np.random.randint(0, 2**31 - 1))
        )
        # C++ GameActorBatch seeds actor `id` with `base_seed + id`; offset Slot 1 by
        # `n0` so Slot 0 [s0, s0 + n0) and Slot 1 [s0 + n0, s0 + num_games) match a
        # single GameActorBatch(num_games, base_seed=s0) with zero seed overlap.
        seeds = (s0, (s0 + n0) & 0xFFFFFFFFFFFFFFFF)
        completed = _play_games_native_actors_pingpong(
            native,
            evaluator,
            cfg,
            simulations,
            num_games,
            concurrency,
            on_game_finished=on_game_finished,
            on_step=on_step,
            tablebase=tablebase,
            add_noise=add_noise,
            exploration_moves=exploration_moves,
            source_iter=source_iter,
            profile=profile,
            start_moves=start_moves,
            slot_seeds=seeds,
        )
        if profile is not None:
            profile.add_seconds("selfplay.total", time.perf_counter() - total_started)
            profile.add_count("selfplay.games", len(completed))
            for game in completed:
                profile.add_count(f"termination.{game.termination}")
                profile.observe("game_length", len(game.samples))
        return completed

    seed = (
        int(base_seed)
        if base_seed is not None
        else int(np.random.randint(0, 2**31 - 1))
    )
    batch = native.GameActorBatch(
        num_games,
        _native_actor_config(
            cfg, simulations, add_noise, exploration_moves,
            has_tablebase=tablebase is not None,
        ),
        _mcts_cfg_dict(cfg),
        seed,
        start_moves if start_moves is not None else None,
    )
    use_linear_csr = (
        hasattr(batch, "pending_legal_linear_csr")
        and bool(getattr(evaluator, "supports_linear_legal_indices", False))
    )
    completed: list[GameResult] = []
    out = np.empty((max(1, concurrency), 20, 8, 8), dtype=np.float32)
    while len(completed) < num_games:
        _service_native_tablebase(batch, tablebase)

        actor_ids, planes = batch.positions_needing_eval(out)
        if len(actor_ids):
            if profile is not None:
                profile.add_count("selfplay.evaluated_positions", len(actor_ids))
                profile.observe("batch_width", len(actor_ids))
            use_wdl = (
                bool(getattr(evaluator, "has_wdl", False))
                and hasattr(batch, "apply_eval_wdl")
            )
            if use_wdl and hasattr(evaluator, "evaluate_legal_wdl") and hasattr(batch, "apply_eval_legal_wdl"):
                if use_linear_csr:
                    legal_indices, legal_offsets = batch.pending_legal_linear_csr()
                    legal_logits, wdl = evaluator.evaluate_legal_wdl(
                        planes, legal_indices, legal_offsets, linear_indices=True
                    )
                else:
                    legal_indices, legal_offsets = batch.pending_legal_csr()
                    legal_logits, wdl = evaluator.evaluate_legal_wdl(
                        planes, legal_indices, legal_offsets
                    )
                batch.apply_eval_legal_wdl(actor_ids, legal_logits, legal_offsets, wdl)
            elif use_wdl and hasattr(evaluator, "evaluate_planes_wdl"):
                logits, wdl = evaluator.evaluate_planes_wdl(planes)
                batch.apply_eval_wdl(actor_ids, logits, wdl)
            elif hasattr(evaluator, "evaluate_legal"):
                if use_linear_csr:
                    legal_indices, legal_offsets = batch.pending_legal_linear_csr()
                    legal_logits, values = evaluator.evaluate_legal(
                        planes, legal_indices, legal_offsets, linear_indices=True
                    )
                else:
                    legal_indices, legal_offsets = batch.pending_legal_csr()
                    legal_logits, values = evaluator.evaluate_legal(
                        planes, legal_indices, legal_offsets
                    )
                batch.apply_eval_legal(actor_ids, legal_logits, legal_offsets, values)
            else:
                logits, values = evaluator.evaluate_planes(planes)
                batch.apply_eval(actor_ids, logits, values)
            if on_step is not None:
                on_step(len(actor_ids))

        _drain_native_completed(
            batch, cfg, start_moves, source_iter, completed, on_game_finished
        )
    if profile is not None:
        profile.add_seconds("selfplay.total", time.perf_counter() - total_started)
        profile.add_count("selfplay.games", len(completed))
        for game in completed:
            profile.add_count(f"termination.{game.termination}")
            profile.observe("game_length", len(game.samples))
    return completed


def play_games_batched_native(
    evaluator: NetEvaluator,
    cfg: Config,
    simulations: int,
    num_games: int,
    concurrency: int,
    on_game_finished: Callable[[GameResult], None] | None = None,
    on_step: Callable[[int], None] | None = None,
    tablebase: Any | None = None,
    *,
    add_noise: bool = True,
    exploration_moves: int = _EXPLORATION_MOVES,
    source_iter: int = 0,
    profile: ProfileCounters | None = None,
) -> list[GameResult]:
    """Cross-game batched self-play using native ``MctsSession`` + ``evaluate_planes``."""
    if num_games <= 0:
        return []
    if concurrency <= 0:
        raise ValueError("concurrency must be >= 1")

    total_started = time.perf_counter() if profile is not None else 0.0
    if hasattr(evaluator, "profile"):
        evaluator.profile = profile
    native = _load_native()
    if native is None or not _native_search_ready(native):
        raise RuntimeError("native MctsSession unavailable")

    active: list[_NativeGameState] = []
    launched = 0
    completed: list[GameResult] = []

    while len(completed) < num_games:
        while launched < num_games and len(active) < concurrency:
            active.append(_NativeGameState(
                board=chess.Board(),
                samples=[],
                moves=[],
                move_count=0,
                low_value_streak={chess.WHITE: 0, chess.BLACK: 0},
                last_root_value=0.0,
                source_iter=source_iter,
            ))
            launched += 1

        # Start searches / finish terminals for games without an active session.
        still_active: list[_NativeGameState] = []
        for state in active:
            if state.finished is not None:
                completed.append(state.finished)
                if on_game_finished is not None:
                    on_game_finished(state.finished)
                continue

            if state.session is not None:
                still_active.append(state)
                continue

            terminal_started = time.perf_counter() if profile is not None else 0.0
            is_terminal = (
                mcts_outcome(state.board, claim_draw=cfg.mcts.claim_draw, in_search_tree=False)
                is not None
                or state.move_count >= cfg.train.max_game_moves
            )
            if profile is not None:
                profile.add_seconds(
                    "selfplay.terminal_checks", time.perf_counter() - terminal_started
                )
                profile.add_count("selfplay.terminal_check_calls")
            if is_terminal:
                finalize_started = time.perf_counter() if profile is not None else 0.0
                game = _finalize_native_game(state, cfg)
                if profile is not None:
                    profile.add_seconds(
                        "selfplay.finalization", time.perf_counter() - finalize_started
                    )
                completed.append(game)
                if on_game_finished is not None:
                    on_game_finished(game)
                continue

            tablebase_started = time.perf_counter() if profile is not None else 0.0
            tb_termination, tb_winner = _tablebase_adjudication(
                state.board, tablebase, cfg.train.tb_max_pieces
            )
            if profile is not None:
                profile.add_seconds(
                    "selfplay.tablebase", time.perf_counter() - tablebase_started
                )
                profile.add_count("selfplay.tablebase_calls")
            if tb_termination == "tablebase_win":
                state.tablebase_winner = tb_winner
                finalize_started = time.perf_counter() if profile is not None else 0.0
                game = _finalize_native_game(state, cfg)
                if profile is not None:
                    profile.add_seconds(
                        "selfplay.finalization", time.perf_counter() - finalize_started
                    )
                completed.append(game)
                if on_game_finished is not None:
                    on_game_finished(game)
                continue
            if tb_termination == "tablebase_draw":
                state.tablebase_draw = True
                finalize_started = time.perf_counter() if profile is not None else 0.0
                game = _finalize_native_game(state, cfg)
                if profile is not None:
                    profile.add_seconds(
                        "selfplay.finalization", time.perf_counter() - finalize_started
                    )
                completed.append(game)
                if on_game_finished is not None:
                    on_game_finished(game)
                continue

            session_started = time.perf_counter() if profile is not None else 0.0
            _native_start_session(native, state, cfg, simulations, add_noise)
            if profile is not None:
                profile.add_seconds(
                    "selfplay.session_create", time.perf_counter() - session_started
                )
                profile.add_count("selfplay.sessions")
            still_active.append(state)

        active = still_active
        if not active:
            continue

        needing = [s for s in active if s.session is not None and not s.session.done()]
        if needing:
            positions_started = time.perf_counter() if profile is not None else 0.0
            plane_list = [
                np.asarray(s.session.positions_needing_eval(), dtype=np.float32)
                for s in needing
            ]
            if profile is not None:
                profile.add_seconds(
                    "selfplay.positions_needing_eval",
                    time.perf_counter() - positions_started,
                )
                profile.add_count("selfplay.positions_needing_eval_calls", len(needing))
            # Each session requests N=0 or N=1; stack non-empty.
            nonempty = [(s, p) for s, p in zip(needing, plane_list) if p.shape[0] > 0]
            if nonempty:
                assembly_started = time.perf_counter() if profile is not None else 0.0
                planes = np.concatenate([p for _, p in nonempty], axis=0)
                if profile is not None:
                    batch_size = int(planes.shape[0])
                    profile.add_seconds(
                        "selfplay.batch_assembly", time.perf_counter() - assembly_started
                    )
                    profile.add_count("selfplay.batch_allocations")
                    profile.add_count("selfplay.evaluated_positions", batch_size)
                    for threshold in (8, 16, 32):
                        if batch_size < threshold:
                            profile.add_count(
                                f"selfplay.positions_in_batches_lt_{threshold}",
                                batch_size,
                            )
                    if len(active) * 2 < concurrency:
                        profile.add_count("selfplay.tail_positions", batch_size)
                    profile.add_bytes("selfplay.assembled_planes", planes.nbytes)
                    profile.observe("batch_width", batch_size)
                    profile.observe("active_games", len(active))
                    profile.observe(
                        "batch_occupancy_pct",
                        round(100 * batch_size / max(1, concurrency)),
                    )
                evaluate_started = time.perf_counter() if profile is not None else 0.0
                use_wdl = bool(getattr(evaluator, "has_wdl", False))
                use_legal = (
                    (
                        hasattr(evaluator, "evaluate_legal_wdl")
                        if use_wdl
                        else hasattr(evaluator, "evaluate_legal")
                    )
                    and all(
                        hasattr(state.session, "pending_legal_indices")
                        and hasattr(
                            state.session,
                            "apply_eval_legal_wdl" if use_wdl else "apply_eval_legal",
                        )
                        for state, _ in nonempty
                    )
                )
                use_wdl_planes = (
                    use_wdl
                    and not use_legal
                    and callable(getattr(evaluator, "evaluate_planes_wdl", None))
                    and all(hasattr(state.session, "apply_eval_wdl") for state, _ in nonempty)
                )
                legal_indices: np.ndarray | None = None
                legal_offsets: np.ndarray | None = None
                wdl_batch: np.ndarray | None = None
                if use_legal:
                    legal_parts = [
                        np.asarray(state.session.pending_legal_indices(), dtype=np.int32)
                        for state, _ in nonempty
                    ]
                    legal_offsets = np.empty(len(legal_parts) + 1, dtype=np.int32)
                    legal_offsets[0] = 0
                    np.cumsum(
                        np.asarray([part.size for part in legal_parts], dtype=np.int32),
                        out=legal_offsets[1:],
                    )
                    legal_indices = (
                        np.concatenate(legal_parts)
                        if legal_parts
                        else np.empty(0, dtype=np.int32)
                    )
                    if use_wdl:
                        legal_logits, wdl_batch = evaluator.evaluate_legal_wdl(
                            planes, legal_indices, legal_offsets
                        )
                    else:
                        legal_logits, values_batch = evaluator.evaluate_legal(
                            planes, legal_indices, legal_offsets
                        )
                elif use_wdl_planes:
                    logits_batch, wdl_batch = evaluator.evaluate_planes_wdl(planes)
                else:
                    logits_batch, values_batch = evaluator.evaluate_planes(planes)
                if profile is not None:
                    profile.add_seconds(
                        "selfplay.evaluate_planes", time.perf_counter() - evaluate_started
                    )
                offset = 0
                apply_started = time.perf_counter() if profile is not None else 0.0
                for row, (state, p) in enumerate(nonempty):
                    n = int(p.shape[0])
                    if use_legal:
                        assert legal_offsets is not None
                        start = int(legal_offsets[row])
                        end = int(legal_offsets[row + 1])
                        if use_wdl:
                            assert wdl_batch is not None
                            state.session.apply_eval_legal_wdl(
                                legal_logits[start:end],
                                float(wdl_batch[row, 0]),
                                float(wdl_batch[row, 1]),
                                float(wdl_batch[row, 2]),
                            )
                        else:
                            state.session.apply_eval_legal(
                                legal_logits[start:end], float(values_batch[row])
                            )
                    elif use_wdl_planes:
                        assert wdl_batch is not None
                        state.session.apply_eval_wdl(
                            logits_batch[offset:offset + n], wdl_batch[offset:offset + n]
                        )
                    else:
                        state.session.apply_eval(
                            logits_batch[offset:offset + n], values_batch[offset:offset + n]
                        )
                    offset += n
                if profile is not None:
                    profile.add_seconds(
                        "selfplay.apply_eval", time.perf_counter() - apply_started
                    )
                    profile.add_count("selfplay.apply_eval_calls", len(nonempty))
                    if use_legal:
                        profile.add_count("selfplay.apply_eval_legal_calls", len(nonempty))
            if on_step is not None:
                on_step(len(active))

        next_active: list[_NativeGameState] = []
        for state in active:
            if state.session is None:
                next_active.append(state)
                continue
            if not state.session.done():
                next_active.append(state)
                continue
            if profile is not None and hasattr(state.session, "stats"):
                native_stats = state.session.stats()
                profile.add_count("native.session_steps", int(native_stats["steps"]))
                profile.add_count(
                    "native.simulations_completed",
                    int(native_stats["simulations_completed"]),
                )
                profile.add_count(
                    "native.nodes_expanded", int(native_stats["nodes_expanded"])
                )
            result_started = time.perf_counter() if profile is not None else 0.0
            result = _coerce_native_result(state.session.result(), state.board, cfg)
            if profile is not None:
                profile.add_seconds(
                    "selfplay.result_coercion", time.perf_counter() - result_started
                )
            application_started = time.perf_counter() if profile is not None else 0.0
            _native_apply_search_result(
                state, result, cfg, exploration_moves=exploration_moves
            )
            if profile is not None:
                profile.add_seconds(
                    "selfplay.result_application",
                    time.perf_counter() - application_started,
                )
            if state.finished is not None:
                completed.append(state.finished)
                if on_game_finished is not None:
                    on_game_finished(state.finished)
            else:
                next_active.append(state)
        active = next_active

    if profile is not None:
        profile.add_seconds("selfplay.total", time.perf_counter() - total_started)
        profile.add_count("selfplay.games", len(completed))
        for game in completed:
            profile.add_count(f"termination.{game.termination}")
            profile.observe("game_length", len(game.samples))
    return completed


def play_games_batched(evaluator: NetEvaluator, cfg: Config, simulations: int,
                       num_games: int, concurrency: int,
                       on_game_finished: Callable[[GameResult], None] | None = None,
                       on_step: Callable[[int], None] | None = None,
                       tablebase: Any | None = None,
                       profile: ProfileCounters | None = None,
                       ) -> list[GameResult]:
    if num_games <= 0:
        return []
    if concurrency <= 0:
        raise ValueError("concurrency must be >= 1")

    if _prefer_native_selfplay():
        return play_games_batched_native_actors(
            evaluator, cfg, simulations, num_games, concurrency,
            on_game_finished=on_game_finished,
            on_step=on_step,
            tablebase=tablebase,
            exploration_moves=int(cfg.train.exploration_moves),
            profile=profile,
        )

    start_moves = _selfplay_start_moves(cfg, num_games)
    active: list[_ActiveGame] = []
    launched = 0
    completed: list[GameResult] = []
    use_wdl = bool(getattr(evaluator, "has_wdl", False)) and hasattr(
        evaluator, "evaluate_planes_wdl"
    )

    while len(completed) < num_games:
        while launched < num_games and len(active) < concurrency:
            prefix = None if start_moves is None else start_moves[launched]
            gen = play_game_gen(
                cfg, simulations, tablebase=tablebase, start_moves=prefix,
                exploration_moves=int(cfg.train.exploration_moves),
            )
            active.append(_ActiveGame(gen=gen, pending=next(gen)))
            launched += 1

        boards = [state.pending.board for state in active]
        if use_wdl:
            planes = np.empty((len(boards), NUM_INPUT_PLANES, 8, 8), dtype=np.float32)
            fill_planes_batch(boards, planes)
            logits_batch, values_batch = evaluator.evaluate_planes_wdl(planes)
        elif hasattr(evaluator, "evaluate_batch"):
            logits_batch, values_batch = evaluator.evaluate_batch(boards)
        else:
            planes = np.empty((len(boards), NUM_INPUT_PLANES, 8, 8), dtype=np.float32)
            fill_planes_batch(boards, planes)
            logits_batch, values_batch = evaluator.evaluate_planes(planes)
        if on_step is not None:
            on_step(len(active))

        next_active: list[_ActiveGame] = []
        for state, logits, value in zip(active, logits_batch, values_batch):
            try:
                pending = state.gen.send((logits, value if use_wdl else float(value)))
                next_active.append(_ActiveGame(gen=state.gen, pending=pending))
            except StopIteration as stop:
                game = stop.value
                completed.append(game)
                if on_game_finished is not None:
                    on_game_finished(game)

        active = next_active

    return completed


def _config_from_dict(data: dict) -> Config:
    return Config(
        net=NetConfig(**data["net"]),
        mcts=MCTSConfig(**data["mcts"]),
        beauty=BeautyConfig(**data["beauty"]),
        train=TrainConfig(**data["train"]),
    )


def _config_to_dict(cfg: Config) -> dict:
    return {
        "net": {
            "blocks": cfg.net.blocks,
            "filters": cfg.net.filters,
            "value_bins": cfg.net.value_bins,
            "wdl_head": bool(cfg.net.wdl_head),
            "se_channels": int(cfg.net.se_channels),
            "policy_head": str(cfg.net.policy_head),
            "value_head": str(cfg.net.value_head),
        },
        "mcts": {
            "simulations": cfg.mcts.simulations,
            "c_puct": cfg.mcts.c_puct,
            "dirichlet_alpha": cfg.mcts.dirichlet_alpha,
            "dirichlet_epsilon": cfg.mcts.dirichlet_epsilon,
            "gumbel_c_visit": cfg.mcts.gumbel_c_visit,
            "gumbel_c_scale": cfg.mcts.gumbel_c_scale,
            "draw_contempt": cfg.mcts.draw_contempt,
            "football_contempt": bool(cfg.mcts.football_contempt),
            "root_policy_temp": float(cfg.mcts.root_policy_temp),
            "claim_draw": cfg.mcts.claim_draw,
            "fpu_reduction": float(cfg.mcts.fpu_reduction),
            "sticky_checkmates": bool(cfg.mcts.sticky_checkmates),
        },
        "beauty": {
            "enabled": cfg.beauty.enabled,
            "soundness_window": cfg.beauty.soundness_window,
            "w_sacrifice": cfg.beauty.w_sacrifice,
            "w_attack": cfg.beauty.w_attack,
            "w_tactical": cfg.beauty.w_tactical,
            "w_surprise": cfg.beauty.w_surprise,
        },
        "train": {
            "games_per_iteration": cfg.train.games_per_iteration,
            "selfplay_concurrency": cfg.train.selfplay_concurrency,
            "train_steps_per_iteration": cfg.train.train_steps_per_iteration,
            "batch_size": cfg.train.batch_size,
            "learning_rate": cfg.train.learning_rate,
            "lr_min": cfg.train.lr_min,
            "lr_warmup_iters": cfg.train.lr_warmup_iters,
            "lr_total_iters": cfg.train.lr_total_iters,
            "weight_decay": cfg.train.weight_decay,
            "replay_buffer_size": cfg.train.replay_buffer_size,
            "replay_window": cfg.train.replay_window,
            "max_game_moves": cfg.train.max_game_moves,
            "syzygy_path": cfg.train.syzygy_path,
            "tb_max_pieces": cfg.train.tb_max_pieces,
            "draw_penalty": cfg.train.draw_penalty,
            "value_target": cfg.train.value_target,
            "policy_target": _validate_policy_target(cfg.train.policy_target),
            "value_q_ratio": cfg.train.value_q_ratio,
            "resign_threshold": cfg.train.resign_threshold,
            "resign_plies": cfg.train.resign_plies,
            "resign_min_moves": cfg.train.resign_min_moves,
            "fast_mate_bonus": cfg.train.fast_mate_bonus,
            "sims_per_move": cfg.train.sims_per_move,
            "checkpoint_dir": cfg.train.checkpoint_dir,
            "grad_clip_norm": cfg.train.grad_clip_norm,
            "value_coef": cfg.train.value_coef,
            "wdl_coef": cfg.train.wdl_coef,
            "move_temperature": cfg.train.move_temperature,
            "move_temperature_plies": cfg.train.move_temperature_plies,
            "exploration_moves": int(cfg.train.exploration_moves),
            "random_opening_plies": cfg.train.random_opening_plies,
            "random_opening_probability": cfg.train.random_opening_probability,
            "policy_surprise_data_weight": cfg.train.policy_surprise_data_weight,
            "fast_sims": int(cfg.train.fast_sims),
            "full_search_prob": float(cfg.train.full_search_prob),
            "reuse_tree": bool(cfg.train.reuse_tree),
            "sample_from_visits": bool(cfg.train.sample_from_visits),
            "opening_root_policy_temp": float(cfg.train.opening_root_policy_temp),
            "opening_root_policy_plies": int(cfg.train.opening_root_policy_plies),
        },
    }


def _split_games(num_games: int, workers: int) -> list[int]:
    if workers <= 0:
        raise ValueError("workers must be >= 1")
    base = num_games // workers
    remainder = num_games % workers
    counts = [base + (1 if i < remainder else 0) for i in range(workers)]
    return [c for c in counts if c > 0]


# Per-process state for persistent SelfplayWorkerPool workers (spawn-safe).
_WORKER_STATE: dict[str, Any] = {}


def _selfplay_worker_init(
    net_cfg_dict: dict,
    device: str,
    syzygy_path: str | None,
    central: tuple[SharedInferenceArena, Any, tuple[Any, ...], InferenceSettings] | None = None,
) -> None:
    """Build + compile the net once per worker process."""
    torch.set_num_threads(1)
    tablebase = None
    if syzygy_path:
        tablebase = chess.syzygy.open_tablebase(syzygy_path)
    _WORKER_STATE.clear()
    _WORKER_STATE["tablebase"] = tablebase
    if central is None:
        net = ChessNet(NetConfig(**net_cfg_dict))
        net.to(device).eval()
        if device.startswith("cuda"):
            net = net.to(memory_format=torch.channels_last)
            if hasattr(torch, "compile"):
                net = torch.compile(net, dynamic=True)
        _WORKER_STATE["net"] = net
        _WORKER_STATE["device"] = device
        _WORKER_STATE["evaluator"] = NetEvaluator(net, device=device)
        _WORKER_STATE["net_builds"] = 1
    else:
        arena, request_queue, response_queues, settings = central
        _WORKER_STATE["central"] = (arena, request_queue, response_queues, settings)


def _load_worker_weights(weights_path: str) -> None:
    net = _WORKER_STATE["net"]
    device = _WORKER_STATE["device"]
    state = torch.load(weights_path, map_location=device)
    model_state = state["model"] if isinstance(state, dict) and "model" in state else state
    net_module = getattr(net, "_orig_mod", net)
    net_module.load_state_dict(model_state, strict=True)


def _selfplay_worker_run(payload: dict) -> tuple[
    list[Sample],
    dict[str, int],
    list[int],
    list[int],
    list[str],
    list[str],
]:
    """Reload weights and play games using the process-local compiled net."""
    n_games = int(payload["n_games"])
    weights_path = payload.get("weights_path")
    cfg = _config_from_dict(payload["cfg_dict"])
    sims = int(payload["sims"])
    seed = int(payload["seed"])

    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)

    central = _WORKER_STATE.get("central")
    if central is None:
        if weights_path is None:
            raise ValueError("legacy self-play worker requires weights_path")
        _load_worker_weights(str(weights_path))
        evaluator = _WORKER_STATE["evaluator"]
        concurrency = n_games
    else:
        arena, request_queue, response_queues, settings = central
        worker_id = int(payload["worker_id"])
        evaluator = RemoteEvaluator(
            arena, worker_id, request_queue,
            response_queues[worker_id], settings, int(payload["run_id"]),
            has_wdl=bool(cfg.net.wdl_head),
        )
        # RemoteEvaluator rejects batches larger than the shared slot; keep the
        # in-flight game count within that capacity.
        concurrency = min(n_games, int(arena.capacities[worker_id]))
    tablebase = _WORKER_STATE.get("tablebase")

    samples: list[Sample] = []
    termination_counts: Counter[str] = Counter()
    game_lengths: list[int] = []
    game_outcomes: list[int] = []
    first_moves: list[str] = []
    free_moves: list[str] = []
    games_done = payload.get("games_done")
    pcr_active = int(cfg.train.fast_sims) > 0 and float(cfg.train.full_search_prob) < 1.0

    def _on_game(game: GameResult) -> None:
        # Length metrics stay 1:1 with played plies (PCR only records full-search plies).
        game_len = (
            max(0, len(game.moves) - game.opening_prefix_plies)
            if pcr_active
            else len(game.samples)
        )
        game_lengths.append(game_len)
        train_samples = expand_samples_by_policy_surprise(
            game.samples, cfg.train.policy_surprise_data_weight,
        )
        samples.extend(train_samples)
        termination_counts[game.termination] += 1
        game_outcomes.append(_winner_of_worker(game))
        if game.moves:
            first_moves.append(game.moves[0])  # White first ply (may be forced prefix)
        free = diversity_move_uci(game.moves, game.opening_prefix_plies)
        if free is not None and cfg.train.random_opening_plies > 0:
            free_moves.append(free)
        if games_done is not None:
            games_done.value += 1

    play_games_batched(
        evaluator,
        cfg,
        simulations=sims,
        num_games=n_games,
        concurrency=concurrency,
        on_game_finished=_on_game,
        tablebase=tablebase,
    )
    return (
        samples,
        dict(termination_counts),
        game_lengths,
        game_outcomes,
        first_moves,
        free_moves,
    )


def _selfplay_worker(payload: dict) -> tuple[
    list[Sample],
    dict[str, int],
    list[int],
    list[int],
    list[str],
    list[str],
]:
    """One-shot worker: init net/compile, play, tear down (ephemeral pool path)."""
    net_cfg = payload["net_cfg"]
    device = str(payload["device"])
    syzygy_path = payload.get("syzygy_path")
    _selfplay_worker_init(net_cfg, device, syzygy_path)
    try:
        return _selfplay_worker_run(payload)
    finally:
        tablebase = _WORKER_STATE.get("tablebase")
        if tablebase is not None:
            tablebase.close()
        _WORKER_STATE.clear()


def _winner_of_worker(game: GameResult) -> int:
    """Map GameResult → +1 white win / -1 black win / 0 draw-or-other."""
    if game.termination not in {"checkmate", "resign", "tablebase_win"}:
        return 0
    if game.winner is None:
        return 0
    return 1 if game.winner == chess.WHITE else -1


def _merge_worker_results(
    results: list[
        tuple[list[Sample], dict[str, int], list[int], list[int], list[str], list[str]]
    ],
) -> tuple[list[Sample], Counter[str], list[int], list[int], list[str], list[str]]:
    all_samples: list[Sample] = []
    termination_counts: Counter[str] = Counter()
    game_lengths: list[int] = []
    game_outcomes: list[int] = []
    first_moves: list[str] = []
    free_moves: list[str] = []
    for samples, term_dict, lengths, outcomes, firsts, frees in results:
        all_samples.extend(samples)
        termination_counts.update(term_dict)
        game_lengths.extend(lengths)
        game_outcomes.extend(outcomes)
        first_moves.extend(firsts)
        free_moves.extend(frees)
    return (
        all_samples,
        termination_counts,
        game_lengths,
        game_outcomes,
        first_moves,
        free_moves,
    )


def _net_cfg_dict(net_cfg: NetConfig) -> dict:
    return {
        "blocks": net_cfg.blocks,
        "filters": net_cfg.filters,
        "value_bins": net_cfg.value_bins,
        "wdl_head": bool(net_cfg.wdl_head),
        "se_channels": int(net_cfg.se_channels),
        "policy_head": str(net_cfg.policy_head),
        "value_head": str(net_cfg.value_head),
    }


class SelfplayWorkerPool:
    """Long-lived spawn pool: compile once per worker, reload weights each iter."""

    def __init__(
        self,
        workers: int,
        net_cfg: NetConfig,
        device: str,
        syzygy_path: str | None = None,
        inference: InferenceSettings | None = None,
    ) -> None:
        if workers <= 1:
            raise ValueError("SelfplayWorkerPool requires workers > 1")
        self.workers = workers
        self.device = device
        self.inference = inference or InferenceSettings(enabled=False)
        from ._env import env_get

        central_raw = env_get(
            "IMMORTALITE_ZERO_CENTRAL_INFERENCE",
            "IMMORTALITE_ONE_CENTRAL_INFERENCE",
            default="1",
        )
        self.centralized = (
            self.inference.enabled
            and device.startswith("cuda")
            and (central_raw or "1") != "0"
        )
        self._closed = False
        self._ctx = mp.get_context("spawn")
        self._manager = self._ctx.Manager()
        self._games_done = self._manager.Value("i", 0)
        self._run_id = 0
        self._arena: SharedInferenceArena | None = None
        self._request_queue: Any | None = None
        self._response_queues: tuple[Any, ...] = ()
        central = None
        if self.centralized:
            # Each worker has at most its assigned games concurrently.
            self._arena = SharedInferenceArena.create(
                [self.inference.max_batch_size] * workers
            )
            self._request_queue = self._ctx.Queue(maxsize=max(1, self.inference.queue_depth * workers))
            self._response_queues = tuple(self._ctx.Queue() for _ in range(workers))
            central = (self._arena, self._request_queue, self._response_queues, self.inference)
        net_cfg_dict = _net_cfg_dict(net_cfg)
        self._pool = self._ctx.Pool(
            processes=workers,
            initializer=_selfplay_worker_init,
            initargs=(net_cfg_dict, "cpu" if self.centralized else device, syzygy_path, central),
        )

    def run(
        self,
        cfg: Config,
        weights_path: str | None,
        simulations: int,
        num_games: int,
        on_progress: Callable[[int], None] | None = None,
        evaluator: NetEvaluator | None = None,
    ) -> tuple[list[Sample], Counter[str], list[int], list[int], list[str], list[str]]:
        if self._closed:
            raise RuntimeError("SelfplayWorkerPool is closed")
        if num_games <= 0:
            return [], Counter(), [], [], [], []

        game_counts = _split_games(num_games, self.workers)
        if self.centralized and evaluator is None:
            raise ValueError("centralized self-play requires the parent NetEvaluator")
        cfg_dict = _config_to_dict(cfg)
        self._games_done.value = 0
        payloads = []
        for worker_id, n_worker_games in enumerate(game_counts):
            seed = (os.getpid() * 2654435761 + worker_id * 1597334677 + int(time.time())) & 0xFFFFFFFF
            payloads.append({
                "worker_id": worker_id,
                "n_games": n_worker_games,
                "cfg_dict": cfg_dict,
                "sims": simulations,
                "seed": seed,
                "games_done": self._games_done,
                "run_id": self._run_id,
            })
            if not self.centralized:
                payloads[-1]["weights_path"] = weights_path
        self._run_id += 1

        async_result = self._pool.map_async(_selfplay_worker_run, payloads)
        if not self.centralized:
            while not async_result.ready():
                if on_progress is not None:
                    on_progress(int(self._games_done.value))
                time.sleep(0.2)
        else:
            assert self._arena is not None and self._request_queue is not None and evaluator is not None
            broker = CentralInferenceBroker(
                evaluator, self._arena, self._request_queue, self._response_queues, self.inference
            )
            try:
                next_progress = 0.0
                while not async_result.ready():
                    broker.service_once(0.001)
                    if on_progress is not None:
                        now = time.monotonic()
                        if now >= next_progress:
                            on_progress(int(self._games_done.value))
                            next_progress = now + 0.2
                broker.drain_until(async_result.ready, poll_s=0.0)
            except BaseException:
                broker.abort()
                raise
        results = async_result.get()
        if on_progress is not None:
            on_progress(num_games)
        return _merge_worker_results(results)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._pool.close()
            self._pool.join()
        finally:
            self._manager.shutdown()
            if self._arena is not None:
                self._arena.close()
                self._arena.unlink()

    def __enter__(self) -> SelfplayWorkerPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def play_games_parallel(
    cfg: Config,
    net_cfg: NetConfig,
    weights_path: str,
    simulations: int,
    num_games: int,
    workers: int,
    device: str,
    syzygy_path: str | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> tuple[list[Sample], Counter[str], list[int], list[int], list[str], list[str]]:
    """One-shot parallel self-play (ephemeral pool). Prefer SelfplayWorkerPool in train."""
    if num_games <= 0:
        return [], Counter(), [], [], [], []
    if workers <= 1:
        raise ValueError("play_games_parallel requires workers > 1")

    game_counts = _split_games(num_games, workers)
    cfg_dict = _config_to_dict(cfg)
    net_cfg_dict = _net_cfg_dict(net_cfg)

    payloads = []
    for worker_id, n_worker_games in enumerate(game_counts):
        seed = (os.getpid() * 2654435761 + worker_id * 1597334677) & 0xFFFFFFFF
        payloads.append({
            "worker_id": worker_id,
            "n_games": n_worker_games,
            "weights_path": weights_path,
            "net_cfg": net_cfg_dict,
            "cfg_dict": cfg_dict,
            "sims": simulations,
            "device": device,
            "syzygy_path": syzygy_path,
            "seed": seed,
        })

    ctx = mp.get_context("spawn")
    with mp.Manager() as manager:
        games_done = manager.Value("i", 0)
        for payload in payloads:
            payload["games_done"] = games_done

        with ctx.Pool(processes=len(payloads)) as pool:
            async_result = pool.map_async(_selfplay_worker, payloads)
            while not async_result.ready():
                if on_progress is not None:
                    on_progress(int(games_done.value))
                time.sleep(0.2)
            results = async_result.get()
            if on_progress is not None:
                on_progress(num_games)

    return _merge_worker_results(results)


@dataclass
class _MatchChunkStats:
    score: float = 0.0
    wins_w: int = 0
    wins_b: int = 0
    losses_w: int = 0
    losses_b: int = 0
    draws_w: int = 0
    draws_b: int = 0
    game_lengths: list[int] | None = None
    termination_counts: Counter[str] | None = None
    openings: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.game_lengths is None:
            self.game_lengths = []
        if self.termination_counts is None:
            self.termination_counts = Counter()
        if self.openings is None:
            self.openings = []


def _record_match_game(
    stats: _MatchChunkStats,
    game: GameResult,
    a_is_white: bool,
    game_idx: int,
) -> None:
    winner = _winner_of_worker(game)
    stats.game_lengths.append(len(game.samples))
    stats.termination_counts[game.termination] += 1
    stats.openings.append(_opening_row(game_idx, a_is_white, game, winner))
    if winner == 0:
        stats.score += 0.5
        if a_is_white:
            stats.draws_w += 1
        else:
            stats.draws_b += 1
    elif (winner == 1 and a_is_white) or (winner == -1 and not a_is_white):
        stats.score += 1.0
        if a_is_white:
            stats.wins_w += 1
        else:
            stats.wins_b += 1
    else:
        if a_is_white:
            stats.losses_w += 1
        else:
            stats.losses_b += 1


def _subset_legal_csr(
    legal_indices: np.ndarray,
    legal_offsets: np.ndarray,
    rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a CSR subset for the given pending-batch row indices."""
    chunks: list[np.ndarray] = []
    offsets = [0]
    for row in rows:
        start = int(legal_offsets[int(row)])
        end = int(legal_offsets[int(row) + 1])
        chunks.append(np.asarray(legal_indices[start:end], dtype=np.int32))
        offsets.append(offsets[-1] + end - start)
    indices = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
    return indices, np.asarray(offsets, dtype=np.int32)


def _apply_match_eval(
    batch: Any,
    eval_a: Any,
    eval_b: Any,
    actor_ids: np.ndarray,
    planes: np.ndarray,
    net_ids: np.ndarray,
) -> None:
    """Route pending actor rows to the net that owns the side to move.

    Supports mixed-generation matches (e.g. WDL v2 vs scalar v1): each net
    uses its native head (WDL or scalar) and C++ backs up unified (W, D, L).
    """
    use_legal = hasattr(eval_a, "evaluate_legal") and hasattr(eval_b, "evaluate_legal")
    if use_legal:
        legal_indices, legal_offsets = batch.pending_legal_csr()
        for net_id, evaluator in ((0, eval_a), (1, eval_b)):
            rows = np.flatnonzero(net_ids == net_id)
            if rows.size == 0:
                continue
            sub_indices, sub_offsets = _subset_legal_csr(
                np.asarray(legal_indices), np.asarray(legal_offsets), rows
            )
            if (
                bool(getattr(evaluator, "has_wdl", False))
                and hasattr(evaluator, "evaluate_legal_wdl")
                and hasattr(batch, "apply_eval_legal_wdl")
            ):
                legal_logits, wdl = evaluator.evaluate_legal_wdl(
                    planes[rows], sub_indices, sub_offsets
                )
                batch.apply_eval_legal_wdl(actor_ids[rows], legal_logits, sub_offsets, wdl)
            else:
                legal_logits, values = evaluator.evaluate_legal(
                    planes[rows], sub_indices, sub_offsets
                )
                batch.apply_eval_legal(actor_ids[rows], legal_logits, sub_offsets, values)
        return

    for net_id, evaluator in ((0, eval_a), (1, eval_b)):
        rows = np.flatnonzero(net_ids == net_id)
        if rows.size == 0:
            continue
        if (
            bool(getattr(evaluator, "has_wdl", False))
            and hasattr(evaluator, "evaluate_planes_wdl")
            and hasattr(batch, "apply_eval_wdl")
        ):
            logits, wdl = evaluator.evaluate_planes_wdl(planes[rows])
            batch.apply_eval_wdl(actor_ids[rows], logits, wdl)
        else:
            logits, values = evaluator.evaluate_planes(planes[rows])
            batch.apply_eval(actor_ids[rows], logits, values)


def play_match_batched_native_actors(
    eval_a: NetEvaluator,
    eval_b: NetEvaluator,
    cfg: Config,
    simulations: int,
    num_games: int,
    concurrency: int,
    *,
    exploration_moves: int = 0,
    tablebase: Any | None = None,
    openings: list[list[str]] | None = None,
    on_progress: Callable[[int], None] | None = None,
    base_seed: int | None = None,
) -> _MatchChunkStats:
    """Run a dual-net strength match on persistent native game actors."""
    if num_games <= 0:
        return _MatchChunkStats()
    if concurrency <= 0:
        raise ValueError("concurrency must be >= 1")
    native = _load_native()
    if native is None or not hasattr(native, "GameActorBatch"):
        raise RuntimeError("native GameActorBatch unavailable")
    if not hasattr(native.GameActorBatch, "pending_net_ids"):
        raise RuntimeError("native GameActorBatch missing pending_net_ids (rebuild extension)")

    from engine.openings import opening_for_game

    start_moves = [
        list(opening_for_game(openings, game_idx) or [])
        for game_idx in range(num_games)
    ]
    a_is_white = [(game_idx % 2) == 0 for game_idx in range(num_games)]
    seed = (
        int(base_seed)
        if base_seed is not None
        else int(np.random.randint(0, 2**31 - 1))
    )
    batch = native.GameActorBatch(
        num_games,
        _native_actor_config(
            cfg, simulations, add_noise=False, exploration_moves=exploration_moves,
            has_tablebase=tablebase is not None,
            allow_pcr=False,
            allow_reuse_tree=False,
            allow_sample_from_visits=False,
            allow_opening_root_policy_temp=False,
        ),
        _mcts_cfg_dict(cfg),
        seed,
        start_moves=start_moves,
        a_is_white=a_is_white,
    )

    stats = _MatchChunkStats()
    completed = 0
    out = np.empty((max(1, concurrency), 20, 8, 8), dtype=np.float32)
    while completed < num_games:
        requests = batch.tablebase_requests()
        if requests:
            ids = np.asarray(
                [request["actor_id"] for request in requests], dtype=np.int32
            )
            outcomes = np.zeros(len(requests), dtype=np.int32)
            for row, request in enumerate(requests):
                if tablebase is None:
                    continue
                board = chess.Board(request["fen"])
                try:
                    wdl = int(tablebase.probe_wdl(board))
                except (KeyError, chess.syzygy.MissingTableError):
                    continue
                outcomes[row] = 1 if wdl == 2 else 2 if wdl == -2 else 3
            batch.apply_tablebase(ids, outcomes)

        actor_ids, planes = batch.positions_needing_eval(out)
        actor_ids = np.asarray(actor_ids)
        if actor_ids.size:
            net_ids = np.asarray(batch.pending_net_ids(), dtype=np.int32)
            _apply_match_eval(batch, eval_a, eval_b, actor_ids, planes, net_ids)

        raw = batch.take_completed()
        for meta in raw["games"]:
            actor_id = int(meta["actor_id"])
            start, end = int(meta["sample_start"]), int(meta["sample_end"])
            surprises = raw["policy_surprise"] if "policy_surprise" in raw else None
            samples = [
                Sample(
                    np.asarray(raw["planes"][sample_row], dtype=np.float16),
                    np.asarray(raw["policies"][sample_row], dtype=np.float16),
                    _color_from_native(int(raw["players"][sample_row])),
                    float(raw["values"][sample_row]),
                    source_iter=0,
                    root_q=float(raw["root_q"][sample_row]),
                    policy_surprise=(
                        float(surprises[sample_row]) if surprises is not None else 0.0
                    ),
                )
                for sample_row in range(start, end)
            ]
            winner_value = int(meta["winner"])
            termination = str(meta["termination"])
            winner = None if winner_value < 0 else _color_from_native(winner_value)
            assign_sample_wdl(
                samples,
                termination=termination,
                winner=winner,
                enabled=bool(cfg.net.wdl_head),
            )
            game = GameResult(
                samples=samples,
                termination=termination,
                winner=winner,
                moves=list(meta["moves"]),
            )
            _record_match_game(stats, game, a_is_white[actor_id], actor_id)
            completed += 1
            if on_progress is not None:
                on_progress(completed)
    return stats


def _run_match_games(
    eval_a: NetEvaluator,
    eval_b: NetEvaluator,
    match_cfg: Config,
    sims: int,
    n_games: int,
    exploration_moves: int,
    tablebase: Any | None,
    *,
    start_game_index: int = 0,
    on_game_finished: Callable[[], None] | None = None,
    openings: list[list[str]] | None = None,
) -> _MatchChunkStats:
    from engine.openings import opening_for_game

    stats = _MatchChunkStats()
    concurrency = max(1, min(n_games, match_cfg.train.selfplay_concurrency))
    active: list[tuple[object, EvalRequest, bool, int]] = []
    launched = 0

    while launched < n_games or active:
        while launched < n_games and len(active) < concurrency:
            game_idx = start_game_index + launched
            a_is_white = (game_idx % 2) == 0
            gen = play_game_gen(
                match_cfg,
                sims,
                add_noise=False,
                exploration_moves=exploration_moves,
                tablebase=tablebase,
                start_moves=opening_for_game(openings, game_idx),
                allow_pcr=False,
            )
            active.append((gen, next(gen), a_is_white, game_idx))
            launched += 1

        if not active:
            break

        a_indices: list[int] = []
        a_boards: list[chess.Board] = []
        b_indices: list[int] = []
        b_boards: list[chess.Board] = []
        for idx, (_, pending, a_is_white, _) in enumerate(active):
            if pending.search_turn == a_is_white:
                a_indices.append(idx)
                a_boards.append(pending.board)
            else:
                b_indices.append(idx)
                b_boards.append(pending.board)

        pending_eval: dict[int, tuple[np.ndarray, float | np.ndarray]] = {}
        if a_boards:
            if bool(getattr(eval_a, "has_wdl", False)) and hasattr(eval_a, "evaluate_planes_wdl"):
                a_planes = np.empty((len(a_boards), NUM_INPUT_PLANES, 8, 8), dtype=np.float32)
                fill_planes_batch(a_boards, a_planes)
                a_logits_batch, a_wdl_batch = eval_a.evaluate_planes_wdl(a_planes)
                for idx, logits, wdl in zip(a_indices, a_logits_batch, a_wdl_batch):
                    pending_eval[idx] = (logits, wdl)
            else:
                a_logits_batch, a_values_batch = eval_a.evaluate_batch(a_boards)
                for idx, logits, value in zip(a_indices, a_logits_batch, a_values_batch):
                    pending_eval[idx] = (logits, float(value))
        if b_boards:
            if bool(getattr(eval_b, "has_wdl", False)) and hasattr(eval_b, "evaluate_planes_wdl"):
                b_planes = np.empty((len(b_boards), NUM_INPUT_PLANES, 8, 8), dtype=np.float32)
                fill_planes_batch(b_boards, b_planes)
                b_logits_batch, b_wdl_batch = eval_b.evaluate_planes_wdl(b_planes)
                for idx, logits, wdl in zip(b_indices, b_logits_batch, b_wdl_batch):
                    pending_eval[idx] = (logits, wdl)
            else:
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
                _record_match_game(stats, stop.value, a_is_white, game_idx)
                if on_game_finished is not None:
                    on_game_finished()
        active = next_active

    return stats


def _match_worker(payload: dict) -> dict[str, Any]:
    worker_id = int(payload["worker_id"])
    n_games = int(payload["n_games"])
    start_game_index = int(payload["start_game_index"])
    weights_path_a = str(payload["weights_path_a"])
    weights_path_b = str(payload["weights_path_b"])
    net_cfg_a = NetConfig(**payload["net_cfg_a"])
    net_cfg_b = NetConfig(**payload["net_cfg_b"])
    cfg = _config_from_dict(payload["cfg_dict"])
    sims = int(payload["sims"])
    device = str(payload["device"])
    syzygy_path = payload.get("syzygy_path")
    exploration_moves = int(payload["exploration_moves"])
    seed = int(payload["seed"])
    openings = payload.get("openings")

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)

    tablebase = None
    if syzygy_path:
        tablebase = chess.syzygy.open_tablebase(syzygy_path)

    try:
        net_a = ChessNet(net_cfg_a)
        state_a = torch.load(weights_path_a, map_location=device)
        model_a = state_a["model"] if isinstance(state_a, dict) and "model" in state_a else state_a
        net_a.load_state_dict(model_a, strict=True)
        net_a.to(device).eval()

        net_b = ChessNet(net_cfg_b)
        state_b = torch.load(weights_path_b, map_location=device)
        model_b = state_b["model"] if isinstance(state_b, dict) and "model" in state_b else state_b
        net_b.load_state_dict(model_b, strict=True)
        net_b.to(device).eval()

        eval_a = NetEvaluator(net_a, device=device)
        eval_b = NetEvaluator(net_b, device=device)
        games_done = payload.get("games_done")

        def _on_game() -> None:
            if games_done is not None:
                games_done.value += 1

        stats = _run_match_games(
            eval_a,
            eval_b,
            cfg,
            sims,
            n_games,
            exploration_moves,
            tablebase,
            start_game_index=start_game_index,
            on_game_finished=_on_game,
            openings=openings,
        )
        return {
            "score": stats.score,
            "wins_w": stats.wins_w,
            "wins_b": stats.wins_b,
            "losses_w": stats.losses_w,
            "losses_b": stats.losses_b,
            "draws_w": stats.draws_w,
            "draws_b": stats.draws_b,
            "game_lengths": stats.game_lengths,
            "termination_counts": dict(stats.termination_counts),
            "openings": stats.openings,
        }
    finally:
        if tablebase is not None:
            tablebase.close()


def play_match_parallel(
    match_cfg: Config,
    net_cfg_a: NetConfig,
    net_cfg_b: NetConfig,
    weights_path_a: str,
    weights_path_b: str,
    n_games: int,
    sims: int,
    workers: int,
    device: str,
    exploration_moves: int,
    syzygy_path: str | None = None,
    on_progress: Callable[[int], None] | None = None,
    openings: list[list[str]] | None = None,
) -> _MatchChunkStats:
    if n_games <= 0:
        return _MatchChunkStats()
    if workers <= 1:
        raise ValueError("play_match_parallel requires workers > 1")

    game_counts = _split_games(n_games, workers)
    cfg_dict = _config_to_dict(match_cfg)
    net_cfg_a_dict = {
        "blocks": net_cfg_a.blocks,
        "filters": net_cfg_a.filters,
        "value_bins": net_cfg_a.value_bins,
        "wdl_head": bool(net_cfg_a.wdl_head),
        "se_channels": int(net_cfg_a.se_channels),
        "policy_head": str(net_cfg_a.policy_head),
        "value_head": str(net_cfg_a.value_head),
    }
    net_cfg_b_dict = {
        "blocks": net_cfg_b.blocks,
        "filters": net_cfg_b.filters,
        "value_bins": net_cfg_b.value_bins,
        "wdl_head": bool(net_cfg_b.wdl_head),
        "se_channels": int(net_cfg_b.se_channels),
        "policy_head": str(net_cfg_b.policy_head),
        "value_head": str(net_cfg_b.value_head),
    }

    payloads = []
    start_index = 0
    for worker_id, n_worker_games in enumerate(game_counts):
        seed = (os.getpid() * 2654435761 + worker_id * 1597334677) & 0xFFFFFFFF
        payloads.append({
            "worker_id": worker_id,
            "n_games": n_worker_games,
            "start_game_index": start_index,
            "weights_path_a": weights_path_a,
            "weights_path_b": weights_path_b,
            "net_cfg_a": net_cfg_a_dict,
            "net_cfg_b": net_cfg_b_dict,
            "cfg_dict": cfg_dict,
            "sims": sims,
            "device": device,
            "syzygy_path": syzygy_path,
            "exploration_moves": exploration_moves,
            "seed": seed,
            "openings": openings,
        })
        start_index += n_worker_games

    merged = _MatchChunkStats()
    ctx = mp.get_context("spawn")
    with mp.Manager() as manager:
        games_done = manager.Value("i", 0)
        for payload in payloads:
            payload["games_done"] = games_done

        with ctx.Pool(processes=len(payloads)) as pool:
            async_result = pool.map_async(_match_worker, payloads)
            while not async_result.ready():
                if on_progress is not None:
                    on_progress(int(games_done.value))
                time.sleep(0.2)
            results = async_result.get()
            if on_progress is not None:
                on_progress(n_games)

    for chunk in results:
        merged.score += float(chunk["score"])
        merged.wins_w += int(chunk["wins_w"])
        merged.wins_b += int(chunk["wins_b"])
        merged.losses_w += int(chunk["losses_w"])
        merged.losses_b += int(chunk["losses_b"])
        merged.draws_w += int(chunk["draws_w"])
        merged.draws_b += int(chunk["draws_b"])
        merged.game_lengths.extend(chunk["game_lengths"])
        merged.termination_counts.update(chunk["termination_counts"])
        merged.openings.extend(chunk.get("openings") or [])

    return merged


def _termination_reason(outcome: chess.Outcome | None, *,
                        hit_max_moves: bool, no_legal_moves: bool, resigned: bool = False,
                        tablebase_win: bool = False, tablebase_draw: bool = False) -> str:
    if tablebase_win:
        return "tablebase_win"
    if tablebase_draw:
        return "tablebase_draw"
    if resigned:
        return "resign"
    if outcome is not None:
        if outcome.termination == chess.Termination.CHECKMATE:
            return "checkmate"
        draw_name = _DRAW_TERMINATION_NAMES.get(outcome.termination)
        if draw_name is not None:
            return draw_name
        if outcome.winner is None:
            return outcome.termination.name.lower()
    if hit_max_moves:
        return "max_moves"
    if no_legal_moves:
        return "no_legal_moves"
    return "no_legal_moves"


def _assign_values(samples: list[Sample], outcome: chess.Outcome | None,
                   termination: str, cfg: Config, move_count: int,
                   winner_override: chess.Color | None = None,
                   truncation_bootstrap: float = 0.0) -> None:
    if cfg.train.value_target == "wdl_q_z":
        alpha = float(cfg.train.value_q_ratio)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"value_q_ratio must be in [0, 1], got {alpha}")
        winner = (
            winner_override if winner_override is not None
            else (outcome.winner if outcome is not None else None)
        )
        is_max_moves = termination == "max_moves" and bool(samples)
        is_decisive = termination in _DECISIVE_TERMINATION_SET and winner is not None
        last_player = samples[-1].player if is_max_moves else chess.WHITE
        if is_max_moves and samples[-1].root_wdl is not None:
            last_wdl = samples[-1].root_wdl
        else:
            v_b = max(-1.0, min(1.0, float(truncation_bootstrap)))
            last_wdl = (0.5 * (1.0 + v_b), 0.0, 0.5 * (1.0 - v_b))
        for s in samples:
            if s.root_wdl is not None:
                rw, rd, rl = s.root_wdl
            else:
                vq = max(-1.0, min(1.0, float(s.root_q)))
                rw, rd, rl = 0.5 * (1.0 + vq), 0.0, 0.5 * (1.0 - vq)
            if is_max_moves:
                zw, zd, zl = (
                    last_wdl if s.player == last_player else (last_wdl[2], last_wdl[1], last_wdl[0])
                )
            elif is_decisive:
                zw, zd, zl = (1.0, 0.0, 0.0) if s.player == winner else (0.0, 0.0, 1.0)
            else:
                zw, zd, zl = (0.0, 1.0, 0.0)
            w = alpha * rw + (1.0 - alpha) * zw
            d = alpha * rd + (1.0 - alpha) * zd
            l = alpha * rl + (1.0 - alpha) * zl
            tot = w + d + l
            if tot > 0.0:
                w, d, l = w / tot, d / tot, l / tot
            else:
                w, d, l = 0.5, 0.0, 0.5
            s.wdl_probs = (w, d, l)
            s.value = w - l
        return

    # Per-ply MCTS value labels: keep each position's searched_root_q (STM POV).
    # Search already applies draw_contempt at terminals; do not overwrite with z.
    if cfg.train.value_target == "root_q":
        for s in samples:
            s.value = float(s.root_q)
        return

    if cfg.train.value_target not in ("outcome", "q_z"):
        raise ValueError(
            f"unknown value_target={cfg.train.value_target!r}; "
            "expected 'outcome', 'root_q', 'q_z', or 'wdl_q_z'"
        )

    # Terminal (or truncation) z in the same POV rules as classic AZ outcome labels.
    if termination == "max_moves" and samples:
        # Max-move truncation is a cutoff, not a terminal chess result. Bootstrap
        # from the final root value so long games don't collapse to all-zero labels.
        final_player = samples[-1].player
        target = float(truncation_bootstrap)
        for s in samples:
            s.value = target if s.player == final_player else -target
    else:
        winner = (
            winner_override if winner_override is not None
            else (outcome.winner if outcome is not None else None)
        )
        if termination in {"checkmate", "resign", "tablebase_win"} and winner is not None:
            target = 1.0
            if termination == "checkmate" and cfg.train.fast_mate_bonus > 0.0:
                target += cfg.train.fast_mate_bonus / max(1, move_count)
        elif termination in _DRAW_TERMINATION_SET or termination == "tablebase_draw":
            # Contempt: a small negative target discourages dull draws,
            # nudging the net toward decisive, imbalanced positions.
            target = -cfg.train.draw_penalty
        else:
            # Truncation at max_game_moves is a training cutoff, not a chess draw.
            target = 0.0

        for s in samples:
            if termination in {"checkmate", "resign", "tablebase_win"} and winner is not None:
                s.value = target if s.player == winner else -target
            else:
                s.value = target

    if cfg.train.value_target == "q_z":
        alpha = float(cfg.train.value_q_ratio)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"value_q_ratio must be in [0, 1], got {alpha}")
        for s in samples:
            s.value = alpha * float(s.root_q) + (1.0 - alpha) * float(s.value)
