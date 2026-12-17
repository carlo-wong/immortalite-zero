"""Comprehensive test suite for the clean-slate v2.4 Football 3-1-0 WDL upgrade."""

from __future__ import annotations

import math
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest
import torch

from engine._python_mcts import PythonMCTS, mcts_outcome
from engine.analyze import Analyzer, value_to_cp
from engine.config import Config, MCTSConfig, NetConfig
from engine.encoding import POLICY_SIZE, board_to_planes, move_to_index
from engine.mcts import MCTS
from engine.network import ChessNet, FusedChessNet, NetEvaluator
from engine.selfplay import (
    Sample,
    _config_from_dict,
    _config_to_dict,
    play_game,
    play_game_gen,
    play_games_batched_native_actors,
)
from engine.train import (
    _load_sample_shard,
    _log_gate_metrics,
    _save_sample_shard,
    build_adamw,
    play_match,
    save_gate_pgn,
    train_step,
)
from scripts.distill_shards import distill_from_shards, scalar_to_soft_wdl


def _planes_key(planes: np.ndarray) -> bytes:
    """Position key from STM-canonical piece planes (0..11) + color plane (17)."""
    pieces = (planes[:12] > 0.5).astype(np.uint8).tobytes()
    color = b"\x01" if float(planes[17, 0, 0]) > 0.5 else b"\x00"
    return pieces + color


class _ConstantWdlEvaluator:
    """Deterministic WDL evaluator keyed by exact board position (works with C++ & Python MCTS)."""

    has_wdl = True

    def __init__(
        self,
        *,
        board_wdl: list[tuple[chess.Board, tuple[float, float, float]]] | None = None,
        default_wdl: tuple[float, float, float] = (0.4, 0.2, 0.4),
        preferred_moves: list[tuple[chess.Board, str]] | None = None,
        preferred_logit: float = 4.0,
    ) -> None:
        self._default_wdl = tuple(float(v) for v in default_wdl)
        self._wdl_by_key: dict[bytes, tuple[float, float, float]] = {}
        self._logits_by_key: dict[bytes, np.ndarray] = {}

        for b, wdl in (board_wdl or []):
            k = _planes_key(board_to_planes(b))
            self._wdl_by_key[k] = (float(wdl[0]), float(wdl[1]), float(wdl[2]))

        for b, uci in (preferred_moves or []):
            k = _planes_key(board_to_planes(b))
            logits = np.zeros(POLICY_SIZE, dtype=np.float32)
            move = chess.Move.from_uci(uci)
            assert move in b.legal_moves
            logits[move_to_index(move, b)] = float(preferred_logit)
            self._logits_by_key[k] = logits

        self._zero_logits = np.zeros(POLICY_SIZE, dtype=np.float32)

    def evaluate_wdl(
        self, board: chess.Board
    ) -> tuple[np.ndarray, tuple[float, float, float]]:
        k = _planes_key(board_to_planes(board))
        logits = self._logits_by_key.get(k, self._zero_logits).copy()
        wdl = self._wdl_by_key.get(k, self._default_wdl)
        return logits, wdl

    def evaluate(self, board: chess.Board) -> tuple[np.ndarray, float]:
        logits, (w, _d, l) = self.evaluate_wdl(board)
        return logits, float(w - l)

    def evaluate_planes_wdl(
        self, planes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n = int(planes.shape[0])
        logits = np.zeros((n, POLICY_SIZE), dtype=np.float32)
        wdl = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            k = _planes_key(planes[i])
            if k in self._logits_by_key:
                logits[i] = self._logits_by_key[k]
            w, d, l = self._wdl_by_key.get(k, self._default_wdl)
            wdl[i] = (w, d, l)
        return logits, wdl

    def evaluate_planes(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, wdl = self.evaluate_planes_wdl(planes)
        return logits, (wdl[:, 0] - wdl[:, 2]).astype(np.float32)


def _run_native_and_python_wdl(
    board: chess.Board,
    evaluator: _ConstantWdlEvaluator,
    cfg: MCTSConfig,
    *,
    simulations: int,
    add_noise: bool = False,
):
    """Run both real native C++ MCTS and PythonMCTS via WDL eval and verify bit-for-bit parity."""
    native_res = MCTS(evaluator, cfg).run(
        board.copy(stack=True), simulations=simulations, add_noise=add_noise
    )
    py_res = PythonMCTS(evaluator, cfg).run(
        board.copy(stack=True), simulations=simulations, add_noise=add_noise
    )

    assert [m.uci() for m in native_res.moves] == [m.uci() for m in py_res.moves]
    np.testing.assert_array_equal(native_res.visits, py_res.visits)
    np.testing.assert_allclose(native_res.q_values, py_res.q_values, atol=1e-6)
    np.testing.assert_allclose(native_res.priors, py_res.priors, atol=1e-6)
    np.testing.assert_allclose(
        native_res.improved_policy(), py_res.improved_policy(), atol=1e-6
    )
    assert native_res.root_wdl is not None and py_res.root_wdl is not None
    assert native_res.searched_root_wdl is not None and py_res.searched_root_wdl is not None
    assert native_res.child_wdl is not None and py_res.child_wdl is not None
    np.testing.assert_allclose(native_res.root_wdl, py_res.root_wdl, atol=1e-6)
    np.testing.assert_allclose(
        native_res.searched_root_wdl, py_res.searched_root_wdl, atol=1e-6
    )
    np.testing.assert_allclose(native_res.child_wdl, py_res.child_wdl, atol=1e-6)
    return native_res, py_res


def test_football_contempt_maxn_vs_root_relative_and_cpp_parity() -> None:
    """In MaxN (football_contempt=True), BOTH sides dislike draws (Q = W - L - c*D).
    In root_relative (football_contempt=False), opponent likes draws (+c*D).
    At c=0, both modes are bit-for-bit identical."""
    # 1) Root-level test: White chooses between m_sharp (D=0.10, W-L=0) and m_drawy (D=0.90, W-L=0).
    root_fen = "7k/8/8/8/8/8/6K1/7R w - - 0 1"
    board = chess.Board(root_fen)
    b_sharp = board.copy()
    b_sharp.push_uci("h1h2")
    b_drawy = board.copy()
    b_drawy.push_uci("h1h3")

    ev = _ConstantWdlEvaluator(
        board_wdl=[
            (board, (0.4, 0.2, 0.4)),
            (b_sharp, (0.45, 0.10, 0.45)),
            (b_drawy, (0.05, 0.90, 0.05)),
        ],
        default_wdl=(0.0, 1.0, 0.0),
    )

    cfg_maxn = MCTSConfig(
        simulations=48,
        dirichlet_epsilon=0.0,
        draw_contempt=1.0 / 3.0,
        football_contempt=True,
        fpu_reduction=0.0,
    )
    _, res_maxn = _run_native_and_python_wdl(board, ev, cfg_maxn, simulations=48)
    idx_sharp = [m.uci() for m in res_maxn.moves].index("h1h2")
    idx_drawy = [m.uci() for m in res_maxn.moves].index("h1h3")
    assert res_maxn.visits[idx_sharp] > res_maxn.visits[idx_drawy]
    assert res_maxn.q_values[idx_sharp] > res_maxn.q_values[idx_drawy]

    # 2) Depth-1 opponent test: White has 1 forced move (Ka2 out of Rh1 check), then Black
    # chooses between Kg8 (100% draw subtree whenever Black king is on g8) and sharp equal lines (D=0.10).
    forced_root = chess.Board("7k/6p1/6P1/8/8/8/1P6/K6r w - - 0 1")
    assert [m.uci() for m in forced_root.legal_moves] == ["a1a2"]

    class _KingG8DrawEvaluator(_ConstantWdlEvaluator):
        """Returns (0, 1, 0) whenever Black's king is on g8, else (0.45, 0.10, 0.45)."""

        def _wdl_from_planes(self, planes: np.ndarray) -> tuple[float, float, float]:
            # King is piece_type=6 -> own plane 5, opponent plane 11.
            # When White STM: Black king is plane 11, g8 is (rank=7, file=6).
            # When Black STM (mirrored): Black king is plane 5, mirror(g8)=g1 is (rank=0, file=6).
            has_black_king_g8 = bool(planes[11, 7, 6] > 0.5 or planes[5, 0, 6] > 0.5)
            return (0.0, 1.0, 0.0) if has_black_king_g8 else (0.45, 0.10, 0.45)

        def evaluate_wdl(self, board: chess.Board):
            planes = board_to_planes(board)
            return self._zero_logits.copy(), self._wdl_from_planes(planes)

        def evaluate_planes_wdl(self, planes: np.ndarray):
            n = int(planes.shape[0])
            logits = np.zeros((n, POLICY_SIZE), dtype=np.float32)
            wdl = np.zeros((n, 3), dtype=np.float32)
            for i in range(n):
                wdl[i] = self._wdl_from_planes(planes[i])
            return logits, wdl

    ev2 = _KingG8DrawEvaluator()

    # Under MaxN (football_contempt=True): Black avoids Kg8 -> searched_root_wdl has LOW D.
    cfg_maxn_d1 = MCTSConfig(
        simulations=100,
        c_puct=0.5,
        dirichlet_epsilon=0.0,
        draw_contempt=1.0 / 3.0,
        football_contempt=True,
        fpu_reduction=0.0,
    )
    _, res_f_maxn = _run_native_and_python_wdl(
        forced_root, ev2, cfg_maxn_d1, simulations=100
    )

    # Under root_relative (football_contempt=False): Black seeks Kg8 -> searched_root_wdl has HIGH D.
    cfg_rel = MCTSConfig(
        simulations=100,
        c_puct=0.5,
        dirichlet_epsilon=0.0,
        draw_contempt=1.0 / 3.0,
        football_contempt=False,
        fpu_reduction=0.0,
    )
    _, res_f_rel = _run_native_and_python_wdl(
        forced_root, ev2, cfg_rel, simulations=100
    )

    assert res_f_maxn.searched_root_wdl[1] < 0.40
    assert res_f_rel.searched_root_wdl[1] > 0.70
    # Directly verify depth-1 Black's visit allocation on Kg8 (h8g8):
    # MaxN avoids Kg8, while root_relative pours visits into Kg8.
    kb_maxn = next(iter(res_f_maxn._root.children.values()))
    kb_rel = next(iter(res_f_rel._root.children.values()))
    kg8_visits_maxn = next(
        ch.N for ch in kb_maxn.children.values() if ch.move and ch.move.uci() == "h8g8"
    )
    kg8_visits_rel = next(
        ch.N for ch in kb_rel.children.values() if ch.move and ch.move.uci() == "h8g8"
    )
    assert kg8_visits_maxn <= 5
    assert kg8_visits_rel >= 60

    # 3) At draw_contempt == 0.0, MaxN and root_relative are bit-for-bit identical.
    cfg_zero_a = MCTSConfig(
        simulations=32, dirichlet_epsilon=0.0, draw_contempt=0.0, football_contempt=True
    )
    cfg_zero_b = MCTSConfig(
        simulations=32, dirichlet_epsilon=0.0, draw_contempt=0.0, football_contempt=False
    )
    _, res_za = _run_native_and_python_wdl(forced_root, ev2, cfg_zero_a, simulations=32)
    _, res_zb = _run_native_and_python_wdl(forced_root, ev2, cfg_zero_b, simulations=32)
    np.testing.assert_array_equal(res_za.visits, res_zb.visits)
    np.testing.assert_allclose(res_za.q_values, res_zb.q_values, atol=1e-9)


def test_mcts_outcome_no_false_lookahead_and_intree_twofold() -> None:
    """Verify 50-move look-ahead bug is gone, checkmate beats 50-move, and 2-fold stops in-tree only."""
    # 1) halfmove_clock == 99 with mate-in-1 (Re8#): NOT a draw!
    mate_fen = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 99 60"
    board = chess.Board(mate_fen)
    assert mcts_outcome(board, claim_draw=True, in_search_tree=False) is None
    assert mcts_outcome(board, claim_draw=True, in_search_tree=True) is None

    # Both native C++ MCTS and PythonMCTS must search and find Re8# (win prob = 1.0), NOT return a draw!
    ev = _ConstantWdlEvaluator(default_wdl=(0.0, 1.0, 0.0))
    cfg = MCTSConfig(
        simulations=24,
        dirichlet_epsilon=0.0,
        claim_draw=True,
        draw_contempt=1.0 / 3.0,
        football_contempt=True,
    )
    native_res, py_res = _run_native_and_python_wdl(board, ev, cfg, simulations=24)
    mate_idx = [m.uci() for m in native_res.moves].index("e1e8")
    assert native_res.visits[mate_idx] > 0
    assert native_res.child_wdl[mate_idx, 0] == pytest.approx(1.0, abs=1e-6)
    assert native_res.best_move().uci() == "e1e8"

    # After Re8# (halfmove_clock == 100), checkmate takes precedence over 50-move draw!
    board.push_uci("e1e8")
    assert board.halfmove_clock == 100
    assert board.is_checkmate()
    out_tree = mcts_outcome(board, claim_draw=True, in_search_tree=True)
    out_root = mcts_outcome(board, claim_draw=True, in_search_tree=False)
    assert out_tree is not None and out_tree.termination == chess.Termination.CHECKMATE and out_tree.winner is True
    assert out_root is not None and out_root.termination == chess.Termination.CHECKMATE and out_root.winner is True

    # 2) Twofold repetition: ongoing at root (in_search_tree=False), draw inside search (in_search_tree=True).
    rep_board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        rep_board.push_uci(uci)
    assert rep_board.is_repetition(2)
    assert not rep_board.is_repetition(3)
    assert mcts_outcome(rep_board, claim_draw=True, in_search_tree=False) is None
    rep_tree_out = mcts_outcome(rep_board, claim_draw=True, in_search_tree=True)
    assert rep_tree_out is not None and rep_tree_out.winner is None

    # Searching from a 1-move-away-from-2-fold position (after g1f3 g8f6 f3g1):
    # Black playing f6g8 repeats the initial position (2nd occurrence inside search tree -> exact draw (0, 1, 0)).
    pre_rep = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1"):
        pre_rep.push_uci(uci)
    ev_win = _ConstantWdlEvaluator(default_wdl=(0.9, 0.05, 0.05))
    native_rep, _ = _run_native_and_python_wdl(pre_rep, ev_win, cfg, simulations=32)
    rep_idx = [m.uci() for m in native_rep.moves].index("f6g8")
    if native_rep.visits[rep_idx] > 0:
        np.testing.assert_allclose(native_rep.child_wdl[rep_idx], [0.0, 1.0, 0.0], atol=1e-6)

    # Third occurrence is draw at root as well.
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        rep_board.push_uci(uci)
    assert rep_board.is_repetition(3)
    rep_root_out = mcts_outcome(rep_board, claim_draw=True, in_search_tree=False)
    assert rep_root_out is not None and rep_root_out.winner is None


def test_root_virtual_visit_sim1_picks_highest_prior() -> None:
    """With root.N=1 on expand, simulation #1 picks the highest-prior move (not move index 0)."""
    board = chess.Board()
    legal = list(board.legal_moves)
    target_uci = "e2e4"
    assert legal[0].uci() != target_uci

    ev = _ConstantWdlEvaluator(
        preferred_moves=[(board, target_uci)],
        preferred_logit=5.0,
    )
    cfg = MCTSConfig(simulations=1, dirichlet_epsilon=0.0, fpu_reduction=0.25)
    _, res = _run_native_and_python_wdl(board, ev, cfg, simulations=1)
    visited = [m.uci() for m, n in zip(res.moves, res.visits) if n > 0]
    assert visited == [target_uci]


def test_unvisited_q_clamped_below_optimistic_root_eval() -> None:
    """Optimistic root NN eval must NOT give 0-visit moves higher Q than visited losing children."""
    board = chess.Board()
    # Root thinks White is crushing (+0.9), while every child says Black (child STM) is crushing (+0.8 -> -0.8 for White).
    ev = _ConstantWdlEvaluator(
        board_wdl=[(board, (0.95, 0.0, 0.05))],
        default_wdl=(0.90, 0.0, 0.10),  # from Black's STM perspective -> White Q = -0.80
        preferred_moves=[(board, "e2e4")],
        preferred_logit=6.0,
    )
    cfg = MCTSConfig(simulations=5, dirichlet_epsilon=0.0, fpu_reduction=0.25)
    _, res = _run_native_and_python_wdl(board, ev, cfg, simulations=5)

    visited_mask = res.visits > 0
    unvisited_mask = res.visits == 0
    assert visited_mask.any() and unvisited_mask.any()
    max_visited_q = float(res.q_values[visited_mask].max())
    assert float(res.q_values[unvisited_mask].max()) <= max_visited_q + 1e-6

    # e2e4 (most visited and highest prior) must have the highest improved_policy mass.
    e4_idx = [m.uci() for m in res.moves].index("e2e4")
    assert int(np.argmax(res.improved_policy())) == e4_idx


def test_root_policy_temp_applies_only_with_noise() -> None:
    """root_policy_temp > 1 flattens root priors when add_noise=True, and is inactive when add_noise=False."""
    board = chess.Board()
    ev = _ConstantWdlEvaluator(
        preferred_moves=[(board, "e2e4")],
        preferred_logit=3.0,
    )
    e4_idx = [m.uci() for m in board.legal_moves].index("e2e4")

    # add_noise=False -> root_policy_temp=1.5 has ZERO effect.
    cfg_10 = MCTSConfig(simulations=8, dirichlet_epsilon=0.0, root_policy_temp=1.0)
    cfg_15 = MCTSConfig(simulations=8, dirichlet_epsilon=0.0, root_policy_temp=1.5)
    _, res_no_noise_10 = _run_native_and_python_wdl(
        board, ev, cfg_10, simulations=8, add_noise=False
    )
    _, res_no_noise_15 = _run_native_and_python_wdl(
        board, ev, cfg_15, simulations=8, add_noise=False
    )
    np.testing.assert_allclose(res_no_noise_10.priors, res_no_noise_15.priors, atol=1e-7)

    # add_noise=True with dirichlet_epsilon=0.0 isolates root_policy_temp purely.
    _, res_noise_10 = _run_native_and_python_wdl(
        board, ev, cfg_10, simulations=8, add_noise=True
    )
    _, res_noise_15 = _run_native_and_python_wdl(
        board, ev, cfg_15, simulations=8, add_noise=True
    )
    assert res_noise_15.priors[e4_idx] < res_noise_10.priors[e4_idx] - 0.05


def test_fused_chessnet_wdl_parity() -> None:
    """FusedChessNet.forward_with_wdl matches ChessNet(include_wdl=True) exactly."""
    torch.manual_seed(7)
    net_cfg = NetConfig(
        blocks=2,
        filters=16,
        se_channels=8,
        policy_head="conv",
        value_head="gap",
        wdl_head=True,
    )
    net = ChessNet(net_cfg).eval()
    fused = FusedChessNet(net).eval()
    fused.sync_from(net)

    x = torch.randn(4, 20, 8, 8)
    with torch.no_grad():
        p_ref, v_ref, w_ref = net(x, include_wdl=True)
        p_fus, v_fus, w_fus = fused.forward_with_wdl(x)

    torch.testing.assert_close(p_fus, p_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v_fus, v_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w_fus, w_ref, atol=1e-4, rtol=1e-4)


def test_wdl_q_z_end_to_end_native_python_shards_train_and_adamw(tmp_path: Path) -> None:
    """Full pipeline: native + Python wdl_q_z self-play, sample_from_visits, shard v2 schema,
    legacy skip, primary WDL train_step, and build_adamw no-decay on BN/bias."""
    torch.manual_seed(17)
    cfg = Config()
    cfg.net = NetConfig(
        blocks=1,
        filters=16,
        se_channels=4,
        policy_head="conv",
        value_head="gap",
        wdl_head=True,
    )
    cfg.mcts = MCTSConfig(
        simulations=6,
        c_puct=1.25,
        fpu_reduction=0.25,
        draw_contempt=1.0 / 3.0,
        football_contempt=True,
        root_policy_temp=1.25,
        claim_draw=True,
    )
    cfg.train.value_target = "wdl_q_z"
    cfg.train.value_q_ratio = 0.5
    cfg.train.value_coef = 1.5
    cfg.train.wdl_coef = 0.0
    cfg.train.draw_penalty = 1.0 / 3.0
    cfg.train.max_game_moves = 12
    cfg.train.sample_from_visits = True
    cfg.train.exploration_moves = 24
    cfg.train.move_temperature = 1.0
    cfg.train.move_temperature_plies = 16

    net = ChessNet(cfg.net).eval()
    evaluator = NetEvaluator(net, device="cpu")
    assert evaluator.has_wdl is True

    # 1) Native batched actors with wdl_q_z + sample_from_visits + football_contempt.
    native_games = play_games_batched_native_actors(
        evaluator, cfg, simulations=6, num_games=2, concurrency=2
    )
    assert len(native_games) == 2
    native_samples = [s for g in native_games for s in g.samples]
    assert len(native_samples) > 0
    for s in native_samples:
        assert s.wdl_probs is not None and len(s.wdl_probs) == 3
        assert s.root_wdl is not None and len(s.root_wdl) == 3
        wp = np.asarray(s.wdl_probs, dtype=np.float32)
        rw = np.asarray(s.root_wdl, dtype=np.float32)
        assert np.all(wp >= -1e-6) and np.all(wp <= 1.0 + 1e-6)
        assert float(wp.sum()) == pytest.approx(1.0, abs=1e-5)
        assert float(rw.sum()) == pytest.approx(1.0, abs=1e-5)
        # Scalar value MUST be pure zero-sum W - L (uncontaminated by draw contempt).
        assert s.value == pytest.approx(float(wp[0] - wp[2]), abs=1e-5)

    # 2) Python fallback play_game with wdl_q_z + sample_from_visits.
    py_game = play_game(evaluator, cfg, simulations=6)
    py_samples = py_game.samples
    assert len(py_samples) > 0
    for s in py_samples:
        assert s.wdl_probs is not None and len(s.wdl_probs) == 3
        wp = np.asarray(s.wdl_probs, dtype=np.float32)
        assert float(wp.sum()) == pytest.approx(1.0, abs=1e-5)
        assert s.value == pytest.approx(float(wp[0] - wp[2]), abs=1e-5)

    # 3) Shard save/load round-trip with stm_wdl_prob_v2 schema + legacy skip.
    ckpt_dir = str(tmp_path)
    _save_sample_shard(ckpt_dir, 1, native_samples, value_target="wdl_q_z")
    shard_path = tmp_path / "samples_iter_0001.npz"
    with np.load(shard_path) as data:
        assert str(data["wdl_probs_schema"].item()) == "stm_wdl_prob_v2"
        assert "wdl_probs" in data

    loaded = _load_sample_shard(str(shard_path), expected_value_target="wdl_q_z")
    assert len(loaded) == len(native_samples)
    for orig, back in zip(native_samples, loaded):
        np.testing.assert_allclose(back.wdl_probs, orig.wdl_probs, atol=1e-3)

    # Legacy scalar q_z shard must be skipped when expecting wdl_q_z.
    legacy_samples = [
        Sample(
            planes=s.planes,
            policy=s.policy,
            player=s.player,
            value=s.value,
        )
        for s in native_samples[:4]
    ]
    _save_sample_shard(ckpt_dir, 0, legacy_samples, value_target="q_z")
    assert (
        _load_sample_shard(
            str(tmp_path / "samples_iter_0000.npz"),
            expected_value_target="wdl_q_z",
        )
        == []
    )

    # 4) build_adamw: weight_decay only on ndim >= 2; 0.0 on all BN/bias params.
    opt = build_adamw(net, lr=1e-3, weight_decay=1e-4)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(1e-4)
    assert opt.param_groups[1]["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in opt.param_groups[0]["params"])
    assert all(p.ndim < 2 for p in opt.param_groups[1]["params"])

    # 5) train_step with wdl_probs trains 3-class WDL head as primary value_loss
    # and does NOT double-count/update the legacy 51-bin value_fc2 head.
    wdl_w_before = net.wdl_fc.weight.detach().clone()
    bin_w_before = net.value_fc2.weight.detach().clone()
    metrics = train_step(
        net,
        opt,
        loaded[:8],
        "cpu",
        value_coef=1.5,
        wdl_coef=0.0,
        grad_clip=10.0,
    )
    assert math.isfinite(metrics["value_loss"]) and metrics["value_loss"] > 0.0
    assert metrics["wdl_labeled_fraction"] == pytest.approx(1.0)
    assert not torch.equal(net.wdl_fc.weight.detach(), wdl_w_before)
    assert torch.equal(net.value_fc2.weight.detach(), bin_w_before)


def test_distill_shards_wdl_head_smoke(tmp_path: Path) -> None:
    """scripts/distill_shards.py --wdl-head distills legacy scalar shards into WDL ckpt_iter_0000.pt."""
    # Exact expectation identity on scalar_to_soft_wdl: W - L == v.
    vs = torch.linspace(-1.0, 1.0, 11)
    soft = scalar_to_soft_wdl(vs)
    torch.testing.assert_close(soft.sum(dim=-1), torch.ones_like(vs), atol=1e-6, rtol=0)
    torch.testing.assert_close(soft[:, 0] - soft[:, 2], vs, atol=1e-6, rtol=0)

    # Create a tiny synthetic legacy scalar shard in tmp_path/legacy.
    legacy_dir = tmp_path / "legacy"
    out_dir = tmp_path / "v2"
    legacy_dir.mkdir()
    rng = np.random.default_rng(9)
    samples = []
    for _ in range(16):
        pol = rng.random(POLICY_SIZE).astype(np.float32)
        pol /= pol.sum()
        samples.append(
            Sample(
                planes=rng.random((20, 8, 8)).astype(np.float32),
                policy=pol,
                player=True,
                value=float(rng.uniform(-0.9, 0.9)),
            )
        )
    _save_sample_shard(str(legacy_dir), 100, samples, value_target="q_z")

    net_cfg = NetConfig(
        blocks=1,
        filters=16,
        se_channels=4,
        policy_head="conv",
        value_head="gap",
        wdl_head=True,
    )
    summary = distill_from_shards(
        shards_dir=str(legacy_dir),
        out_dir=str(out_dir),
        net_cfg=net_cfg,
        device="cpu",
        epochs=1,
        batch_size=8,
        value_coef=1.5,
        stamp_value_target="wdl_q_z",
        max_steps=2,
    )
    assert summary["steps"] == 2
    assert (out_dir / "ckpt_iter_0000.pt").is_file()
    assert (out_dir / "latest.pt").is_file()
    state = torch.load(out_dir / "latest.pt", map_location="cpu")
    assert state["iteration"] == 0
    assert state["net"]["wdl_head"] is True
    assert state["value_target"] == "wdl_q_z"
    assert "wdl_fc.weight" in state["model"]


def test_analyzer_displays_pure_zero_sum_wdl_under_football_contempt() -> None:
    """Analyzer must display pure chess win_prob = W + 0.5*D and eval_cp = cp(W - L), never contempt-skewed."""
    cfg = Config()
    cfg.net = NetConfig(blocks=1, filters=8, se_channels=0, wdl_head=True)
    cfg.mcts = MCTSConfig(
        simulations=8,
        dirichlet_epsilon=0.0,
        draw_contempt=1.0 / 3.0,
        football_contempt=True,
    )
    analyzer = Analyzer(checkpoint_path=None, cfg=cfg, device="cpu")
    # Pure-draw WDL evaluator: (0.0, 1.0, 0.0) everywhere.
    # Search utility under football_contempt=1/3 is -1/3, but displayed chess eval MUST be 0 cp / 0.50 win_prob!
    pure_draw_ev = _ConstantWdlEvaluator(default_wdl=(0.0, 1.0, 0.0))
    analyzer.evaluator = pure_draw_ev  # type: ignore[assignment]
    analyzer.mcts = MCTS(pure_draw_ev, cfg.mcts)  # type: ignore[arg-type]

    analysis = analyzer.analyze(chess.Board(), multipv=3, simulations=8, pv_len=2)
    assert analysis.eval_cp == value_to_cp(0.0) == 0
    assert analysis.win_prob == pytest.approx(0.5, abs=1e-6)
    for line in analysis.lines:
        assert line["eval_cp"] == 0
        assert line["win_prob"] == pytest.approx(0.5, abs=1e-6)


def test_mixed_gen_native_match_wdl_vs_legacy_scalar() -> None:
    """play_match runs a cross-generation v2 WDL net vs v1 scalar net cleanly via native actors."""
    torch.manual_seed(23)
    wdl_cfg = NetConfig(
        blocks=1, filters=16, se_channels=4, policy_head="conv", value_head="gap", wdl_head=True
    )
    scalar_cfg = NetConfig(
        blocks=1, filters=12, se_channels=0, policy_head="fc", value_head="fc", wdl_head=False
    )
    net_wdl = ChessNet(wdl_cfg).eval()
    net_scalar = ChessNet(scalar_cfg).eval()

    cfg = Config()
    cfg.mcts.c_puct = 1.25
    cfg.mcts.fpu_reduction = 0.25
    cfg.train.max_game_moves = 16

    metrics = play_match(
        net_wdl,
        net_scalar,
        cfg,
        n_games=4,
        sims=6,
        device="cpu",
        exploration_moves=0,
        workers=1,
        concurrency=4,
        openings=None,
    )
    assert metrics["games_played"] == 4
    total_wdl = (
        metrics["wins_as_white"]
        + metrics["wins_as_black"]
        + metrics["losses_as_white"]
        + metrics["losses_as_black"]
        + metrics["draws_as_white"]
        + metrics["draws_as_black"]
    )
    assert total_wdl == 4


def test_sample_from_visits_low_temperature_no_overflow() -> None:
    """Log-space visit sampling must never overflow/NaN at extreme low T (C++ & Python)."""
    cfg = Config()
    cfg.net = NetConfig(blocks=1, filters=8, wdl_head=True)
    cfg.mcts = MCTSConfig(simulations=24, dirichlet_epsilon=0.0, football_contempt=True, draw_contempt=1.0 / 3.0)
    cfg.train.value_target = "wdl_q_z"
    cfg.train.sample_from_visits = True
    cfg.train.exploration_moves = 8
    cfg.train.move_temperature = 0.001
    cfg.train.move_temperature_plies = 8
    cfg.train.max_game_moves = 6
    cfg.train.resign_plies = 0

    ev = _ConstantWdlEvaluator(default_wdl=(0.4, 0.3, 0.3))

    # Native C++ GameActorBatch
    native_games = play_games_batched_native_actors(
        ev, cfg, simulations=24, num_games=2, concurrency=2, exploration_moves=8
    )
    assert len(native_games) == 2
    for g in native_games:
        assert len(g.moves) == 6
        assert all(s.wdl_probs is not None and np.all(np.isfinite(s.wdl_probs)) for s in g.samples)

    # Python play_game_gen fallback
    gen = play_game_gen(cfg, simulations=24, exploration_moves=8)
    req = next(gen)
    while True:
        logits, wdl = ev.evaluate_wdl(req.board)
        try:
            req = gen.send((logits, wdl))
        except StopIteration as stop:
            py_game = stop.value
            break
    assert len(py_game.moves) == 6
    assert all(s.wdl_probs is not None and np.all(np.isfinite(s.wdl_probs)) for s in py_game.samples)


def test_opening_root_policy_temp_ply0_only_cpp_and_python() -> None:
    """Ply-0 opening_root_policy_temp softens move 1 only, keeping ply 1+ & gates untouched."""
    start = chess.Board()
    after_e4 = chess.Board()
    after_e4.push_uci("e2e4")

    ev = _ConstantWdlEvaluator(
        default_wdl=(0.45, 0.20, 0.35),
        preferred_moves=[(start, "c2c4"), (after_e4, "c7c5")],
        preferred_logit=6.0,
    )

    def _make_cfg(*, opening_temp: float, opening_plies: int) -> Config:
        cfg = Config()
        cfg.net = NetConfig(blocks=1, filters=8, wdl_head=True)
        cfg.mcts = MCTSConfig(
            simulations=32,
            c_puct=1.25,
            dirichlet_epsilon=0.0,
            root_policy_temp=1.0,
            football_contempt=True,
            draw_contempt=1.0 / 3.0,
        )
        cfg.train.value_target = "wdl_q_z"
        cfg.train.sample_from_visits = True
        cfg.train.exploration_moves = 4
        cfg.train.move_temperature = 1.0
        cfg.train.move_temperature_plies = 4
        cfg.train.opening_root_policy_temp = opening_temp
        cfg.train.opening_root_policy_plies = opening_plies
        cfg.train.max_game_moves = 2
        cfg.train.resign_plies = 0
        return cfg

    # 1. Config dict round-trip (worker-pool serialization).
    cfg_on = _make_cfg(opening_temp=2.5, opening_plies=1)
    rt = _config_from_dict(_config_to_dict(cfg_on))
    assert rt.train.opening_root_policy_temp == pytest.approx(2.5)
    assert rt.train.opening_root_policy_plies == 1

    # 2. C++ native actors: ply-0 softening breaks c2c4 crowding when add_noise=True.
    cfg_off = _make_cfg(opening_temp=1.0, opening_plies=0)
    games_off = play_games_batched_native_actors(
        ev, cfg_off, simulations=32, num_games=24, concurrency=24, add_noise=True, exploration_moves=4
    )
    games_on = play_games_batched_native_actors(
        ev, cfg_on, simulations=32, num_games=24, concurrency=24, add_noise=True, exploration_moves=4
    )
    c4_off = sum(1 for g in games_off if g.moves[0] == "c2c4")
    c4_on = sum(1 for g in games_on if g.moves[0] == "c2c4")
    assert c4_off >= 20, f"expected peaked c2c4 without opening temp, got {c4_off}/24"
    assert c4_on <= 14, f"expected ply-0 softening to spread move 1, got c2c4={c4_on}/24"

    # 3. C++ native actors: disabled when add_noise=False (gates / deterministic eval).
    games_nonoise = play_games_batched_native_actors(
        ev, cfg_on, simulations=32, num_games=16, concurrency=16, add_noise=False, exploration_moves=4
    )
    c4_nonoise = sum(1 for g in games_nonoise if g.moves[0] == "c2c4")
    assert c4_nonoise >= 14, f"add_noise=False must ignore opening_root_policy_temp, got {c4_nonoise}/16"

    # 4. Python play_game_gen: ply-0 softened, ply-1 (after start_moves=['e2e4']) NOT softened.
    np.random.seed(123)
    py_ply0_c4 = 0
    for _ in range(20):
        gen = play_game_gen(cfg_on, simulations=32, add_noise=True, exploration_moves=4)
        req = next(gen)
        while True:
            logits, wdl = ev.evaluate_wdl(req.board)
            try:
                req = gen.send((logits, wdl))
            except StopIteration as stop:
                if stop.value.moves[0] == "c2c4":
                    py_ply0_c4 += 1
                break
    assert py_ply0_c4 <= 12, f"Python play_game_gen should soften ply 0, got c2c4={py_ply0_c4}/20"

    py_ply1_c5 = 0
    for _ in range(16):
        gen = play_game_gen(
            cfg_on, simulations=32, add_noise=True, exploration_moves=4, start_moves=["e2e4"]
        )
        req = next(gen)
        while True:
            logits, wdl = ev.evaluate_wdl(req.board)
            try:
                req = gen.send((logits, wdl))
            except StopIteration as stop:
                if stop.value.moves[1] == "c7c5":
                    py_ply1_c5 += 1
                break
    assert py_ply1_c5 >= 14, f"ply 1 must NOT use opening_root_policy_temp, got c7c5={py_ply1_c5}/16"


def test_policy_target_visits_native_python_parity_and_validation() -> None:
    """policy_target='visits' records exact normalized N / sum(N) in C++ and Python,
    assigns exact 0.0 to unvisited moves, round-trips through worker config, and rejects invalid values."""
    import json
    import re

    from engine import _native
    from engine.selfplay import (
        _config_from_dict,
        _config_to_dict,
        _native_actor_config,
        play_game_gen,
        play_games_batched_native_actors,
    )

    start = chess.Board()
    # Strong prior on e2e4 with small Q spread across children; low sim count leaves most moves unvisited.
    ev = _ConstantWdlEvaluator(
        board_wdl=[(start, (0.55, 0.25, 0.20))],
        default_wdl=(0.45, 0.25, 0.30),
        preferred_moves=[(start, "e2e4")],
        preferred_logit=5.0,
    )

    def _make_cfg(policy_target: str) -> Config:
        cfg = Config()
        cfg.net = NetConfig(blocks=1, filters=8, wdl_head=True)
        cfg.mcts = MCTSConfig(
            simulations=8,
            c_puct=1.25,
            dirichlet_epsilon=0.0,
            root_policy_temp=1.0,
            football_contempt=False,
            draw_contempt=0.0,
        )
        cfg.train.draw_penalty = 0.0
        cfg.train.value_target = "wdl_q_z"
        cfg.train.policy_target = policy_target
        cfg.train.sample_from_visits = True
        cfg.train.exploration_moves = 0
        cfg.train.max_game_moves = 1
        cfg.train.resign_plies = 0
        return cfg

    # 1. Worker config round-trip preserves policy_target.
    cfg_visits = _make_cfg("visits")
    rt = _config_from_dict(_config_to_dict(cfg_visits))
    assert rt.train.policy_target == "visits"

    # 2. Exact C++ vs Python parity on ply-0 target policy for policy_target='visits'.
    native_games = play_games_batched_native_actors(
        ev, cfg_visits, simulations=8, num_games=1, concurrency=1, add_noise=False, exploration_moves=0
    )
    assert len(native_games) == 1 and len(native_games[0].samples) == 1
    nat_pol = native_games[0].samples[0].policy.astype(np.float64)

    gen = play_game_gen(cfg_visits, simulations=8, add_noise=False, exploration_moves=0)
    req = next(gen)
    while True:
        logits, wdl = ev.evaluate_wdl(req.board)
        try:
            req = gen.send((logits, wdl))
        except StopIteration as stop:
            py_game = stop.value
            break
    assert len(py_game.samples) == 1
    py_pol = py_game.samples[0].policy.astype(np.float64)

    # Exact parity + sum == 1 + unvisited moves strictly 0.0 (20 legal moves, only 8 sims -> >=12 zeros).
    np.testing.assert_allclose(nat_pol, py_pol, atol=1e-3)
    assert nat_pol.sum() == pytest.approx(1.0, abs=2e-3)
    assert int((nat_pol > 0.0).sum()) <= 8
    # Every non-zero entry must be a clean multiple of 1/8 (since N_total == 8).
    nz = nat_pol[nat_pol > 0.0]
    np.testing.assert_allclose(nz * 8.0, np.round(nz * 8.0), atol=2e-2)

    # Contrast against gumbel: gumbel gives non-zero mass to all 20 legal moves (unvisited leak).
    cfg_gumbel = _make_cfg("gumbel")
    gumbel_games = play_games_batched_native_actors(
        ev, cfg_gumbel, simulations=8, num_games=1, concurrency=1, add_noise=False, exploration_moves=0
    )
    gumbel_pol = gumbel_games[0].samples[0].policy.astype(np.float64)
    assert int((gumbel_pol > 0.0).sum()) == len(list(start.legal_moves))

    # 3. Invalid policy_target rejected by Python helper and C++ bindings.
    cfg_bad = _make_cfg("bogus")
    with pytest.raises(ValueError, match="policy_target"):
        _native_actor_config(cfg_bad, 8, False, 0)
    with pytest.raises(ValueError, match="policy_target"):
        _native.GameActorBatch(1, {"policy_target": "bogus"}, {}, 0)

    # 4. Colab & Lightning recipes stay in sync on v2.4.7 zk-temp-sticky-mate settings & version banner.
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "colab" / "train.ipynb").read_text(encoding="utf-8"))
    banner = "".join(nb["cells"][0].get("source", []))
    cell5 = "".join(nb["cells"][5].get("source", []))
    cell8 = "".join(nb["cells"][8].get("source", []))
    m_banner = re.search(r"Notebook version:\*\*\s*`([^`]+)`", banner)
    m_cell5 = re.search(r"NOTEBOOK_VERSION\s*=\s*'([^']+)'", cell5)
    assert m_banner and m_cell5 and m_banner.group(1) == m_cell5.group(1) == "v2.4.7-zk-temp-sticky-mate"
    lightning = (root / "lightning-ai" / "run_train.py").read_text(encoding="utf-8")
    assert "'policy_target': 'visits'" in cell5
    assert '"policy_target": "visits"' in lightning
    assert "--policy-target {TRAIN['policy_target']}" in cell5
    assert '"--policy-target", str(train_cfg["policy_target"])' in lightning
    assert "'draw_penalty': 0.0" in cell5 and '"draw_penalty": 0.0' in lightning
    assert "'football_contempt': False" in cell5 and '"football_contempt": False' in lightning
    assert "'sticky_checkmates': True" in cell5 and '"sticky_checkmates": True' in lightning
    assert "'move_temperature': 1.5" in cell5 and '"move_temperature": 1.5' in lightning
    assert "'move_temperature_plies': 6" in cell5 and '"move_temperature_plies": 6' in lightning
    assert "'random_opening_probability': 0.05" in cell5
    assert '"random_opening_probability": 0.05' in lightning
    assert "'root_policy_temp': 1.0" in cell5
    assert '"root_policy_temp": 1.0' in lightning
    assert "{sticky_arg}" in cell5
    assert '"--sticky-checkmates"' in lightning
    assert "cfg.mcts.sticky_checkmates" in cell8
    assert "save_gate_pgn" in cell8


def test_native_session_selfplay_matches_actor_wdl_and_visits() -> None:
    """play_games_batched_native must use WDL eval and match GameActorBatch under wdl_q_z + visits."""
    from engine.selfplay import play_games_batched_native

    cfg = Config()
    cfg.net = NetConfig(blocks=1, filters=16, se_channels=4, policy_head="conv", value_head="gap", wdl_head=True)
    cfg.mcts = MCTSConfig(simulations=8, dirichlet_epsilon=0.0, draw_contempt=0.0, football_contempt=False)
    cfg.train.value_target = "wdl_q_z"
    cfg.train.policy_target = "visits"
    cfg.train.sample_from_visits = True
    cfg.train.max_game_moves = 6
    cfg.train.draw_penalty = 0.0
    cfg.train.resign_plies = 0
    cfg.train.tb_max_pieces = 0

    torch.manual_seed(17)
    net = ChessNet(cfg.net).eval()
    ev = NetEvaluator(net, device="cpu")

    actor_game = play_games_batched_native_actors(
        ev, cfg, simulations=8, num_games=1, concurrency=1, add_noise=False, exploration_moves=0
    )[0]
    session_game = play_games_batched_native(
        ev, cfg, simulations=8, num_games=1, concurrency=1, add_noise=False, exploration_moves=0
    )[0]

    assert actor_game.moves == session_game.moves
    assert len(actor_game.samples) == len(session_game.samples) == 6
    for s_actor, s_sess in zip(actor_game.samples, session_game.samples):
        assert s_actor.root_wdl is not None and s_sess.root_wdl is not None
        assert s_sess.root_wdl[1] > 0.0  # proves WDL head was used, not scalar fallback (D == 0)
        np.testing.assert_allclose(s_actor.root_wdl, s_sess.root_wdl, atol=1e-5)
        np.testing.assert_allclose(s_actor.wdl_probs, s_sess.wdl_probs, atol=1e-5)
        np.testing.assert_allclose(s_actor.policy, s_sess.policy, atol=1e-4)
        assert s_actor.value == pytest.approx(s_sess.value, abs=1e-5)


_GATE_PGN_POLARITY = (
    # (a_is_white, result, pgn Result) — White/Black names follow a_is_white.
    (0, "W", "0-1"),
    (0, "D", "1/2-1/2"),
    (0, "L", "1-0"),
    (1, "W", "1-0"),
    (1, "D", "1/2-1/2"),
    (1, "L", "0-1"),
)


def test_gate_pgn_logging_and_roundtrip(tmp_path: Path) -> None:
    """save_gate_pgn polarity + empty no-op, and live play_match -> _log_gate_metrics PGN roundtrip."""
    empty_path = tmp_path / "empty" / "empty.pgn"
    assert save_gate_pgn(str(empty_path), [], label_a="A", label_b="B") == 0
    assert not empty_path.exists()
    assert not empty_path.parent.exists()

    no_moves_path = tmp_path / "no_moves.pgn"
    assert (
        save_gate_pgn(
            str(no_moves_path),
            [
                {
                    "game_idx": 0,
                    "a_is_white": 1,
                    "result": "W",
                    "opening_uci": "e2e4",
                    "termination": "checkmate",
                    "plies": 10,
                }
            ],
            label_a="A",
            label_b="B",
        )
        == 0
    )
    assert not no_moves_path.exists()

    moves_uci = "e2e4 e7e5 g1f3 b8c6"
    polarity_rows = []
    for game_idx, (a_is_white, result, _) in enumerate(_GATE_PGN_POLARITY):
        polarity_rows.append(
            {
                "game_idx": game_idx,
                "a_is_white": a_is_white,
                "result": result,
                "moves_uci": moves_uci,
                "opening_uci": "e2e4 e7e5",
                "termination": f"term_{a_is_white}_{result}",
                "plies": 4 + game_idx,
            }
        )
    polarity_path = tmp_path / "polarity.pgn"
    assert save_gate_pgn(str(polarity_path), polarity_rows, label_a="cand", label_b="base") == 6
    with polarity_path.open(encoding="utf-8") as f:
        games = []
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            games.append(game)
    assert len(games) == 6
    for game, (a_is_white, result, pgn_result), row in zip(
        games, _GATE_PGN_POLARITY, polarity_rows, strict=True
    ):
        white = "cand" if a_is_white else "base"
        black = "base" if a_is_white else "cand"
        assert game.headers["Result"] == pgn_result
        assert game.headers["White"] == white
        assert game.headers["Black"] == black
        assert game.headers["Termination"] == row["termination"]
        assert game.headers["PlyCount"] == str(len(moves_uci.split()))
        assert game.headers["GameIdx"] == str(row["game_idx"])
        assert game.headers["OpeningUCI"] == row["opening_uci"]
        replayed = " ".join(move.uci() for move in game.mainline_moves())
        assert replayed == moves_uci

    torch.manual_seed(41)
    net_cfg = NetConfig(
        blocks=1, filters=8, se_channels=4, policy_head="conv", value_head="gap", wdl_head=True
    )
    net_a = ChessNet(net_cfg).eval()
    net_b = ChessNet(net_cfg).eval()
    cfg = Config()
    cfg.net = net_cfg
    cfg.mcts = MCTSConfig(simulations=4, dirichlet_epsilon=0.0)
    cfg.train.max_game_moves = 12

    metrics = play_match(
        net_a,
        net_b,
        cfg,
        n_games=4,
        sims=4,
        device="cpu",
        exploration_moves=0,
        workers=1,
        concurrency=4,
        openings=None,
    )
    assert metrics["games_played"] == 4
    assert len(metrics["openings"]) == 4

    log_dir = tmp_path / "gate_log"
    _log_gate_metrics(str(log_dir), 80, 60, metrics, 4)

    gates_csv = log_dir / "metrics_gates.csv"
    openings_csv = log_dir / "metrics_gates_openings.csv"
    pgn_path = log_dir / "gate_games" / "gate_0080_vs_0060.pgn"
    assert gates_csv.is_file()
    assert openings_csv.is_file()
    openings_header = openings_csv.read_text(encoding="utf-8").splitlines()[0]
    assert openings_header == "iter,prev_iter,game_idx,a_is_white,opening_uci,result,termination,plies"
    assert len(openings_header.split(",")) == 8
    assert pgn_path.is_file()

    with pgn_path.open(encoding="utf-8") as f:
        pgn_games = []
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            pgn_games.append(game)
    assert len(pgn_games) == 4
    pgn_by_idx = {}
    for game in pgn_games:
        replayed = " ".join(move.uci() for move in game.mainline_moves())
        pgn_by_idx[int(game.headers["GameIdx"])] = replayed
    assert set(pgn_by_idx) == {0, 1, 2, 3}
    for i, row in enumerate(metrics["openings"]):
        replayed = pgn_by_idx[int(row["game_idx"])]
        assert replayed == metrics["openings"][i]["moves_uci"]
        board = chess.Board()
        for uci in replayed.split():
            board.push_uci(uci)




