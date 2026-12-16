"""Regression coverage for native FEN/MCTS, encoding, analyzer, SPRT, and recipes."""

from __future__ import annotations

import importlib.util
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import pytest
import torch

from engine import _native
from engine.analyze import Analyzer
from engine.config import Config, MCTSConfig
from engine.encoding import NUM_INPUT_PLANES, POLICY_SIZE, board_to_planes, fill_planes_from_fen
from engine.mcts import MCTS, _board_root_fen_and_moves
from engine.network import NetEvaluator
from engine._python_mcts import PythonMCTS
from engine.sprt import (
    elo_to_score,
    score_to_elo,
    sprt_bounds,
    sprt_decision,
    sprt_elo,
    sprt_llr,
)


class _ConstEvaluator:
    def __init__(self, value: float = 0.15, seed: int = 7) -> None:
        self.logits = np.random.default_rng(seed).normal(size=POLICY_SIZE).astype(np.float32)
        self.value = float(value)

    def evaluate(self, board: chess.Board) -> tuple[np.ndarray, float]:
        del board
        return self.logits.copy(), self.value

    def evaluate_planes(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = int(planes.shape[0])
        return (
            np.repeat(self.logits[None, :], n, axis=0),
            np.full(n, self.value, dtype=np.float32),
        )


def _mcts_cfg(simulations: int = 8) -> MCTSConfig:
    return MCTSConfig(
        simulations=simulations,
        claim_draw=True,
        dirichlet_epsilon=0.0,
        draw_contempt=1 / 3,
    )


def _cfg_dict(cfg: MCTSConfig) -> dict:
    return {
        "simulations": cfg.simulations,
        "c_puct": cfg.c_puct,
        "dirichlet_alpha": cfg.dirichlet_alpha,
        "dirichlet_epsilon": cfg.dirichlet_epsilon,
        "gumbel_c_visit": cfg.gumbel_c_visit,
        "gumbel_c_scale": cfg.gumbel_c_scale,
        "draw_contempt": cfg.draw_contempt,
        "claim_draw": cfg.claim_draw,
    }


def _run_native_session(board: chess.Board, evaluator: _ConstEvaluator, cfg: MCTSConfig):
    fen, moves = _board_root_fen_and_moves(board)
    session = _native.MctsSession(
        fen, cfg.simulations, _cfg_dict(cfg), False, moves if moves else None
    )
    while not session.done():
        planes = np.asarray(session.positions_needing_eval(), dtype=np.float32)
        if planes.shape[0] == 0:
            break
        logits, values = evaluator.evaluate_planes(planes)
        session.apply_eval(logits, values)
    return session.result()


def test_native_rejects_malformed_and_kingless_fens() -> None:
    bads = (
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1BNR w KQkq - 0 1",
        "8/8/8/8 w - - 0 1",
    )
    for fen in bads:
        with pytest.raises((ValueError, RuntimeError)):
            _native.fill_planes_fen(fen)
        with pytest.raises((ValueError, RuntimeError)):
            _native.MctsSession(fen, 8, {}, False, None)


def test_native_movegen_high_pseudo_legal_position() -> None:
    fen = "QQQQQQQQ/8/8/8/8/8/k7/K7 w - - 0 1"
    board = chess.Board(fen)
    native_pairs = list(_native.legal_move_indices_fen(fen))
    assert len(native_pairs) == board.legal_moves.count()
    assert {uci for _, uci in native_pairs} == {move.uci() for move in board.legal_moves}


def test_native_threefold_claim_parity() -> None:
    cfg = _mcts_cfg(8)
    evaluator = _ConstEvaluator()
    histories = (
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
        ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"],
    )
    for ucis in histories:
        board = chess.Board()
        for uci in ucis:
            board.push_uci(uci)
        py = PythonMCTS(evaluator, cfg).run(board.copy(), simulations=8, add_noise=False)
        raw = _run_native_session(board, evaluator, cfg)
        py_visits = {move.uci(): int(n) for move, n in zip(py.moves, py.visits)}
        native_visits = {uci: int(n) for uci, n in zip(raw["moves"], raw["visits"])}
        assert native_visits == py_visits
        assert float(raw["root_value"]) == pytest.approx(py.root_value, abs=1e-5)


def _play_actor(evaluator: _ConstEvaluator, base_seed: int) -> tuple[list[str], np.ndarray]:
    batch = _native.GameActorBatch(
        1,
        {
            "simulations": 4,
            "max_game_moves": 6,
            "tb_max_pieces": 0,
            "add_noise": True,
        },
        {"simulations": 4},
        base_seed,
    )
    for _ in range(64):
        actor_ids, planes = batch.positions_needing_eval()
        if len(actor_ids):
            logits, values = evaluator.evaluate_planes(np.asarray(planes, dtype=np.float32))
            batch.apply_eval(actor_ids, logits, values)
        raw = batch.take_completed()
        games = raw["games"]
        if games:
            meta = games[0]
            start, end = int(meta["sample_start"]), int(meta["sample_end"])
            return list(meta["moves"]), np.asarray(raw["policies"][start:end])
    raise AssertionError("GameActorBatch did not complete")


def test_native_game_actor_deterministic_noise() -> None:
    evaluator = _ConstEvaluator(seed=42)
    moves_a, policies_a = _play_actor(evaluator, 42)
    moves_b, policies_b = _play_actor(evaluator, 42)
    assert moves_a == moves_b
    np.testing.assert_array_equal(policies_a, policies_b)


def test_encoding_fill_planes_from_fen_uses_native(monkeypatch) -> None:
    import engine.encoding as encoding

    if encoding._NATIVE is None or not hasattr(encoding._NATIVE, "fill_planes_fen"):
        pytest.skip("native fill_planes_fen is unavailable")

    calls: list[str] = []
    original = encoding._NATIVE.fill_planes_fen

    def _spy(fen, moves=None):
        calls.append(fen)
        if moves is None:
            return original(fen)
        return original(fen, moves)

    monkeypatch.setattr(encoding._NATIVE, "fill_planes_fen", _spy)
    fen = chess.STARTING_FEN
    out = np.zeros((NUM_INPUT_PLANES, 8, 8), dtype=np.float32)
    fill_planes_from_fen(fen, out)
    assert calls == [fen]
    np.testing.assert_array_equal(out, board_to_planes(chess.Board(fen)))


def test_cuda_eager_without_profile_does_not_assert(tiny_net, monkeypatch) -> None:
    evaluator = NetEvaluator(tiny_net, device="cpu", graph_mode="off", profile=None)
    monkeypatch.setattr(evaluator, "_use_cuda_autocast", True)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: nullcontext())
    planes = np.ascontiguousarray(board_to_planes(chess.Board())[None, ...])
    logits, values, used_events = evaluator._forward_policy_value(planes)
    assert logits.shape[0] == 1
    assert values.shape[0] == 1
    assert used_events is False


def test_sprt_math_invariants() -> None:
    for elo in (-100.0, 0.0, 25.0, 100.0):
        assert score_to_elo(elo_to_score(elo)) == pytest.approx(elo)
    assert elo_to_score(0.0) == pytest.approx(0.5)

    lower, upper = sprt_bounds()
    assert lower < 0.0 < upper
    assert sprt_llr(0, 0, 0) == 0.0
    assert sprt_llr(10, 0, 0) > 0.0
    assert sprt_llr(0, 0, 10) < 0.0

    elo, elo_lower, elo_upper, los = sprt_elo(8, 2, 1)
    assert elo_lower <= elo <= elo_upper
    assert los > 0.5
    _, _, _, los_loss = sprt_elo(1, 2, 8)
    assert los_loss < 0.5

    assert sprt_decision(upper + 1.0, lower, upper) == "accept"
    assert sprt_decision(lower - 1.0, lower, upper) == "reject"
    assert sprt_decision(0.0, lower, upper) == "continue"


def test_analyzer_terminal_win_prob_and_best_move_eval(tiny_evaluator) -> None:
    analyzer = Analyzer.__new__(Analyzer)
    analyzer.cfg = Config()
    analyzer.evaluator = tiny_evaluator
    analyzer.mcts = MCTS(tiny_evaluator, analyzer.cfg.mcts)

    mate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert mate.is_checkmate()
    mated = analyzer.analyze(mate)
    assert not math.isnan(mated.win_prob)
    assert mated.win_prob == 0.0

    stalemate = chess.Board("k7/8/1QK5/8/8/8/8/8 b - - 0 1")
    assert stalemate.is_stalemate()
    tv = analyzer.mcts._terminal_value(stalemate)
    drawn = analyzer.analyze(stalemate)
    assert drawn.win_prob == pytest.approx((tv + 1) / 2)

    start = analyzer.analyze(chess.Board(), simulations=4, multipv=3)
    assert start.lines
    assert start.eval_cp == start.lines[0]["eval_cp"]


def test_fastapi_server_validation() -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from server.app import app

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200

    kingless = client.post(
        "/analyze",
        json={"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ1BNR w KQkq - 0 1"},
    )
    assert kingless.status_code == 400

    too_many = client.post(
        "/analyze",
        json={"fen": chess.STARTING_FEN, "simulations": 99999},
    )
    assert too_many.status_code == 422

    ok = client.post(
        "/analyze",
        json={
            "fen": chess.STARTING_FEN,
            "simulations": 4,
            "moves": ["e2e4", "e7e5"],
        },
    )
    assert ok.status_code == 200
    body = ok.json()
    for key in ("fen", "eval_cp", "win_prob", "best_move", "lines"):
        assert key in body

    hm99 = client.post(
        "/analyze",
        json={"fen": "k7/6Q1/1K6/8/8/8/8/8 w - - 99 80", "simulations": 4},
    )
    assert hm99.status_code == 200
    hm99_body = hm99.json()
    assert hm99_body["game_over"] is False
    assert hm99_body["best_move"] is not None


def test_lightning_run_train_and_gate_imports_and_flags(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    lightning_dir = root / "lightning-ai"
    if str(lightning_dir) not in sys.path:
        sys.path.insert(0, str(lightning_dir))
    path = lightning_dir / "run_train_and_gate.py"
    spec = importlib.util.spec_from_file_location("lightning_run_train_and_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module is not None

    run_train_path = lightning_dir / "run_train.py"
    train_spec = importlib.util.spec_from_file_location("lightning_run_train_flags", run_train_path)
    assert train_spec is not None and train_spec.loader is not None
    run_train = importlib.util.module_from_spec(train_spec)
    train_spec.loader.exec_module(run_train)

    paths = SimpleNamespace(
        repo_dir=str(root),
        ckpt_dir=str(tmp_path / "ckpt"),
        tb_dir=str(tmp_path / "tb"),
    )
    cmd = run_train.build_train_cmd(
        paths,
        run_train.TRAIN,
        preset=["--device", "cpu", "--light"],
        resume_path=str(tmp_path / "latest.pt"),
        train_iterations=1,
        reset_optimizer=False,
    )
    assert "--random-opening-probability" in cmd
    assert "--wdl-coef" in cmd
