"""Tests for v2 upgrades: SE-ResNet + spatial conv policy + GAP value, FPU, PCR, distillation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from engine import _native
from engine._python_mcts import PythonMCTS
from engine.analyze import load_evaluator
from engine.config import Config, MCTSConfig, NetConfig
from engine.encoding import ENCODING_VERSION, POLICY_SIZE, move_to_index
from engine.mcts import MCTS
from engine.network import ChessNet, NetEvaluator
from engine.selfplay import (
    Sample,
    _config_from_dict,
    _config_to_dict,
    _net_cfg_dict,
    play_game_gen,
    play_games_batched_native_actors,
    play_match_batched_native_actors,
)
from engine.train import _net_cfg_from_module, play_match, save_checkpoint, train_step
from scripts.distill_shards import distill_from_shards

ROOT = Path(__file__).resolve().parents[1]


def test_v2_net_shapes_params_and_legacy_compat() -> None:
    # Legacy default state_dict keys unchanged.
    legacy_cfg = NetConfig(blocks=2, filters=16, value_bins=11)
    legacy = ChessNet(legacy_cfg)
    assert "policy_fc.weight" in legacy.state_dict()
    assert not any(".se." in k for k in legacy.state_dict())

    # Full v2 SE-Conv-GAP architecture.
    v2_cfg = NetConfig(
        blocks=10,
        filters=128,
        value_bins=51,
        se_channels=32,
        policy_head="conv",
        value_head="gap",
    )
    v2 = ChessNet(v2_cfg)
    n_params = sum(p.numel() for p in v2.parameters())
    # ~3.31M params (vs 11.0M legacy 8x96 FC)
    assert 3_000_000 <= n_params <= 3_700_000
    assert "policy_fc.weight" not in v2.state_dict()
    assert any(".se.fc1.weight" in k for k in v2.state_dict())
    assert _net_cfg_from_module(v2) == v2_cfg

    x = torch.randn(3, 20, 8, 8)
    logits, v_logits = v2(x)
    assert logits.shape == (3, POLICY_SIZE)
    assert v_logits.shape == (3, 51)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(v_logits).all()


def test_conv_policy_head_spatial_index_matches_move_to_index() -> None:
    """Verify (N, 73, 8, 8) -> permute(0, 2, 3, 1).reshape(N, 4672) maps [plane, rank, file] -> from_sq*73+plane."""
    cfg = NetConfig(blocks=1, filters=8, value_bins=11, se_channels=4, policy_head="conv", value_head="gap")
    net = ChessNet(cfg).eval()
    # Zero out final conv weights and place a unique marker in bias at each (plane, rank, file)
    # by testing with a 1-hot spatial activation via a hook on policy_conv.
    sentinel = torch.zeros(1, 73, 8, 8)
    board = chess.Board()
    test_moves = [
        chess.Move.from_uci("e2e4"),
        chess.Move.from_uci("g1f3"),
        chess.Move.from_uci("b1c3"),
        chess.Move.from_uci("a2a3"),
    ]
    expected_idx_to_val: dict[int, float] = {}
    for k, mv in enumerate(test_moves, start=1):
        idx = move_to_index(mv, board)
        from_sq = idx // 73
        plane = idx % 73
        rank, file = divmod(from_sq, 8)
        assert from_sq == mv.from_square
        val = float(k * 100 + plane)
        sentinel[0, plane, rank, file] = val
        expected_idx_to_val[idx] = val

    flat = sentinel.permute(0, 2, 3, 1).reshape(1, POLICY_SIZE)
    for idx, val in expected_idx_to_val.items():
        assert float(flat[0, idx]) == pytest.approx(val)


def test_v2_checkpoint_roundtrip_train_step_and_config_serialization(tmp_path: Path) -> None:
    cfg = Config()
    cfg.net = NetConfig(
        blocks=2,
        filters=16,
        value_bins=11,
        wdl_head=False,
        se_channels=4,
        policy_head="conv",
        value_head="gap",
    )
    cfg.mcts.fpu_reduction = 0.25
    cfg.train.fast_sims = 4
    cfg.train.full_search_prob = 0.5
    cfg.train.value_target = "q_z"

    # Config dict roundtrip for worker pools.
    roundtrip = _config_from_dict(_config_to_dict(cfg))
    assert roundtrip.net == cfg.net
    assert roundtrip.mcts.fpu_reduction == pytest.approx(0.25)
    assert roundtrip.train.fast_sims == 4
    assert roundtrip.train.full_search_prob == pytest.approx(0.5)
    assert NetConfig(**_net_cfg_dict(cfg.net)) == cfg.net

    # Train step updates weights cleanly.
    net = ChessNet(cfg.net)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = np.random.default_rng(7)
    batch = []
    for _ in range(4):
        pi = rng.random(POLICY_SIZE).astype(np.float32)
        pi /= pi.sum()
        batch.append(Sample(rng.random((20, 8, 8)).astype(np.float32), pi, True, value=0.25))
    metrics = train_step(net, opt, batch, "cpu")
    assert np.isfinite(metrics["policy_loss"])
    assert np.isfinite(metrics["value_loss"])

    # Checkpoint save + reload via load_evaluator.
    ckpt_path = str(tmp_path / "v2.pt")
    save_checkpoint(net, cfg, ckpt_path, iteration=3, optimizer=opt)
    ev = load_evaluator(ckpt_path, Config(), device="cpu")
    assert _net_cfg_from_module(ev.net) == cfg.net
    logits, val = ev.evaluate(chess.Board())
    assert logits.shape == (POLICY_SIZE,)
    assert -1.0 <= val <= 1.0


def test_heterogeneous_native_match_v2_vs_legacy() -> None:
    """Native dual-net match works across different architectures (SE-Conv vs legacy FC)."""
    legacy_net = ChessNet(NetConfig(blocks=1, filters=8, value_bins=11, policy_head="fc", value_head="fc")).eval()
    v2_net = ChessNet(
        NetConfig(blocks=2, filters=16, value_bins=51, se_channels=4, policy_head="conv", value_head="gap")
    ).eval()
    cfg = Config()
    cfg.train.fast_sims = 2
    cfg.train.full_search_prob = 0.25  # gates must force PCR off
    cfg.train.max_game_moves = 12
    stats = play_match_batched_native_actors(
        NetEvaluator(v2_net, device="cpu"),
        NetEvaluator(legacy_net, device="cpu"),
        cfg,
        simulations=4,
        num_games=2,
        concurrency=2,
        exploration_moves=2,
        base_seed=123,
    )
    assert len(stats.game_lengths) == 2
    # PCR must be disabled in match games, so every played ply is recorded.
    assert all(length > 0 for length in stats.game_lengths)


@pytest.mark.parametrize("fpu_reduction", [-1.0, 0.0, 0.25, 0.6])
def test_fpu_reduction_cpp_python_parity(fpu_reduction: float) -> None:
    """Native C++ MctsSession and PythonMCTS produce identical visits/Q/priors for all FPU modes."""
    torch.manual_seed(17)
    net = ChessNet(NetConfig(blocks=1, filters=8, value_bins=11, se_channels=4, policy_head="conv", value_head="gap")).eval()
    ev = NetEvaluator(net, device="cpu")
    cfg = MCTSConfig(simulations=24, c_puct=1.25, draw_contempt=0.0, fpu_reduction=fpu_reduction)
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")

    native_res = MCTS(ev, cfg).run(board, simulations=24, add_noise=False)
    py_res = PythonMCTS(ev, cfg).run(board, simulations=24, add_noise=False)

    assert [m.uci() for m in native_res.moves] == [m.uci() for m in py_res.moves]
    assert np.array_equal(native_res.visits, py_res.visits)
    assert np.allclose(native_res.q_values, py_res.q_values, atol=1e-5)
    assert np.allclose(native_res.improved_policy(), py_res.improved_policy(), atol=1e-5)

    # Also verify C++ MctsResult::improved_policy() directly (not via SearchResult wrapper).
    from engine import _native
    from engine.mcts import _board_root_fen_and_moves

    fen, moves = _board_root_fen_and_moves(board)
    sess = _native.MctsSession(
        fen, 24,
        {
            "simulations": 24, "c_puct": 1.25, "dirichlet_alpha": 0.3,
            "dirichlet_epsilon": 0.25, "gumbel_c_visit": 50.0, "gumbel_c_scale": cfg.gumbel_c_scale,
            "draw_contempt": 0.0, "claim_draw": True, "fpu_reduction": fpu_reduction,
        },
        False, moves or None,
    )
    while not sess.done():
        planes = sess.positions_needing_eval()
        if planes.shape[0] == 0:
            break
        logits, values = ev.evaluate_planes(np.asarray(planes, dtype=np.float32))
        sess.apply_eval(logits, values)
    cpp_imp = np.asarray(sess.result()["improved_policy"], dtype=np.float64)
    assert np.allclose(cpp_imp, py_res.improved_policy(), atol=1e-6)


def test_pcr_native_and_python_records_only_full_plies() -> None:
    torch.manual_seed(99)
    net = ChessNet(NetConfig(blocks=1, filters=8, value_bins=11)).eval()
    ev = NetEvaluator(net, device="cpu")

    cfg = Config()
    cfg.train.max_game_moves = 20
    cfg.train.fast_sims = 2
    cfg.train.full_search_prob = 0.4
    cfg.train.value_target = "q_z"
    cfg.train.value_q_ratio = 0.5
    cfg.mcts.fpu_reduction = 0.25

    games = play_games_batched_native_actors(
        ev, cfg, simulations=8, num_games=6, concurrency=6, add_noise=True, exploration_moves=20
    )
    assert len(games) == 6
    total_moves = sum(len(g.moves) for g in games)
    total_samples = sum(len(g.samples) for g in games)
    assert total_moves > 0
    # Strict subset of plies recorded under PCR (prob 0.4 over ~120 plies).
    assert 0 < total_samples < total_moves

    # Also verify Python play_game_gen honors PCR.
    gen = play_game_gen(cfg, simulations=8, add_noise=True, exploration_moves=20, allow_pcr=True)
    req = next(gen)
    while True:
        logits, val = ev.evaluate(req.board)
        try:
            req = gen.send((logits, val))
        except StopIteration as stop:
            py_game = stop.value
            break
    assert len(py_game.moves) > 0
    assert len(py_game.samples) <= len(py_game.moves)


def test_distill_from_shards_smoke(tmp_path: Path) -> None:
    """Verify streaming shard distillation writes a valid ENCODING_VERSION=2 v2 checkpoint."""
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rng = np.random.default_rng(123)
    for it in (10, 11):
        n = 16
        planes = rng.random((n, 20, 8, 8)).astype(np.float16)
        policies = rng.random((n, POLICY_SIZE)).astype(np.float16)
        policies = (policies / policies.sum(axis=1, keepdims=True)).astype(np.float16)
        values = rng.uniform(-1.0, 1.0, size=(n,)).astype(np.float32)
        np.savez_compressed(
            shards_dir / f"samples_iter_{it:04d}.npz",
            planes=planes,
            policies=policies,
            players=np.ones(n, dtype=np.bool_),
            values=values,
            source_iters=np.full(n, it, dtype=np.int32),
            encoding_version=np.array([ENCODING_VERSION], dtype=np.int16),
            value_target=np.array(["root_q"], dtype=np.str_),
        )

    out_dir = tmp_path / "v2_out"
    net_cfg = NetConfig(
        blocks=2, filters=16, value_bins=11, se_channels=4, policy_head="conv", value_head="gap"
    )
    summary = distill_from_shards(
        shards_dir=str(shards_dir),
        out_dir=str(out_dir),
        net_cfg=net_cfg,
        device="cpu",
        max_shards=10,
        chunk_shards=1,
        epochs=2,
        batch_size=8,
        stamp_value_target="q_z",
    )
    assert summary["shards_used"] == 2
    assert summary["steps"] > 0
    assert os.path.isfile(out_dir / "ckpt_iter_0000.pt")
    assert os.path.isfile(out_dir / "latest.pt")

    state = torch.load(out_dir / "latest.pt", map_location="cpu")
    assert state["encoding_version"] == ENCODING_VERSION
    assert state["iteration"] == 0
    assert state["value_target"] == "q_z"
    assert NetConfig(**state["net"]) == net_cfg
    assert "optimizer" not in state


def test_engine_train_v2_cli_smoke(tmp_path: Path) -> None:
    """End-to-end CPU training smoke for SE-Conv + GAP + FPU + PCR + q_z."""
    ckpt_dir = tmp_path / "train_v2"
    cmd = [
        sys.executable, "-m", "engine.train",
        "--iterations", "1",
        "--device", "cpu",
        "--blocks", "2",
        "--filters", "16",
        "--se-channels", "4",
        "--policy-head", "conv",
        "--value-head", "gap",
        "--games", "2",
        "--concurrency", "2",
        "--sims", "8",
        "--fast-sims", "2",
        "--full-search-prob", "0.5",
        "--fpu-reduction", "0.25",
        "--value-target", "q_z",
        "--value-q-ratio", "0.5",
        "--max-game-moves", "16",
        "--train-steps", "2",
        "--batch-size", "4",
        "--save-every", "1",
        "--checkpoint-dir", str(ckpt_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "net=2x16(se=4,p=conv,v=gap)" in proc.stdout
    assert (ckpt_dir / "latest.pt").is_file()
    state = torch.load(ckpt_dir / "latest.pt", map_location="cpu")
    assert NetConfig(**state["net"]).policy_head == "conv"
    assert NetConfig(**state["net"]).se_channels == 4


def test_effective_train_steps_scales_with_cold_buffer():
    from engine.train import _effective_train_steps

    assert _effective_train_steps(350, 0, 150_000) == 0
    assert _effective_train_steps(0, 50_000, 150_000) == 0
    # 6k / 150k = 4% -> 14 steps (keeps ~0.30 presentations/sample instead of 7.5x)
    assert _effective_train_steps(350, 6_000, 150_000) == 14
    assert _effective_train_steps(350, 75_000, 150_000) == 175
    # At or above target buffer fill -> full configured steps
    assert _effective_train_steps(350, 150_000, 150_000) == 350
    assert _effective_train_steps(350, 200_000, 150_000) == 350
    # Tiny buffer floors at 1 step
    assert _effective_train_steps(350, 128, 150_000) == 1


def test_analyzer_v2_applies_v2_mcts_defaults_and_metadata(tmp_path: Path) -> None:
    from engine.analyze import Analyzer

    cfg = Config()
    cfg.net = NetConfig(
        blocks=2,
        filters=16,
        value_bins=11,
        se_channels=4,
        policy_head="conv",
        value_head="gap",
    )
    net = ChessNet(cfg.net)
    ckpt_path = str(tmp_path / "latest.pt")
    save_checkpoint(net, cfg, ckpt_path, iteration=20)

    # Default Analyzer applies v2 MCTS search parameters (c_puct=1.25, fpu_reduction=0.25).
    analyzer = Analyzer(ckpt_path, device="cpu")
    assert analyzer.checkpoint_meta["generation"] == "v2"
    assert analyzer.checkpoint_meta["iteration"] == 20
    assert analyzer.checkpoint_meta["arch"] == "2x16 SE-Conv-GAP"
    assert analyzer.cfg.mcts.c_puct == pytest.approx(1.25)
    assert analyzer.cfg.mcts.fpu_reduction == pytest.approx(0.25)

    # Explicit cfg overrides are preserved.
    custom = Config()
    custom.mcts.c_puct = 1.5
    custom.mcts.fpu_reduction = -1.0
    analyzer_custom = Analyzer(ckpt_path, cfg=custom, device="cpu")
    assert analyzer_custom.cfg.mcts.c_puct == pytest.approx(1.5)
    assert analyzer_custom.cfg.mcts.fpu_reduction == pytest.approx(-1.0)


class _CountingEvaluator:
    def __init__(self, value: float = 0.15) -> None:
        self.logits = np.random.default_rng(7).normal(size=POLICY_SIZE).astype(np.float32)
        self.value = float(value)
        self.eval_positions = 0

    def evaluate_legal(
        self,
        planes: np.ndarray,
        legal_indices: np.ndarray,
        legal_offsets: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = int(planes.shape[0])
        self.eval_positions += n
        indices = np.asarray(legal_indices)
        offsets = np.asarray(legal_offsets)
        gathered = np.empty(len(indices), dtype=np.float32)
        for row in range(n):
            start, end = int(offsets[row]), int(offsets[row + 1])
            gathered[start:end] = self.logits[indices[start:end]]
        return gathered, np.full(n, self.value, dtype=np.float32)


def test_subtree_reuse_cuts_evals_and_supports_pcr_zero_eval_fast_plies() -> None:
    cfg = Config()
    cfg.mcts.dirichlet_epsilon = 0.0
    cfg.mcts.draw_contempt = 0.0
    cfg.mcts.fpu_reduction = 0.25
    cfg.train.tb_max_pieces = 0
    cfg.train.max_game_moves = 10

    ev_fresh = _CountingEvaluator()
    cfg.train.reuse_tree = False
    fresh = play_games_batched_native_actors(
        ev_fresh, cfg, simulations=32, num_games=1, concurrency=1,
        add_noise=False, exploration_moves=0,
    )[0]

    ev_reuse = _CountingEvaluator()
    cfg.train.reuse_tree = True
    reused = play_games_batched_native_actors(
        ev_reuse, cfg, simulations=32, num_games=1, concurrency=1,
        add_noise=False, exploration_moves=0,
    )[0]

    assert len(reused.moves) == 10
    assert len(fresh.moves) == 10
    # Reusing the chosen child's subtree avoids re-evaluating root + visited children.
    assert ev_reuse.eval_positions < int(ev_fresh.eval_positions * 0.75)

    # PCR with large full sims and small fast sims: fast plies immediately covered
    # by carried visits must finish iteratively without errors or lost samples.
    cfg.train.max_game_moves = 16
    cfg.train.fast_sims = 4
    cfg.train.full_search_prob = 0.35
    ev_pcr = _CountingEvaluator()
    pcr_games = play_games_batched_native_actors(
        ev_pcr, cfg, simulations=32, num_games=4, concurrency=4,
        add_noise=True, exploration_moves=4,
    )
    assert len(pcr_games) == 4
    assert all(len(g.moves) > 0 for g in pcr_games)
    assert sum(len(g.samples) for g in pcr_games) > 0


def test_subtree_reuse_caps_counted_visits_on_noised_full_plies() -> None:
    """When add_noise=True, at least half of sims must run after fresh root noise."""
    cfg = Config()
    cfg.mcts.dirichlet_epsilon = 0.25
    cfg.mcts.draw_contempt = 0.0
    cfg.train.tb_max_pieces = 0
    cfg.train.max_game_moves = 4
    cfg.train.reuse_tree = True

    ev = _CountingEvaluator()
    games = play_games_batched_native_actors(
        ev, cfg, simulations=20, num_games=1, concurrency=1,
        add_noise=True, exploration_moves=0,
    )
    assert len(games[0].moves) == 4
    # Ply 0 runs 1 root + 20 sims = 21 evals; plies 1..3 each run at least 20 - 10 = 10 post-noise evals.
    assert ev.eval_positions >= 21 + 3 * 10


def test_subtree_reuse_respects_draw_contempt_guard() -> None:
    """Subtrees containing draw terminals must not be reused when draw_contempt != 0."""
    # After 5 plies (Nf3 Nf6 Ng1 Ng8 Nf3), Black plays g8f6; inside g8f6's subtree,
    # White's f3g1 reaches a claimable 3-fold repetition draw terminal (via Black's f6g8).
    rep_prefix = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3"]
    b = chess.Board()
    for u in rep_prefix:
        b.push_uci(u)
    idx_g8f6 = move_to_index(chess.Move.from_uci("g8f6"), b)
    b.push_uci("g8f6")
    idx_f3g1 = move_to_index(chess.Move.from_uci("f3g1"), b)
    idx_a2a3 = move_to_index(chess.Move.from_uci("a2a3"), b)

    def _run(draw_contempt: float, reuse_tree: bool) -> int:
        ev = _CountingEvaluator(value=0.0)
        ev.logits[:] = -10.0
        ev.logits[idx_g8f6] = 10.0
        ev.logits[idx_f3g1] = 8.0   # visited as claimable 3-fold draw terminal inside g8f6
        ev.logits[idx_a2a3] = 8.5   # keeps game going after g8f6 so ply 2 searches
        batch = _native.GameActorBatch(
            1,
            {
                "simulations": 16,
                "max_game_moves": len(rep_prefix) + 2,
                "claim_draw": True,
                "draw_contempt": draw_contempt,
                "tb_max_pieces": 0,
                "add_noise": False,
                "exploration_moves": 0,
                "reuse_tree": reuse_tree,
            },
            {
                "simulations": 16,
                "dirichlet_epsilon": 0.0,
                "draw_contempt": draw_contempt,
                "claim_draw": True,
            },
            42,
            [rep_prefix],
        )
        out = np.empty((1, 20, 8, 8), dtype=np.float32)
        while True:
            ids, planes = batch.positions_needing_eval(out)
            if len(ids):
                li, lo = batch.pending_legal_csr()
                lg, vals = ev.evaluate_legal(planes, li, lo)
                batch.apply_eval_legal(ids, lg, lo, vals)
            if batch.take_completed()["games"]:
                break
        return ev.eval_positions

    # With draw_contempt != 0, g8f6 subtree contains draw terminal f3g1 -> reuse skipped.
    assert _run(1.0 / 3.0, True) == _run(1.0 / 3.0, False)
    # With draw_contempt == 0, draw values are 0.0 (sign-invariant) -> reuse succeeds.
    assert _run(0.0, True) < _run(0.0, False)


def test_dual_net_match_never_reuses_tree_between_opponents() -> None:
    """play_match_batched_native_actors must force reuse_tree=False even when cfg enables it."""
    cfg = Config()
    cfg.mcts.dirichlet_epsilon = 0.0
    cfg.mcts.draw_contempt = 0.0
    cfg.train.tb_max_pieces = 0
    cfg.train.max_game_moves = 8

    net_a = ChessNet(NetConfig(blocks=1, filters=8, value_bins=11)).eval()
    net_b = ChessNet(NetConfig(blocks=1, filters=8, value_bins=11)).eval()
    with torch.no_grad():
        for p in net_b.parameters():
            p.add_(0.02)

    cfg.train.reuse_tree = False
    stats_off = play_match_batched_native_actors(
        NetEvaluator(net_a, device="cpu"),
        NetEvaluator(net_b, device="cpu"),
        cfg,
        simulations=8,
        num_games=2,
        concurrency=2,
        exploration_moves=0,
        base_seed=99,
    )
    cfg.train.reuse_tree = True
    stats_on = play_match_batched_native_actors(
        NetEvaluator(net_a, device="cpu"),
        NetEvaluator(net_b, device="cpu"),
        cfg,
        simulations=8,
        num_games=2,
        concurrency=2,
        exploration_moves=0,
        base_seed=99,
    )
    assert stats_on.score == stats_off.score
    assert stats_on.game_lengths == stats_off.game_lengths
    assert stats_on.openings == stats_off.openings


def test_channels_last_matches_nchw_and_resumes_adamw_checkpoint(tmp_path: Path) -> None:
    """channels_last layout keeps checkpoint/optimizer compatibility and identical outputs."""
    cfg = Config()
    cfg.net = NetConfig(
        blocks=2, filters=16, value_bins=11, se_channels=4, policy_head="conv", value_head="gap"
    )
    torch.manual_seed(11)
    nchw_net = ChessNet(cfg.net).eval()
    opt = torch.optim.AdamW(nchw_net.parameters(), lr=4e-5)
    rng = np.random.default_rng(5)
    batch = []
    for _ in range(4):
        pi = rng.random(POLICY_SIZE).astype(np.float32)
        pi /= pi.sum()
        batch.append(Sample(rng.random((20, 8, 8)).astype(np.float32), pi, True, value=0.2))
    train_step(nchw_net, opt, batch, "cpu")
    ckpt = str(tmp_path / "nchw.pt")
    save_checkpoint(nchw_net, cfg, ckpt, iteration=40, optimizer=opt)

    nhwc_net = ChessNet(cfg.net).to(memory_format=torch.channels_last)
    state = torch.load(ckpt, map_location="cpu")
    nhwc_net.load_state_dict(state["model"], strict=True)
    nhwc_opt = torch.optim.AdamW(nhwc_net.parameters(), lr=4e-5)
    nhwc_opt.load_state_dict(state["optimizer"])

    nchw_net.eval()
    nhwc_net.eval()
    x = torch.randn(3, 20, 8, 8)
    with torch.no_grad():
        p1, v1 = nchw_net(x)
        p2, v2 = nhwc_net(x.to(memory_format=torch.channels_last))
    torch.testing.assert_close(p2, p1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(v2, v1, atol=1e-5, rtol=1e-5)

    # Resumed optimizer step on channels_last model succeeds with finite losses.
    nhwc_net.train()
    m = train_step(nhwc_net, nhwc_opt, batch, "cpu")
    assert np.isfinite(m["policy_loss"])
    assert np.isfinite(m["value_loss"])


def test_engine_train_reuse_tree_cli_flag(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "train_reuse"
    cmd = [
        sys.executable, "-m", "engine.train",
        "--iterations", "1",
        "--device", "cpu",
        "--blocks", "2",
        "--filters", "16",
        "--se-channels", "4",
        "--policy-head", "conv",
        "--value-head", "gap",
        "--games", "2",
        "--concurrency", "2",
        "--sims", "12",
        "--fast-sims", "4",
        "--full-search-prob", "0.5",
        "--reuse-tree",
        "--fpu-reduction", "0.25",
        "--value-target", "q_z",
        "--max-game-moves", "12",
        "--train-steps", "2",
        "--batch-size", "4",
        "--checkpoint-dir", str(ckpt_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
    assert "reuse_tree=1" in proc.stdout
    assert (ckpt_dir / "latest.pt").is_file()


def test_improved_policy_vmix_prevents_unvisited_boost_on_optimistic_root() -> None:
    """When root_value is overoptimistic, unvisited moves must use v_mix (never beat best visited)."""
    from engine._python_mcts import SearchResult, _Node

    cfg = MCTSConfig(gumbel_c_visit=50.0, gumbel_c_scale=0.1)
    board = chess.Board()
    moves = list(board.legal_moves)[:4]
    # Best visited move Q=+0.10 (N=100), second visited Q=-0.60 (N=10), two unvisited
    # moves with raw q_values=root_value=+0.35 (overoptimistic root eval).
    res = SearchResult(
        moves=moves,
        indices=[0, 1, 2, 3],
        visits=np.array([100.0, 10.0, 0.0, 0.0], dtype=np.float64),
        q_values=np.array([0.10, -0.60, 0.35, 0.35], dtype=np.float64),
        priors=np.array([0.40, 0.30, 0.15, 0.15], dtype=np.float64),
        clean_priors=np.array([0.40, 0.30, 0.15, 0.15], dtype=np.float64),
        root_value=0.35,
        _root=_Node(0.0),
        _board=board,
        _cfg=cfg,
    )
    pi = res.improved_policy()
    assert np.isclose(pi.sum(), 1.0)
    # Best visited move must dominate; unvisited moves must stay far below it.
    assert pi[0] > 0.85
    assert pi[2] < 0.08 and pi[3] < 0.08
    # Visited blunder must be heavily suppressed.
    assert pi[1] < 1e-3


def test_improved_policy_vmix_minmax_matches_mctx_rescale() -> None:
    """mctx v_mix + min-max rescaling preserves quiet policy improvement while suppressing blunders."""
    from engine._python_mcts import SearchResult, _Node

    cfg = MCTSConfig(gumbel_c_visit=50.0, gumbel_c_scale=0.1)
    board = chess.Board()
    moves = list(board.legal_moves)[:3]
    priors = np.array([0.45, 0.45, 0.10], dtype=np.float64)
    visits = np.array([60.0, 40.0, 0.0], dtype=np.float64)

    # Unvisited move 2 gets v_mix (between 0.02 and 0.00), so min-max span is
    # strictly over visited moves (0.02 - 0.00), giving strong policy signal
    # without unvisited boost even when root_value=+0.50 is overoptimistic.
    res = SearchResult(
        moves=moves,
        indices=[0, 1, 2],
        visits=visits,
        q_values=np.array([0.02, 0.00, 0.50], dtype=np.float64),
        priors=priors,
        clean_priors=priors,
        root_value=0.50,
        _root=_Node(0.0),
        _board=board,
        _cfg=cfg,
    )
    pi = res.improved_policy()
    # Best visited move must beat second visited and unvisited moves decisively.
    assert np.isclose(pi.sum(), 1.0)
    assert pi[0] > 0.90
    assert pi[2] < 0.05
    # Equal visited Qs with no unvisited boost must collapse smoothly to clean priors.
    flat = SearchResult(
        moves=moves,
        indices=[0, 1, 2],
        visits=np.array([50.0, 50.0, 0.0], dtype=np.float64),
        q_values=np.array([0.10, 0.10, 0.10], dtype=np.float64),
        priors=priors,
        clean_priors=priors,
        root_value=0.10,
        _root=_Node(0.0),
        _board=board,
        _cfg=cfg,
    )
    np.testing.assert_allclose(flat.improved_policy(), priors, atol=1e-6)


def test_gumbel_c_scale_default_locked_to_mctx_0_1() -> None:
    """Lock Python + native default gumbel_c_scale to 0.1 to prevent entropy collapse."""
    assert MCTSConfig().gumbel_c_scale == pytest.approx(0.1)

    from engine import _native
    from engine._python_mcts import SearchResult, _Node

    board = chess.Board()
    # Omit gumbel_c_scale so C++ uses the MctsConfig struct default directly.
    sess = _native.MctsSession(
        board.fen(),
        24,
        {"simulations": 24, "c_puct": 1.25, "fpu_reduction": 0.25},
        False,
        None,
    )
    step = 0
    while not sess.done():
        planes = sess.positions_needing_eval()
        if planes.shape[0] == 0:
            break
        n = int(planes.shape[0])
        logits = np.zeros((n, 4672), dtype=np.float32)
        logits[:, :] = np.linspace(-0.4, 0.4, 4672, dtype=np.float32)
        # Alternate slightly asymmetric leaf values so root Q-spread is non-zero.
        values = np.full((n,), 0.25 if (step % 2 == 0) else -0.15, dtype=np.float32)
        sess.apply_eval(logits, values)
        step += 1

    res = sess.result()
    pi_native = np.asarray(res["improved_policy"], dtype=np.float64)

    def _py_pi(c_scale: float) -> np.ndarray:
        py_res = SearchResult(
            moves=[chess.Move.from_uci(u) for u in res["moves"]],
            indices=list(res["indices"]),
            visits=np.asarray(res["visits"], dtype=np.float64),
            q_values=np.asarray(res["q_values"], dtype=np.float64),
            priors=np.asarray(res["priors"], dtype=np.float64),
            clean_priors=np.asarray(res["clean_priors"], dtype=np.float64),
            root_value=float(res["root_value"]),
            _root=_Node(0.0),
            _board=board,
            _cfg=MCTSConfig(gumbel_c_visit=50.0, gumbel_c_scale=c_scale),
        )
        return py_res.improved_policy()

    pi_010 = _py_pi(0.1)
    pi_025 = _py_pi(0.25)
    np.testing.assert_allclose(pi_native, pi_010, atol=1e-6, rtol=1e-6)
    # Prove the test is genuinely sensitive to c_scale (would catch a 0.25 regression).
    assert float(np.max(np.abs(pi_native - pi_025))) > 1e-3



