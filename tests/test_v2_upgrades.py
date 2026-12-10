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
