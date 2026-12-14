"""Parity and invariant tests for Tier 1 + Tier 2 self-play speedups:

- FusedChessNet.forward_wdl_only (skips unused 51-bin value_fc2)
- C++ GameActorBatch.pending_legal_linear_csr() vs CSR expansion
- NetEvaluator submit_legal_eval / finish_legal_eval (2-lane async + sync fallback)
- In-process 2-batch CPU/GPU ping-pong bit-for-bit parity & overlap invariants
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from engine.config import Config, MCTSConfig, NetConfig
from engine.encoding import POLICY_SIZE
from engine.mcts import _load_native
from engine.network import ChessNet, CudaBatchExecutor, FusedChessNet, NetEvaluator
from engine.profile import ProfileCounters
from engine.selfplay import GameResult, play_games_batched_native_actors


def _tiny_wdl_cfg(*, wdl_head: bool = True, max_moves: int = 8) -> Config:
    cfg = Config()
    cfg.net = NetConfig(
        blocks=1,
        filters=16,
        value_bins=11,
        se_channels=4,
        policy_head="conv",
        value_head="gap",
        wdl_head=wdl_head,
    )
    cfg.mcts = MCTSConfig(
        simulations=6,
        c_puct=1.25,
        fpu_reduction=0.25,
        draw_contempt=1.0 / 3.0,
        football_contempt=wdl_head,
        root_policy_temp=1.25,
        claim_draw=True,
    )
    cfg.train.value_target = "wdl_q_z" if wdl_head else "q_z"
    cfg.train.value_q_ratio = 0.5
    cfg.train.draw_penalty = 1.0 / 3.0
    cfg.train.max_game_moves = max_moves
    cfg.train.tb_max_pieces = 0
    cfg.train.sample_from_visits = True
    cfg.train.exploration_moves = 6
    cfg.train.move_temperature = 1.0
    cfg.train.move_temperature_plies = 4
    cfg.train.opening_root_policy_temp = 2.5
    cfg.train.opening_root_policy_plies = 1
    cfg.train.random_opening_plies = 0
    cfg.train.random_opening_probability = 0.0
    return cfg


def _game_signature(game: GameResult) -> tuple:
    return (
        tuple(game.moves),
        game.termination,
        game.winner,
        game.opening_prefix_plies,
        len(game.samples),
    )


def _assert_games_identical(got: list[GameResult], want: list[GameResult]) -> None:
    assert len(got) == len(want)
    got_sorted = sorted(got, key=_game_signature)
    want_sorted = sorted(want, key=_game_signature)
    for actual, expected in zip(got_sorted, want_sorted):
        assert actual.moves == expected.moves
        assert actual.termination == expected.termination
        assert actual.winner == expected.winner
        assert actual.opening_prefix_plies == expected.opening_prefix_plies
        assert len(actual.samples) == len(expected.samples)
        for s_got, s_want in zip(actual.samples, expected.samples):
            assert s_got.player == s_want.player
            np.testing.assert_array_equal(s_got.planes, s_want.planes)
            np.testing.assert_array_equal(s_got.policy, s_want.policy)
            assert s_got.root_q == pytest.approx(s_want.root_q, abs=1e-6)
            assert s_got.value == pytest.approx(s_want.value, abs=1e-6)
            assert s_got.policy_surprise == pytest.approx(s_want.policy_surprise, abs=1e-6)
            assert s_got.wdl == s_want.wdl
            if s_want.wdl_probs is not None:
                assert s_got.wdl_probs is not None
                np.testing.assert_allclose(s_got.wdl_probs, s_want.wdl_probs, atol=1e-6)
            if s_want.root_wdl is not None:
                assert s_got.root_wdl is not None
                np.testing.assert_allclose(s_got.root_wdl, s_want.root_wdl, atol=1e-6)


def test_fused_forward_wdl_only_matches_chessnet_and_skips_value_fc2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(123)
    net_cfg = NetConfig(
        blocks=2,
        filters=16,
        value_bins=51,
        se_channels=8,
        policy_head="conv",
        value_head="gap",
        wdl_head=True,
    )
    src = ChessNet(net_cfg).train()
    for _ in range(3):
        src(torch.randn(4, 20, 8, 8))
    src.eval()

    fused = FusedChessNet.from_chessnet(src, device="cpu", dtype=torch.float32, channels_last=True)
    x = torch.randn(5, 20, 8, 8)
    with torch.no_grad():
        p_ref, _v_ref, w_ref = src(x, include_wdl=True)

    # Guard: forward_wdl_only must never invoke the unused 51-bin value_fc2 head.
    def _boom(*_args, **_kwargs):
        raise AssertionError("forward_wdl_only must skip value_fc2")

    monkeypatch.setattr(fused.value_fc2, "forward", _boom)
    with torch.no_grad():
        p_got, w_got = fused.forward_wdl_only(x.to(memory_format=torch.channels_last))

    torch.testing.assert_close(p_got, p_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_got, w_ref, atol=1e-5, rtol=1e-5)


def test_cpp_pending_legal_linear_csr_matches_python_expansion() -> None:
    native = _load_native()
    if native is None or not hasattr(native, "GameActorBatch"):
        pytest.skip("native GameActorBatch unavailable")

    batch = native.GameActorBatch(
        4,
        {"simulations": 6, "tb_max_pieces": 0, "add_noise": True},
        {"simulations": 6, "dirichlet_epsilon": 0.25},
        77,
        start_moves=[[], ["e2e4"], ["d2d4", "d7d5"], ["c2c4", "e7e5", "b1c3"]],
    )
    actor_ids, planes = batch.positions_needing_eval()
    assert len(actor_ids) == 4

    indices, offsets = batch.pending_legal_csr()
    lin_indices, lin_offsets = batch.pending_legal_linear_csr()

    assert lin_indices.dtype == np.int64
    assert lin_offsets.dtype == np.int32
    np.testing.assert_array_equal(lin_offsets, offsets)

    counts = np.diff(offsets.astype(np.int64))
    row_ids = np.repeat(np.arange(len(actor_ids), dtype=np.int64), counts)
    expected_linear = row_ids * POLICY_SIZE + indices.astype(np.int64)
    np.testing.assert_array_equal(lin_indices, expected_linear)

    # Evaluator linear_indices=True must match non-linear CSR bit-for-bit.
    torch.manual_seed(9)
    cfg = _tiny_wdl_cfg(wdl_head=True)
    ev = NetEvaluator(ChessNet(cfg.net).eval(), device="cpu")
    lg_csr, wdl_csr = ev.evaluate_legal_wdl(planes, indices, offsets)
    lg_lin, wdl_lin = ev.evaluate_legal_wdl(planes, lin_indices, lin_offsets, linear_indices=True)
    np.testing.assert_array_equal(lg_lin, lg_csr)
    np.testing.assert_array_equal(wdl_lin, wdl_csr)

    lg_s_csr, v_csr = ev.evaluate_legal(planes, indices, offsets)
    lg_s_lin, v_lin = ev.evaluate_legal(planes, lin_indices, lin_offsets, linear_indices=True)
    np.testing.assert_array_equal(lg_s_lin, lg_s_csr)
    np.testing.assert_array_equal(v_lin, v_csr)

    # Out-of-range linear index must raise clearly.
    bad_lin = lin_indices.copy()
    bad_lin[0] = len(actor_ids) * POLICY_SIZE
    with pytest.raises(ValueError, match="out-of-range linear policy index"):
        ev.evaluate_legal_wdl(planes, bad_lin, lin_offsets, linear_indices=True)


@pytest.mark.parametrize("wdl_head", [True, False])
@pytest.mark.parametrize("num_games,concurrency", [(4, 4), (5, 4), (6, 4)])
def test_pingpong_bit_exact_parity_with_single_slot(
    wdl_head: bool, num_games: int, concurrency: int
) -> None:
    """2-batch ping-pong must match a single GameActorBatch(num_games, base_seed) bit-for-bit.

    This also directly verifies Slot 0 [s0, s0+n0) and Slot 1 [s0+n0, s0+N) use
    disjoint actor RNG seeds identical to single-slot self-play.
    """
    torch.manual_seed(314)
    cfg = _tiny_wdl_cfg(wdl_head=wdl_head, max_moves=6)
    ev = NetEvaluator(ChessNet(cfg.net).eval(), device="cpu")

    ref = play_games_batched_native_actors(
        ev, cfg, simulations=6, num_games=num_games, concurrency=concurrency,
        base_seed=1001, pingpong=False,
    )

    profile = ProfileCounters()
    got = play_games_batched_native_actors(
        ev, cfg, simulations=6, num_games=num_games, concurrency=concurrency,
        base_seed=1001, pingpong=True, profile=profile,
    )

    _assert_games_identical(got, ref)
    snap = profile.snapshot()
    assert snap["counts"]["selfplay.games"] == num_games
    assert snap["counts"]["selfplay.evaluated_positions"] > 0


def test_pingpong_slots_produce_disjoint_games_no_seed_collision() -> None:
    """Regression test for e285205: Slot 0 and Slot 1 must never clone games via seed overlap."""
    torch.manual_seed(404)
    cfg = _tiny_wdl_cfg(wdl_head=True, max_moves=8)
    ev = NetEvaluator(ChessNet(cfg.net).eval(), device="cpu")

    # With 16 games and add_noise=True + opening_root_policy_temp=2.5 + exploration_moves=6,
    # the old (s0, s0 + 1) bug cloned 7/8 games (<= 9 unique move lists out of 16).
    games = play_games_batched_native_actors(
        ev, cfg, simulations=8, num_games=16, concurrency=16,
        base_seed=5000, pingpong=True,
    )
    move_seqs = [tuple(g.moves) for g in games]
    assert len(set(move_seqs)) == 16, (
        f"detected duplicate games across ping-pong slots: {len(set(move_seqs))}/16 unique"
    )


def test_pingpong_truly_overlaps_two_lanes_and_cleans_up_on_error() -> None:
    """Ping-pong must reach 2 concurrent in-flight evals, never >2, and drain on error."""
    torch.manual_seed(55)
    cfg = _tiny_wdl_cfg(wdl_head=True, max_moves=5)
    inner = NetEvaluator(ChessNet(cfg.net).eval(), device="cpu")

    class _SpyAsyncEvaluator:
        has_wdl = True
        supports_linear_legal_indices = True
        supports_async_legal_eval = True

        def __init__(self, fail_on_submit: int | None = None) -> None:
            self.in_flight = 0
            self.max_in_flight = 0
            self.submits = 0
            self.finishes = 0
            self.fail_on_submit = fail_on_submit

        def submit_legal_eval(self, planes, indices, offsets, *, wdl, linear_indices=False):
            self.submits += 1
            if self.fail_on_submit is not None and self.submits == self.fail_on_submit:
                raise RuntimeError("injected submit error")
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            assert self.in_flight <= 2, f"exceeded 2 ping-pong lanes: {self.in_flight}"
            return inner.submit_legal_eval(
                planes, indices, offsets, wdl=wdl, linear_indices=linear_indices
            )

        def finish_legal_eval(self, pending):
            self.in_flight -= 1
            self.finishes += 1
            return inner.finish_legal_eval(pending)

    spy = _SpyAsyncEvaluator()
    games = play_games_batched_native_actors(
        spy, cfg, simulations=6, num_games=4, concurrency=4,
        base_seed=11, pingpong=True,
    )
    assert len(games) == 4
    assert spy.max_in_flight == 2, "expected 2 overlapping in-flight lanes"
    assert spy.in_flight == 0
    assert spy.submits == spy.finishes

    # Verify exception during submit drains the other in-flight lane via finally.
    failing_spy = _SpyAsyncEvaluator(fail_on_submit=4)
    with pytest.raises(RuntimeError, match="injected submit error"):
        play_games_batched_native_actors(
            failing_spy, cfg, simulations=6, num_games=4, concurrency=4,
            base_seed=11, pingpong=True,
        )
    assert failing_spy.in_flight == 0


def test_pingpong_preserves_random_opening_prefixes_and_env_killswitch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ping-pong splits start_moves cleanly across slots and obeys IMMORTALITE_ZERO_PINGPONG=0."""
    torch.manual_seed(88)
    cfg = _tiny_wdl_cfg(wdl_head=True, max_moves=6)
    cfg.train.random_opening_plies = 1
    cfg.train.random_opening_probability = 1.0
    ev = NetEvaluator(ChessNet(cfg.net).eval(), device="cpu")

    games = play_games_batched_native_actors(
        ev, cfg, simulations=4, num_games=5, concurrency=4,
        base_seed=31, pingpong=True,
    )
    assert len(games) == 5
    assert all(g.opening_prefix_plies == 1 for g in games)
    assert all(len(g.moves) >= 1 for g in games)

    # Env kill-switch disables auto-pingpong even when evaluator advertises async support.
    from engine.selfplay import _pingpong_enabled

    monkeypatch.setenv("IMMORTALITE_ZERO_PINGPONG", "0")
    assert _pingpong_enabled() is False
    monkeypatch.setenv("IMMORTALITE_ZERO_PINGPONG", "1")
    assert _pingpong_enabled() is True


def test_prepare_pingpong_slot_handles_chained_tablebase_requests() -> None:
    """Chained NeedTablebase -> NeedTablebase transitions must not raise stalled error."""
    from engine.selfplay import _PingPongSlot, _prepare_pingpong_slot

    class _ChainedTbBatch:
        def __init__(self) -> None:
            self.tb_rounds = 0
            self.done = False

        def tablebase_requests(self):
            if self.tb_rounds < 2:
                return [{"actor_id": 0, "fen": "8/8/8/8/8/5k2/4p3/4K3 w - - 0 1", "piece_count": 3}]
            return []

        def apply_tablebase(self, ids, outcomes) -> None:
            assert len(ids) == 1
            self.tb_rounds += 1
            if self.tb_rounds >= 2:
                self.done = True

        def positions_needing_eval(self, out):
            return np.empty(0, dtype=np.int32), out[:0]

        def take_completed(self):
            if not self.done:
                return {"games": []}
            self.done = False
            return {
                "planes": np.zeros((0, 20, 8, 8), dtype=np.float32),
                "policies": np.zeros((0, POLICY_SIZE), dtype=np.float32),
                "players": np.zeros(0, dtype=np.int32),
                "values": np.zeros(0, dtype=np.float32),
                "root_q": np.zeros(0, dtype=np.float32),
                "wdl": np.zeros((0, 3), dtype=np.float32),
                "root_wdl": np.zeros((0, 3), dtype=np.float32),
                "policy_surprise": np.zeros(0, dtype=np.float32),
                "games": [{
                    "actor_id": 0,
                    "sample_start": 0,
                    "sample_end": 0,
                    "termination": "tablebase_draw",
                    "winner": -1,
                    "moves": [],
                }],
            }

    cfg = _tiny_wdl_cfg(wdl_head=True)
    slot = _PingPongSlot(
        batch=_ChainedTbBatch(),
        out=np.empty((1, 20, 8, 8), dtype=np.float32),
        num_games=1,
        start_moves=None,
    )
    completed: list[GameResult] = []
    needs_eval = _prepare_pingpong_slot(
        slot, cfg, None, 0, completed, None, use_linear_csr=False
    )
    assert needs_eval is False
    assert slot.completed_count == 1
    assert len(completed) == 1
    assert completed[0].termination == "tablebase_draw"


def test_pingpong_handles_concurrency_greater_than_num_games() -> None:
    torch.manual_seed(19)
    cfg = _tiny_wdl_cfg(wdl_head=True, max_moves=4)
    ev = NetEvaluator(ChessNet(cfg.net).eval(), device="cpu")
    games = play_games_batched_native_actors(
        ev, cfg, simulations=4, num_games=4, concurrency=160,
        base_seed=50, pingpong=True,
    )
    assert len(games) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("wdl_head", [True, False])
def test_cuda_async_two_lane_submit_finish_matches_sync(wdl_head: bool) -> None:
    """Two back-to-back async CUDA graph submissions must match sync evaluation."""
    torch.manual_seed(77)
    cfg = _tiny_wdl_cfg(wdl_head=wdl_head, max_moves=6)
    net = ChessNet(cfg.net).eval().to("cuda")
    ev = NetEvaluator(net, device="cuda", graph_mode="on")
    assert ev.supports_async_legal_eval

    rng = np.random.default_rng(99)
    p0 = rng.standard_normal((8, 20, 8, 8)).astype(np.float32)
    p1 = rng.standard_normal((12, 20, 8, 8)).astype(np.float32)
    # Mix empty and non-empty rows to exercise CSR edge cases.
    idx0 = np.array([0, 5, 19, 4671, 3, 7, 100, 200, 300, 400], dtype=np.int32)
    off0 = np.array([0, 2, 2, 4, 5, 6, 7, 9, 10], dtype=np.int32)
    idx1 = np.arange(24, dtype=np.int32) * 17
    off1 = np.arange(0, 25, 2, dtype=np.int32)

    if wdl_head:
        ref0 = ev.evaluate_legal_wdl(p0, idx0, off0)
        ref1 = ev.evaluate_legal_wdl(p1, idx1, off1)
    else:
        ref0 = ev.evaluate_legal(p0, idx0, off0)
        ref1 = ev.evaluate_legal(p1, idx1, off1)

    h0 = ev.submit_legal_eval(p0, idx0, off0, wdl=wdl_head)
    h1 = ev.submit_legal_eval(p1, idx1, off1, wdl=wdl_head)
    assert h0.lane == 0 and h1.lane == 1
    with pytest.raises(RuntimeError, match="at most 2 async legal evaluations"):
        ev.submit_legal_eval(p0, idx0, off0, wdl=wdl_head)

    got0 = ev.finish_legal_eval(h0)
    got1 = ev.finish_legal_eval(h1)

    np.testing.assert_allclose(got0[0], ref0[0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(got0[1], ref0[1], rtol=0, atol=1e-4)
    np.testing.assert_allclose(got1[0], ref1[0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(got1[1], ref1[1], rtol=0, atol=1e-4)

    # Out-of-order finish (finish h1 before h0, then immediately submit h2) must pick free lane.
    h0b = ev.submit_legal_eval(p0, idx0, off0, wdl=wdl_head)
    h1b = ev.submit_legal_eval(p1, idx1, off1, wdl=wdl_head)
    got1b = ev.finish_legal_eval(h1b)
    h2b = ev.submit_legal_eval(p1, idx1, off1, wdl=wdl_head)
    assert h2b.lane == h1b.lane
    got0b = ev.finish_legal_eval(h0b)
    got2b = ev.finish_legal_eval(h2b)
    np.testing.assert_allclose(got0b[0], ref0[0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(got1b[0], ref1[0], rtol=0, atol=1e-4)
    np.testing.assert_allclose(got2b[0], ref1[0], rtol=0, atol=1e-4)

    # Full ping-pong self-play on CUDA with graph capture & zero fallbacks.
    games = play_games_batched_native_actors(
        ev, cfg, simulations=6, num_games=4, concurrency=4,
        base_seed=21, pingpong=True,
    )
    assert len(games) == 4
    assert ev._cuda_executor is not None
    assert ev._cuda_executor.graph_fallback_count == 0
    assert len(ev._cuda_executor.captured_buckets) > 0
