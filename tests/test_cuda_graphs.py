"""CUDA graph batching must preserve eager inference results."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from engine.config import NetConfig
from engine.encoding import POLICY_SIZE
from engine.inference import (
    CentralInferenceBroker,
    InferenceRequest,
    InferenceSettings,
    SharedInferenceArena,
)
from engine.network import ChessNet, CudaBatchExecutor, FusedChessNet, NetEvaluator


def _net() -> ChessNet:
    torch.manual_seed(20260724)
    return ChessNet(NetConfig(blocks=1, filters=8, value_bins=51)).eval()


def _planes(n: int) -> np.ndarray:
    return np.random.default_rng(n).standard_normal((n, 20, 8, 8)).astype(np.float32)


def test_cpu_executor_runs_eagerly_without_graphs() -> None:
    executor = CudaBatchExecutor(_net(), "cpu", graph_mode="on")
    logits, values = executor.forward(_planes(3))

    assert logits.shape == (3, POLICY_SIZE)
    assert values.shape == (3,)
    assert executor.graph_fallback_count == 0
    assert not executor._cuda
    assert executor._graphs == {}


def test_custom_graph_buckets_and_broker_settings_are_wired() -> None:
    executor = CudaBatchExecutor(
        _net(), "cpu", graph_mode="on", graph_buckets=(4, 12)
    )
    assert executor._bucket_for(4) == 4
    assert executor._bucket_for(5) == 12
    assert executor._bucket_for(13) is None

    class RecordingEvaluator:
        configured = None

        def configure_cuda_graphs(self, mode, buckets) -> None:
            self.configured = (mode, buckets)

    evaluator = RecordingEvaluator()
    settings = InferenceSettings(cuda_graphs="off", graph_buckets=(4, 12))
    CentralInferenceBroker(evaluator, None, None, (), settings)
    assert evaluator.configured == ("off", (4, 12))


def test_default_buckets_cover_80_and_160() -> None:
    """Both single-worker 80-game half-waves and full 160-game waves hit exact buckets."""
    assert InferenceSettings().max_batch_size == 160
    assert 80 in InferenceSettings().graph_buckets
    assert 160 in InferenceSettings().graph_buckets
    assert CudaBatchExecutor.BUCKETS[-1] == 160
    executor = CudaBatchExecutor(_net(), "cpu", graph_mode="on")
    assert executor._bucket_for(80) == 80
    assert executor._bucket_for(81) == 128
    for n in (129, 160):
        assert executor._bucket_for(n) == 160
    assert executor._bucket_for(161) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("n", [1, 7, 8, 9, 16, 17, 64])
def test_graph_bucket_padding_matches_eager(n: int) -> None:
    planes = _planes(n)
    eager = NetEvaluator(_net(), "cuda", graph_mode="off")
    graph = NetEvaluator(_net(), "cuda", graph_mode="on")
    graph.net.load_state_dict(eager.net.state_dict())

    eager_logits, eager_values = eager.evaluate_planes(planes)
    graph_logits, graph_values = graph.evaluate_planes(planes)

    assert graph_logits.shape == (n, POLICY_SIZE)
    assert graph_values.shape == (n,)
    np.testing.assert_allclose(graph_logits, eager_logits, rtol=0, atol=1e-3)
    np.testing.assert_allclose(graph_values, eager_values, rtol=0, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_invalidated_graphs_run_after_weight_reload() -> None:
    evaluator = NetEvaluator(_net(), "cuda", graph_mode="on")
    planes = _planes(8)
    before_logits, before_values = evaluator.evaluate_planes(planes)
    assert evaluator._cuda_executor is not None

    torch.manual_seed(20260725)
    reloaded = ChessNet(NetConfig(blocks=1, filters=8, value_bins=51)).eval().to("cuda")
    evaluator.net.load_state_dict(reloaded.state_dict())
    evaluator._cuda_executor.invalidate_graphs()
    logits, values = evaluator.evaluate_planes(planes)

    eager = NetEvaluator(reloaded, "cuda", graph_mode="off")
    eager_logits, eager_values = eager.evaluate_planes(planes)
    assert logits.shape == (8, POLICY_SIZE)
    assert values.shape == (8,)
    np.testing.assert_allclose(logits, eager_logits, rtol=0, atol=1e-3)
    np.testing.assert_allclose(values, eager_values, rtol=0, atol=1e-3)
    # Reloaded weights must change outputs so this is not a vacuous shape-only check.
    assert not np.allclose(logits, before_logits, rtol=0, atol=1e-3) or not np.allclose(
        values, before_values, rtol=0, atol=1e-3
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_capture_failure_falls_back_to_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = CudaBatchExecutor(_net().to("cuda"), "cuda", graph_mode="on")

    def fail_capture(bucket: int) -> object:
        raise RuntimeError(f"forced capture failure for bucket {bucket}")

    monkeypatch.setattr(executor, "_capture_bucket", fail_capture)
    # Capture must be attempted (not skipped) so the except-path fallback runs.
    assert executor._bucket_for(3) == 8
    logits, values = executor.forward(_planes(3))

    assert logits.shape == (3, POLICY_SIZE)
    assert values.shape == (3,)
    assert executor.graph_fallback_count == 1
    assert 8 in executor._unavailable_buckets
    # Second call must take the unavailable-bucket eager path, not re-capture.
    logits2, values2 = executor.forward(_planes(3))
    assert logits2.shape == (3, POLICY_SIZE)
    assert values2.shape == (3,)
    assert executor.graph_fallback_count == 1


@pytest.mark.parametrize(
    "net_cfg",
    [
        NetConfig(blocks=2, filters=16, value_bins=11, se_channels=0, policy_head="fc", value_head="fc"),
        NetConfig(blocks=2, filters=16, value_bins=51, se_channels=4, policy_head="conv", value_head="gap"),
        NetConfig(blocks=2, filters=16, value_bins=51, se_channels=4, policy_head="conv", value_head="gap", wdl_head=True),
    ],
)
def test_fused_chessnet_matches_chessnet_and_syncs_after_updates(net_cfg: NetConfig) -> None:
    """BN-folded FusedChessNet must match eval ChessNet exactly and track weight + BN updates."""
    torch.manual_seed(101)
    src = ChessNet(net_cfg).train()
    # Populate non-trivial BatchNorm running_mean / running_var.
    for _ in range(3):
        src(torch.randn(6, 20, 8, 8) * 2.5 + 0.7)
    src.eval()

    fused = FusedChessNet.from_chessnet(src, device="cpu", dtype=torch.float32, channels_last=True)
    x = torch.randn(5, 20, 8, 8)
    with torch.no_grad():
        ref_p, ref_v_logits = src(x)
        ref_v = src.value_from_logits(ref_v_logits)
        got_p, got_v_logits = fused(x.to(memory_format=torch.channels_last))
        got_v = fused.value_from_logits(got_v_logits)
    torch.testing.assert_close(got_p, ref_p, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_v, ref_v, atol=1e-5, rtol=1e-5)

    # Mutate weights AND BN running stats, then sync_from in-place.
    src.train()
    with torch.no_grad():
        for p in src.parameters():
            p.add_(0.05)
    src(torch.randn(6, 20, 8, 8) * 0.5 - 1.2)
    src.eval()
    fused.sync_from(src)
    with torch.no_grad():
        ref_p2, ref_v_logits2 = src(x)
        ref_v2 = src.value_from_logits(ref_v_logits2)
        got_p2, got_v_logits2 = fused(x.to(memory_format=torch.channels_last))
        got_v2 = fused.value_from_logits(got_v_logits2)
    torch.testing.assert_close(got_p2, ref_p2, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got_v2, ref_v2, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(got_p2, got_p, atol=1e-3)


def test_broker_fill_skips_dead_wait_when_all_workers_pending_and_single_req_path() -> None:
    """Broker must not sleep max_wait_us once every synchronous worker has queued a request."""
    import queue
    import time

    arena = SharedInferenceArena.create([8, 8])
    try:
        req_q: queue.Queue = queue.Queue()
        resp_qs = (queue.Queue(), queue.Queue())
        ev = NetEvaluator(_net(), "cpu")
        settings = InferenceSettings(
            max_batch_size=16, max_wait_us=250_000, queue_depth=1
        )
        broker = CentralInferenceBroker(ev, arena, req_q, resp_qs, settings)

        # Both workers submit partial batches (total 6 < max_batch_size 16):
        # _fill must break immediately without waiting 250ms.
        for wid in (0, 1):
            slot = arena.worker(wid)
            slot["planes"][:3] = _planes(3)
            req_q.put(InferenceRequest(run_id=1, worker_id=wid, request_id=wid, count=3, legal=False))
        t0 = time.perf_counter()
        served = broker.service_once(timeout_s=0.01)
        dt = time.perf_counter() - t0
        assert served == 2
        assert dt < 0.10, f"broker slept despite all workers pending ({dt:.3f}s)"
        for wid in (0, 1):
            resp = resp_qs[wid].get_nowait()
            assert resp.error is None and resp.count == 3

        # Single-request legal zero-copy fast path.
        slot0 = arena.worker(0)
        slot0["planes"][:2] = _planes(2)
        slot0["legal_indices"][:4] = np.array([1, 5, 10, 42], dtype=np.int32)
        slot0["legal_offsets"][:3] = np.array([0, 2, 4], dtype=np.int32)
        req_q.put(InferenceRequest(run_id=1, worker_id=0, request_id=9, count=2, legal=True, legal_count=4))
        settings_fast = InferenceSettings(max_batch_size=16, max_wait_us=0, queue_depth=1)
        broker2 = CentralInferenceBroker(ev, arena, req_q, resp_qs, settings_fast)
        assert broker2.service_once(timeout_s=0.01) == 1
        resp0 = resp_qs[0].get_nowait()
        assert resp0.error is None and resp0.legal and resp0.count == 2
        ref_lg, ref_v = ev.evaluate_legal(
            slot0["planes"][:2],
            slot0["legal_indices"][:4],
            slot0["legal_offsets"][:3],
        )
        np.testing.assert_allclose(slot0["legal_logits"][:4], ref_lg, atol=1e-5)
        np.testing.assert_allclose(slot0["values"][:2], ref_v, atol=1e-5)
    finally:
        arena.close()
        arena.unlink()
