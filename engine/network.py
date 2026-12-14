"""Lightweight ResNet with policy and value heads (AlphaZero-style)."""

from __future__ import annotations

from dataclasses import dataclass
import time

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import NetConfig
from .encoding import NUM_INPUT_PLANES, POLICY_SIZE, board_to_planes, fill_planes_batch
from .profile import ProfileCounters


class SEBlock(nn.Module):
    """KataGo/Lc0-style Squeeze-and-Excitation (channel scale + bias)."""

    def __init__(self, filters: int, se_channels: int):
        super().__init__()
        self.fc1 = nn.Linear(filters, se_channels)
        self.fc2 = nn.Linear(se_channels, 2 * filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mean over spatial dims (8x8); fixed shape, CUDA-graph safe.
        s = x.mean(dim=(2, 3))
        s = self.fc2(F.relu(self.fc1(s)))
        scale, bias = s.chunk(2, dim=1)
        return (
            x * torch.sigmoid(scale).unsqueeze(-1).unsqueeze(-1)
            + bias.unsqueeze(-1).unsqueeze(-1)
        )


class ResidualBlock(nn.Module):
    def __init__(self, filters: int, se_channels: int = 0):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)
        self.se = SEBlock(filters, se_channels) if se_channels > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        if self.se is not None:
            x = self.se(x)
        return F.relu(x + residual)


class ChessNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        cfg = cfg or NetConfig()
        if cfg.policy_head not in ("fc", "conv"):
            raise ValueError(f"unsupported policy_head: {cfg.policy_head!r}")
        if cfg.value_head not in ("fc", "gap"):
            raise ValueError(f"unsupported value_head: {cfg.value_head!r}")
        if int(cfg.se_channels) < 0:
            raise ValueError(f"se_channels must be >= 0, got {cfg.se_channels}")

        f = cfg.filters
        self.value_bins = cfg.value_bins
        self.wdl_head = bool(cfg.wdl_head)
        self.se_channels = int(cfg.se_channels)
        self.policy_head = str(cfg.policy_head)
        self.value_head = str(cfg.value_head)

        self.stem = nn.Sequential(
            nn.Conv2d(NUM_INPUT_PLANES, f, 3, padding=1, bias=False),
            nn.BatchNorm2d(f),
            nn.ReLU(inplace=True),
        )
        self.tower = nn.Sequential(
            *[ResidualBlock(f, se_channels=self.se_channels) for _ in range(cfg.blocks)]
        )

        # Policy head: legacy FC or AlphaZero spatial 8x8x73 conv head.
        if self.policy_head == "conv":
            self.policy_conv = nn.Sequential(
                nn.Conv2d(f, f, 3, padding=1, bias=False),
                nn.BatchNorm2d(f),
                nn.ReLU(inplace=True),
                nn.Conv2d(f, POLICY_SIZE // 64, 1),
            )
            self.policy_fc = None
        else:
            self.policy_conv = nn.Sequential(
                nn.Conv2d(f, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True)
            )
            self.policy_fc = nn.Linear(32 * 8 * 8, POLICY_SIZE)

        # Value head: legacy spatial FC or spatial + global average pool.
        self.value_conv = nn.Sequential(
            nn.Conv2d(f, 8, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU(inplace=True)
        )
        value_in = 8 * 8 * 8 + (f if self.value_head == "gap" else 0)
        self.value_fc1 = nn.Linear(value_in, 128)
        self.value_fc2 = nn.Linear(128, self.value_bins)
        self.register_buffer("value_support", torch.linspace(-1.0, 1.0, self.value_bins))

        # Optional terminal WDL head [W, D, L] from the value representation.
        # Absent when disabled so state_dict keys match baseline checkpoints.
        if self.wdl_head:
            self.wdl_fc = nn.Linear(128, 3)

    def forward(
        self, x: torch.Tensor, *, include_wdl: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[
        torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """Return policy/value logits and, when requested, terminal WDL logits."""
        if include_wdl and not self.wdl_head:
            raise ValueError("include_wdl=True requires a WDL-enabled network")
        p, value_logits, wdl_logits = self._forward_core(x, compute_wdl=include_wdl)
        if wdl_logits is None:
            return p, value_logits
        return p, value_logits, wdl_logits

    def forward_train(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compatibility wrapper for callers that want all enabled heads."""
        return self.forward(x, include_wdl=self.wdl_head)

    def _forward_core(
        self, x: torch.Tensor, *, compute_wdl: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x = self.stem(x)
        x = self.tower(x)

        if self.policy_head == "conv":
            # (N, 73, 8, 8) -> (N, 8, 8, 73) -> (N, 64*73): index = from_sq*73 + plane.
            p = self.policy_conv(x).permute(0, 2, 3, 1).reshape(x.shape[0], POLICY_SIZE)
        else:
            p = self.policy_conv(x).flatten(1)
            assert self.policy_fc is not None
            p = self.policy_fc(p)  # logits

        v = self.value_conv(x).flatten(1)
        if self.value_head == "gap":
            v = torch.cat((v, x.mean(dim=(2, 3))), dim=1)
        v = F.relu(self.value_fc1(v))
        value_logits = self.value_fc2(v)

        wdl_logits: torch.Tensor | None = None
        if compute_wdl:
            wdl_logits = self.wdl_fc(v)
        return p, value_logits, wdl_logits

    def value_from_logits(self, value_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(value_logits.float(), dim=-1)
        return torch.sum(probs * self.value_support, dim=-1)

    @staticmethod
    def wdl_from_logits(wdl_logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(wdl_logits.float(), dim=-1)

    @staticmethod
    def scalar_to_wdl(values: torch.Tensor) -> torch.Tensor:
        v = values.float().clamp(-1.0, 1.0)
        w = 0.5 * (1.0 + v)
        d = torch.zeros_like(w)
        l = 1.0 - w
        return torch.stack((w, d, l), dim=-1)


def _unwrap_chessnet(net: nn.Module) -> nn.Module:
    return getattr(net, "_orig_mod", net)


def _fold_conv_bn_into(conv: nn.Conv2d, bn: nn.BatchNorm2d, dst: nn.Conv2d) -> None:
    """Fold eval-mode Conv2d + BatchNorm2d into biased Conv2d `dst` in-place (FP32 math)."""
    with torch.no_grad():
        w = conv.weight.detach().float()
        assert bn.running_mean is not None and bn.running_var is not None
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        gamma = bn.weight.detach().float() if bn.weight is not None else torch.ones_like(mean)
        beta = bn.bias.detach().float() if bn.bias is not None else torch.zeros_like(mean)
        scale = gamma * torch.rsqrt(var + bn.eps)
        fused_w = w * scale.reshape(-1, 1, 1, 1)
        conv_b = conv.bias.detach().float() if conv.bias is not None else torch.zeros_like(mean)
        fused_b = (conv_b - mean) * scale + beta
        dst.weight.copy_(fused_w.to(dtype=dst.weight.dtype, device=dst.weight.device))
        assert dst.bias is not None
        dst.bias.copy_(fused_b.to(dtype=dst.bias.dtype, device=dst.bias.device))


def _copy_module_params(src: nn.Module, dst: nn.Module) -> None:
    with torch.no_grad():
        for p_src, p_dst in zip(src.parameters(), dst.parameters()):
            p_dst.copy_(p_src.detach().to(dtype=p_dst.dtype, device=p_dst.device))


class FusedResidualBlock(nn.Module):
    """Eval-only ResidualBlock with BatchNorm folded into Conv2d biases."""

    def __init__(self, filters: int, se_channels: int = 0):
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1, bias=True)
        self.se = SEBlock(filters, se_channels) if se_channels > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(self.conv1(x), inplace=True)
        x = self.conv2(x)
        if self.se is not None:
            s = x.mean(dim=(2, 3), dtype=torch.float32).to(x.dtype)
            s = self.se.fc2(F.relu(self.se.fc1(s), inplace=True))
            scale, bias = s.chunk(2, dim=1)
            gate = torch.sigmoid(scale.float()).to(x.dtype)
            x = x * gate.unsqueeze(-1).unsqueeze(-1) + bias.unsqueeze(-1).unsqueeze(-1)
        return F.relu(x + residual, inplace=True)


class FusedChessNet(nn.Module):
    """Eval-only BN-folded mirror of ChessNet (policy + scalar value, pure FP16/NHWC safe).

    Eliminates all 23 BatchNorm2d launches and avoids torch.compile + CUDAGraph
    capture conflicts while leaving the training ChessNet, checkpoints, and AdamW
    completely untouched.
    """

    def __init__(self, src: ChessNet):
        super().__init__()
        f = int(src.stem[0].out_channels)
        self.value_bins = int(src.value_bins)
        self.wdl_head = bool(src.wdl_head)
        self.se_channels = int(src.se_channels)
        self.policy_head = str(src.policy_head)
        self.value_head = str(src.value_head)

        self.stem_conv = nn.Conv2d(NUM_INPUT_PLANES, f, 3, padding=1, bias=True)
        self.tower = nn.Sequential(
            *[FusedResidualBlock(f, se_channels=self.se_channels) for _ in range(len(src.tower))]
        )
        if self.policy_head == "conv":
            self.policy_conv1 = nn.Conv2d(f, f, 3, padding=1, bias=True)
            self.policy_conv2 = nn.Conv2d(f, POLICY_SIZE // 64, 1, bias=True)
            self.policy_fc = None
        else:
            self.policy_conv1 = nn.Conv2d(f, 32, 1, bias=True)
            self.policy_conv2 = None
            self.policy_fc = nn.Linear(32 * 8 * 8, POLICY_SIZE)

        self.value_conv = nn.Conv2d(f, 8, 1, bias=True)
        value_in = 8 * 8 * 8 + (f if self.value_head == "gap" else 0)
        self.value_fc1 = nn.Linear(value_in, 128)
        self.value_fc2 = nn.Linear(128, self.value_bins)
        self.wdl_fc = nn.Linear(128, 3) if self.wdl_head else None
        # Keep value_support strictly FP32 even when conv/linear params are FP16.
        self.register_buffer("value_support", src.value_support.detach().float().clone())

    @classmethod
    def from_chessnet(
        cls,
        src: ChessNet,
        device: torch.device | str,
        dtype: torch.dtype = torch.float16,
        channels_last: bool = True,
    ) -> FusedChessNet:
        fused = cls(src).to(device=device, dtype=dtype)
        if channels_last:
            fused = fused.to(memory_format=torch.channels_last)
        # Restore value_support to FP32 so softmax expectation stays accurate.
        fused.value_support = src.value_support.detach().to(device=device, dtype=torch.float32).clone()
        fused.eval()
        fused.sync_from(src)
        return fused

    def sync_from(self, src: ChessNet) -> None:
        """Re-fold all Conv+BN pairs and copy linear/bias weights from `src` in-place."""
        raw = _unwrap_chessnet(src)
        assert isinstance(raw, ChessNet)
        _fold_conv_bn_into(raw.stem[0], raw.stem[1], self.stem_conv)
        for src_blk, dst_blk in zip(raw.tower, self.tower):
            _fold_conv_bn_into(src_blk.conv1, src_blk.bn1, dst_blk.conv1)
            _fold_conv_bn_into(src_blk.conv2, src_blk.bn2, dst_blk.conv2)
            if src_blk.se is not None and dst_blk.se is not None:
                _copy_module_params(src_blk.se, dst_blk.se)
        _fold_conv_bn_into(raw.policy_conv[0], raw.policy_conv[1], self.policy_conv1)
        if self.policy_head == "conv":
            assert self.policy_conv2 is not None
            _copy_module_params(raw.policy_conv[3], self.policy_conv2)
        else:
            assert self.policy_fc is not None and raw.policy_fc is not None
            _copy_module_params(raw.policy_fc, self.policy_fc)
        _fold_conv_bn_into(raw.value_conv[0], raw.value_conv[1], self.value_conv)
        _copy_module_params(raw.value_fc1, self.value_fc1)
        _copy_module_params(raw.value_fc2, self.value_fc2)
        if self.wdl_fc is not None and raw.wdl_head:
            _copy_module_params(raw.wdl_fc, self.wdl_fc)
        with torch.no_grad():
            self.value_support.copy_(
                raw.value_support.detach().to(device=self.value_support.device, dtype=torch.float32)
            )

    def _forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.stem_conv(x), inplace=True)
        x = self.tower(x)
        if self.policy_head == "conv":
            assert self.policy_conv2 is not None
            p = (
                self.policy_conv2(F.relu(self.policy_conv1(x), inplace=True))
                .permute(0, 2, 3, 1)
                .reshape(x.shape[0], POLICY_SIZE)
            )
        else:
            assert self.policy_fc is not None
            p = self.policy_fc(F.relu(self.policy_conv1(x), inplace=True).flatten(1))
        v = F.relu(self.value_conv(x), inplace=True).flatten(1)
        if self.value_head == "gap":
            v = torch.cat((v, x.mean(dim=(2, 3), dtype=torch.float32).to(v.dtype)), dim=1)
        v = F.relu(self.value_fc1(v), inplace=True)
        return p, v

    def _forward_trunk_and_heads(
        self, x: torch.Tensor, *, include_wdl: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        p, v = self._forward_features(x)
        value_logits = self.value_fc2(v)
        wdl_logits = self.wdl_fc(v) if (include_wdl and self.wdl_fc is not None) else None
        return p, value_logits, wdl_logits

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p, value_logits, _ = self._forward_trunk_and_heads(x, include_wdl=False)
        return p, value_logits

    def forward_with_wdl(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return self._forward_trunk_and_heads(x, include_wdl=self.wdl_head)

    def forward_wdl_only(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Policy + WDL logits only, skipping the unused 51-bin scalar value head."""
        assert self.wdl_fc is not None
        p, v = self._forward_features(x)
        return p, self.wdl_fc(v)

    def value_from_logits(self, value_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(value_logits.float(), dim=-1)
        return torch.sum(probs * self.value_support, dim=-1)

    @staticmethod
    def wdl_from_logits(wdl_logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(wdl_logits.float(), dim=-1)


class CudaBatchExecutor:
    """Run fixed-size CUDA graph buckets without changing model semantics."""

    BUCKETS = (8, 16, 32, 64, 80, 128, 160)

    def __init__(
        self,
        net: ChessNet,
        device: str,
        graph_mode: str = "auto",
        profile: ProfileCounters | None = None,
        graph_buckets: tuple[int, ...] = BUCKETS,
    ):
        if graph_mode not in {"auto", "on", "off"}:
            raise ValueError("graph_mode must be 'auto', 'on', or 'off'")
        if not graph_buckets or any(
            bucket <= 0 or (i and bucket <= graph_buckets[i - 1])
            for i, bucket in enumerate(graph_buckets)
        ):
            raise ValueError("graph_buckets must be strictly increasing positive integers")
        self.net = net
        self._raw_net = _unwrap_chessnet(net)
        self.device = torch.device(device)
        self.graph_mode = graph_mode
        self.graph_buckets = tuple(int(bucket) for bucket in graph_buckets)
        self.profile = profile
        self._cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._graph_weight_versions: dict[int, tuple[int, ...]] = {}
        self._unavailable_buckets: set[int] = set()
        self._wdl_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._wdl_graph_weight_versions: dict[int, tuple[int, ...]] = {}
        self._wdl_unavailable_buckets: set[int] = set()
        self._fallback_count = 0
        self._lane = 0
        self._host_lanes: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # Track a small fixed sentinel subset of tensors from the source net
        # (first/last param + first/last buffer, covering BN running stats)
        # instead of scanning all 185+ parameters on every inference batch.
        params = list(self._raw_net.parameters())
        buffers = list(self._raw_net.buffers())
        sentinels: list[torch.Tensor] = []
        if params:
            sentinels.append(params[0])
            if len(params) > 1:
                sentinels.append(params[-1])
        if buffers:
            sentinels.append(buffers[0])
            if len(buffers) > 1:
                sentinels.append(buffers[-1])
        self._sentinel_tensors = tuple(sentinels)
        self._fused_net: FusedChessNet | None = None
        self._fused_versions: tuple[int, ...] | None = None
        if self._cuda:
            self._compute_stream = torch.cuda.Stream(device=self.device)
            self._h2d_done = (torch.cuda.Event(), torch.cuda.Event())
            self._compute_done = (torch.cuda.Event(), torch.cuda.Event())
            if isinstance(self._raw_net, ChessNet):
                self._fused_net = FusedChessNet.from_chessnet(
                    self._raw_net, device=self.device, dtype=torch.float16, channels_last=True
                )
                self._fused_versions = self._weight_versions()

    @property
    def graph_fallback_count(self) -> int:
        return self._fallback_count

    @property
    def bn_fused(self) -> bool:
        return self._fused_net is not None

    @property
    def captured_buckets(self) -> tuple[int, ...]:
        return tuple(sorted(set(self._graphs.keys()) | set(self._wdl_graphs.keys())))

    def invalidate_graphs(self) -> None:
        """Discard captured graphs after model weights or architecture change."""
        if self._cuda:
            self._compute_stream.synchronize()
        self._graphs.clear()
        self._graph_weight_versions.clear()
        self._unavailable_buckets.clear()
        self._wdl_graphs.clear()
        self._wdl_graph_weight_versions.clear()
        self._wdl_unavailable_buckets.clear()
        self._fused_versions = None

    def _weight_versions(self) -> tuple[int, ...]:
        return (
            int(self.net.training),
            *(t._version for t in self._sentinel_tensors),
        )

    def _sync_fused_if_needed(self, versions: tuple[int, ...] | None = None) -> tuple[int, ...]:
        if versions is None:
            versions = self._weight_versions()
        if self._fused_net is not None and self._fused_versions != versions:
            self._fused_net.sync_from(self._raw_net)
            self._fused_versions = versions
        return versions

    def _bucket_for(self, n: int) -> int | None:
        return next((bucket for bucket in self.graph_buckets if n <= bucket), None)

    def _ensure_lanes(self, bucket: int) -> None:
        if bucket in self._host_lanes:
            return
        shape = (bucket, NUM_INPUT_PLANES, 8, 8)
        self._host_lanes[bucket] = (
            torch.empty(shape, dtype=torch.float32, pin_memory=True),
            torch.empty(shape, dtype=torch.float32, pin_memory=True),
        )

    def _capture_bucket(
        self, bucket: int
    ) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]:
        static_input = torch.zeros(
            (bucket, NUM_INPUT_PLANES, 8, 8), dtype=torch.float32, device=self.device
        )
        # Ensure _compute_stream observes default-stream static_input init & weight sync.
        self._compute_stream.wait_stream(torch.cuda.current_stream(self.device))
        # Warm up allocations outside capture so the graph only contains inference.
        if self._fused_net is not None:
            with torch.cuda.stream(self._compute_stream):
                x = static_input.to(dtype=torch.float16, memory_format=torch.channels_last)
                self._fused_net(x)
            torch.cuda.current_stream(self.device).wait_stream(self._compute_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._compute_stream):
                x = static_input.to(dtype=torch.float16, memory_format=torch.channels_last)
                logits, value_logits = self._fused_net(x)
                values = self._fused_net.value_from_logits(value_logits)
            return graph, static_input, logits, values
        with torch.cuda.stream(self._compute_stream):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                x = static_input.to(memory_format=torch.channels_last)
                self.net(x)
        torch.cuda.current_stream(self.device).wait_stream(self._compute_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self._compute_stream):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                x = static_input.to(memory_format=torch.channels_last)
                logits, value_logits = self.net(x)
            values = self.net.value_from_logits(value_logits)
        return graph, static_input, logits, values

    def _eager(self, planes: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(planes).to(self.device)
        if self._fused_net is not None:
            self._sync_fused_if_needed()
            x = x.to(dtype=torch.float16, memory_format=torch.channels_last)
            logits, value_logits = self._fused_net(x)
            return logits, self._fused_net.value_from_logits(value_logits)
        if self._cuda:
            x = x.to(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, value_logits = self.net(x)
        else:
            logits, value_logits = self.net(x)
        return logits, self.net.value_from_logits(value_logits)

    @torch.inference_mode()
    def forward(self, planes: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Return dense policy logits and scalar values for pre-encoded planes."""
        n = int(planes.shape[0])
        if not self._cuda or self.graph_mode == "off":
            return self._eager(planes)
        bucket = self._bucket_for(n)
        if bucket is None or bucket in self._unavailable_buckets:
            return self._eager(planes)

        self._ensure_lanes(bucket)
        lane = self._lane
        self._lane = 1 - lane
        host = self._host_lanes[bucket][lane]
        h2d_done = self._h2d_done[lane]
        compute_done = self._compute_done[lane]
        # Ensure any previous H2D from this pinned host lane has completed.
        h2d_done.synchronize()
        host[:n].copy_(torch.from_numpy(planes))
        if n < bucket:
            host[n:].zero_()

        try:
            captured = self._graphs.get(bucket)
            versions = self._sync_fused_if_needed()
            if (
                captured is not None
                and self._graph_weight_versions.get(bucket) != versions
            ):
                self.invalidate_graphs()
                self._sync_fused_if_needed(versions)
                captured = None
            if captured is None:
                captured = self._capture_bucket(bucket)
                self._graphs[bucket] = captured
                self._graph_weight_versions[bucket] = versions
            graph, static_input, logits, values = captured
            with torch.cuda.stream(self._compute_stream):
                # Stream FIFO order guarantees static_input is only overwritten
                # after any prior graph.replay() on _compute_stream finishes.
                static_input.copy_(host, non_blocking=True)
                h2d_done.record(self._compute_stream)
                graph.replay()
                compute_done.record(self._compute_stream)
            torch.cuda.current_stream(self.device).wait_event(compute_done)
            return logits[:n], values[:n]
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            self._graphs.pop(bucket, None)
            self._unavailable_buckets.add(bucket)
            self._fallback_count += 1
            return self._eager(planes)

    def _capture_bucket_wdl(
        self, bucket: int
    ) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor]:
        static_input = torch.zeros(
            (bucket, NUM_INPUT_PLANES, 8, 8), dtype=torch.float32, device=self.device
        )
        # Ensure _compute_stream observes default-stream static_input init & weight sync.
        self._compute_stream.wait_stream(torch.cuda.current_stream(self.device))
        use_wdl_head = bool(getattr(self._raw_net, "wdl_head", False))
        if self._fused_net is not None:
            wdl_only = use_wdl_head and self._fused_net.wdl_fc is not None
            with torch.cuda.stream(self._compute_stream):
                x = static_input.to(dtype=torch.float16, memory_format=torch.channels_last)
                if wdl_only:
                    self._fused_net.forward_wdl_only(x)
                else:
                    self._fused_net.forward_with_wdl(x)
            torch.cuda.current_stream(self.device).wait_stream(self._compute_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._compute_stream):
                x = static_input.to(dtype=torch.float16, memory_format=torch.channels_last)
                if wdl_only:
                    logits, wdl_logits = self._fused_net.forward_wdl_only(x)
                    wdl = self._fused_net.wdl_from_logits(wdl_logits)
                else:
                    logits, value_logits, wdl_logits = self._fused_net.forward_with_wdl(x)
                    if use_wdl_head and wdl_logits is not None:
                        wdl = self._fused_net.wdl_from_logits(wdl_logits)
                    else:
                        wdl = ChessNet.scalar_to_wdl(
                            self._fused_net.value_from_logits(value_logits)
                        )
            return graph, static_input, logits, wdl
        with torch.cuda.stream(self._compute_stream):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                x = static_input.to(memory_format=torch.channels_last)
                self.net(x, include_wdl=use_wdl_head)
        torch.cuda.current_stream(self.device).wait_stream(self._compute_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self._compute_stream):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                x = static_input.to(memory_format=torch.channels_last)
                out = self.net(x, include_wdl=use_wdl_head)
            if use_wdl_head:
                logits, _value_logits, wdl_logits = out
                wdl = ChessNet.wdl_from_logits(wdl_logits)
            else:
                logits, value_logits = out
                wdl = ChessNet.scalar_to_wdl(self.net.value_from_logits(value_logits))
        return graph, static_input, logits, wdl

    def _eager_wdl(self, planes: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(planes).to(self.device)
        use_wdl_head = bool(getattr(self._raw_net, "wdl_head", False))
        if self._fused_net is not None:
            self._sync_fused_if_needed()
            x = x.to(dtype=torch.float16, memory_format=torch.channels_last)
            if use_wdl_head and self._fused_net.wdl_fc is not None:
                logits, wdl_logits = self._fused_net.forward_wdl_only(x)
                return logits, self._fused_net.wdl_from_logits(wdl_logits)
            logits, value_logits, wdl_logits = self._fused_net.forward_with_wdl(x)
            if use_wdl_head and wdl_logits is not None:
                return logits, self._fused_net.wdl_from_logits(wdl_logits)
            return logits, ChessNet.scalar_to_wdl(self._fused_net.value_from_logits(value_logits))
        if self._cuda:
            x = x.to(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = self.net(x, include_wdl=use_wdl_head)
        else:
            out = self.net(x, include_wdl=use_wdl_head)
        if use_wdl_head:
            logits, _value_logits, wdl_logits = out
            return logits, ChessNet.wdl_from_logits(wdl_logits)
        logits, value_logits = out
        return logits, ChessNet.scalar_to_wdl(self.net.value_from_logits(value_logits))

    @torch.inference_mode()
    def forward_wdl(self, planes: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Return dense policy logits and WDL probabilities (N, 3) for pre-encoded planes."""
        n = int(planes.shape[0])
        if not self._cuda or self.graph_mode == "off":
            return self._eager_wdl(planes)
        bucket = self._bucket_for(n)
        if bucket is None or bucket in self._wdl_unavailable_buckets:
            return self._eager_wdl(planes)

        self._ensure_lanes(bucket)
        lane = self._lane
        self._lane = 1 - lane
        host = self._host_lanes[bucket][lane]
        h2d_done = self._h2d_done[lane]
        compute_done = self._compute_done[lane]
        h2d_done.synchronize()
        host[:n].copy_(torch.from_numpy(planes))
        if n < bucket:
            host[n:].zero_()

        try:
            captured = self._wdl_graphs.get(bucket)
            versions = self._sync_fused_if_needed()
            if (
                captured is not None
                and self._wdl_graph_weight_versions.get(bucket) != versions
            ):
                self.invalidate_graphs()
                self._sync_fused_if_needed(versions)
                captured = None
            if captured is None:
                captured = self._capture_bucket_wdl(bucket)
                self._wdl_graphs[bucket] = captured
                self._wdl_graph_weight_versions[bucket] = versions
            graph, static_input, logits, wdl = captured
            with torch.cuda.stream(self._compute_stream):
                static_input.copy_(host, non_blocking=True)
                h2d_done.record(self._compute_stream)
                graph.replay()
                compute_done.record(self._compute_stream)
            torch.cuda.current_stream(self.device).wait_event(compute_done)
            return logits[:n], wdl[:n]
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            self._wdl_graphs.pop(bucket, None)
            self._wdl_unavailable_buckets.add(bucket)
            self._fallback_count += 1
            return self._eager_wdl(planes)

    @torch.inference_mode()
    def forward_async_on_stream(
        self,
        planes: np.ndarray,
        lane: int,
        *,
        wdl: bool,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Enqueue H2D + CUDA graph replay onto ``_compute_stream`` without synchronizing.

        Caller MUST immediately consume the returned ``(logits[:n], out_val[:n])`` on
        ``self._compute_stream`` before any subsequent replay can overwrite the graph's
        static output buffers. Returns ``None`` if CUDA graphs are unavailable for ``n``
        so the caller can fall back to eager execution.
        """
        if lane not in (0, 1):
            raise ValueError(f"lane must be 0 or 1, got {lane}")
        if not self._cuda or self.graph_mode == "off":
            return None
        n = int(planes.shape[0])
        bucket = self._bucket_for(n)
        unavailable = self._wdl_unavailable_buckets if wdl else self._unavailable_buckets
        if bucket is None or bucket in unavailable:
            return None

        self._ensure_lanes(bucket)
        host = self._host_lanes[bucket][lane]
        h2d_done = self._h2d_done[lane]
        h2d_done.synchronize()
        host[:n].copy_(torch.from_numpy(planes))
        if n < bucket:
            host[n:].zero_()

        graphs = self._wdl_graphs if wdl else self._graphs
        graph_versions = (
            self._wdl_graph_weight_versions if wdl else self._graph_weight_versions
        )
        try:
            captured = graphs.get(bucket)
            versions = self._weight_versions()
            fused_stale = (
                self._fused_net is not None and self._fused_versions != versions
            )
            graph_stale = (
                captured is not None and graph_versions.get(bucket) != versions
            )
            if fused_stale or graph_stale or captured is None:
                # Drain any in-flight async replay before mutating fused weights,
                # invalidating graphs, or capturing a new bucket graph.
                self._compute_stream.synchronize()
                if graph_stale:
                    self.invalidate_graphs()
                    captured = None
                versions = self._sync_fused_if_needed(versions)
                # Ensure _compute_stream observes weight copies made on the default stream.
                self._compute_stream.wait_stream(torch.cuda.current_stream(self.device))
                if captured is None:
                    captured = (
                        self._capture_bucket_wdl(bucket)
                        if wdl
                        else self._capture_bucket(bucket)
                    )
                    graphs[bucket] = captured
                    graph_versions[bucket] = versions
            graph, static_input, logits, out_val = captured
            with torch.cuda.stream(self._compute_stream):
                static_input.copy_(host, non_blocking=True)
                h2d_done.record(self._compute_stream)
                graph.replay()
            return logits[:n], out_val[:n]
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            graphs.pop(bucket, None)
            unavailable.add(bucket)
            self._fallback_count += 1
            return None


@dataclass
class _PendingLegalEval:
    """Handle for an in-flight (or eagerly completed) legal-move evaluation."""

    n: int
    n_legal: int
    wdl: bool
    lane: int | None = None
    sync_result: tuple[np.ndarray, np.ndarray] | None = None
    started: float = 0.0
    consumed: bool = False


class NetEvaluator:
    """Wraps a ChessNet for single-position inference used by MCTS."""

    def __init__(
        self,
        net: ChessNet,
        device: str = "cpu",
        profile: ProfileCounters | None = None,
        graph_mode: str = "auto",
        graph_buckets: tuple[int, ...] = CudaBatchExecutor.BUCKETS,
    ):
        self.net = net.to(device).eval()
        self.device = device
        self.profile = profile
        self.graph_mode = graph_mode
        self.graph_buckets = tuple(graph_buckets)
        self._use_cuda_autocast = str(device).startswith("cuda")
        if self._use_cuda_autocast and not hasattr(self.net, "_orig_mod"):
            self.net.to(memory_format=torch.channels_last)
        self._batch_cap = 0
        self._planes_buf: np.ndarray | None = None
        self._host_input: torch.Tensor | None = None
        self._gather_host: torch.Tensor | None = None
        self._gather_dev: torch.Tensor | None = None
        self._profile_cuda_events: tuple[torch.cuda.Event, ...] | None = None
        self._cuda_executor: CudaBatchExecutor | None = None
        # Per-lane buffers for 2-batch CPU/GPU ping-pong async legal evaluation.
        self._async_gather_host: list[torch.Tensor | None] = [None, None]
        self._async_gather_dev: list[torch.Tensor | None] = [None, None]
        self._async_out_dev: list[torch.Tensor | None] = [None, None]
        self._async_out_host: list[torch.Tensor | None] = [None, None]
        self._async_d2h_done: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self._async_lane_in_flight: list[bool] = [False, False]
        self._async_next_lane: int = 0

    @property
    def has_wdl(self) -> bool:
        return bool(getattr(_unwrap_chessnet(self.net), "wdl_head", False))

    @property
    def supports_linear_legal_indices(self) -> bool:
        return True

    @property
    def supports_async_legal_eval(self) -> bool:
        return bool(
            self._use_cuda_autocast
            and self.graph_mode != "off"
            and torch.cuda.is_available()
        )

    def invalidate_graphs(self) -> None:
        """Discard any captured CUDA graphs (e.g. right after training updates)."""
        if self._cuda_executor is not None:
            self._cuda_executor.invalidate_graphs()

    def inference_backend_summary(self) -> str:
        """One-line summary of CUDA graph / BN-fusion state for runtime telemetry."""
        ex = self._cuda_executor
        if ex is None:
            return f"device={self.device} graph_mode={self.graph_mode} executor=eager"
        buckets = ",".join(str(b) for b in ex.captured_buckets) or "none"
        return (
            f"device={self.device} graph_mode={self.graph_mode} "
            f"bn_fused={int(ex.bn_fused)} buckets=[{buckets}] "
            f"fallbacks={ex.graph_fallback_count}"
        )

    def configure_cuda_graphs(
        self, graph_mode: str, graph_buckets: tuple[int, ...]
    ) -> None:
        """Apply central-inference graph settings, invalidating stale captures."""
        buckets = tuple(graph_buckets)
        if self.graph_mode == graph_mode and self.graph_buckets == buckets:
            return
        if graph_mode not in {"auto", "on", "off"}:
            raise ValueError("graph_mode must be 'auto', 'on', or 'off'")
        if not buckets or any(
            bucket <= 0 or (i and bucket <= buckets[i - 1])
            for i, bucket in enumerate(buckets)
        ):
            raise ValueError("graph_buckets must be strictly increasing positive integers")
        self.graph_mode = graph_mode
        self.graph_buckets = buckets
        if self._cuda_executor is not None:
            self._cuda_executor.invalidate_graphs()
        self._cuda_executor = None
        self._async_lane_in_flight = [False, False]

    def _ensure_batch_buffers(self, batch_size: int) -> None:
        if batch_size <= self._batch_cap and self._planes_buf is not None:
            return
        new_cap = max(batch_size, self._batch_cap, 128)
        self._batch_cap = new_cap
        self._planes_buf = np.zeros(
            (new_cap, NUM_INPUT_PLANES, 8, 8), dtype=np.float32,
        )
        if self._use_cuda_autocast:
            self._host_input = torch.empty(
                (new_cap, NUM_INPUT_PLANES, 8, 8),
                dtype=torch.float32,
                pin_memory=True,
            )
        else:
            self._host_input = None

    @torch.inference_mode()
    def evaluate(self, board: chess.Board) -> tuple[np.ndarray, float]:
        """Return (policy_logits over POLICY_SIZE, value in [-1, 1])."""
        x = torch.from_numpy(board_to_planes(board)).unsqueeze(0).to(self.device)
        if self._use_cuda_autocast:
            x = x.to(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, value_logits = self.net(x)
        else:
            logits, value_logits = self.net(x)
        value = self.net.value_from_logits(value_logits)
        return logits[0].float().cpu().numpy(), float(value[0].float().cpu())

    @torch.inference_mode()
    def evaluate_batch(self, boards: list[chess.Board]) -> tuple[np.ndarray, np.ndarray]:
        n = len(boards)
        if n == 0:
            return np.zeros((0, POLICY_SIZE), dtype=np.float32), np.zeros(0, dtype=np.float32)
        self._ensure_batch_buffers(n)
        assert self._planes_buf is not None
        fill_planes_batch(boards, self._planes_buf[:n])
        if self._host_input is not None:
            self._host_input[:n].copy_(torch.from_numpy(self._planes_buf[:n]))
            x = self._host_input[:n].to(self.device, non_blocking=True)
        else:
            x = torch.from_numpy(self._planes_buf[:n]).to(self.device)
        if self._use_cuda_autocast:
            x = x.to(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, value_logits = self.net(x)
        else:
            logits, value_logits = self.net(x)
        value = self.net.value_from_logits(value_logits)
        return logits.float().cpu().numpy(), value.float().cpu().numpy()

    def _validate_planes(self, planes: np.ndarray) -> tuple[np.ndarray, int]:
        if planes.ndim != 4 or planes.shape[1:] != (NUM_INPUT_PLANES, 8, 8):
            raise ValueError(
                f"planes must have shape (N, {NUM_INPUT_PLANES}, 8, 8), got {planes.shape}"
            )
        n = int(planes.shape[0])
        if planes.dtype != np.float32:
            planes = np.asarray(planes, dtype=np.float32)
        return np.ascontiguousarray(planes), n

    @torch.inference_mode()
    def _forward_policy_value(
        self, contiguous: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Run the net; return ``(logits, values, used_eager_cuda_events)``.

        Tensors remain on the inference device so callers can gather before D2H.
        """
        n = int(contiguous.shape[0])
        profile = self.profile
        if profile is not None:
            profile.add_count("network.calls")
            profile.add_count("network.positions", n)
            profile.add_bytes("network.input", contiguous.nbytes)

        cuda_events = (
            profile is not None
            and self._use_cuda_autocast
            and self.graph_mode == "off"
        )
        h2d_start = h2d_end = forward_start = forward_end = None
        if cuda_events:
            if self._profile_cuda_events is None:
                self._profile_cuda_events = tuple(
                    torch.cuda.Event(enable_timing=True) for _ in range(4)
                )
            h2d_start, h2d_end, forward_start, forward_end = self._profile_cuda_events
        forward_started = time.perf_counter() if profile is not None else 0.0
        if self._use_cuda_autocast and self.graph_mode != "off":
            if self._cuda_executor is None:
                self._cuda_executor = CudaBatchExecutor(
                    self.net,
                    self.device,
                    graph_mode=self.graph_mode,
                    profile=profile,
                    graph_buckets=self.graph_buckets,
                )
            logits, value = self._cuda_executor.forward(contiguous)
        elif self._use_cuda_autocast:
            if cuda_events:
                h2d_start.record()
            x = torch.from_numpy(contiguous).to(self.device).to(memory_format=torch.channels_last)
            if cuda_events:
                h2d_end.record()
                forward_start.record()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, value_logits = self.net(x)
            value = self.net.value_from_logits(value_logits)
            if cuda_events:
                forward_end.record()
        else:
            x = torch.from_numpy(contiguous).to(self.device)
            logits, value_logits = self.net(x)
            value = self.net.value_from_logits(value_logits)
        if profile is not None:
            profile.add_seconds("network.forward_host", time.perf_counter() - forward_started)
        if cuda_events:
            profile.add_seconds("network.h2d_cuda", h2d_start.elapsed_time(h2d_end) / 1000.0)
            profile.add_seconds(
                "network.forward_cuda", forward_start.elapsed_time(forward_end) / 1000.0
            )
        return logits, value, cuda_events

    @torch.inference_mode()
    def evaluate_planes(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate pre-encoded planes.

        Args:
            planes: float32 array of shape ``(N, 20, 8, 8)``.

        Returns:
            ``(logits, values)`` where ``logits`` is ``(N, 4672)`` and
            ``values`` is ``(N,)`` in ``[-1, 1]``.
        """
        contiguous, n = self._validate_planes(planes)
        if n == 0:
            return np.zeros((0, POLICY_SIZE), dtype=np.float32), np.zeros(0, dtype=np.float32)
        profile = self.profile
        assembly_started = time.perf_counter() if profile is not None else 0.0
        if profile is not None:
            profile.add_seconds("network.input_staging", time.perf_counter() - assembly_started)

        logits, value, _cuda_events = self._forward_policy_value(contiguous)

        policy_started = time.perf_counter() if profile is not None else 0.0
        policy = logits.float().cpu().numpy()
        if profile is not None:
            profile.add_seconds(
                "network.policy_d2h_and_sync_host",
                time.perf_counter() - policy_started,
            )
            profile.add_bytes("network.policy_d2h", policy.nbytes)
        value_started = time.perf_counter() if profile is not None else 0.0
        values = value.float().cpu().numpy()
        if profile is not None:
            profile.add_seconds("network.value_d2h_host", time.perf_counter() - value_started)
            profile.add_bytes("network.value_d2h", values.nbytes)
        return policy, values

    @staticmethod
    def _prepare_legal_indices(
        n: int,
        legal_indices: np.ndarray,
        legal_offsets: np.ndarray,
        *,
        linear_indices: bool = False,
    ) -> np.ndarray:
        """Validate CSR legal indices and return contiguous int64 linear indices."""
        indices = np.asarray(legal_indices)
        offsets = np.asarray(legal_offsets)
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("legal_indices must be an integer array")
        if not np.issubdtype(offsets.dtype, np.integer):
            raise ValueError("legal_offsets must be an integer array")
        if offsets.shape != (n + 1,):
            raise ValueError(f"legal_offsets must have shape ({n + 1},), got {offsets.shape}")
        if int(offsets[0]) != 0 or int(offsets[-1]) != len(indices):
            raise ValueError("legal_offsets must span legal_indices")
        if np.any(offsets[1:] < offsets[:-1]):
            raise ValueError("legal_offsets must be nondecreasing")
        if linear_indices:
            limit = n * POLICY_SIZE
            if len(indices) and (np.any(indices < 0) or np.any(indices >= limit)):
                raise ValueError("legal_indices contain an out-of-range linear policy index")
            return np.ascontiguousarray(indices, dtype=np.int64)
        if len(indices) and (np.any(indices < 0) or np.any(indices >= POLICY_SIZE)):
            raise ValueError("legal_indices contain an out-of-range policy index")
        if n == 0 or len(indices) == 0:
            return np.empty(0, dtype=np.int64)
        counts = np.diff(offsets.astype(np.int64, copy=False))
        row_ids = np.repeat(np.arange(n, dtype=np.int64), counts)
        return np.ascontiguousarray(
            row_ids * POLICY_SIZE + indices.astype(np.int64, copy=False), dtype=np.int64
        )

    @torch.inference_mode()
    def _gather_legal_sync(
        self,
        logits: torch.Tensor,
        out_val: torch.Tensor,
        linear_idx: np.ndarray,
        n: int,
        *,
        wdl: bool,
        started: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        profile = self.profile
        device = logits.device
        n_legal = len(linear_idx)
        if logits.is_cuda and n_legal > 0:
            if self._gather_host is None or self._gather_host.numel() < n_legal:
                cap = max(n_legal, 4096 if self._gather_host is None else self._gather_host.numel() * 2)
                self._gather_host = torch.empty(cap, dtype=torch.int64, pin_memory=True)
                self._gather_dev = torch.empty(cap, dtype=torch.int64, device=device)
            host_view = self._gather_host[:n_legal]
            host_view.copy_(torch.from_numpy(linear_idx))
            assert self._gather_dev is not None
            gather_t = self._gather_dev[:n_legal]
            gather_t.copy_(host_view, non_blocking=True)
        else:
            gather_t = torch.from_numpy(linear_idx).to(device)
        gathered_t = torch.take(logits, gather_t).float()
        if self._use_cuda_autocast:
            # Single D2H transfer + sync for both legal logits and values/WDL.
            packed = torch.cat((gathered_t, out_val.reshape(-1).float())).cpu().numpy()
            gathered = packed[:n_legal]
            val_np = packed[n_legal:].reshape(n, 3) if wdl else packed[n_legal:]
        else:
            gathered = gathered_t.cpu().numpy()
            val_np = out_val.float().cpu().numpy()
        if profile is not None:
            profile.add_seconds("network.legal_gather", time.perf_counter() - started)
            profile.add_count("network.legal_gather_calls")
            profile.add_bytes("network.legal_gather", gathered.nbytes)
            profile.add_bytes("network.value_d2h", val_np.nbytes)
        return gathered, val_np

    @torch.inference_mode()
    def evaluate_legal(
        self,
        planes: np.ndarray,
        legal_indices: np.ndarray,
        legal_offsets: np.ndarray,
        *,
        linear_indices: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate planes and return policy logits packed in CSR legal-move order.

        Gathers legal logits on-device before D2H so the full ``(N, 4672)`` policy
        is not transferred when only legal moves are needed.
        """
        contiguous, n = self._validate_planes(planes)
        linear_idx = self._prepare_legal_indices(
            n, legal_indices, legal_offsets, linear_indices=linear_indices
        )
        if n == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

        profile = self.profile
        assembly_started = time.perf_counter() if profile is not None else 0.0
        if profile is not None:
            profile.add_seconds("network.input_staging", time.perf_counter() - assembly_started)

        logits, value, _cuda_events = self._forward_policy_value(contiguous)
        started = time.perf_counter() if profile is not None else 0.0
        return self._gather_legal_sync(logits, value, linear_idx, n, wdl=False, started=started)

    @torch.inference_mode()
    def _forward_policy_wdl(
        self, contiguous: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Run the net; return ``(logits, wdl_probs[N,3], used_eager_cuda_events)``."""
        n = int(contiguous.shape[0])
        profile = self.profile
        if profile is not None:
            profile.add_count("network.calls")
            profile.add_count("network.positions", n)
            profile.add_bytes("network.input", contiguous.nbytes)

        use_wdl_head = self.has_wdl
        cuda_events = (
            profile is not None
            and self._use_cuda_autocast
            and self.graph_mode == "off"
        )
        h2d_start = h2d_end = forward_start = forward_end = None
        if cuda_events:
            if self._profile_cuda_events is None:
                self._profile_cuda_events = tuple(
                    torch.cuda.Event(enable_timing=True) for _ in range(4)
                )
            h2d_start, h2d_end, forward_start, forward_end = self._profile_cuda_events
        forward_started = time.perf_counter() if profile is not None else 0.0
        if self._use_cuda_autocast and self.graph_mode != "off":
            if self._cuda_executor is None:
                self._cuda_executor = CudaBatchExecutor(
                    self.net,
                    self.device,
                    graph_mode=self.graph_mode,
                    profile=profile,
                    graph_buckets=self.graph_buckets,
                )
            logits, wdl = self._cuda_executor.forward_wdl(contiguous)
        elif self._use_cuda_autocast:
            if cuda_events:
                h2d_start.record()
            x = torch.from_numpy(contiguous).to(self.device).to(memory_format=torch.channels_last)
            if cuda_events:
                h2d_end.record()
                forward_start.record()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = self.net(x, include_wdl=use_wdl_head)
            if use_wdl_head:
                logits, _value_logits, wdl_logits = out
                wdl = ChessNet.wdl_from_logits(wdl_logits)
            else:
                logits, value_logits = out
                wdl = ChessNet.scalar_to_wdl(self.net.value_from_logits(value_logits))
            if cuda_events:
                forward_end.record()
        else:
            x = torch.from_numpy(contiguous).to(self.device)
            out = self.net(x, include_wdl=use_wdl_head)
            if use_wdl_head:
                logits, _value_logits, wdl_logits = out
                wdl = ChessNet.wdl_from_logits(wdl_logits)
            else:
                logits, value_logits = out
                wdl = ChessNet.scalar_to_wdl(self.net.value_from_logits(value_logits))
        if profile is not None:
            profile.add_seconds("network.forward_host", time.perf_counter() - forward_started)
        if cuda_events:
            profile.add_seconds("network.h2d_cuda", h2d_start.elapsed_time(h2d_end) / 1000.0)
            profile.add_seconds(
                "network.forward_cuda", forward_start.elapsed_time(forward_end) / 1000.0
            )
        return logits, wdl, cuda_events

    @torch.inference_mode()
    def evaluate_wdl(self, board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
        """Return (policy_logits over POLICY_SIZE, wdl_probs shape (3,))."""
        planes = board_to_planes(board)[None, ...]
        logits, wdl = self.evaluate_planes_wdl(planes)
        return logits[0], wdl[0]

    @torch.inference_mode()
    def evaluate_planes_wdl(self, planes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate pre-encoded planes; return ``(logits (N, 4672), wdl (N, 3))``."""
        contiguous, n = self._validate_planes(planes)
        if n == 0:
            return (
                np.zeros((0, POLICY_SIZE), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
            )
        profile = self.profile
        assembly_started = time.perf_counter() if profile is not None else 0.0
        if profile is not None:
            profile.add_seconds("network.input_staging", time.perf_counter() - assembly_started)

        logits, wdl, _cuda_events = self._forward_policy_wdl(contiguous)

        policy_started = time.perf_counter() if profile is not None else 0.0
        policy = logits.float().cpu().numpy()
        if profile is not None:
            profile.add_seconds(
                "network.policy_d2h_and_sync_host",
                time.perf_counter() - policy_started,
            )
            profile.add_bytes("network.policy_d2h", policy.nbytes)
        value_started = time.perf_counter() if profile is not None else 0.0
        wdl_np = wdl.float().cpu().numpy()
        if profile is not None:
            profile.add_seconds("network.value_d2h_host", time.perf_counter() - value_started)
            profile.add_bytes("network.value_d2h", wdl_np.nbytes)
        return policy, wdl_np

    @torch.inference_mode()
    def evaluate_legal_wdl(
        self,
        planes: np.ndarray,
        legal_indices: np.ndarray,
        legal_offsets: np.ndarray,
        *,
        linear_indices: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate planes and return ``(legal_logits (L,), wdl (N, 3))``."""
        contiguous, n = self._validate_planes(planes)
        linear_idx = self._prepare_legal_indices(
            n, legal_indices, legal_offsets, linear_indices=linear_indices
        )
        if n == 0:
            return np.empty(0, dtype=np.float32), np.empty((0, 3), dtype=np.float32)

        profile = self.profile
        assembly_started = time.perf_counter() if profile is not None else 0.0
        if profile is not None:
            profile.add_seconds("network.input_staging", time.perf_counter() - assembly_started)

        logits, wdl, _cuda_events = self._forward_policy_wdl(contiguous)
        started = time.perf_counter() if profile is not None else 0.0
        return self._gather_legal_sync(logits, wdl, linear_idx, n, wdl=True, started=started)

    @torch.inference_mode()
    def submit_legal_eval(
        self,
        planes: np.ndarray,
        legal_indices: np.ndarray,
        legal_offsets: np.ndarray,
        *,
        wdl: bool,
        linear_indices: bool = False,
    ) -> _PendingLegalEval:
        """Enqueue legal-move evaluation asynchronously on CUDA, or fall back synchronously.

        Pair every call with :meth:`finish_legal_eval`. At most 2 evaluations may be
        in flight concurrently (ping-pong lanes 0 and 1).
        """
        contiguous, n = self._validate_planes(planes)
        linear_idx = self._prepare_legal_indices(
            n, legal_indices, legal_offsets, linear_indices=linear_indices
        )
        n_legal = len(linear_idx)
        if n == 0:
            empty_val = (
                np.empty((0, 3), dtype=np.float32)
                if wdl
                else np.empty(0, dtype=np.float32)
            )
            return _PendingLegalEval(
                n=0,
                n_legal=0,
                wdl=wdl,
                lane=None,
                sync_result=(np.empty(0, dtype=np.float32), empty_val),
            )

        profile = self.profile
        started = time.perf_counter() if profile is not None else 0.0
        if self.supports_async_legal_eval:
            if self._cuda_executor is None:
                self._cuda_executor = CudaBatchExecutor(
                    self.net,
                    self.device,
                    graph_mode=self.graph_mode,
                    profile=profile,
                    graph_buckets=self.graph_buckets,
                )
            lane = self._async_next_lane
            if self._async_lane_in_flight[lane]:
                lane = 1 - lane
                if self._async_lane_in_flight[lane]:
                    raise RuntimeError(
                        "at most 2 async legal evaluations may be in flight simultaneously"
                    )
            res = self._cuda_executor.forward_async_on_stream(
                contiguous, lane, wdl=wdl
            )
            if res is not None:
                logits, out_val = res
                if profile is not None:
                    profile.add_count("network.calls")
                    profile.add_count("network.positions", n)
                    profile.add_bytes("network.input", contiguous.nbytes)
                if self._async_d2h_done is None:
                    self._async_d2h_done = (torch.cuda.Event(), torch.cuda.Event())
                device = logits.device
                stream = self._cuda_executor._compute_stream
                if n_legal > 0:
                    cur_gh = self._async_gather_host[lane]
                    if cur_gh is None or cur_gh.numel() < n_legal:
                        cap = max(n_legal, 4096 if cur_gh is None else cur_gh.numel() * 2)
                        self._async_gather_host[lane] = torch.empty(
                            cap, dtype=torch.int64, pin_memory=True
                        )
                        with torch.cuda.stream(stream):
                            self._async_gather_dev[lane] = torch.empty(
                                cap, dtype=torch.int64, device=device
                            )
                    gh_view = self._async_gather_host[lane][:n_legal]
                    gh_view.copy_(torch.from_numpy(linear_idx))
                total_floats = n_legal + (3 * n if wdl else n)
                cur_od = self._async_out_dev[lane]
                if cur_od is None or cur_od.numel() < total_floats:
                    cap = max(total_floats, 4096 if cur_od is None else cur_od.numel() * 2)
                    with torch.cuda.stream(stream):
                        self._async_out_dev[lane] = torch.empty(
                            cap, dtype=torch.float32, device=device
                        )
                    self._async_out_host[lane] = torch.empty(
                        cap, dtype=torch.float32, pin_memory=True
                    )
                out_dev = self._async_out_dev[lane][:total_floats]
                out_host = self._async_out_host[lane][:total_floats]
                with torch.cuda.stream(stream):
                    if n_legal > 0:
                        gd_view = self._async_gather_dev[lane][:n_legal]
                        gd_view.copy_(self._async_gather_host[lane][:n_legal], non_blocking=True)
                        out_dev[:n_legal].copy_(torch.take(logits, gd_view))
                    out_dev[n_legal:].copy_(out_val.reshape(-1))
                    out_host.copy_(out_dev, non_blocking=True)
                    self._async_d2h_done[lane].record(stream)
                self._async_lane_in_flight[lane] = True
                self._async_next_lane = 1 - lane
                return _PendingLegalEval(
                    n=n, n_legal=n_legal, wdl=wdl, lane=lane, started=started
                )

        # Fallback: CPU, eager CUDA (graph_mode='off'), or n > max_bucket.
        if wdl:
            logits, out_val, _ = self._forward_policy_wdl(contiguous)
        else:
            logits, out_val, _ = self._forward_policy_value(contiguous)
        result = self._gather_legal_sync(
            logits, out_val, linear_idx, n, wdl=wdl, started=started
        )
        return _PendingLegalEval(
            n=n, n_legal=n_legal, wdl=wdl, lane=None, sync_result=result
        )

    @torch.inference_mode()
    def finish_legal_eval(
        self, pending: _PendingLegalEval
    ) -> tuple[np.ndarray, np.ndarray]:
        """Wait for a submitted legal-move evaluation and return copied NumPy results."""
        if pending.consumed:
            raise RuntimeError("PendingLegalEval has already been finished")
        pending.consumed = True
        if pending.sync_result is not None:
            return pending.sync_result

        lane = pending.lane
        assert lane is not None and self._async_d2h_done is not None
        try:
            self._async_d2h_done[lane].synchronize()
            total_floats = pending.n_legal + (3 * pending.n if pending.wdl else pending.n)
            out_host = self._async_out_host[lane]
            assert out_host is not None
            packed = out_host[:total_floats].numpy()
            gathered = packed[: pending.n_legal].copy()
            val_np = (
                packed[pending.n_legal :].reshape(pending.n, 3).copy()
                if pending.wdl
                else packed[pending.n_legal :].copy()
            )
        finally:
            self._async_lane_in_flight[lane] = False

        profile = self.profile
        if profile is not None:
            profile.add_seconds("network.legal_gather", time.perf_counter() - pending.started)
            profile.add_count("network.legal_gather_calls")
            profile.add_bytes("network.legal_gather", gathered.nbytes)
            profile.add_bytes("network.value_d2h", val_np.nbytes)
        return gathered, val_np
