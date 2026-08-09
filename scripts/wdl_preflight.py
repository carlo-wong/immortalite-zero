"""Disposable WDL-head throughput and one-iteration preflight.

This script never trains in the source checkpoint directory. It benchmarks the
baseline and WDL arms first, then copies the minimum replay set needed by the
resume guard into an isolated directory before running iteration 661.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from engine.config import NetConfig
from engine.encoding import ENCODING_VERSION, NUM_INPUT_PLANES, POLICY_SIZE
from engine.network import ChessNet
from engine.selfplay import Sample, WDL_DRAW, WDL_LOSS, WDL_WIN
from engine.train import train_step


SOURCE_ITERATION = 660
DISPOSABLE_ITERATION = 661
REPLAY_SIZE = 200_000
WARM_FILL_RATIO = 0.85
WDL_COEF = 0.25
BATCH_SIZE = 128
TRAIN_STEPS = 800
RESULT_FILENAME = "wdl_preflight_result.json"


@dataclass(frozen=True)
class ShardCopy:
    """One compatible replay shard selected for isolated staging."""

    source: Path
    iteration: int
    samples: int


@dataclass(frozen=True)
class Thresholds:
    """Benchmark and disposable-iteration acceptance thresholds."""

    min_relative_throughput: float = 0.90
    min_steps_per_second: float = 38.3
    max_projected_seconds: float = 21.0


def validate_isolated_paths(source_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Resolve and require disjoint source and output directory trees."""

    source = source_dir.expanduser().resolve()
    output = output_dir.expanduser().resolve()
    source_key = Path(os.path.normcase(str(source)))
    output_key = Path(os.path.normcase(str(output)))
    if source_key == output_key:
        raise ValueError("isolated output directory resolves to source checkpoint directory")
    if output_key.is_relative_to(source_key):
        raise ValueError("isolated output directory must not be nested in source")
    if source_key.is_relative_to(output_key):
        raise ValueError("source checkpoint directory must not be nested in isolated output")
    return source, output


def _shard_iteration(path: Path) -> int | None:
    name = path.name
    prefix = "samples_iter_"
    suffix = ".npz"
    if not (name.startswith(prefix) and name.endswith(suffix)):
        return None
    raw = name[len(prefix) : -len(suffix)]
    return int(raw) if raw.isdigit() else None


def _compatible_shard_samples(path: Path, *, value_target: str) -> int:
    """Return compatible sample count, or zero for a shard train.py would skip."""

    try:
        with np.load(path, allow_pickle=False) as data:
            if "encoding_version" not in data:
                return 0
            version = int(np.asarray(data["encoding_version"]).reshape(-1)[0])
            if version != ENCODING_VERSION:
                return 0
            if "value_target" in data:
                stamped_target = str(np.asarray(data["value_target"]).reshape(-1)[0])
                if stamped_target != value_target:
                    return 0
            if "wdl" in data:
                if "wdl_schema" not in data:
                    return 0
                schema = str(np.asarray(data["wdl_schema"]).reshape(-1)[0])
                if schema != "stm_wdl_v1":
                    return 0
            required_choices = (
                ("planes",),
                ("policies", "policy"),
                ("players", "player"),
                ("values", "value"),
            )
            selected_keys: list[str] = []
            for choices in required_choices:
                key = next((candidate for candidate in choices if candidate in data), None)
                if key is None:
                    return 0
                selected_keys.append(key)
            counts = [int(np.asarray(data[key]).shape[0]) for key in selected_keys]
            if not counts or len(set(counts)) != 1:
                return 0
            return counts[0]
    except (OSError, ValueError, EOFError, KeyError):
        return 0


def plan_shard_copies(
    source_dir: Path,
    *,
    max_iteration: int = SOURCE_ITERATION,
    required_samples: int = math.ceil(REPLAY_SIZE * WARM_FILL_RATIO),
    value_target: str = "root_q",
) -> list[ShardCopy]:
    """Select newest compatible shards deterministically until the guard is met."""

    candidates: list[tuple[int, Path]] = []
    for path in source_dir.glob("samples_iter_*.npz"):
        iteration = _shard_iteration(path)
        if iteration is not None and iteration <= max_iteration:
            candidates.append((iteration, path))
    candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)

    selected: list[ShardCopy] = []
    total = 0
    for iteration, path in candidates:
        samples = _compatible_shard_samples(path, value_target=value_target)
        if samples <= 0:
            continue
        selected.append(ShardCopy(path.resolve(), iteration, samples))
        total += samples
        if total >= required_samples:
            break
    if total < required_samples:
        raise RuntimeError(
            f"compatible replay shards at/before {max_iteration} provide "
            f"{total}/{required_samples} samples required by the warm-buffer guard"
        )
    return sorted(selected, key=lambda shard: (shard.iteration, shard.source.name))


def copy_shard_plan(plan: Sequence[ShardCopy], output_dir: Path) -> None:
    """Copy an explicit replay plan without deleting or modifying source data."""

    for shard in plan:
        destination = output_dir / shard.source.name
        if os.path.lexists(destination):
            raise FileExistsError(f"refusing to overwrite staged shard: {destination}")
        shutil.copy2(shard.source, destination)


def require_empty_output_directory(output_dir: Path) -> None:
    """Require a nonexistent or real, readable, completely empty directory."""

    path = output_dir.expanduser().absolute()
    if path.is_symlink():
        raise ValueError("isolated output directory must not be a symlink")
    if os.path.lexists(path):
        if not path.is_dir():
            raise ValueError("isolated output path must be a directory")
        try:
            first_entry = next(path.iterdir(), None)
        except OSError as exc:
            raise ValueError(f"cannot inspect isolated output directory: {exc}") from exc
        if first_entry is not None:
            raise RuntimeError(
                "isolated output directory must be completely empty before execution"
            )


def benchmark_verdict(
    baseline_steps_per_second: float,
    wdl_steps_per_second: float,
    thresholds: Thresholds,
    *,
    train_steps: int = TRAIN_STEPS,
) -> dict[str, Any]:
    """Evaluate benchmark boundaries; equality passes."""

    relative = (
        wdl_steps_per_second / baseline_steps_per_second
        if baseline_steps_per_second > 0.0
        else float("nan")
    )
    projected = (
        train_steps / wdl_steps_per_second
        if wdl_steps_per_second > 0.0
        else float("inf")
    )
    reasons: list[str] = []
    if not math.isfinite(relative) or relative < thresholds.min_relative_throughput:
        reasons.append(
            f"WDL relative throughput {relative:.4f} is below "
            f"{thresholds.min_relative_throughput:.4f}"
        )
    if (
        not math.isfinite(wdl_steps_per_second)
        or wdl_steps_per_second < thresholds.min_steps_per_second
    ):
        reasons.append(
            f"WDL throughput {wdl_steps_per_second:.4f} steps/s is below "
            f"{thresholds.min_steps_per_second:.4f}"
        )
    if not math.isfinite(projected) or projected > thresholds.max_projected_seconds:
        reasons.append(
            f"projected {train_steps}-step time {projected:.4f}s exceeds "
            f"{thresholds.max_projected_seconds:.4f}s"
        )
    return {
        "verdict": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "baseline_steps_per_second": baseline_steps_per_second,
        "wdl_steps_per_second": wdl_steps_per_second,
        "relative_throughput": relative,
        "projected_800_step_seconds": projected,
        "thresholds": asdict(thresholds),
    }


def _load_source_checkpoint(path: Path) -> tuple[dict[str, Any], NetConfig]:
    state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict) or "model" not in state or "net" not in state:
        raise ValueError("source checkpoint must contain model and net stamps")
    if int(state.get("iteration", -1)) != SOURCE_ITERATION:
        raise ValueError(f"source checkpoint must be stamped iteration {SOURCE_ITERATION}")
    if int(state.get("encoding_version", -1)) != ENCODING_VERSION:
        raise ValueError("source checkpoint encoding stamp is incompatible")
    if str(state.get("value_target", "")) != "root_q":
        raise ValueError("source checkpoint must be stamped value_target=root_q")
    cfg = NetConfig(**state["net"])
    if (cfg.blocks, cfg.filters, cfg.value_bins) != (8, 96, 51):
        raise ValueError(
            "source checkpoint architecture must be production-sized 8x96, 51 value bins"
        )
    if cfg.wdl_head:
        raise ValueError("source checkpoint 660 must be a WDL-off baseline")
    return state, cfg


def _synthetic_batch(size: int = BATCH_SIZE) -> list[Sample]:
    rng = np.random.default_rng(20260808)
    planes = rng.standard_normal((size, NUM_INPUT_PLANES, 8, 8), dtype=np.float32)
    policy_indices = rng.integers(0, POLICY_SIZE, size=size)
    values = rng.uniform(-1.0, 1.0, size=size)
    labels = (WDL_WIN, WDL_DRAW, WDL_LOSS)
    batch: list[Sample] = []
    for index in range(size):
        policy = np.zeros(POLICY_SIZE, dtype=np.float32)
        policy[int(policy_indices[index])] = 1.0
        batch.append(
            Sample(
                planes=planes[index],
                policy=policy,
                player=bool(index % 2),
                value=float(values[index]),
                wdl=labels[index % len(labels)],
            )
        )
    return batch


def _compile_like_production(net: ChessNet, device: str) -> torch.nn.Module:
    net = net.to(device)
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is unavailable; cannot match production")
    return torch.compile(net, dynamic=True)


def _run_benchmark_arm(
    net: torch.nn.Module,
    batch: list[Sample],
    device: str,
    *,
    wdl_coef: float,
    warmup_steps: int,
    timed_steps: int,
) -> tuple[float, dict[str, float]]:
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-5, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    result: dict[str, float] = {}
    for _ in range(warmup_steps):
        result = train_step(
            net, optimizer, batch, device, scaler=scaler, grad_clip=10.0,
            value_coef=1.0, wdl_coef=wdl_coef,
        )
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(timed_steps):
        result = train_step(
            net, optimizer, batch, device, scaler=scaler, grad_clip=10.0,
            value_coef=1.0, wdl_coef=wdl_coef,
        )
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return timed_steps / elapsed, result


def run_microbenchmark(
    checkpoint: Path,
    device: str,
    *,
    warmup_steps: int,
    timed_steps: int,
    thresholds: Thresholds,
) -> dict[str, Any]:
    """Run same-batch production-sized baseline and WDL train_step arms."""

    state, baseline_cfg = _load_source_checkpoint(checkpoint)
    model_state = state["model"]
    baseline = ChessNet(baseline_cfg)
    baseline.load_state_dict(model_state, strict=True)

    wdl_cfg = replace(baseline_cfg, wdl_head=True)
    wdl = ChessNet(wdl_cfg)
    load_result = wdl.load_state_dict(model_state, strict=False)
    if load_result.unexpected_keys or set(load_result.missing_keys) != {
        "wdl_fc.weight",
        "wdl_fc.bias",
    }:
        raise ValueError(
            "WDL upgrade did not preserve the source architecture and shared weights"
        )
    shared_state = wdl.state_dict()
    for name, tensor in model_state.items():
        if not torch.equal(shared_state[name].cpu(), tensor.cpu()):
            raise ValueError(f"WDL arm shared parameter differs after load: {name}")

    baseline_compiled = _compile_like_production(baseline, device)
    wdl_compiled = _compile_like_production(wdl, device)
    batch = _synthetic_batch()
    wdl_before = {
        name: parameter.detach().clone()
        for name, parameter in wdl.named_parameters()
        if name.startswith("wdl_")
    }
    baseline_rate, baseline_metrics = _run_benchmark_arm(
        baseline_compiled, batch, device, wdl_coef=0.0,
        warmup_steps=warmup_steps, timed_steps=timed_steps,
    )
    wdl_rate, wdl_metrics = _run_benchmark_arm(
        wdl_compiled, batch, device, wdl_coef=WDL_COEF,
        warmup_steps=warmup_steps, timed_steps=timed_steps,
    )
    head_updated = any(
        not torch.equal(wdl_before[name], parameter.detach())
        for name, parameter in wdl.named_parameters()
        if name in wdl_before
    )
    metrics_finite = all(
        math.isfinite(float(value))
        for metrics in (baseline_metrics, wdl_metrics)
        for value in metrics.values()
    )
    verdict = benchmark_verdict(baseline_rate, wdl_rate, thresholds)
    if not head_updated:
        verdict["reasons"].append("WDL head parameters did not update")
    if not metrics_finite:
        verdict["reasons"].append("benchmark produced non-finite train_step metrics")
    if verdict["reasons"]:
        verdict["verdict"] = "FAIL"
    verdict.update(
        {
            "warmup_steps": warmup_steps,
            "timed_steps": timed_steps,
            "batch_size": BATCH_SIZE,
            "wdl_head_updated": head_updated,
            "metrics_finite": metrics_finite,
            "baseline_metrics": baseline_metrics,
            "wdl_metrics": wdl_metrics,
        }
    )
    return verdict


def build_training_command(
    *,
    python_executable: str,
    output_dir: Path,
    staged_checkpoint: Path,
    syzygy_path: Path,
    device: str = "cuda",
) -> list[str]:
    """Construct the exact one-iteration held-recipe WDL command."""

    return [
        python_executable, "-m", "engine.train",
        "--iterations", "1",
        "--device", device,
        "--gpu",
        "--games", "160",
        "--train-steps", "800",
        "--batch-size", "128",
        "--concurrency", "160",
        "--selfplay-workers", "2",
        "--replay-buffer", "200000",
        "--replay-window", "200000",
        "--sims", "200",
        "--c-puct", "1.25",
        "--dirichlet-alpha", "0.30",
        "--dirichlet-epsilon", "0.25",
        "--draw-penalty", str(1 / 3),
        "--value-target", "root_q",
        "--value-q-ratio", "0.5",
        "--value-coef", "1.0",
        "--policy-surprise-data-weight", "0.0",
        "--lr", "5e-5",
        "--lr-min", "5e-5",
        "--lr-total-iters", "10000",
        "--lr-warmup-iters", "0",
        "--grad-clip", "10.0",
        "--move-temperature", "4.0",
        "--move-temperature-plies", "10",
        "--random-opening-plies", "1",
        "--random-opening-probability", "0.30",
        "--max-game-moves", "10000",
        "--syzygy-path", str(syzygy_path),
        "--wdl-head",
        "--wdl-coef", str(WDL_COEF),
        "--reset-optimizer",
        "--save-every", "0",
        "--gate-every", "0",
        "--quick-eval-games", "0",
        "--checkpoint-dir", str(output_dir),
        "--resume", str(staged_checkpoint),
    ]


def _read_iteration_row(path: Path, iteration: int) -> dict[str, str] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["iter"]) == iteration]
    return rows[-1] if rows else None


def validate_training_outputs(
    output_dir: Path,
    thresholds: Thresholds,
    *,
    iteration: int = DISPOSABLE_ITERATION,
    expected_steps: int = TRAIN_STEPS,
) -> dict[str, Any]:
    """Validate isolated metrics and the WDL-stamped disposable checkpoint."""

    reasons: list[str] = []
    training = _read_iteration_row(output_dir / "metrics_training.csv", iteration)
    performance = _read_iteration_row(output_dir / "metrics_performance.csv", iteration)
    step_path = output_dir / "metrics_steps.csv"
    step_rows: list[dict[str, str]] = []
    if step_path.is_file():
        with step_path.open(encoding="utf-8", newline="") as handle:
            step_rows = [
                row for row in csv.DictReader(handle) if int(row["iter"]) == iteration
            ]
    wdl_values: dict[str, float] = {}
    if training is None:
        reasons.append(f"missing training metrics for iteration {iteration}")
    else:
        for field in ("wdl_coef", "wdl_loss", "wdl_accuracy", "wdl_labeled_fraction"):
            try:
                value = float(training[field])
            except (KeyError, ValueError):
                value = float("nan")
            wdl_values[field] = value
            if not math.isfinite(value):
                reasons.append(f"training metric {field} is not finite")
        if wdl_values["wdl_labeled_fraction"] <= 0.0:
            reasons.append("wdl_labeled_fraction must be > 0")
        if not math.isclose(wdl_values["wdl_coef"], WDL_COEF):
            reasons.append(f"wdl_coef is not stamped as {WDL_COEF}")
    if len(step_rows) != expected_steps:
        reasons.append(f"expected {expected_steps} step rows, found {len(step_rows)}")

    rate = float("nan")
    if performance is None:
        reasons.append(f"missing performance metrics for iteration {iteration}")
    else:
        try:
            rate = float(performance["train_steps_per_second"])
        except (KeyError, ValueError):
            rate = float("nan")
        if not math.isfinite(rate) or rate < thresholds.min_steps_per_second:
            reasons.append(
                f"training throughput {rate:.4f} steps/s is below "
                f"{thresholds.min_steps_per_second:.4f}"
            )
        projected = expected_steps / rate if rate > 0.0 else float("inf")
        if not math.isfinite(projected) or projected > thresholds.max_projected_seconds:
            reasons.append(
                f"projected {expected_steps}-step training time {projected:.4f}s exceeds "
                f"{thresholds.max_projected_seconds:.4f}s"
            )
        if int(float(performance.get("train_steps", "0"))) != expected_steps:
            reasons.append("performance metrics do not stamp exactly 800 train steps")

    checkpoint_path = output_dir / "latest.pt"
    checkpoint_summary: dict[str, Any] = {}
    if not checkpoint_path.is_file():
        reasons.append("isolated latest.pt is missing")
    else:
        state = torch.load(checkpoint_path, map_location="cpu")
        checkpoint_summary = {
            "iteration": state.get("iteration") if isinstance(state, dict) else None,
            "wdl_coef": state.get("wdl_coef") if isinstance(state, dict) else None,
            "wdl_head": (
                state.get("net", {}).get("wdl_head")
                if isinstance(state, dict) and isinstance(state.get("net"), dict)
                else None
            ),
        }
        if checkpoint_summary != {
            "iteration": iteration,
            "wdl_coef": WDL_COEF,
            "wdl_head": True,
        }:
            reasons.append("isolated latest.pt lacks exact iteration/WDL stamps")

    return {
        "verdict": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "step_rows": len(step_rows),
        "train_steps_per_second": rate,
        "checkpoint": checkpoint_summary,
        "training_metrics": training,
        "performance_metrics": performance,
    }


def _fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def shard_stat_summaries(plan: Sequence[ShardCopy]) -> list[dict[str, Any]]:
    """Capture cheap source-shard identity without hashing large shard contents."""

    summaries: list[dict[str, Any]] = []
    for shard in plan:
        resolved = shard.source.resolve(strict=True)
        stat = resolved.stat()
        summaries.append(
            {
                "iteration": shard.iteration,
                "samples": shard.samples,
                "resolved_path": str(resolved),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return summaries


def assert_shards_unchanged(expected: Sequence[Mapping[str, Any]]) -> None:
    """Fail if a selected source shard changed path, size, or modification time."""

    for summary in expected:
        path = Path(str(summary["resolved_path"]))
        resolved = path.resolve(strict=True)
        stat = resolved.stat()
        current = {
            "iteration": int(summary["iteration"]),
            "samples": int(summary["samples"]),
            "resolved_path": str(resolved),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if current != dict(summary):
            raise RuntimeError(
                f"selected source shard changed during preflight: {path.name}"
            )


def _assert_unchanged(before: Mapping[str, dict[str, Any]]) -> None:
    for label, expected in before.items():
        current = _fingerprint(Path(expected["path"]))
        if current != expected:
            raise RuntimeError(f"source artifact changed during preflight: {label}")


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_json_safe(report), indent=2, sort_keys=True, allow_nan=False)
    with (output_dir / RESULT_FILENAME).open("x", encoding="utf-8") as handle:
        handle.write(payload + "\n")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--syzygy-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-iteration", type=int, default=SOURCE_ITERATION)
    parser.add_argument("--source-checkpoint", type=Path, default=None)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--timed-steps", type=int, default=400)
    parser.add_argument("--min-relative-throughput", type=float, default=0.90)
    parser.add_argument("--min-steps-per-second", type=float, default=38.3)
    parser.add_argument("--max-projected-seconds", type=float, default=21.0)
    return parser.parse_args(argv)


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the fail-closed preflight and return its machine-readable report."""

    require_empty_output_directory(args.output_dir)
    source_dir, output_dir = validate_isolated_paths(args.source_dir, args.output_dir)
    if args.source_iteration != SOURCE_ITERATION:
        raise ValueError("this preflight is pinned to source iteration 660")
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source checkpoint directory not found: {source_dir}")
    syzygy_path = args.syzygy_path.expanduser().resolve()
    if not syzygy_path.is_dir():
        raise FileNotFoundError(f"Syzygy directory not found: {syzygy_path}")
    if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("WDL preflight requires an available CUDA device")
    if args.warmup_steps < 0 or args.timed_steps <= 0:
        raise ValueError("warmup steps must be >=0 and timed steps must be >0")
    if (
        args.min_relative_throughput <= 0.0
        or args.min_steps_per_second <= 0.0
        or args.max_projected_seconds <= 0.0
    ):
        raise ValueError("all acceptance thresholds must be >0")

    checkpoint = (
        args.source_checkpoint.expanduser().resolve()
        if args.source_checkpoint is not None
        else source_dir / f"ckpt_iter_{args.source_iteration:04d}.pt"
    )
    if not checkpoint.is_relative_to(source_dir):
        raise ValueError("source checkpoint must reside inside source checkpoint directory")
    latest = source_dir / "latest.pt"
    if not checkpoint.is_file() or not latest.is_file():
        raise FileNotFoundError("source checkpoint and source latest.pt must both exist")
    _load_source_checkpoint(checkpoint)
    _load_source_checkpoint(latest)

    thresholds = Thresholds(
        min_relative_throughput=args.min_relative_throughput,
        min_steps_per_second=args.min_steps_per_second,
        max_projected_seconds=args.max_projected_seconds,
    )
    source_before = {
        "latest": _fingerprint(latest),
        "checkpoint": _fingerprint(checkpoint),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(output_dir / "torchinductor_cache")
    report: dict[str, Any] = {
        "verdict": "FAIL",
        "reasons": [],
        "source_iteration": args.source_iteration,
        "disposable_iteration": DISPOSABLE_ITERATION,
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "source_before": source_before,
    }

    benchmark = run_microbenchmark(
        checkpoint,
        str(args.device),
        warmup_steps=args.warmup_steps,
        timed_steps=args.timed_steps,
        thresholds=thresholds,
    )
    report["benchmark"] = benchmark
    _assert_unchanged(source_before)
    if benchmark["verdict"] != "PASS":
        report["reasons"] = list(benchmark["reasons"])
        report["source_after"] = {
            "latest": _fingerprint(latest),
            "checkpoint": _fingerprint(checkpoint),
        }
        return report

    plan = plan_shard_copies(source_dir, max_iteration=args.source_iteration)
    shard_summaries = shard_stat_summaries(plan)
    report["source_shards_before"] = shard_summaries
    staged_checkpoint = output_dir / checkpoint.name
    if os.path.lexists(staged_checkpoint):
        raise FileExistsError(f"refusing to overwrite staged checkpoint: {staged_checkpoint}")
    shutil.copy2(checkpoint, staged_checkpoint)
    copy_shard_plan(plan, output_dir)
    _assert_unchanged(source_before)
    assert_shards_unchanged(shard_summaries)
    report["source_after_staging"] = {
        "latest": _fingerprint(latest),
        "checkpoint": _fingerprint(checkpoint),
    }
    report["source_shards_after_staging"] = shard_stat_summaries(plan)
    report["staged_shards"] = [
        {"name": shard.source.name, "iteration": shard.iteration, "samples": shard.samples}
        for shard in plan
    ]
    report["staged_samples"] = sum(shard.samples for shard in plan)

    command = build_training_command(
        python_executable=sys.executable,
        output_dir=output_dir,
        staged_checkpoint=staged_checkpoint,
        syzygy_path=syzygy_path,
        device=str(args.device),
    )
    report["training_command"] = command
    completed = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    with (output_dir / "train.log").open("x", encoding="utf-8") as handle:
        handle.write(completed.stdout)
    report["training_returncode"] = completed.returncode
    _assert_unchanged(source_before)
    assert_shards_unchanged(shard_summaries)
    report["source_after"] = {
        "latest": _fingerprint(latest),
        "checkpoint": _fingerprint(checkpoint),
    }
    report["source_shards_after"] = shard_stat_summaries(plan)
    if completed.returncode != 0:
        report["reasons"] = [f"engine.train exited with status {completed.returncode}"]
        return report

    validation = validate_training_outputs(output_dir, thresholds)
    report["training_validation"] = validation
    report["reasons"] = list(validation["reasons"])
    report["verdict"] = validation["verdict"]
    return report


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    report: dict[str, Any]
    output_dir: Path | None = None
    output_accepted = False
    try:
        require_empty_output_directory(args.output_dir)
        _, output_dir = validate_isolated_paths(args.source_dir, args.output_dir)
        output_accepted = True
        report = run_preflight(args)
    except Exception as exc:
        report = {"verdict": "FAIL", "reasons": [f"{type(exc).__name__}: {exc}"]}
    if output_accepted and output_dir is not None:
        _write_report(output_dir, report)
    print(f"WDL preflight {report['verdict']}")
    for reason in report.get("reasons", []):
        print(f"- {reason}")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
