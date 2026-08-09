"""Unit tests for the isolated WDL preflight safety and verdict helpers."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.wdl_preflight import (
    Thresholds,
    _parse_args,
    assert_shards_unchanged,
    benchmark_verdict,
    build_training_command,
    plan_shard_copies,
    require_empty_output_directory,
    shard_stat_summaries,
    validate_isolated_paths,
    validate_training_outputs,
)


def _write_shard(
    path: Path,
    samples: int,
    *,
    value_target: str = "root_q",
    stamped: bool = True,
) -> None:
    payload = {
        "planes": np.zeros((samples, 1), dtype=np.float16),
        "policies": np.zeros((samples, 1), dtype=np.float16),
        "players": np.zeros(samples, dtype=np.bool_),
        "values": np.zeros(samples, dtype=np.float32),
        "value_target": np.array([value_target], dtype=np.str_),
    }
    if stamped:
        payload["encoding_version"] = np.array([2], dtype=np.int16)
    np.savez_compressed(path, **payload)


def _write_csv(path: Path, fieldnames: list[str], row: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def test_path_safety_rejects_same_and_nested_paths(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError, match="resolves to source"):
        validate_isolated_paths(source, source / ".")
    with pytest.raises(ValueError, match="nested in source"):
        validate_isolated_paths(source, source / "preflight")

    output_parent = tmp_path / "output"
    nested_source = output_parent / "source"
    nested_source.mkdir(parents=True)
    with pytest.raises(ValueError, match="nested in isolated output"):
        validate_isolated_paths(nested_source, output_parent)


def test_path_safety_accepts_disjoint_siblings(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    assert validate_isolated_paths(source, output) == (
        source.resolve(),
        output.resolve(),
    )


@pytest.mark.parametrize("name", ["wdl_preflight_result.json", "train.log", ".hidden"])
def test_output_directory_must_be_completely_empty(tmp_path: Path, name: str) -> None:
    output = tmp_path / "output"
    output.mkdir()
    (output / name).write_text("occupied", encoding="utf-8")

    with pytest.raises(RuntimeError, match="completely empty"):
        require_empty_output_directory(output)


def test_output_directory_rejects_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_link = tmp_path / "output-link"
    resolved_input = output_link.absolute()
    real_is_symlink = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda path: path == resolved_input or real_is_symlink(path),
    )
    with pytest.raises(ValueError, match="must not be a symlink"):
        require_empty_output_directory(output_link)


def test_output_directory_counts_dangling_symlink_as_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    dangling = output / "dangling"
    assert not dangling.exists()
    real_iterdir = Path.iterdir
    monkeypatch.setattr(
        Path,
        "iterdir",
        lambda path: iter([dangling]) if path == output.absolute() else real_iterdir(path),
    )
    with pytest.raises(RuntimeError, match="completely empty"):
        require_empty_output_directory(output)


def test_parser_defaults_cover_notebook_invocation(tmp_path: Path) -> None:
    args = _parse_args(
        [
            "--source-dir",
            str(tmp_path / "source"),
            "--output-dir",
            str(tmp_path / "output"),
            "--syzygy-path",
            str(tmp_path / "syzygy"),
        ]
    )
    assert args.device == "cuda"
    assert args.source_iteration == 660
    assert args.warmup_steps == 100
    assert args.timed_steps == 400


def test_shard_plan_is_newest_first_selection_but_copy_order_deterministic(
    tmp_path: Path,
) -> None:
    _write_shard(tmp_path / "samples_iter_0657.npz", 70)
    _write_shard(tmp_path / "samples_iter_0658.npz", 60)
    _write_shard(tmp_path / "samples_iter_0659.npz", 50, value_target="outcome")
    _write_shard(tmp_path / "samples_iter_0660.npz", 55)
    _write_shard(tmp_path / "samples_iter_0661.npz", 1_000)

    plan = plan_shard_copies(
        tmp_path,
        max_iteration=660,
        required_samples=120,
    )

    assert [(item.iteration, item.samples) for item in plan] == [
        (657, 70),
        (658, 60),
        (660, 55),
    ]
    assert all(item.iteration <= 660 for item in plan)
    assert sum(item.samples for item in plan) >= 120


def test_shard_plan_fails_when_compatible_capacity_is_too_small(tmp_path: Path) -> None:
    _write_shard(tmp_path / "samples_iter_0660.npz", 99)
    _write_shard(tmp_path / "samples_iter_0661.npz", 1_000)
    with pytest.raises(RuntimeError, match="99/100"):
        plan_shard_copies(tmp_path, max_iteration=660, required_samples=100)


def test_unstamped_shard_is_excluded_from_capacity(tmp_path: Path) -> None:
    _write_shard(tmp_path / "samples_iter_0659.npz", 99)
    _write_shard(tmp_path / "samples_iter_0660.npz", 1_000, stamped=False)

    with pytest.raises(RuntimeError, match="99/100"):
        plan_shard_copies(tmp_path, max_iteration=660, required_samples=100)


def test_selected_shard_stat_summaries_detect_source_change(tmp_path: Path) -> None:
    shard_path = tmp_path / "samples_iter_0660.npz"
    _write_shard(shard_path, 10)
    plan = plan_shard_copies(tmp_path, required_samples=10)
    summaries = shard_stat_summaries(plan)

    assert summaries[0]["resolved_path"] == str(shard_path.resolve())
    assert summaries[0]["size"] == shard_path.stat().st_size
    assert_shards_unchanged(summaries)

    original = shard_path.stat()
    os.utime(
        shard_path,
        ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000),
    )
    with pytest.raises(RuntimeError, match="selected source shard changed"):
        assert_shards_unchanged(summaries)


def test_training_command_is_exact_one_iteration_held_recipe(tmp_path: Path) -> None:
    command = build_training_command(
        python_executable="python",
        output_dir=tmp_path / "isolated",
        staged_checkpoint=tmp_path / "isolated" / "ckpt_iter_0660.pt",
        syzygy_path=tmp_path / "syzygy",
    )
    joined = " ".join(command)

    assert command[command.index("--iterations") + 1] == "1"
    expected_pairs = {
        "--games": "160",
        "--train-steps": "800",
        "--batch-size": "128",
        "--sims": "200",
        "--c-puct": "1.25",
        "--replay-buffer": "200000",
        "--replay-window": "200000",
        "--lr": "5e-5",
        "--lr-min": "5e-5",
        "--value-target": "root_q",
        "--move-temperature": "4.0",
        "--move-temperature-plies": "10",
        "--random-opening-plies": "1",
        "--random-opening-probability": "0.30",
        "--gate-every": "0",
        "--quick-eval-games": "0",
    }
    for flag, expected in expected_pairs.items():
        assert command[command.index(flag) + 1] == expected
    assert "--wdl-head" in command
    assert "--wdl-coef 0.25" in joined
    assert "--reset-optimizer" in command
    assert "--allow-cold-buffer" not in command


def test_benchmark_threshold_boundaries_pass() -> None:
    thresholds = Thresholds()
    result = benchmark_verdict(
        baseline_steps_per_second=38.3 / 0.90,
        wdl_steps_per_second=38.3,
        thresholds=thresholds,
    )
    assert result["verdict"] == "PASS"
    assert result["relative_throughput"] == pytest.approx(0.90)
    assert result["projected_800_step_seconds"] < 21.0


@pytest.mark.parametrize(
    ("baseline", "wdl", "reason_fragment"),
    [
        (50.0, 44.99, "relative throughput"),
        (40.0, 38.29, "steps/s"),
        (40.0, 800 / 21.01, "projected"),
    ],
)
def test_benchmark_threshold_failures(
    baseline: float, wdl: float, reason_fragment: str
) -> None:
    result = benchmark_verdict(baseline, wdl, Thresholds())
    assert result["verdict"] == "FAIL"
    assert any(reason_fragment in reason for reason in result["reasons"])


def test_output_validation_passes_exact_disposable_artifacts(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "metrics_training.csv",
        ["iter", "wdl_coef", "wdl_loss", "wdl_accuracy", "wdl_labeled_fraction"],
        {
            "iter": 661,
            "wdl_coef": 0.25,
            "wdl_loss": 1.1,
            "wdl_accuracy": 0.4,
            "wdl_labeled_fraction": 1.0,
        },
    )
    _write_csv(
        tmp_path / "metrics_performance.csv",
        ["iter", "train_steps", "train_steps_per_second"],
        {"iter": 661, "train_steps": 800, "train_steps_per_second": 38.3},
    )
    with (tmp_path / "metrics_steps.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["iter", "step"], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"iter": 661, "step": step} for step in range(800))
    torch.save(
        {
            "iteration": 661,
            "wdl_coef": 0.25,
            "net": {"wdl_head": True},
        },
        tmp_path / "latest.pt",
    )

    result = validate_training_outputs(tmp_path, Thresholds())

    assert result["verdict"] == "PASS"
    assert result["step_rows"] == 800


def test_output_validation_fails_bad_metrics_and_checkpoint(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / "metrics_training.csv",
        ["iter", "wdl_coef", "wdl_loss", "wdl_accuracy", "wdl_labeled_fraction"],
        {
            "iter": 661,
            "wdl_coef": 0.0,
            "wdl_loss": "nan",
            "wdl_accuracy": 0.0,
            "wdl_labeled_fraction": 0.0,
        },
    )
    _write_csv(
        tmp_path / "metrics_performance.csv",
        ["iter", "train_steps", "train_steps_per_second"],
        {"iter": 661, "train_steps": 799, "train_steps_per_second": 38.29},
    )
    torch.save(
        {"iteration": 660, "wdl_coef": 0.0, "net": {"wdl_head": False}},
        tmp_path / "latest.pt",
    )

    result = validate_training_outputs(tmp_path, Thresholds())

    assert result["verdict"] == "FAIL"
    assert result["reasons"]


def test_notebook_keeps_isolated_preflight_and_enables_production_wdl() -> None:
    root = Path(__file__).resolve().parents[1]
    notebook_path = root / "colab" / "train.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
    preflight_cells = [cell for cell in cells if "OPTIONAL DISPOSABLE WDL PREFLIGHT" in cell]
    assert len(preflight_cells) == 1
    preflight = preflight_cells[0]
    assert "PREFLIGHT_DIR = '/content/wdl_preflight_660'" in preflight
    assert "scripts/wdl_preflight.py" in preflight
    assert '--output-dir "$PREFLIGHT_DIR"' in preflight
    assert "Checkpoint directory is not readable" in preflight
    assert "rerun Drive mount cell 2" in preflight

    production_cells = [
        cell for cell in cells if "TRAIN = {" in cell
    ]
    assert len(production_cells) == 1
    production = production_cells[0]
    assert "PREFLIGHT_DIR" not in production
    assert "'wdl_head': True" in production
    assert "'wdl_coef': 0.25" in production
    assert (
        'wdl_arg = f"--wdl-head --wdl-coef {TRAIN[\'wdl_coef\']}" '
        "if TRAIN['wdl_head'] else ''"
    ) in production
    assert "_needs_wdl_optimizer_reset" in production
    assert "RESET_OPTIMIZER = _needs_wdl_optimizer_reset(" in production
    assert "reset_opt_arg = '--reset-optimizer' if RESET_OPTIMIZER else ''" in production
