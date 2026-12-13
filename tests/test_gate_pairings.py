"""Pairing aggregation for masters-book gate matches."""

from __future__ import annotations

import csv
from pathlib import Path

from engine.sprt import (
    match_sprt_elo,
    match_sprt_llr,
    pentanomial_counts,
    sprt_elo,
    sprt_elo_pentanomial,
    sprt_llr,
    sprt_llr_pentanomial,
)
from engine.train import (
    GATE_CSV_COLUMNS,
    GATE_CSV_HEADER,
    _elo_ci_verdict,
    _log_gate_metrics,
    _pairing_field_values,
    _pairing_stats,
    _slice_openings_for_wave,
    backfill_gate_pairings,
)


def _row(game_idx: int, a_is_white: int, result: str) -> dict:
    return {
        "game_idx": game_idx,
        "a_is_white": a_is_white,
        "result": result,
        "opening_uci": "e2e4 e7e5",
        "termination": "checkmate",
        "plies": 40,
    }


def test_pairing_win_white_win_black_draw() -> None:
    # Win as White + draw as Black = 1.5 → pairing WIN
    stats = _pairing_stats([_row(0, 1, "W"), _row(1, 0, "D")])
    assert stats == {
        "pairings": 1,
        "pair_wins": 1,
        "pair_draws": 0,
        "pair_losses": 0,
        "pair_winrate": 1.0,
    }


def test_pairing_draw_and_loss_mix() -> None:
    openings = [
        _row(0, 1, "W"),
        _row(1, 0, "L"),  # 1.0 → draw
        _row(2, 1, "D"),
        _row(3, 0, "D"),  # 1.0 → draw
        _row(4, 1, "L"),
        _row(5, 0, "L"),  # 0.0 → loss
        _row(6, 1, "W"),
        _row(7, 0, "W"),  # 2.0 → win
    ]
    stats = _pairing_stats(openings)
    assert stats["pairings"] == 4
    assert stats["pair_wins"] == 1
    assert stats["pair_draws"] == 2
    assert stats["pair_losses"] == 1
    assert stats["pair_winrate"] == 0.5  # (1 + 0.5*2) / 4


def test_pairing_skips_incomplete_pair() -> None:
    stats = _pairing_stats([_row(0, 1, "W")])  # odd SPRT stop
    assert stats["pairings"] == 0
    assert _pairing_field_values([]) == {
        "pairings": "",
        "pair_wins": "",
        "pair_draws": "",
        "pair_losses": "",
        "pair_winrate": "",
    }
    assert _pairing_field_values([_row(0, 1, "W")]) == {
        "pairings": "0",
        "pair_wins": "0",
        "pair_draws": "0",
        "pair_losses": "0",
        "pair_winrate": "",
    }


def test_gate_csv_column_order() -> None:
    assert GATE_CSV_COLUMNS[:8] == (
        "iter",
        "prev_iter",
        "games",
        "games_played",
        "wins",
        "draws",
        "losses",
        "winrate",
    )
    assert GATE_CSV_COLUMNS[14:19] == (
        "pairings",
        "pair_wins",
        "pair_draws",
        "pair_losses",
        "pair_winrate",
    )
    assert GATE_CSV_COLUMNS[19:24] == (
        "elo",
        "elo_lower",
        "elo_upper",
        "los",
        "verdict",
    )
    assert GATE_CSV_COLUMNS[-2:] == ("mean_game_len", "terminations")


def test_log_gate_metrics_writes_pairing_columns(tmp_path: Path) -> None:
    metrics = {
        "wins_as_white": 1,
        "wins_as_black": 0,
        "losses_as_white": 0,
        "losses_as_black": 0,
        "draws_as_white": 0,
        "draws_as_black": 1,
        "winrate": 0.75,
        "mean_game_len": 40.0,
        "terminations": "checkmate:1;threefold_repetition:1",
        "games_played": 2,
        "openings": [_row(0, 1, "W"), _row(1, 0, "D")],
        "book_lines": 1,
    }
    _log_gate_metrics(str(tmp_path), 20, 0, metrics, games=2)
    with (tmp_path / "metrics_gates.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == list(GATE_CSV_COLUMNS)
    assert rows[0]["pairings"] == "1"
    assert rows[0]["pair_wins"] == "1"
    assert rows[0]["pair_draws"] == "0"
    assert rows[0]["pair_losses"] == "0"
    assert rows[0]["pair_winrate"] == "1.000000"
    assert rows[0]["wins"] == "1"
    assert rows[0]["verdict"] == _elo_ci_verdict(*sprt_elo(1, 1, 0)[1:3])


def test_backfill_uses_trailing_openings_block(tmp_path: Path) -> None:
    gates = tmp_path / "metrics_gates.csv"
    openings = tmp_path / "metrics_gates_openings.csv"
    # Legacy header without pairing columns / old column order.
    gates.write_text(
        "iter,prev_iter,games,games_played,"
        "wins_as_white,wins_as_black,losses_as_white,losses_as_black,"
        "draws_as_white,draws_as_black,"
        "winrate,wins,draws,losses,mean_game_len,terminations,"
        "elo,elo_lower,elo_upper,los,verdict\n"
        "20,0,2,2,1,0,0,0,0,1,0.750000,1,1,0,40.00,checkmate:1,"
        "100.00,10.00,200.00,0.900000,PASS\n",
        encoding="utf-8",
    )
    # Stale first block (loss+loss) then trailing match matching the gate row.
    openings.write_text(
        "iter,prev_iter,game_idx,a_is_white,opening_uci,result,termination,plies\n"
        "20,0,0,1,e2e4,L,checkmate,10\n"
        "20,0,1,0,e2e4,L,checkmate,10\n"
        "20,0,0,1,e2e4,W,checkmate,40\n"
        "20,0,1,0,e2e4,D,threefold_repetition,40\n",
        encoding="utf-8",
    )
    filled, empty = backfill_gate_pairings(tmp_path)
    assert (filled, empty) == (1, 0)
    with gates.open(encoding="utf-8", newline="") as f:
        text = f.read()
        rows = list(csv.DictReader(text.splitlines()))
    assert text.startswith(GATE_CSV_HEADER.rstrip("\n"))
    assert list(rows[0].keys()) == list(GATE_CSV_COLUMNS)
    assert rows[0]["pair_wins"] == "1"
    assert rows[0]["pair_winrate"] == "1.000000"
    assert rows[0]["wins"] == "1"
    assert rows[0]["mean_game_len"] == "40.00"


def test_pentanomial_counts_and_unbalanced_opening_variance_reduction() -> None:
    """Color-reversed pairs with White advantage shrink CI & raise LLR under pentanomial."""
    # Construct 100 complete opening pairs (200 games):
    # - 60 pairs where White always wins (W as White, L as Black -> WL_DD = 60)
    # - 25 pairs of WW (candidate wins both colors)
    # - 15 pairs of WD (candidate wins White, draws Black)
    # Total per-game WDL: W = 60 + 50 + 15 = 125, D = 15, L = 60 -> winrate = 132.5 / 200 = 0.6625.
    openings: list[dict] = []
    pair_idx = 0
    for _ in range(60):
        openings.append(_row(2 * pair_idx, 1, "W"))
        openings.append(_row(2 * pair_idx + 1, 0, "L"))
        pair_idx += 1
    for _ in range(25):
        openings.append(_row(2 * pair_idx, 1, "W"))
        openings.append(_row(2 * pair_idx + 1, 0, "W"))
        pair_idx += 1
    for _ in range(15):
        openings.append(_row(2 * pair_idx, 1, "W"))
        openings.append(_row(2 * pair_idx + 1, 0, "D"))
        pair_idx += 1

    penta = pentanomial_counts(openings)
    assert penta == (0, 0, 60, 15, 25)

    tri_elo, tri_lo, tri_hi, tri_los = sprt_elo(125, 15, 60)
    pen_elo, pen_lo, pen_hi, pen_los = sprt_elo_pentanomial(penta)
    assert pen_elo == tri_elo
    # Canceling White-bias variance yields a strictly tighter CI and higher LOS/LLR.
    assert (pen_hi - pen_lo) < (tri_hi - tri_lo)
    assert pen_lo > tri_lo
    assert pen_los > tri_los
    assert sprt_llr_pentanomial(penta) > sprt_llr(125, 15, 60)

    # Dispatchers use pentanomial for complete pairs (>=2) and fall back to trinomial otherwise.
    assert match_sprt_elo(125, 15, 60, openings=openings) == (pen_elo, pen_lo, pen_hi, pen_los)
    assert match_sprt_llr(125, 15, 60, openings=openings) == sprt_llr_pentanomial(penta)
    assert match_sprt_elo(125, 15, 60, openings=None) == (tri_elo, tri_lo, tri_hi, tri_los)
    # Single pair (M=1) falls back to trinomial to avoid degenerate 0-variance CI.
    assert match_sprt_elo(1, 1, 0, openings=[_row(0, 1, "W"), _row(1, 0, "D")]) == sprt_elo(1, 1, 0)


def test_log_gate_metrics_uses_pentanomial_ci_for_paired_match(tmp_path: Path) -> None:
    openings: list[dict] = []
    for p in range(40):
        openings.append(_row(2 * p, 1, "W"))
        openings.append(_row(2 * p + 1, 0, "L"))
    for p in range(40, 50):
        openings.append(_row(2 * p, 1, "W"))
        openings.append(_row(2 * p + 1, 0, "W"))
    # 60W 0D 40L -> trinomial CI includes 0 (INCONCLUSIVE), pentanomial CI excludes 0 (PASS).
    metrics = {
        "wins_as_white": 50,
        "wins_as_black": 10,
        "losses_as_white": 0,
        "losses_as_black": 40,
        "draws_as_white": 0,
        "draws_as_black": 0,
        "winrate": 0.60,
        "mean_game_len": 40.0,
        "terminations": "checkmate:100",
        "games_played": 100,
        "openings": openings,
        "book_lines": 50,
    }
    _log_gate_metrics(str(tmp_path), 60, 40, metrics, games=100)
    with (tmp_path / "metrics_gates.csv").open(encoding="utf-8", newline="") as f:
        row = list(csv.DictReader(f))[0]
    pen_elo, pen_lo, pen_hi, _ = sprt_elo_pentanomial((0, 0, 40, 0, 10))
    assert float(row["elo"]) == round(pen_elo, 2)
    assert float(row["elo_lower"]) == round(pen_lo, 2)
    assert float(row["elo_upper"]) == round(pen_hi, 2)
    assert row["verdict"] == "PASS"


def test_slice_openings_for_wave_matches_opening_for_game() -> None:
    from engine.openings import opening_for_game

    book = [[f"m{i}"] for i in range(10)]
    for wave_offset in (0, 2, 6, 20, 24):
        rotated = _slice_openings_for_wave(book, wave_offset)
        for local_idx in range(12):
            assert opening_for_game(rotated, local_idx) == opening_for_game(
                book, wave_offset + local_idx
            )


def test_play_match_native_waves_slice_openings_and_early_stop(monkeypatch) -> None:
    """Native play_match runs paired waves, slices openings, and early-stops on SPRT."""
    from collections import Counter

    from engine.config import Config, NetConfig
    from engine.network import ChessNet
    from engine.selfplay import _MatchChunkStats
    from engine.train import play_match

    book = [[f"line{i}"] for i in range(60)]
    seen_waves: list[tuple[int, list[list[str]] | None]] = []

    def _fake_native(
        eval_a, eval_b, cfg, sims, num_games, concurrency, *,
        exploration_moves=0, tablebase=None, openings=None, on_progress=None, base_seed=None,
    ):
        seen_waves.append((num_games, list(openings) if openings is not None else None))
        # Candidate sweeps every single game -> Wave 1 crosses SPRT accept immediately!
        open_rows = [
            {
                "game_idx": i,
                "a_is_white": 1 if i % 2 == 0 else 0,
                "opening_uci": openings[(i // 2) % len(openings)][0] if openings else "",
                "result": "W",
                "termination": "checkmate",
                "plies": 30,
            }
            for i in range(num_games)
        ]
        if on_progress:
            on_progress(num_games)
        return _MatchChunkStats(
            score=float(num_games),
            wins_w=num_games // 2,
            wins_b=num_games - num_games // 2,
            losses_w=0,
            losses_b=0,
            draws_w=0,
            draws_b=0,
            game_lengths=[30] * num_games,
            termination_counts=Counter({"checkmate": num_games}),
            openings=open_rows,
        )

    monkeypatch.setattr("engine.train._native_match_actors_ready", lambda: True)
    monkeypatch.setattr("engine.train.play_match_batched_native_actors", _fake_native)

    cfg = Config()
    cfg.net = NetConfig(blocks=1, filters=8, value_bins=11)
    net_a = ChessNet(cfg.net).eval()
    net_b = ChessNet(cfg.net).eval()

    # Case 1: decisive Wave 1 (60-0 sweep, LLR > +2.94) -> early-stops after 1 wave instead of 120.
    res = play_match(
        net_a, net_b, cfg, n_games=120, sims=4, device="cpu",
        sprt=True, concurrency=60, openings=book,
    )
    assert len(seen_waves) == 1
    assert res["games_played"] == 60
    assert res["sprt_decision"] == "accept"
    assert res["pentanomial"] == [0, 0, 0, 0, 30]
    assert [r["game_idx"] for r in res["openings"]] == list(range(60))

    # Case 2: dead-even waves -> plays both waves and slices Wave 2 to lines 10..19.
    seen_waves.clear()

    def _fake_even(
        eval_a, eval_b, cfg, sims, num_games, concurrency, *,
        exploration_moves=0, tablebase=None, openings=None, on_progress=None, base_seed=None,
    ):
        seen_waves.append((num_games, list(openings) if openings is not None else None))
        open_rows = [
            {
                "game_idx": i,
                "a_is_white": 1 if i % 2 == 0 else 0,
                "opening_uci": openings[(i // 2) % len(openings)][0] if openings else "",
                "result": "W" if i % 2 == 0 else "L",
                "termination": "checkmate",
                "plies": 30,
            }
            for i in range(num_games)
        ]
        if on_progress:
            on_progress(num_games)
        return _MatchChunkStats(
            score=num_games * 0.5,
            wins_w=num_games // 2,
            wins_b=0,
            losses_w=0,
            losses_b=num_games // 2,
            draws_w=0,
            draws_b=0,
            game_lengths=[30] * num_games,
            termination_counts=Counter({"checkmate": num_games}),
            openings=open_rows,
        )

    monkeypatch.setattr("engine.train.play_match_batched_native_actors", _fake_even)
    res2 = play_match(
        net_a, net_b, cfg, n_games=40, sims=4, device="cpu",
        sprt=True, concurrency=20, openings=book,
    )
    assert len(seen_waves) == 2
    assert res2["games_played"] == 40
    assert res2["pentanomial"] == [0, 0, 20, 0, 0]
    assert [r["game_idx"] for r in res2["openings"]] == list(range(40))
    # Wave 1 played line0..line9, Wave 2 played line10..line19 (each x2 colors).
    played_lines = [r["opening_uci"] for r in res2["openings"][::2]]
    assert played_lines == [f"line{i}" for i in range(20)]


def test_default_masters_opening_book_top256_invariants() -> None:
    """Default gate book has 256 unique, strictly prefix-free, legal Lichess Masters lines."""
    import chess

    from engine.openings import load_default_gate_openings

    lines = load_default_gate_openings()
    assert len(lines) == 256
    uci_tuples = [tuple(line) for line in lines]
    assert len(set(uci_tuples)) == 256

    proper_prefixes: set[tuple[str, ...]] = set()
    fen4s: set[str] = set()
    for line in uci_tuples:
        assert len(line) >= 1
        for k in range(1, len(line)):
            proper_prefixes.add(line[:k])
        board = chess.Board()
        for mv in line:
            move = chess.Move.from_uci(mv)
            assert board.is_legal(move), f"illegal move {mv} in {line}"
            board.push(move)
        fen4 = " ".join(board.fen().split(" ")[:4])
        fen4s.add(fen4)

    assert len(fen4s) == 256
    for line in uci_tuples:
        assert line not in proper_prefixes, f"prefix violation: {line}"
