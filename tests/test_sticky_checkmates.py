"""Lc0 StickyEndgames: visited-only sticky_checkmates (zero unvisited lookahead)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from engine._python_mcts import PythonMCTS
from engine.config import Config, MCTSConfig, NetConfig
from engine.encoding import POLICY_SIZE, move_to_index
from engine.mcts import MCTS, _load_native, _native_search_ready
from engine.network import ChessNet, NetEvaluator
from engine.policy_surprise import policy_kl_target_from_prior
from engine.selfplay import _config_from_dict, _config_to_dict, _mcts_cfg_dict, _native_actor_config

# Scholar's mate: White to play Qxf7#.
SCHOLAR_M1_FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
SCHOLAR_M1_UCI = "h5f7"
SCHOLAR_NON_MATE_UCI = "b1c3"
# One ply earlier: Black to move; Nf6?? allows Qxf7#.
SCHOLAR_BLUNDER_FEN = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"
SCHOLAR_BLUNDER_UCI = "g8f6"
# Two rook mates on the back rank.
DOUBLE_M1_FEN = "k7/8/1K6/8/8/8/8/R6R w - - 0 1"

# Root-STM predicted win. Opponent-to-move leaves use the flipped triple so Q stays +1.
# Equal Q vs M1 lets 0.80 vs 0.15 priors drown vanilla PUCT; sticky still locks M1.
_ROOT_WIN_WDL = (1.0, 0.0, 0.0)
_OPP_LOSS_WDL = (0.0, 0.0, 1.0)
_ROOT_WDL = (0.5, 0.0, 0.5)


def _native():
    native = _load_native()
    if native is None or not _native_search_ready(native):
        pytest.skip("native MctsSession is unavailable")
    return native


def _m1_moves(fen: str) -> list[str]:
    board = chess.Board(fen)
    out: list[str] = []
    for move in board.legal_moves:
        if not board.gives_check(move):
            continue
        board.push(move)
        if board.is_checkmate():
            out.append(move.uci())
        board.pop()
    assert out, f"expected mate-in-1 in {fen}"
    return out


def _cfg_dict(*, sticky: bool, sims: int, dirichlet_epsilon: float = 0.0) -> dict:
    return {
        "simulations": sims,
        "c_puct": 1.25,
        "dirichlet_alpha": 0.3,
        "dirichlet_epsilon": dirichlet_epsilon,
        "draw_contempt": 0.0,
        "football_contempt": False,
        "claim_draw": True,
        "fpu_reduction": 0.25,
        "sticky_checkmates": sticky,
    }


def _logits_from_priors(fen: str, pending: np.ndarray, priors: dict[str, float]) -> np.ndarray:
    board = chess.Board(fen)
    n = int(pending.size)
    mass = np.full(n, 0.0, dtype=np.float64)
    assigned = 0.0
    unspecified: list[int] = []
    for i, idx in enumerate(pending):
        uci = None
        for move in board.legal_moves:
            if move_to_index(move, board) == int(idx):
                uci = move.uci()
                break
        if uci is not None and uci in priors:
            mass[i] = float(priors[uci])
            assigned += mass[i]
        else:
            unspecified.append(i)
    leftover = max(0.0, 1.0 - assigned)
    fill = leftover / len(unspecified) if unspecified and leftover > 0.0 else 1e-30
    for i in unspecified:
        mass[i] = fill
    return np.log(np.maximum(mass, 1e-30)).astype(np.float32)


def _scholar_white_to_move(planes: np.ndarray) -> bool:
    """Detect White to move in the Scholar's Mate line from STM-canonical planes."""
    p = np.asarray(planes, dtype=np.float32)
    if p.ndim == 4:
        p = p[0]
    if float(p[4, 4, 7]) > 0.5:  # our queen on h5
        return True
    if float(p[10, 3, 7]) > 0.5:  # them queen on h4 (h5 mirrored)
        return False
    if float(p[4, 0, 3]) > 0.5:  # our queen on d1 => Black STM, Black queen
        return False
    if float(p[10, 7, 3]) > 0.5:  # them queen on d8 => White STM
        return True
    return True


def _apply_kind(session, kind: str, pending: np.ndarray, logits: np.ndarray,
                w: float, d: float, l: float) -> None:
    if kind == "legal_wdl":
        session.apply_eval_legal_wdl(logits, w, d, l)
        return
    if kind == "legal":
        session.apply_eval_legal(logits, float(w - l))
        return
    full = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    for i, idx in enumerate(pending):
        full[0, int(idx)] = logits[i]
    if kind == "eval":
        session.apply_eval(full, np.array([w - l], dtype=np.float32))
        return
    session.apply_eval_wdl(full, np.array([[w, d, l]], dtype=np.float32))


def _run_legal_wdl(
    fen: str,
    *,
    sticky: bool,
    sims: int,
    prior_by_uci: dict[str, float] | None = None,
    add_noise: bool = False,
    dirichlet_epsilon: float = 0.0,
    root_wdl: tuple[float, float, float] | None = None,
    leaf_wdl: tuple[float, float, float] | None = None,
    win_uci: str | None = None,
    kind: str = "legal_wdl",
) -> dict:
    native = _native()
    session = native.MctsSession(
        fen, sims, _cfg_dict(sticky=sticky, sims=sims, dirichlet_epsilon=dirichlet_epsilon),
        add_noise, None,
    )
    evals = 0
    while not session.done():
        planes = session.positions_needing_eval()
        if planes.shape[0] == 0:
            break
        pending = np.asarray(session.pending_legal_indices(), dtype=np.int32)
        if evals == 0 and prior_by_uci is not None:
            logits = _logits_from_priors(fen, pending, prior_by_uci)
        else:
            logits = np.zeros(pending.size, dtype=np.float32)
        if evals == 0:
            w, d, l = root_wdl if root_wdl is not None else (
                _ROOT_WIN_WDL if win_uci else _ROOT_WDL
            )
        elif leaf_wdl is not None:
            w, d, l = leaf_wdl
        elif win_uci:
            w, d, l = _ROOT_WIN_WDL if _scholar_white_to_move(planes) else _OPP_LOSS_WDL
        else:
            w, d, l = _OPP_LOSS_WDL
        _apply_kind(session, kind, pending, logits, w, d, l)
        evals += 1
        if evals > 256:
            raise AssertionError("MctsSession did not finish")
    return session.result()


def test_sticky_zero_unvisited_lookahead_purity() -> None:
    """M1 with prior 1e-6 is never probed: sticky does not visit unvisited mates."""
    mates = _m1_moves(SCHOLAR_M1_FEN)
    assert SCHOLAR_M1_UCI in mates
    raw = _run_legal_wdl(
        SCHOLAR_M1_FEN,
        sticky=True,
        sims=5,
        prior_by_uci={SCHOLAR_M1_UCI: 1e-6, SCHOLAR_NON_MATE_UCI: 0.999999},
        win_uci=SCHOLAR_M1_UCI,
    )
    moves = list(raw["moves"])
    visits = np.asarray(raw["visits"], dtype=np.float64)
    priors = np.asarray(raw["priors"], dtype=np.float64)
    mate_i = moves.index(SCHOLAR_M1_UCI)
    drown_i = moves.index(SCHOLAR_NON_MATE_UCI)
    assert priors[mate_i] == pytest.approx(1e-6, rel=0.25)
    assert int(visits[mate_i]) == 0
    assert int(np.argmax(visits)) == drown_i


def test_sticky_visited_lock_beats_puct_drowning() -> None:
    """Once PUCT visits M1, sticky locks; vanilla PUCT keeps the high-prior drowner."""
    prior = {SCHOLAR_M1_UCI: 0.15, SCHOLAR_NON_MATE_UCI: 0.80}
    raw_off = _run_legal_wdl(
        SCHOLAR_M1_FEN, sticky=False, sims=60, prior_by_uci=prior, win_uci=SCHOLAR_M1_UCI
    )
    raw_on = _run_legal_wdl(
        SCHOLAR_M1_FEN, sticky=True, sims=60, prior_by_uci=prior, win_uci=SCHOLAR_M1_UCI
    )
    moves = list(raw_off["moves"])
    assert list(raw_on["moves"]) == moves
    v_off = np.asarray(raw_off["visits"], dtype=np.float64)
    v_on = np.asarray(raw_on["visits"], dtype=np.float64)
    mate_i = moves.index(SCHOLAR_M1_UCI)
    drown_i = moves.index(SCHOLAR_NON_MATE_UCI)
    assert int(np.argmax(v_off)) == drown_i
    assert int(v_on[mate_i]) > 0
    assert int(np.argmax(v_on)) == mate_i
    assert v_on[mate_i] / v_on.sum() > 0.5


def test_sticky_internal_node_locks_mate_reply() -> None:
    """After a mate reply is visited under a blunder, later visits lock onto it."""
    native = _native()
    sims = 60
    session = native.MctsSession(
        SCHOLAR_BLUNDER_FEN, sims, _cfg_dict(sticky=True, sims=sims), False, None
    )
    evals = 0
    while not session.done():
        planes = session.positions_needing_eval()
        if planes.shape[0] == 0:
            break
        pending = np.asarray(session.pending_legal_indices(), dtype=np.int32)
        if evals == 0:
            logits = _logits_from_priors(
                SCHOLAR_BLUNDER_FEN, pending, {SCHOLAR_BLUNDER_UCI: 0.90}
            )
            session.apply_eval_legal_wdl(logits, *_ROOT_WDL)
        elif evals == 1:
            logits = _logits_from_priors(
                SCHOLAR_M1_FEN, pending,
                {SCHOLAR_M1_UCI: 0.15, SCHOLAR_NON_MATE_UCI: 0.80},
            )
            session.apply_eval_legal_wdl(logits, *_ROOT_WDL)
        else:
            logits = np.zeros(pending.size, dtype=np.float32)
            # Non-mate White replies: Black is winning, so the blunder looks fine until mate.
            session.apply_eval_legal_wdl(logits, 0.99, 0.01, 0.0)
        evals += 1
        if evals > 256:
            raise AssertionError("internal-node sticky session did not finish")
    raw = session.result()
    moves = list(raw["moves"])
    visits = np.asarray(raw["visits"], dtype=np.float64)
    q_values = np.asarray(raw["q_values"], dtype=np.float64)
    i = moves.index(SCHOLAR_BLUNDER_UCI)
    assert visits[i] >= 8
    assert q_values[i] < -0.3
    blunder_node = next(n for n in raw["tree"] if n["move"] == SCHOLAR_BLUNDER_UCI)
    mate_node = next(c for c in blunder_node["children"] if c["move"] == SCHOLAR_M1_UCI)
    sibling_n = sum(int(c["N"]) for c in blunder_node["children"])
    assert int(mate_node["N"]) > 0
    assert int(mate_node["N"]) / max(sibling_n, 1) > 0.5


def test_sticky_false_preserves_legacy_puct() -> None:
    raw_off = _run_legal_wdl(
        SCHOLAR_M1_FEN,
        sticky=False,
        sims=32,
        prior_by_uci={SCHOLAR_M1_UCI: 1e-4, SCHOLAR_NON_MATE_UCI: 0.9999},
    )
    moves = list(raw_off["moves"])
    visits = np.asarray(raw_off["visits"], dtype=np.float64)
    mate_i = moves.index(SCHOLAR_M1_UCI)
    total = float(visits.sum())
    assert total > 0
    assert visits[mate_i] / total < 0.5

    torch.manual_seed(21)
    net = ChessNet(NetConfig(blocks=1, filters=8, value_bins=11)).eval()
    ev = NetEvaluator(net, device="cpu")
    cfg = MCTSConfig(
        simulations=24,
        c_puct=1.25,
        dirichlet_epsilon=0.0,
        draw_contempt=0.0,
        fpu_reduction=0.25,
        sticky_checkmates=False,
    )
    board = chess.Board(SCHOLAR_M1_FEN)
    native_res = MCTS(ev, cfg).run(board, simulations=24, add_noise=False)
    py_res = PythonMCTS(ev, cfg).run(board, simulations=24, add_noise=False)
    assert [m.uci() for m in native_res.moves] == [m.uci() for m in py_res.moves]
    assert np.array_equal(native_res.visits, py_res.visits)
    assert np.allclose(native_res.q_values, py_res.q_values, atol=1e-5)


def test_sticky_splits_visited_mates_by_prior() -> None:
    mates = set(_m1_moves(DOUBLE_M1_FEN))
    assert len(mates) >= 2
    raw = _run_legal_wdl(DOUBLE_M1_FEN, sticky=True, sims=48)
    moves = list(raw["moves"])
    visits = np.asarray(raw["visits"], dtype=np.float64)
    total = float(visits.sum())
    mate_mass = sum(float(visits[i]) for i, uci in enumerate(moves) if uci in mates)
    assert total > 0
    visited_mates = [uci for i, uci in enumerate(moves) if uci in mates and visits[i] > 0]
    assert len(visited_mates) >= 1
    assert mate_mass / total > 0.5
    assert moves[int(np.argmax(visits))] in mates


def test_game_actor_batch_completes_mate_in_1_visits_target() -> None:
    native = _native()
    cfg = Config()
    cfg.net = NetConfig(
        blocks=1, filters=8, se_channels=4, policy_head="conv", value_head="gap", wdl_head=True
    )
    cfg.mcts = MCTSConfig(
        simulations=60,
        dirichlet_epsilon=0.0,
        draw_contempt=0.0,
        sticky_checkmates=True,
        fpu_reduction=0.25,
        c_puct=1.25,
    )
    cfg.train.value_target = "wdl_q_z"
    cfg.train.policy_target = "visits"
    cfg.train.sample_from_visits = True
    cfg.train.max_game_moves = 8
    cfg.train.tb_max_pieces = 0
    cfg.train.resign_plies = 0
    start_moves = [["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6"]]
    batch = native.GameActorBatch(
        1,
        _native_actor_config(cfg, 60, False, 0, has_tablebase=False),
        _mcts_cfg_dict(cfg),
        0,
        start_moves,
    )
    mate_idx = move_to_index(chess.Move.from_uci(SCHOLAR_M1_UCI), chess.Board(SCHOLAR_M1_FEN))
    drown_idx = move_to_index(chess.Move.from_uci(SCHOLAR_NON_MATE_UCI), chess.Board(SCHOLAR_M1_FEN))
    raw = None
    for _ in range(128):
        ids, planes = batch.positions_needing_eval()
        if len(ids):
            legal_idx, offsets = batch.pending_legal_csr()
            logits = np.full((len(ids), POLICY_SIZE), -20.0, dtype=np.float32)
            wdl = np.zeros((len(ids), 3), dtype=np.float32)
            for i in range(len(ids)):
                sl = [int(x) for x in legal_idx[int(offsets[i]):int(offsets[i + 1])]]
                sl_set = set(sl)
                if mate_idx in sl_set:
                    for idx in sl:
                        logits[i, idx] = math.log(1e-30)
                    logits[i, mate_idx] = math.log(0.15)
                    logits[i, drown_idx] = math.log(0.80)
                    wdl[i] = list(_ROOT_WIN_WDL)
                else:
                    for idx in sl:
                        logits[i, idx] = 0.0
                    wdl[i] = list(_OPP_LOSS_WDL)
            batch.apply_eval_wdl(ids, logits, wdl)
        drained = batch.take_completed()
        if drained["games"]:
            raw = drained
            break
    assert raw is not None
    meta = raw["games"][0]
    assert meta["termination"] == "checkmate"
    assert meta["moves"][-1] == SCHOLAR_M1_UCI
    start, end = int(meta["sample_start"]), int(meta["sample_end"])
    assert end - start == 1
    policy = np.asarray(raw["policies"][start], dtype=np.float64)
    assert np.isfinite(policy).all()
    assert policy.sum() == pytest.approx(1.0, abs=1e-5)
    assert policy[mate_idx] > 0.5
    wdl = np.asarray(raw["wdl"][start], dtype=np.float64)
    assert np.isfinite(wdl).all()


def test_sticky_reused_root_keeps_visited_mate_child() -> None:
    """Reused subtree keeps has_mate_child; White needs no second M1 root eval."""
    native = _native()
    cfg = Config()
    cfg.net = NetConfig(
        blocks=1, filters=8, se_channels=4, policy_head="conv", value_head="gap", wdl_head=True
    )
    cfg.mcts = MCTSConfig(
        simulations=48,
        dirichlet_epsilon=0.0,
        draw_contempt=0.0,
        sticky_checkmates=True,
        fpu_reduction=0.25,
        c_puct=1.25,
    )
    cfg.train.value_target = "wdl_q_z"
    cfg.train.policy_target = "visits"
    cfg.train.sample_from_visits = True
    cfg.train.max_game_moves = 8
    cfg.train.tb_max_pieces = 0
    cfg.train.resign_plies = 0
    cfg.train.reuse_tree = True
    cfg.train.exploration_moves = 0
    start_moves = [["e2e4", "e7e5", "f1c4", "b8c6", "d1h5"]]
    batch = native.GameActorBatch(
        1,
        _native_actor_config(cfg, 48, False, 0, has_tablebase=False),
        _mcts_cfg_dict(cfg),
        0,
        start_moves,
    )
    blunder_idx = move_to_index(
        chess.Move.from_uci(SCHOLAR_BLUNDER_UCI), chess.Board(SCHOLAR_BLUNDER_FEN)
    )
    mate_idx = move_to_index(chess.Move.from_uci(SCHOLAR_M1_UCI), chess.Board(SCHOLAR_M1_FEN))
    drown_idx = move_to_index(
        chess.Move.from_uci(SCHOLAR_NON_MATE_UCI), chess.Board(SCHOLAR_M1_FEN)
    )
    m1_root_idxs = {int(i) for i, _ in native.legal_move_indices_fen(SCHOLAR_M1_FEN)}
    m1_root_evals = 0
    raw = None
    for _ in range(256):
        ids, planes = batch.positions_needing_eval()
        if len(ids):
            legal_idx, offsets = batch.pending_legal_csr()
            logits = np.full((len(ids), POLICY_SIZE), -20.0, dtype=np.float32)
            wdl = np.zeros((len(ids), 3), dtype=np.float32)
            for i in range(len(ids)):
                sl = [int(x) for x in legal_idx[int(offsets[i]):int(offsets[i + 1])]]
                sl_set = set(sl)
                if sl_set == m1_root_idxs:
                    m1_root_evals += 1
                    for idx in sl:
                        logits[i, idx] = math.log(1e-30)
                    if m1_root_evals == 1:
                        logits[i, mate_idx] = math.log(0.15)
                        logits[i, drown_idx] = math.log(0.80)
                    else:
                        logits[i, mate_idx] = math.log(1e-6)
                        logits[i, drown_idx] = math.log(0.999999)
                    wdl[i] = list(_ROOT_WIN_WDL)
                elif blunder_idx in sl_set:
                    for idx in sl:
                        logits[i, idx] = 0.0
                    logits[i, blunder_idx] = math.log(0.995 / 0.005 * max(len(sl) - 1, 1))
                    wdl[i] = list(_ROOT_WDL)
                elif mate_idx in sl_set:
                    for idx in sl:
                        logits[i, idx] = 0.0
                    wdl[i] = list(_ROOT_WIN_WDL)
                else:
                    for idx in sl:
                        logits[i, idx] = 0.0
                    wdl[i] = list(_OPP_LOSS_WDL)
            batch.apply_eval_wdl(ids, logits, wdl)
        drained = batch.take_completed()
        if drained["games"]:
            raw = drained
            break
    assert raw is not None
    meta = raw["games"][0]
    assert meta["termination"] == "checkmate"
    assert meta["moves"][-2:] == [SCHOLAR_BLUNDER_UCI, SCHOLAR_M1_UCI]
    assert m1_root_evals >= 1


def test_sticky_config_roundtrip_and_notebook_sync() -> None:
    cfg = Config()
    cfg.mcts.sticky_checkmates = True
    rt = _config_from_dict(_config_to_dict(cfg))
    assert rt.mcts.sticky_checkmates is True
    assert _mcts_cfg_dict(cfg)["sticky_checkmates"] is True

    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "colab" / "train.ipynb").read_text(encoding="utf-8"))
    banner = "".join(nb["cells"][0].get("source", []))
    cell5 = "".join(nb["cells"][5].get("source", []))
    cell8 = "".join(nb["cells"][8].get("source", []))
    lightning = (root / "lightning-ai" / "run_train.py").read_text(encoding="utf-8")
    m_banner = re.search(r"Notebook version:\*\*\s*`([^`]+)`", banner)
    m_cell5 = re.search(r"NOTEBOOK_VERSION\s*=\s*'([^']+)'", cell5)
    assert m_banner and m_cell5 and m_banner.group(1) == m_cell5.group(1) == "v2.4.7-zk-temp-sticky-mate"
    assert "'sticky_checkmates': True" in cell5
    assert '"sticky_checkmates": True' in lightning
    assert "{sticky_arg}" in cell5
    assert '"--sticky-checkmates"' in lightning
    assert "cfg.mcts.sticky_checkmates" in cell8
    assert "sticky_checkmates=bool(TRAIN.get(" in (root / "lightning-ai" / "run_train_and_gate.py").read_text(
        encoding="utf-8"
    )
    cell3 = "".join(nb["cells"][3].get("source", []))
    assert "--force-reinstall" in cell3 and "--no-cache-dir" in cell3
    assert "sticky_checkmates native probe ok" in cell3
    assert "MctsSession(_probe_fen" in cell3


@pytest.mark.parametrize("kind", ["eval", "eval_wdl", "legal", "legal_wdl"])
def test_all_four_eval_entrypoints_sticky_on_mate_in_1(kind: str) -> None:
    prior = {SCHOLAR_M1_UCI: 0.15, SCHOLAR_NON_MATE_UCI: 0.80}
    raw = _run_legal_wdl(
        SCHOLAR_M1_FEN,
        sticky=True,
        sims=60,
        prior_by_uci=prior,
        win_uci=SCHOLAR_M1_UCI,
        kind=kind,
    )
    visits = np.asarray(raw["visits"], dtype=np.float64)
    mate_i = list(raw["moves"]).index(SCHOLAR_M1_UCI)
    assert visits.sum() > 0
    assert int(visits[mate_i]) > 0
    assert int(np.argmax(visits)) == mate_i
    assert visits[mate_i] / visits.sum() > 0.5


def test_sticky_dirichlet_noise_still_picks_m1_after_visit() -> None:
    raw = _run_legal_wdl(
        SCHOLAR_M1_FEN,
        sticky=True,
        sims=80,
        prior_by_uci={SCHOLAR_M1_UCI: 0.25, SCHOLAR_NON_MATE_UCI: 0.70},
        win_uci=SCHOLAR_M1_UCI,
        add_noise=True,
        dirichlet_epsilon=0.25,
    )
    visits = np.asarray(raw["visits"], dtype=np.float64)
    mate_i = list(raw["moves"]).index(SCHOLAR_M1_UCI)
    assert int(visits[mate_i]) > 0
    assert int(np.argmax(visits)) == mate_i
    assert visits[mate_i] / visits.sum() > 0.5


def test_sticky_one_hot_visits_finite_gumbel_wdl_and_policy_surprise() -> None:
    raw = _run_legal_wdl(
        SCHOLAR_M1_FEN,
        sticky=True,
        sims=60,
        prior_by_uci={SCHOLAR_M1_UCI: 0.15, SCHOLAR_NON_MATE_UCI: 0.80},
        win_uci=SCHOLAR_M1_UCI,
    )
    visits = np.asarray(raw["visits"], dtype=np.float64)
    q_values = np.asarray(raw["q_values"], dtype=np.float64)
    priors = np.asarray(raw["clean_priors"], dtype=np.float64)
    improved = np.asarray(raw["improved_policy"], dtype=np.float64)
    assert np.isfinite(visits).all()
    assert np.isfinite(q_values).all()
    assert np.isfinite(improved).all()
    assert not np.isnan(improved).any()
    visit_sum = float(visits.sum())
    assert visit_sum > 0.0
    pi_visits = visits / visit_sum
    assert np.isfinite(pi_visits).all()
    assert pi_visits.sum() == pytest.approx(1.0, abs=1e-9)
    mate_i = list(raw["moves"]).index(SCHOLAR_M1_UCI)
    assert pi_visits[mate_i] > 0.5
    kl = policy_kl_target_from_prior(priors, pi_visits)
    assert math.isfinite(kl)
    assert improved.min() >= 0.0
    assert improved.sum() == pytest.approx(1.0, abs=1e-6)


def test_python_sticky_matches_native_on_scholar_mate() -> None:
    torch.manual_seed(11)
    net = ChessNet(NetConfig(blocks=1, filters=8, value_bins=11)).eval()
    ev = NetEvaluator(net, device="cpu")
    cfg = MCTSConfig(
        simulations=48,
        c_puct=1.25,
        dirichlet_epsilon=0.0,
        draw_contempt=0.0,
        fpu_reduction=0.25,
        sticky_checkmates=True,
    )
    board = chess.Board(SCHOLAR_M1_FEN)
    native_res = MCTS(ev, cfg).run(board, simulations=48, add_noise=False)
    py_res = PythonMCTS(ev, cfg).run(board, simulations=48, add_noise=False)
    assert [m.uci() for m in native_res.moves] == [m.uci() for m in py_res.moves]
    np.testing.assert_allclose(native_res.visits, py_res.visits, atol=0)
    np.testing.assert_allclose(
        native_res.searched_root_wdl, py_res.searched_root_wdl, atol=1e-6
    )
