"""Python MCTS fallback (ported from the archived pure-Python Immortalite Zero).

Used when the native extension is unavailable or
``IMMORTALITE_ZERO_FORCE_PYTHON=1`` is set (alias: ``IMMORTALITE_ONE_FORCE_PYTHON``).
Production search prefers native.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Generator

import chess
import numpy as np

from .config import MCTSConfig
from .encoding import index_to_move, legal_move_indices, move_to_index
from .network import NetEvaluator


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def _scalar_to_wdl(value: float) -> tuple[float, float, float]:
    v = max(-1.0, min(1.0, float(value)))
    w = 0.5 * (1.0 + v)
    return (w, 0.0, 1.0 - w)


def _normalize_wdl(wdl: tuple[float, float, float] | np.ndarray) -> tuple[float, float, float]:
    w = max(0.0, float(wdl[0]))
    d = max(0.0, float(wdl[1]))
    l = max(0.0, float(wdl[2]))
    s = w + d + l
    if s > 0.0:
        return (w / s, d / s, l / s)
    return (0.5, 0.0, 0.5)


def _coerce_eval_wdl(value: float | np.ndarray | tuple[float, ...]) -> tuple[float, float, float]:
    if isinstance(value, (tuple, list, np.ndarray)) and len(value) == 3:
        return _normalize_wdl(value)
    return _scalar_to_wdl(float(value))


def mcts_outcome(
    board: chess.Board, *, claim_draw: bool, in_search_tree: bool
) -> chess.Outcome | None:
    """MCTS/game outcome without 1-move look-ahead on optional draw claims.

    Matches C++ ``Position::mcts_outcome(claim_draw, in_search_tree)`` exactly:
    1. Checkmate/Stalemate always takes precedence.
    2. Insufficient material / 75-move / 5-fold repetition.
    3. When ``claim_draw``: 50-move (>=100 halfmoves) and repetition
       (>=2 inside search tree, >=3 at root/live game).
    """
    if not any(board.generate_legal_moves()):
        if board.is_check():
            return chess.Outcome(chess.Termination.CHECKMATE, not board.turn)
        return chess.Outcome(chess.Termination.STALEMATE, None)
    if board.is_insufficient_material():
        return chess.Outcome(chess.Termination.INSUFFICIENT_MATERIAL, None)
    if board.halfmove_clock >= 150:
        return chess.Outcome(chess.Termination.SEVENTYFIVE_MOVES, None)
    if board.is_repetition(5):
        return chess.Outcome(chess.Termination.FIVEFOLD_REPETITION, None)
    if claim_draw:
        if board.halfmove_clock >= 100:
            return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
        if board.is_repetition(2 if in_search_tree else 3):
            return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    return None


class _Node:
    __slots__ = (
        "prior", "children", "N", "W", "W_w", "W_d", "W_l",
        "eval_value", "eval_w", "eval_d", "eval_l",
        "terminal_checked", "is_terminal", "is_draw_terminal", "terminal_wdl", "move",
        "has_mate_child",
    )

    def __init__(self, prior: float, move: chess.Move | None = None):
        self.prior = prior
        self.move = move
        self.children: dict[int, _Node] = {}
        self.N = 0
        self.W = 0.0
        self.W_w = 0.0
        self.W_d = 0.0
        self.W_l = 0.0
        self.eval_value = 0.0
        self.eval_w = 0.5
        self.eval_d = 0.0
        self.eval_l = 0.5
        self.terminal_checked = False
        self.is_terminal = False
        self.is_draw_terminal = False
        self.terminal_wdl: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.has_mate_child = False

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N > 0 else 0.0

    @property
    def expanded(self) -> bool:
        return len(self.children) > 0


@dataclass
class SearchResult:
    moves: list[chess.Move]
    indices: list[int]
    visits: np.ndarray
    q_values: np.ndarray          # from side-to-move perspective (utility)
    priors: np.ndarray
    clean_priors: np.ndarray
    root_value: float
    _root: _Node
    _board: chess.Board
    _cfg: MCTSConfig
    root_wdl: np.ndarray | None = None
    searched_root_wdl: np.ndarray | None = None
    child_wdl: np.ndarray | None = None

    def visit_policy(self) -> np.ndarray:
        total = self.visits.sum()
        return self.visits / total if total > 0 else self.clean_priors

    @property
    def searched_root_q(self) -> float:
        total = float(self.visits.sum())
        if total > 0:
            return float(np.dot(self.visits, self.q_values) / total)
        if self._root.N > 0:
            return float(self._root.Q)
        return float(self.root_value)

    def improved_policy(self) -> np.ndarray:
        """Gumbel completed-Q improved policy over the considered moves."""
        max_n = self.visits.max() if self.visits.size else 0.0
        sigma = (self._cfg.gumbel_c_visit + max_n) * self._cfg.gumbel_c_scale
        q = self.q_values
        q_span = float(q.max() - q.min())
        q_norm = (q - q.min()) / q_span if q_span > 0 else np.zeros_like(q)
        logits = np.log(np.clip(self.clean_priors, 1e-9, None)) + sigma * q_norm
        return _softmax(logits)

    def best_move(self) -> chess.Move:
        return self.moves[int(np.argmax(self.visits))]

    def principal_variation(self, max_len: int = 8) -> list[chess.Move]:
        pv: list[chess.Move] = []
        board = self._board.copy()
        node = self._root
        for _ in range(max_len):
            if not node.children:
                break
            idx = max(node.children, key=lambda i: node.children[i].N)
            move = index_to_move(idx, board)
            if move is None:
                break
            pv.append(move)
            board.push(move)
            node = node.children[idx]
        return pv

    def principal_variation_from(self, first: chess.Move, max_len: int = 8) -> list[chess.Move]:
        """PV starting with ``first``, then following max-N children (like ``principal_variation``)."""
        if max_len < 1:
            return []
        board = self._board.copy()
        idx = move_to_index(first, board)
        if idx not in self._root.children:
            return [first]
        pv: list[chess.Move] = [first]
        board.push(first)
        node = self._root.children[idx]
        for _ in range(max_len - 1):
            if not node.children:
                break
            child_idx = max(node.children, key=lambda i: node.children[i].N)
            move = index_to_move(child_idx, board)
            if move is None:
                break
            pv.append(move)
            board.push(move)
            node = node.children[child_idx]
        return pv


class PythonMCTS:
    """Full python-chess MCTS (Immortalite Zero port, WDL + Football 3-1-0 parity)."""

    def __init__(self, evaluator: NetEvaluator | None, cfg: MCTSConfig | None = None):
        self.evaluator = evaluator
        self.cfg = cfg or MCTSConfig()

    def _wdl_utility(
        self, w: float, d: float, l: float, side: chess.Color, root_turn: chess.Color
    ) -> float:
        base = w - l
        c = float(self.cfg.draw_contempt)
        if c == 0.0:
            return base
        if self.cfg.football_contempt or side == root_turn:
            return base - c * d
        return base + c * d

    def _expand_from_eval(
        self,
        node: _Node,
        board: chess.Board,
        logits: np.ndarray,
        wdl: tuple[float, float, float],
        root_turn: chess.Color,
        *,
        is_root: bool = False,
        add_noise: bool = False,
    ) -> dict[int, float]:
        """Attach children from evaluator outputs; return clean priors if root."""
        w, d, l = wdl
        node.eval_w = w
        node.eval_d = d
        node.eval_l = l
        node.eval_value = self._wdl_utility(w, d, l, board.turn, root_turn)
        mapping = legal_move_indices(board)
        if not mapping:
            return {}
        idxs = list(mapping.keys())
        raw = np.take(logits, idxs).astype(np.float32, copy=False)
        clean = _softmax(raw)
        clean_map = {i: float(p) for i, p in zip(idxs, clean)}
        temp = float(self.cfg.root_policy_temp)
        if is_root and add_noise and temp > 0.0 and abs(temp - 1.0) > 1e-6:
            search_priors = _softmax(raw / np.float32(temp))
        else:
            search_priors = clean
        for i, p in zip(idxs, search_priors):
            node.children[i] = _Node(float(p), move=mapping[i])
        return clean_map

    @staticmethod
    def _is_proven_m1_child(child: _Node) -> bool:
        return bool(
            child.terminal_checked
            and child.is_terminal
            and not child.is_draw_terminal
            and child.terminal_wdl[2] > 0.5
        )

    def search_gen(
        self,
        board: chess.Board,
        simulations: int | None = None,
        add_noise: bool = False,
    ) -> Generator[chess.Board, tuple[np.ndarray, float | np.ndarray], SearchResult]:
        sims = simulations if simulations is not None else self.cfg.simulations
        root_turn = board.turn
        root = _Node(0.0)
        root_terminal, root_terminal_wdl = self._terminal_eval(
            root, board, in_search_tree=False
        )
        if root_terminal:
            return self._collect(root, board, root_terminal_wdl, root_turn, {})

        logits, raw_val = yield board
        root_wdl = _coerce_eval_wdl(raw_val)
        root_clean_priors = self._expand_from_eval(
            root, board, logits, root_wdl, root_turn, is_root=True, add_noise=add_noise
        )
        # Seed root virtual visit N=1 so simulation #1 uses PUCT priors instead of argmax(0).
        root.N = 1
        root.W_w, root.W_d, root.W_l = root_wdl
        root.W = root_wdl[0] - root_wdl[2]

        if add_noise and root.children:
            self._add_dirichlet_noise(root)

        for _ in range(sims):
            node = root
            path = [root]
            depth = 0

            is_terminal = False
            terminal_wdl: tuple[float, float, float] = (0.0, 0.0, 0.0)
            while node.expanded and not is_terminal:
                idx, child = self._select_child(node, board.turn, root_turn)
                move = child.move
                if move is None:
                    move = index_to_move(idx, board)
                if move is None:
                    break
                board.push(move)
                depth += 1
                node = child
                path.append(node)
                is_terminal, terminal_wdl = self._terminal_eval(
                    node, board, in_search_tree=True
                )
                if (
                    is_terminal
                    and self.cfg.sticky_checkmates
                    and not node.is_draw_terminal
                    and node.terminal_wdl[2] > 0.5
                    and len(path) >= 2
                ):
                    path[-2].has_mate_child = True

            if is_terminal:
                w, d, l = terminal_wdl
            else:
                logits, raw_val = yield board
                w, d, l = _coerce_eval_wdl(raw_val)
                self._expand_from_eval(node, board, logits, (w, d, l), root_turn)

            for n in reversed(path):
                n.N += 1
                n.W_w += w
                n.W_d += d
                n.W_l += l
                n.W += (w - l)
                w, l = l, w

            for _ in range(depth):
                board.pop()

        return self._collect(root, board, root_wdl, root_turn, root_clean_priors)

    def run(
        self,
        board: chess.Board,
        simulations: int | None = None,
        add_noise: bool = False,
    ) -> SearchResult:
        if self.evaluator is None:
            raise ValueError("MCTS.run requires an evaluator")

        use_wdl = bool(getattr(self.evaluator, "has_wdl", False)) and callable(
            getattr(self.evaluator, "evaluate_wdl", None)
        )
        gen = self.search_gen(board, simulations=simulations, add_noise=add_noise)
        try:
            req = next(gen)
        except StopIteration as stop:
            return stop.value

        while True:
            if use_wdl:
                logits, val = self.evaluator.evaluate_wdl(req)
            else:
                logits, val = self.evaluator.evaluate(req)
            try:
                req = gen.send((logits, val))
            except StopIteration as stop:
                return stop.value

    def _select_child(
        self, node: _Node, node_turn: chess.Color, root_turn: chess.Color
    ) -> tuple[int, _Node]:
        c_puct = self.cfg.c_puct
        sqrt_n = math.sqrt(node.N)
        fpu_red = float(self.cfg.fpu_reduction)
        use_fpu = fpu_red >= 0.0
        parent_eval_u = self._wdl_utility(
            node.eval_w, node.eval_d, node.eval_l, node_turn, root_turn
        )
        fpu_q = max(-1.0, min(1.0, parent_eval_u - fpu_red)) if use_fpu else 0.0
        restrict_mates = bool(self.cfg.sticky_checkmates and node.has_mate_child)

        def _score_child(child: _Node) -> float:
            child_n = child.N
            if child_n > 0:
                inv_n = 1.0 / child_n
                p_w = child.W_l * inv_n
                p_d = child.W_d * inv_n
                p_l = child.W_w * inv_n
                q = self._wdl_utility(p_w, p_d, p_l, node_turn, root_turn)
            else:
                q = fpu_q
            u = c_puct * child.prior * sqrt_n / (1 + child_n)
            return q + u

        def _pick(mates_only: bool) -> tuple[int, _Node] | None:
            best_score = -float("inf")
            best_idx = None
            best_child = None
            found = False
            for idx, child in node.children.items():
                if mates_only and not self._is_proven_m1_child(child):
                    continue
                found = True
                score = _score_child(child)
                if score > best_score:
                    best_score = score
                    best_idx = idx
                    best_child = child
            if found and best_idx is not None and best_child is not None:
                return best_idx, best_child
            return None

        if restrict_mates:
            picked = _pick(True)
            if picked is not None:
                return picked
        picked = _pick(False)
        assert picked is not None
        return picked

    def _add_dirichlet_noise(self, root: _Node) -> None:
        idxs = list(root.children.keys())
        noise = np.random.dirichlet([self.cfg.dirichlet_alpha] * len(idxs))
        eps = self.cfg.dirichlet_epsilon
        for i, n in zip(idxs, noise):
            child = root.children[i]
            child.prior = (1 - eps) * child.prior + eps * float(n)

    def _is_terminal(self, board: chess.Board) -> bool:
        return mcts_outcome(board, claim_draw=self.cfg.claim_draw, in_search_tree=False) is not None

    def _terminal_eval(
        self, node: _Node, board: chess.Board, *, in_search_tree: bool
    ) -> tuple[bool, tuple[float, float, float]]:
        if node.terminal_checked:
            return node.is_terminal, node.terminal_wdl
        outcome = mcts_outcome(
            board, claim_draw=self.cfg.claim_draw, in_search_tree=in_search_tree
        )
        node.is_terminal = outcome is not None
        if outcome is not None:
            if outcome.termination == chess.Termination.CHECKMATE:
                stm_won = outcome.winner == board.turn
                node.terminal_wdl = (1.0, 0.0, 0.0) if stm_won else (0.0, 0.0, 1.0)
                node.is_draw_terminal = False
            else:
                node.terminal_wdl = (0.0, 1.0, 0.0)
                node.is_draw_terminal = True
        else:
            node.terminal_wdl = (0.0, 0.0, 0.0)
            node.is_draw_terminal = False
        node.terminal_checked = True
        return node.is_terminal, node.terminal_wdl

    def _terminal_value(
        self, board: chess.Board, root_turn: chess.Color | None = None
    ) -> float:
        if root_turn is None:
            root_turn = board.turn
        outcome = mcts_outcome(
            board, claim_draw=self.cfg.claim_draw, in_search_tree=False
        )
        if outcome is None:
            return 0.0
        if outcome.termination == chess.Termination.CHECKMATE:
            return 1.0 if outcome.winner == board.turn else -1.0
        return self._wdl_utility(0.0, 1.0, 0.0, board.turn, root_turn)

    def _collect(
        self,
        root: _Node,
        board: chess.Board,
        root_wdl: tuple[float, float, float],
        root_turn: chess.Color,
        clean_priors: dict[int, float],
    ) -> SearchResult:
        root_value = self._wdl_utility(
            root_wdl[0], root_wdl[1], root_wdl[2], root_turn, root_turn
        )
        has_visited = False
        max_visited_q = -float("inf")
        sum_w = sum_d = sum_l = total_visits = 0.0

        for child in root.children.values():
            if child.move is None or child.N <= 0:
                continue
            inv_n = 1.0 / child.N
            p_w = child.W_l * inv_n
            p_d = child.W_d * inv_n
            p_l = child.W_w * inv_n
            q = self._wdl_utility(p_w, p_d, p_l, root_turn, root_turn)
            if not has_visited or q > max_visited_q:
                max_visited_q = q
                has_visited = True
            sum_w += child.N * p_w
            sum_d += child.N * p_d
            sum_l += child.N * p_l
            total_visits += child.N

        if total_visits > 0.0:
            searched_wdl = np.array(
                [sum_w / total_visits, sum_d / total_visits, sum_l / total_visits],
                dtype=np.float32,
            )
        else:
            searched_wdl = np.array(root_wdl, dtype=np.float32)

        unvisited_q = min(root_value, max_visited_q) if has_visited else root_value

        moves, indices, visits, qs, priors, clean, child_wdl = [], [], [], [], [], [], []
        for idx, child in root.children.items():
            move = child.move
            if move is None:
                continue
            moves.append(move)
            indices.append(idx)
            visits.append(child.N)
            if child.N > 0:
                inv_n = 1.0 / child.N
                p_w = child.W_l * inv_n
                p_d = child.W_d * inv_n
                p_l = child.W_w * inv_n
                qs.append(self._wdl_utility(p_w, p_d, p_l, root_turn, root_turn))
                child_wdl.append((p_w, p_d, p_l))
            else:
                qs.append(unvisited_q)
                child_wdl.append(root_wdl)
            priors.append(child.prior)
            clean.append(clean_priors.get(idx, child.prior))
        return SearchResult(
            moves=moves,
            indices=indices,
            visits=np.array(visits, dtype=np.float64),
            q_values=np.array(qs, dtype=np.float64),
            priors=np.array(priors, dtype=np.float64),
            clean_priors=np.array(clean, dtype=np.float64),
            root_value=root_value,
            _root=root,
            _board=board,
            _cfg=self.cfg,
            root_wdl=np.array(root_wdl, dtype=np.float32),
            searched_root_wdl=searched_wdl,
            child_wdl=np.array(child_wdl, dtype=np.float64).reshape(len(moves), 3),
        )
