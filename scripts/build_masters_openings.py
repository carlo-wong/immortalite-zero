#!/usr/bin/env python3
"""Build a prefix-free top-K Lichess Masters opening book.

Walks explorer.lichess.ovh/masters best-first, then selects an antichain with
the same invariants as engine/data/masters_prefix_free_top128.tsv:

  rank, games, eco, name, pgn
  exact K rows, ranks 1..K, games non-increasing
  0 UCI proper-prefix pairs, 0 duplicate FEN4s
  PGN is python-chess variation_san (numbered SAN, O-O) and roundtrips
  through engine.openings.pgn_to_uci

Example:
  python scripts/build_masters_openings.py --max-requests 45 --delay 0.35 --probe-only
  python scripts/build_masters_openings.py --top-k 256
"""
from __future__ import annotations

import argparse
import heapq
import http.client
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.openings import pgn_to_uci

EXPLORER_URL = "https://explorer.lichess.ovh/masters"
USER_AGENT = "ImmortaliteZero/1.0"
POLITE_DELAY_AFTER_429 = 3.1
DEFAULT_429_WAIT = 60.0
TK_CHECK_EVERY = 25
SAFETY_MARGIN = 0.85


def fen4_of(board: chess.Board) -> str:
    return " ".join(board.fen().split(" ")[:4])


def start_fen4() -> str:
    return fen4_of(chess.Board())


def apply_uci(moves: list[str] | tuple[str, ...]) -> chess.Board:
    board = chess.Board()
    for u in moves:
        move = _parse_explorer_move(board, u)
        board.push(move)
    return board


def _parse_explorer_move(board: chess.Board, uci: str, san: str | None = None) -> chess.Move:
    """Parse a Lichess explorer move (which uses Chess960 castling UCI like e1h1)."""
    if san:
        try:
            return board.parse_san(san)
        except ValueError:
            pass
    # Map standard castling rook-square notation (e1h1/e1a1/e8h8/e8a8) to standard UCI.
    _castle_map = {
        "e1h1": "e1g1",
        "e1a1": "e1c1",
        "e8h8": "e8g8",
        "e8a8": "e8c8",
    }
    if uci in _castle_map:
        king = board.piece_at(chess.parse_square(uci[:2]))
        if king is not None and king.piece_type == chess.KING:
            cand = chess.Move.from_uci(_castle_map[uci])
            if board.is_legal(cand):
                return cand
    return chess.Move.from_uci(uci)


def normalize_uci_line(moves: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Return canonical standard UCI moves (e1g1 etc.) for a Lichess explorer line."""
    board = chess.Board()
    out: list[str] = []
    for u in moves:
        mv = _parse_explorer_move(board, u)
        out.append(mv.uci())
        board.push(mv)
    return tuple(out)


def total_games(white: int, draws: int, black: int) -> int:
    return int(white) + int(draws) + int(black)


def is_proper_uci_prefix(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    return len(a) < len(b) and b[: len(a)] == a


def opening_pair(raw: Any) -> tuple[str, str] | None:
    if not isinstance(raw, dict):
        return None
    eco = str(raw.get("eco") or "").strip()
    name = str(raw.get("name") or "").strip()
    if not eco or not name:
        return None
    return eco, name


def slim_moves(raw_moves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in raw_moves:
        uci = m.get("uci")
        if not uci:
            continue
        out.append(
            {
                "uci": str(uci),
                "san": m.get("san"),
                "white": int(m.get("white") or 0),
                "draws": int(m.get("draws") or 0),
                "black": int(m.get("black") or 0),
                "opening": m.get("opening"),
            }
        )
    return out


def parse_retry_after(headers: Any) -> float:
    raw = ""
    if headers is not None:
        raw = headers.get("Retry-After") or headers.get("retry-after") or ""
    raw = str(raw).strip()
    if not raw:
        return DEFAULT_429_WAIT
    try:
        return max(float(raw), 1.0)
    except ValueError:
        return DEFAULT_429_WAIT


@dataclass
class ChildMove:
    uci: str
    games: int
    child_fen4: str


@dataclass
class Node:
    fen4: str
    play_uci: tuple[str, ...]
    games: int
    eco: str
    name: str
    children: list[ChildMove] = field(default_factory=list)

    @property
    def ply(self) -> int:
        return len(self.play_uci)

    @property
    def named(self) -> bool:
        return self.ply >= 1 and bool(self.eco) and bool(self.name)


class MastersCache:
    """JSONL cache keyed by FEN4. First write for a FEN4 wins; flushed every line."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.by_fen4: dict[str, dict[str, Any]] = {}
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    fen4 = rec.get("fen4")
                    if fen4 and fen4 not in self.by_fen4:
                        self.by_fen4[str(fen4)] = rec
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", encoding="utf-8")

    def get(self, fen4: str) -> dict[str, Any] | None:
        return self.by_fen4.get(fen4)

    def put(self, rec: dict[str, Any]) -> None:
        fen4 = str(rec["fen4"])
        if fen4 in self.by_fen4:
            return
        self.by_fen4[fen4] = rec
        self._fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        self._fh.close()


@dataclass
class HttpStats:
    attempts: int = 0
    ok: int = 0
    n_429: int = 0
    first_429_attempt: int | None = None
    first_429_retry_after: float | None = None
    last_status: int | None = None
    rtts: list[float] = field(default_factory=list)

    @property
    def mean_rtt(self) -> float:
        return sum(self.rtts) / len(self.rtts) if self.rtts else 0.0


class ExplorerClient:
    def __init__(self, token: str, delay: float, stats: HttpStats) -> None:
        self.token = token.strip()
        self.delay = float(delay)
        self.stats = stats
        self._last_http_at = 0.0
        self._conn: http.client.HTTPSConnection | None = None

    def _get_conn(self) -> http.client.HTTPSConnection:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection("explorer.lichess.ovh", timeout=30)
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def fetch(self, play_uci: list[str] | tuple[str, ...]) -> dict[str, Any]:
        play = ",".join(play_uci)
        path = f"/masters?play={play}&moves=30&topGames=0&recentGames=0"
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        transient_errors = 0
        while True:
            wait = self.delay - (time.monotonic() - self._last_http_at)
            if self._last_http_at > 0.0 and wait > 0:
                time.sleep(wait)
            t0 = time.monotonic()
            self.stats.attempts += 1
            attempt_n = self.stats.attempts
            try:
                conn = self._get_conn()
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                status = int(resp.status)
                resp_headers = resp.headers
                body = resp.read()
            except (http.client.HTTPException, OSError) as exc:
                self._reset_conn()
                self._last_http_at = time.monotonic()
                transient_errors += 1
                if transient_errors > 5:
                    raise RuntimeError(
                        f"explorer connection failed after retries for play={play!r}: {exc}"
                    ) from exc
                time.sleep(min(2.0 * transient_errors, 10.0))
                continue

            rtt = time.monotonic() - t0
            self._last_http_at = time.monotonic()
            self.stats.last_status = status
            if status == 200:
                transient_errors = 0
                self.stats.rtts.append(rtt)
                self.stats.ok += 1
                return json.loads(body.decode("utf-8"))
            if status == 429:
                self.stats.n_429 += 1
                retry_after = parse_retry_after(resp_headers)
                if self.stats.first_429_attempt is None:
                    self.stats.first_429_attempt = attempt_n
                    self.stats.first_429_retry_after = retry_after
                self.delay = max(self.delay, POLITE_DELAY_AFTER_429)
                print(
                    f"HTTP 429 on attempt {attempt_n}  Retry-After={retry_after}s  "
                    f"new delay={self.delay:.2f}s",
                    flush=True,
                )
                self._reset_conn()
                time.sleep(retry_after)
                continue
            if status in (500, 502, 503, 504):
                self._reset_conn()
                transient_errors += 1
                if transient_errors > 5:
                    raise RuntimeError(
                        f"explorer HTTP {status} after retries for play={play!r}: {body[:200]!r}"
                    )
                time.sleep(min(5.0 * transient_errors, 30.0))
                continue
            raise RuntimeError(
                f"explorer HTTP {status} for play={play!r}: {body[:200]!r}"
            )


def annotate_children(play_uci: tuple[str, ...], moves: list[dict[str, Any]]) -> list[ChildMove]:
    board = apply_uci(play_uci)
    children: list[ChildMove] = []
    for m in moves:
        games = total_games(m.get("white") or 0, m.get("draws") or 0, m.get("black") or 0)
        if games <= 0:
            continue
        uci = str(m["uci"])
        san = m.get("san")
        try:
            move = _parse_explorer_move(board, uci, str(san) if san else None)
            board.push(move)
        except ValueError:
            continue
        children.append(ChildMove(uci=move.uci(), games=games, child_fen4=fen4_of(board)))
        board.pop()
    return children


def node_from_response(
    fen4: str,
    play_uci: tuple[str, ...],
    resp: dict[str, Any],
    parent_eco: str,
    parent_name: str,
) -> Node:
    norm_uci = normalize_uci_line(play_uci)
    games = total_games(resp.get("white") or 0, resp.get("draws") or 0, resp.get("black") or 0)
    inherited = opening_pair(resp.get("opening"))
    if inherited is not None:
        eco, name = inherited
    else:
        eco, name = parent_eco, parent_name
    children = annotate_children(norm_uci, slim_moves(list(resp.get("moves") or [])))
    return Node(fen4=fen4, play_uci=norm_uci, games=games, eco=eco, name=name, children=children)


def build_fen_graph(expanded: dict[str, Node]) -> dict[str, list[str]]:
    graph: dict[str, list[str]] = {}
    for node in expanded.values():
        graph[node.fen4] = [c.child_fen4 for c in node.children]
    return graph


def reachable_from(start: str, graph: dict[str, list[str]]) -> set[str]:
    seen: set[str] = set()
    stack = list(graph.get(start, ()))
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(graph.get(cur, ()))
    return seen


def maximal_at_or_above(
    nodes: list[Node],
    threshold: int,
    *,
    graph: dict[str, list[str]] | None,
    check_child_games: bool,
    desc_cache: dict[str, set[str]] | None = None,
) -> list[Node]:
    """Antichain of named nodes with games >= T.

    A node is dropped if it is a proper UCI prefix of another >= T node, if it
    has a FEN4 descendant that is also a >= T candidate (when graph is given),
    or if any explorer child has child_games >= T (when check_child_games).
    """
    cand = [n for n in nodes if n.named and n.games >= threshold]
    if not cand:
        return []
    cand_fen = {n.fen4 for n in cand}
    proper_prefixes: set[tuple[str, ...]] = set()
    for n in cand:
        uci = n.play_uci
        for k in range(1, len(uci)):
            proper_prefixes.add(uci[:k])
    if desc_cache is None:
        desc_cache = {}
    kept: list[Node] = []
    for node in cand:
        if node.play_uci in proper_prefixes:
            continue
        if check_child_games and any(ch.games >= threshold for ch in node.children):
            continue
        if graph is not None:
            desc = desc_cache.get(node.fen4)
            if desc is None:
                desc = reachable_from(node.fen4, graph)
                desc_cache[node.fen4] = desc
            if any(fen in cand_fen for fen in desc):
                continue
        kept.append(node)
    return kept


def largest_threshold(
    nodes: list[Node],
    top_k: int,
    *,
    graph: dict[str, list[str]] | None,
    check_child_games: bool,
) -> int | None:
    """Largest T (among unique game counts) with |maximal_at_or_above| >= top_k.

    Scans candidate thresholds from highest to lowest rather than binary
    searching because transposition merges can make |maximal_at_or_above(T)|
    locally non-monotonic.
    """
    named = [n for n in nodes if n.named]
    if len(named) < top_k:
        return None
    thresholds = sorted({n.games for n in named}, reverse=True)
    # Need at least top_k named nodes with games >= T, so skip unreachable high T.
    sorted_games = sorted((n.games for n in named), reverse=True)
    max_feasible_t = sorted_games[top_k - 1]
    desc_cache: dict[str, set[str]] = {}
    for t in thresholds:
        if t > max_feasible_t:
            continue
        kept = maximal_at_or_above(
            named,
            t,
            graph=graph,
            check_child_games=check_child_games,
            desc_cache=desc_cache,
        )
        if len(kept) >= top_k:
            return t
    return None


def format_pgn(play_uci: tuple[str, ...]) -> str:
    board = chess.Board()
    moves = [chess.Move.from_uci(u) for u in play_uci]
    return board.variation_san(moves)


def write_tsv(path: Path, rows: list[Node]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("rank\tgames\teco\tname\tpgn\n")
        for rank, node in enumerate(rows, 1):
            pgn = format_pgn(node.play_uci)
            f.write(f"{rank}\t{node.games}\t{node.eco}\t{node.name}\t{pgn}\n")


def validate_rows(rows: list[Node], top_k: int) -> None:
    if len(rows) != top_k:
        raise RuntimeError(f"expected {top_k} rows, got {len(rows)}")
    games = [n.games for n in rows]
    if games != sorted(games, reverse=True):
        raise RuntimeError("games are not non-increasing")
    fen4s = [n.fen4 for n in rows]
    if len(set(fen4s)) != len(fen4s):
        raise RuntimeError("duplicate FEN4 in selected book")
    ucis = [n.play_uci for n in rows]
    for i, a in enumerate(ucis):
        for j, b in enumerate(ucis):
            if i != j and is_proper_uci_prefix(a, b):
                raise RuntimeError(
                    f"UCI prefix violation: {format_pgn(a)!r} prefix of {format_pgn(b)!r}"
                )
    for rank, node in enumerate(rows, 1):
        pgn = format_pgn(node.play_uci)
        got = tuple(pgn_to_uci(pgn))
        if got != node.play_uci:
            raise RuntimeError(
                f"rank {rank} PGN roundtrip mismatch: {pgn!r} -> {got} != {node.play_uci}"
            )


def heap_push(
    heap: list[tuple[Any, ...]],
    games: int,
    play_uci: tuple[str, ...],
    fen4: str,
    parent_eco: str,
    parent_name: str,
) -> None:
    heapq.heappush(heap, (-int(games), len(play_uci), play_uci, fen4, parent_eco, parent_name))


def peek_unexpanded(
    heap: list[tuple[Any, ...]], expanded: dict[str, Node]
) -> tuple[Any, ...] | None:
    while heap and heap[0][3] in expanded:
        heapq.heappop(heap)
    return heap[0] if heap else None


def antichain_size(named: list[Node], threshold: int) -> int:
    return len(
        maximal_at_or_above(named, threshold, graph=None, check_child_games=True)
    )


def report_progress(
    *,
    expanded: dict[str, Node],
    heap: list[tuple[Any, ...]],
    stats: HttpStats,
    cache_hits: int,
    tk: int | None,
    last_games: int | None,
    extra: str = "",
) -> None:
    named = sum(1 for n in expanded.values() if n.named)
    top = peek_unexpanded(heap, expanded)
    heap_top = -top[0] if top is not None else None
    msg = (
        f"expanded={len(expanded)} named={named} http_200={stats.ok} "
        f"http_attempts={stats.attempts} cache_hits={cache_hits} "
        f"429s={stats.n_429} heap={len(heap)} heap_top={heap_top} "
        f"last_games={last_games} T_k={tk}"
    )
    if extra:
        msg += f" {extra}"
    print(msg, flush=True)


def estimate_remaining(
    expanded: dict[str, Node],
    heap: list[tuple[Any, ...]],
    top_k: int,
    min_games_hint: int,
    tk: int | None,
    delay: float,
    mean_rtt: float,
) -> dict[str, Any]:
    t_guess = int(tk) if tk is not None else int(min_games_hint)
    cutoff = SAFETY_MARGIN * t_guess
    heap_items = [item for item in heap if item[3] not in expanded]
    heap_games = [-item[0] for item in heap_items]
    heap_qual = sum(1 for g in heap_games if g >= cutoff)
    expanded_qual = sum(1 for n in expanded.values() if n.games >= cutoff)
    named = [n for n in expanded.values() if n.named]
    sizes = {t: antichain_size(named, t) for t in (8095, 7000, 5000, 4000, 3500, t_guess)}
    # Prior investigation: ~800-1500 expansions for k=256. Frontier undercounts
    # because deep children are not queued until their parents expand.
    prior_lo, prior_hi = 800, 1500
    n = len(expanded)
    if tk is not None:
        remaining_lb = heap_qual
        remaining_hi = max(heap_qual, prior_hi - n)
        remaining_mid = max(remaining_lb, (remaining_lb + remaining_hi) // 2)
    else:
        remaining_lb = max(heap_qual, prior_lo - n)
        remaining_hi = max(0, prior_hi - n)
        remaining_mid = max(remaining_lb, (prior_lo + prior_hi) // 2 - n)
    remaining_mid = max(0, remaining_mid)
    remaining_hi = max(remaining_mid, remaining_hi)
    remaining_lb = max(0, min(remaining_lb, remaining_mid))
    per_req = delay + mean_rtt
    return {
        "t_guess": t_guess,
        "cutoff": cutoff,
        "heap_qual": heap_qual,
        "expanded_qual": expanded_qual,
        "heap_size": len(heap_items),
        "heap_top": max(heap_games) if heap_games else None,
        "heap_min": min(heap_games) if heap_games else None,
        "antichain_sizes": sizes,
        "remaining_lb": remaining_lb,
        "remaining_mid": remaining_mid,
        "remaining_hi": remaining_hi,
        "seconds_per_request": per_req,
        "eta_mid_s": remaining_mid * per_req,
        "eta_hi_s": remaining_hi * per_req,
        "named": len(named),
        "need": top_k,
    }


def select_top_k(expanded: dict[str, Node], top_k: int) -> tuple[list[Node], int]:
    named = [n for n in expanded.values() if n.named]
    graph = build_fen_graph(expanded)
    t = largest_threshold(named, top_k, graph=graph, check_child_games=True)
    if t is None:
        raise RuntimeError(
            f"not enough maximal named lines for top_k={top_k} "
            f"(named={len(named)}, expanded={len(expanded)})"
        )
    kept = maximal_at_or_above(named, t, graph=graph, check_child_games=True)
    kept.sort(key=lambda n: (-n.games, -n.ply, n.name))
    if len(kept) < top_k:
        raise RuntimeError(f"maximal set at T={t} has {len(kept)} < top_k={top_k}")
    return kept[:top_k], t


def walk(
    *,
    top_k: int,
    min_games_hint: int,
    max_requests: int,
    client: ExplorerClient,
    cache: MastersCache,
) -> tuple[dict[str, Node], list[tuple[Any, ...]], str, int | None, int]:
    expanded: dict[str, Node] = {}
    heap: list[tuple[Any, ...]] = []
    cache_hits = 0
    tk: int | None = None
    last_games: int | None = None
    expansions_since_tk = 0
    stop_reason = "heap_empty"

    def expand_one(play_uci: tuple[str, ...], fen4: str, parent_eco: str, parent_name: str) -> bool:
        """Expand fen4. Returns False if max-requests forbids a new HTTP fetch."""
        nonlocal cache_hits, last_games, expansions_since_tk
        if fen4 in expanded:
            return True
        cached = cache.get(fen4)
        if cached is not None:
            cache_hits += 1
            resp = {
                "white": cached.get("white") or 0,
                "draws": cached.get("draws") or 0,
                "black": cached.get("black") or 0,
                "opening": cached.get("opening"),
                "moves": cached.get("moves") or [],
            }
            play_used = tuple(str(u) for u in (cached.get("play_uci") or play_uci))
        else:
            if max_requests > 0 and client.stats.ok >= max_requests:
                return False
            resp = client.fetch(play_uci)
            play_used = play_uci
            rec = {
                "fen4": fen4,
                "play_uci": list(play_uci),
                "white": int(resp.get("white") or 0),
                "draws": int(resp.get("draws") or 0),
                "black": int(resp.get("black") or 0),
                "games": total_games(
                    resp.get("white") or 0, resp.get("draws") or 0, resp.get("black") or 0
                ),
                "opening": resp.get("opening"),
                "moves": slim_moves(list(resp.get("moves") or [])),
            }
            cache.put(rec)
        node = node_from_response(fen4, play_used, resp, parent_eco, parent_name)
        expanded[node.fen4] = node
        last_games = node.games
        expansions_since_tk += 1
        for ch in node.children:
            if ch.child_fen4 in expanded:
                continue
            child_uci = node.play_uci + (ch.uci,)
            heap_push(heap, ch.games, child_uci, ch.child_fen4, node.eco, node.name)
        return True

    # Root first (play="").
    if not expand_one((), start_fen4(), "", ""):
        return expanded, heap, "max_requests", tk, cache_hits
    report_progress(
        expanded=expanded,
        heap=heap,
        stats=client.stats,
        cache_hits=cache_hits,
        tk=tk,
        last_games=last_games,
        extra="root",
    )

    while True:
        nxt = peek_unexpanded(heap, expanded)
        if nxt is None:
            stop_reason = "heap_empty"
            break
        if max_requests > 0 and client.stats.ok >= max_requests:
            stop_reason = "max_requests"
            break

        heap_top_games = -int(nxt[0])
        need_tk = expansions_since_tk >= TK_CHECK_EVERY
        if need_tk or (tk is not None and heap_top_games < SAFETY_MARGIN * tk):
            named = [n for n in expanded.values() if n.named]
            graph = build_fen_graph(expanded)
            tk = largest_threshold(named, top_k, graph=graph, check_child_games=True)
            expansions_since_tk = 0

        if tk is not None and heap_top_games < SAFETY_MARGIN * tk:
            stop_reason = f"tk_margin T_k={tk} heap_top={heap_top_games}"
            break
        if min_games_hint > 0 and tk is None and heap_top_games < min_games_hint:
            stop_reason = (
                f"min_games_hint={min_games_hint} heap_top={heap_top_games} (T_k unset)"
            )
            break

        _neg, _ply, play_uci, fen4, parent_eco, parent_name = heapq.heappop(heap)
        if not expand_one(play_uci, fen4, parent_eco, parent_name):
            heap_push(heap, -int(_neg), play_uci, fen4, parent_eco, parent_name)
            stop_reason = "max_requests"
            break

        n_exp = len(expanded)
        if n_exp <= 5 or n_exp % TK_CHECK_EVERY == 0:
            report_progress(
                expanded=expanded,
                heap=heap,
                stats=client.stats,
                cache_hits=cache_hits,
                tk=tk,
                last_games=last_games,
            )

    report_progress(
        expanded=expanded,
        heap=heap,
        stats=client.stats,
        cache_hits=cache_hits,
        tk=tk,
        last_games=last_games,
        extra=f"stop={stop_reason}",
    )
    return expanded, heap, stop_reason, tk, cache_hits


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top-k", type=int, default=256)
    p.add_argument(
        "--out",
        type=Path,
        default=Path("engine/data/masters_prefix_free_top256.tsv"),
    )
    p.add_argument(
        "--cache",
        type=Path,
        default=Path("tmp/lichess_masters_cache.jsonl"),
    )
    p.add_argument("--min-games-hint", type=int, default=3500)
    p.add_argument("--delay", type=float, default=0.4)
    p.add_argument("--token", default=os.environ.get("LICHESS_TOKEN", ""))
    p.add_argument("--max-requests", type=int, default=0)
    p.add_argument(
        "--probe-only",
        action="store_true",
        help="Do not write --out if the walk stops early (still saves --cache).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.top_k < 1:
        print("--top-k must be >= 1", file=sys.stderr)
        return 2
    stats = HttpStats()
    client = ExplorerClient(token=args.token, delay=args.delay, stats=stats)
    cache = MastersCache(args.cache)
    t0 = time.monotonic()
    try:
        expanded, leftover, stop_reason, tk_search, _cache_hits = walk(
            top_k=args.top_k,
            min_games_hint=args.min_games_hint,
            max_requests=args.max_requests,
            client=client,
            cache=cache,
        )
    finally:
        cache.close()
    elapsed = time.monotonic() - t0

    named = [n for n in expanded.values() if n.named]
    if tk_search is None:
        tk_search = largest_threshold(named, args.top_k, graph=None, check_child_games=True)
    est = estimate_remaining(
        expanded,
        leftover,
        args.top_k,
        args.min_games_hint,
        tk_search,
        client.delay,
        stats.mean_rtt,
    )

    print(
        json.dumps(
            {
                "stop_reason": stop_reason,
                "elapsed_s": round(elapsed, 2),
                "http_attempts": stats.attempts,
                "http_200": stats.ok,
                "http_429": stats.n_429,
                "first_429_attempt": stats.first_429_attempt,
                "first_429_retry_after": stats.first_429_retry_after,
                "mean_rtt_s": round(stats.mean_rtt, 3),
                "delay_s": client.delay,
                "expanded": len(expanded),
                "cache_size": len(cache.by_fen4),
                "last_expanded_games": min((n.games for n in expanded.values()), default=None),
                "all_200": stats.n_429 == 0 and stats.ok == stats.attempts and stats.ok > 0,
                **{k: est[k] for k in est},
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        flush=True,
    )
    eta_mid_min = float(est["eta_mid_s"]) / 60.0
    eta_hi_min = float(est["eta_hi_s"]) / 60.0
    print(
        f"PILOT http_200={stats.ok}/{stats.attempts} 429s={stats.n_429} "
        f"first_429={stats.first_429_attempt} retry_after={stats.first_429_retry_after} "
        f"heap_top={est['heap_top']} heap_min={est['heap_min']} "
        f"last_expanded={min((n.games for n in expanded.values()), default=None)} "
        f"remaining~{est['remaining_mid']} ({est['remaining_lb']}..{est['remaining_hi']}) "
        f"eta~{eta_mid_min:.1f}min (hi {eta_hi_min:.1f}min) delay={client.delay}s "
        f"rtt={stats.mean_rtt:.3f}s",
        flush=True,
    )

    stopped_early = stop_reason in {"max_requests"} or stop_reason.startswith("max_requests")
    if args.probe_only and stopped_early:
        print("probe-only: cache saved, --out not written", flush=True)
        return 0
    if args.probe_only and stop_reason != "heap_empty" and not stop_reason.startswith("tk_margin"):
        print(f"probe-only: stop={stop_reason}; cache saved, --out not written", flush=True)
        return 0

    rows, t_final = select_top_k(expanded, args.top_k)
    validate_rows(rows, args.top_k)
    write_tsv(args.out, rows)
    print(
        f"wrote {args.out}  rows={len(rows)}  T={t_final}  "
        f"games={rows[0].games}..{rows[-1].games}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
