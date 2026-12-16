"""FastAPI analysis backend for the web GUI.

Run:  python -m uvicorn server.app:app --reload --port 8000
Optional env vars:
  IMMORTALITE_ZERO_CHECKPOINT  path to a trained .pt checkpoint
  IMMORTALITE_ZERO_DEVICE      cpu | cuda (default: cpu)
  (aliases: IMMORTALITE_ONE_CHECKPOINT / IMMORTALITE_ONE_DEVICE)
"""

from __future__ import annotations

import json
import os
import pathlib
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Literal

import chess
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine._python_mcts import mcts_outcome
from engine.analyze import Analyzer
from engine.encoding import ENCODING_VERSION
from engine._env import env_get

app = FastAPI(title="Immortalite Zero Analysis")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_repo_root = pathlib.Path(__file__).resolve().parent.parent
_default_checkpoint_candidates = (
    _repo_root / "results" / "v2" / "latest.pt",
    _repo_root / "results_v2" / "latest.pt",
    _repo_root / "results" / "immortalite_zero_checkpoints" / "v2" / "latest.pt",
    _repo_root / "results" / "v1" / "latest.pt",
    _repo_root / "results" / "latest.pt",
    _repo_root / "checkpoints" / "latest.pt",
    _repo_root / "results" / "immortalite_zero_checkpoints" / "latest.pt",
    _repo_root / "results" / "immortalite_one_checkpoints" / "latest.pt",
)
_default_checkpoint = next(
    (str(path) for path in _default_checkpoint_candidates if path.exists()),
    str(_default_checkpoint_candidates[0]),
)
_checkpoint = env_get(
    "IMMORTALITE_ZERO_CHECKPOINT",
    "IMMORTALITE_ONE_CHECKPOINT",
) or (
    _default_checkpoint if os.path.exists(_default_checkpoint) else None
)
_device = env_get(
    "IMMORTALITE_ZERO_DEVICE",
    "IMMORTALITE_ONE_DEVICE",
    default="cpu",
) or "cpu"
_analyzer = Analyzer(_checkpoint, device=_device)
_cfg = _analyzer.cfg
_analyze_lock = threading.Lock()
_book_lock = threading.Lock()


class AnalyzeRequest(BaseModel):
    fen: str
    multipv: int = Field(default=5, ge=1, le=20)
    simulations: int | None = Field(default=None, ge=1, le=4096)
    pv_len: int = Field(default=8, ge=1, le=24)
    moves: list[str] | None = None


def _format_checkpoint_label(checkpoint_path: str | None) -> str:
    if not checkpoint_path:
        return "untrained"
    path = pathlib.Path(checkpoint_path)
    parent = path.parent.name
    if parent in {"v1", "v2"}:
        return f"{parent}/{path.name}"
    return path.name


def _checkpoint_status() -> dict:
    trained = bool(_checkpoint and os.path.exists(_checkpoint))
    meta = _analyzer.checkpoint_meta
    return {
        "checkpoint": _checkpoint if trained else "untrained",
        "checkpoint_label": _format_checkpoint_label(_checkpoint) if trained else "untrained",
        "trained": trained,
        "iteration": meta.get("iteration") if trained else None,
        "generation": meta.get("generation") if trained else None,
        "arch": meta.get("arch"),
        "encoding_version": ENCODING_VERSION,
        "device": _device,
        "mcts": {
            "c_puct": _cfg.mcts.c_puct,
            "fpu_reduction": _cfg.mcts.fpu_reduction,
        },
    }


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/app/")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", **_checkpoint_status()}


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    try:
        board = chess.Board(req.fen)
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid FEN")

    if board.king(chess.WHITE) is None or board.king(chess.BLACK) is None:
        raise HTTPException(status_code=400, detail="invalid FEN: missing king")

    if req.moves:
        for uci in req.moves:
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                raise HTTPException(
                    status_code=400, detail=f"illegal or invalid move: {uci}"
                )
            if move not in board.legal_moves:
                raise HTTPException(
                    status_code=400, detail=f"illegal or invalid move: {uci}"
                )
            board.push(move)

    sims = req.simulations if req.simulations is not None else _cfg.mcts.simulations
    pv_len = max(1, min(int(req.pv_len), 24))
    t0 = time.perf_counter()
    with _analyze_lock:
        analysis = _analyzer.analyze(
            board, multipv=req.multipv, simulations=sims, pv_len=pv_len,
        )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "fen": analysis.fen,
        "eval_cp": analysis.eval_cp,
        "win_prob": analysis.win_prob,
        "best_move": analysis.best_move,
        "lines": analysis.lines,
        "elapsed_ms": elapsed_ms,
        "game_over": (
            mcts_outcome(board, claim_draw=_cfg.mcts.claim_draw, in_search_tree=False)
            is not None
        ),
        "simulations": sims,
        "depth": sims,
    }


_EXPLORER_URLS = {
    "masters": "https://explorer.lichess.ovh/masters",
    "lichess": "https://explorer.lichess.ovh/lichess",
}

# fen -> {moves: {san: games}, openings: [(games, eco, name), ...]}
_local_book: dict[str, dict] | None = None


def _normalize_fen(fen: str) -> str:
    parts = fen.split()
    if len(parts) >= 4:
        return " ".join(parts[:4])
    return fen.strip()


def _load_local_book() -> dict[str, dict]:
    """Index prefix-free masters openings by FEN for offline explorer fallback."""
    global _local_book
    if _local_book is not None:
        return _local_book
    with _book_lock:
        if _local_book is not None:
            return _local_book

        book: dict[str, dict] = {}
        csv_path = _repo_root / "tmp" / "masters_prefix_free_top128.csv"
        if not csv_path.is_file():
            csv_path = _repo_root / "tmp" / "masters_prefix_free_top64.csv"
        if not csv_path.is_file():
            _local_book = book
            return book

        import csv

        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    games = int(row.get("games") or 0)
                except ValueError:
                    continue
                pgn = (row.get("pgn") or "").strip()
                if not pgn or games <= 0:
                    continue
                eco = (row.get("eco") or "").strip() or None
                name = (row.get("name") or "").strip() or None
                tokens = [
                    t for t in pgn.replace("\n", " ").split()
                    if t
                    and not t.endswith(".")
                    and t not in {"1-0", "0-1", "1/2-1/2", "*"}
                    and not t.startswith("{")
                ]
                board = chess.Board()
                for san in tokens:
                    key = _normalize_fen(board.fen())
                    entry = book.setdefault(key, {"moves": {}, "openings": []})
                    entry["moves"][san] = entry["moves"].get(san, 0) + games
                    if eco or name:
                        entry["openings"].append((games, eco, name))
                    try:
                        board.push_san(san)
                    except ValueError:
                        break
                key = _normalize_fen(board.fen())
                entry = book.setdefault(key, {"moves": {}, "openings": []})
                if eco or name:
                    entry["openings"].append((games, eco, name))

        _local_book = book
        return book


def _local_explorer(fen: str) -> dict:
    book = _load_local_book()
    entry = book.get(_normalize_fen(fen))
    if not entry:
        return {"opening": None, "white": 0, "draws": 0, "black": 0, "moves": []}

    openings = sorted(entry["openings"], key=lambda x: -x[0])
    opening = None
    if openings:
        _g, eco, name = openings[0]
        opening = {"eco": eco, "name": name}

    moves_out = []
    for san, games in sorted(entry["moves"].items(), key=lambda kv: -kv[1]):
        # Offline book has game counts only — put mass in draws for the W/D/B bar.
        moves_out.append({
            "san": san,
            "uci": None,
            "white": 0,
            "draws": games,
            "black": 0,
            "averageRating": None,
        })
    total = sum(m["draws"] for m in moves_out)
    return {
        "opening": opening,
        "white": 0,
        "draws": total,
        "black": 0,
        "moves": moves_out,
        "source": "local_masters",
    }


@app.get("/explorer")
def explorer(
    fen: str = Query(...),
    database: Literal["masters", "lichess"] = "masters",
) -> dict:
    """Proxy Lichess opening explorer; fall back to local masters book on failure."""
    params: dict[str, str] = {"fen": fen}
    if database == "lichess":
        params["speeds"] = "blitz,rapid,classical"
        params["ratings"] = "1600,1800,2000,2200,2500"
    url = f"{_EXPLORER_URLS[database]}?{urllib.parse.urlencode(params)}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ImmortaliteZero/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
        return _local_explorer(fen)


# Serve the static analysis GUI at /app  ->  http://localhost:8000/app/
_web_dir = _repo_root / "web"
app.mount("/app", StaticFiles(directory=str(_web_dir), html=True), name="web")
