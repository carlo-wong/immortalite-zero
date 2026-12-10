# Training Immortalite Zero on Lightning AI

Self-play on a Lightning AI Studio GPU via `run_train.py`, `run_gate.py`, and `run_train_and_gate.py`. Sibling `results/` and `syzygy345/` folders are reused across sessions.

---

## Workspace layout

```
parent/
├── immortalite-zero/       # git clone (canonical hybrid product)
│   └── lightning-ai/
│       ├── run_train.py
│       ├── run_gate.py
│       ├── run_train_and_gate.py
│       └── paths.py
├── immortalite-zero-python/  # optional archived pure-Python oracle
├── results/                # checkpoints/shards; reused directly
│   ├── latest.pt
│   ├── metrics_training.csv
│   ├── metrics_performance.csv
│   ├── metrics_gates.csv
│   └── ckpt_iter_XXXX.pt
└── syzygy345/              # tablebases; reused directly
```

Build Syzygy locally once:

```bash
python scripts/download_syzygy345.py --out syzygy345
```

---

## Before you start

- Lightning AI account with GPU studio.
- Keep `results/` and `syzygy345/` as **siblings** of the repo; do not rename or copy them.
- Push engine changes to GitHub; `git pull` before `run_train.py`.
- **Native extension required:** build `engine._native` once per studio with `pip install -e . --no-deps` (see Step 1). Do **not** `pip install -r requirements.txt` on Lightning — that can replace the studio CUDA torch.

---

## Step 1 — Studio setup (copy-paste)

A compiled C++ extension (`engine._native`) is required. Running `python lightning-ai/run_train*.py` alone is not enough until this succeeds. Re-run after a fresh studio, env wipe, or C++ changes after `git pull`.

```bash
cd /teamspace/studios/this_studio/immortalite-zero
sudo apt-get install -y build-essential ninja-build python3-dev
pip install -q "cmake>=3.26,<4.0" ninja pybind11 scikit-build-core
pip install -q python-chess numpy tqdm
pip install -q -e . --no-deps
python -c "import torch; from engine import _native; print(torch.__version__, torch.version.cuda, _native.version())"
```

`--no-deps` compiles `cpp/` into `engine._native` without replacing Lightning’s preinstalled CUDA torch. Do **not** `pip install -r requirements.txt` on the studio.

If import fails with a “circular import” message for `_native`, the extension is missing — re-run the block above (not a real circular import).

## Step 2 — Train

Edit `TRAIN` in `lightning-ai/run_train.py` if needed, then:

```bash
cd immortalite-zero
nohup python lightning-ai/run_train.py > ../results/train.log 2>&1 &
tail -f ../results/train.log
```

Or train to the next ×20 milestone **and** gate automatically:

```bash
nohup python lightning-ai/run_train_and_gate.py > ../results/train_and_gate.log 2>&1 &
tail -f ../results/train_and_gate.log
```

Writes `latest.pt`, `metrics_training.csv`, `metrics_performance.csv`, and shards
every iteration to `../results/`. Existing combined metrics are preserved as
`metrics_legacy.csv` when first split. Training survives browser close (~4h
studio limit still applies).

After the job finishes (success or failure), scripts call `Studio().stop()` when `SLEEP_STUDIO=True` in `lightning-ai/studio_sleep.py` (default on), after a **5-minute delay** (`SLEEP_STUDIO_DELAY_SEC`). That ends GPU billing instead of waiting for idle auto-sleep. Set `SLEEP_STUDIO = False` if you are debugging interactively, or `SLEEP_STUDIO_DELAY_SEC = 0` to stop immediately. Requires `pip install lightning-sdk` once per studio (usually preinstalled).

### Current `TRAIN` defaults (v2)

Same recipe as Colab except `selfplay_workers=4` / `gate_workers=4` (Lightning T4 has 4 vCPUs; Colab is 2). Legacy files live in `../results/v1/` (read-only source for one-time shard distillation up to iter 660 and `ckpt_iter_0660.pt` benchmark; falls back to `../results/` if `v1/` does not exist); v2 checkpoints and shards write to `../results/v2/` (override via `IMMORTALITE_ZERO_CKPT_DIR`). See `TRAINING_CHANGELOG.md`.

| Key | Value |
|-----|-------|
| `blocks` / `filters` / `se_channels` | **10 / 128 / 32** (SE-ResNet, 3.35M params) |
| `policy_head` / `value_head` | **`conv`** (`8×8×73`) / **`gap`** (spatial + GAP) |
| `sims` / `fast_sims` / `full_search_prob` | **320 / 48 / 0.35** (KataGo PCR, ~143.2 avg sims/ply; gates stay 100 fixed) |
| `fpu_reduction` | **0.25** (relative FPU; gates keep legacy `-1.0`) |
| `c_puct` / `dirichlet_alpha` / `dirichlet_epsilon` | **1.25** / **0.30** / **0.25** |
| `games` / `concurrency` | **160** / **160** |
| `train_steps` | **350** (~7.2× reuse on ~6.2k PCR samples/iter) |
| `selfplay_workers` / `gate_workers` | 4 / 4 |
| `value_target` / `value_q_ratio` | **`q_z`** / **0.5** (50% root Q + 50% game outcome `z`) |
| `value_coef` / `wdl_head` / `wdl_coef` | **1.0** / `False` / **0.0** |
| `policy_surprise_data_weight` | **0.0** |
| `move_temperature` / `move_temperature_plies` | **4.0** / **10** (sampling only) |
| `random_opening_plies` / `probability` | **1** / **0.30** |
| `resign` | off |
| `replay_buffer` / `replay_window` | **150k** (`--allow-cold-buffer` auto-set for iters `<= 25`) |
| `gate_games` / `gate_sims` / `gate_concurrency` | **256** / **100** / **256** |
| `gate_exploration_moves` / `gate_openings` | 0 / masters (128×2 colors) |
| `lr` / `lr_min` / `lr_total_iters` / `warmup` | **6e-5 → 2e-5** cosine AdamW / **600** / **10** (steps scale with buffer fill) |
| Training span | auto-stops at multiples of 20 (20, 40, …) |
| `RESET_OPTIMIZER` | `False` |

### Gating

In-loop gating is off (`--gate-every 0`). Manual gate:

```bash
# edit CHECKPOINT_A / CHECKPOINT_B in run_gate.py first (defaults: 380 vs 360)
python lightning-ai/run_gate.py
```

Or use Colab cell 6. Gates use the native actor + dual-evaluator path when `engine._native` is built.

**Why `gate_workers` is ignored on the native path:** a strength gate needs **two** nets on GPU. The fast path keeps both evaluators in one process and packs games with `gate_concurrency`. Multi-worker split would either copy both nets into every worker (VRAM) or require dual-net central inference (not built). Self-play multi-worker works because it is a **single** net + central inference. Speed gates with `gate_concurrency`, not more `gate_workers`.

## Step 3 — Sessions and resuming

When a studio ends, **download the updated `results/` folder**.

| Goal | Action |
|------|--------|
| Resume | Re-upload `results/` with `latest.pt`, re-run train |
| Fresh start | Empty `results/` (no `latest.pt`) |

Rotate old `metrics_gates.csv` if upgrading from pre-SPRT recipes.

## Step 5 — Use locally

```bash
python -m engine.inspect_encoding --checkpoint-dir results
python -m uci.uci_engine results/latest.pt
```

Legacy checkpoints that lack `value_target` metadata: resume with an explicit `--value-target root_q` (Lightning’s `run_train.py` already passes it). Mismatched stamped shards (e.g. leftover `q_z`) are skipped on warm-up.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `engine._native` import error | Re-run Step 1 (`pip install -e . --no-deps` + pinned cmake) |
| Syzygy incomplete | All 145 `.rtbw` in `syzygy345/` sibling folder |
| `results/` not found | Sibling of repo, not inside it |
| Slow self-play | Keep `concurrency` = `games`; `selfplay_workers=4` on Lightning (4 vCPUs). Colab bench only tested 2 |
| Slow gates / workers ignored | Expected on native path — raise `gate_concurrency` |
| OOM | Lower `games` and `concurrency` together |

Recipe history: **[TRAINING_CHANGELOG.md](../TRAINING_CHANGELOG.md)**
