# Training recipe changelog

Compatible with Immortalite Zero checkpoints / shards (`ENCODING_VERSION = 2`). New checkpoints and shards stamp `value_target`; when resuming a legacy artifact that lacks that field, pass `--value-target` explicitly (Colab/Lightning already pass `root_q`).

**2026-07-25 cutover:** Immortalite One was renamed to Immortalite Zero (hybrid C++/Python). The pure-Python tree is archived as [`immortalite-zero-python`](https://github.com/carlo-wong/immortalite-zero-python). Colab Drive (`immortalite_zero_checkpoints`) and Lightning sibling `results/` / `syzygy345/` paths are unchanged.

Resume from the listed **start iter** with the `TRAIN` settings below (`colab/train.ipynb` cell 6 or `lightning-ai/run_train.py`). Training-parameter changes were aligned to **every 20 iterations** so each gate compares against a checkpoint trained on the same recipe.

Gates run every 20 iters vs the checkpoint **20 iters ago**. Edit only the `TRAIN` dict when moving to a new row.

| Start iter | Games | Train steps | Concurrency | Workers | Replay | Gate | LR | Notes |
|------------|-------|-------------|-------------|---------|--------|------|-----|-------|
| **0** | 64 | 400 | 64 | 1 | 50k | 64 games, winrate | cosine 6e-4→1e-4 | draw 1/3, 100 sims, resign off |
| **20** | 64 | 400 | 64 | 1 | 50k | 64 | (cosine) | same recipe |
| **40** | 64 | 400 | 64 | 1 | 50k | 64 | (cosine) | same recipe |
| **60** | 64 | 400 | **128** | 1 | **200k** | 64 | (cosine) | MCTS batch throughput |
| **61**† | **128** | **800** | 128 | 1 | 200k | 64 | (cosine) | scale games + steps with concurrency |
| **80** | 128 | 800 | 128 | 1 | 200k | 64 | **~6e-4 flat** | resume from `ckpt_iter_0080` |
| **100** | 128 | 800 | 128 | 1 | 200k | 64 | **2.5e-4 flat** | consolidate after hot LR |
| **120** | 256 | 1600 | 256 | 1 | 200k | 512 SPRT | 2.5e-4 flat | scale-up trial; reverted at 122 |
| **122** | **128** | **800** | **128** | **1** | 200k | **128 SPRT** | 2.5e-4 flat | faster s/game; gate cap matches batch |
| **161**‡ | **128** | **800** | **128** | **1** | **120k** | **128 SPRT** | **5e-4→2e-4** (161–196) | Phase 2A — **reverted** (regressed ~69 Elo vs 160); shards/checkpoints 161–180 removed |
| **161**§ | **128** | **800** | **128** | **1** | **200k** | **256 SPRT** | **2.5e-4 flat** | rewind to `ckpt_iter_0160`; 200 sims only; resign off — **reverted** (one-hot policy targets from c_scale=1.0 bug + worst-child root-Q bug; iters 161–180 discarded) |
| **161**¶ | **128** | **800** | **128** | **2** | **200k** | **128 games** | **2.5e-4 flat** | claim_draw off in search — **reverted** (17× repetition draws corrupted value targets; gate 180 vs 160 −112 Elo FAIL; iters 161–180 discarded) |
| **161** | **128** | **800** | **128** | **2** | **200k** | **128 games** (Elo CI) | **2.5e-4 flat** | **100 sims**; resign off; **claim_draw on** in search; **value_target=root_q** (per-ply MCTS Q); Gumbel c_scale 0.1 + root-Q fixes; encoding vectorized |
| **241** | **128** | **800** | **128** | **2**/4 | **200k** | **128 games** (Elo CI) | **2.5e-4 flat** | same as 161 + **move_temperature=4.0** for first **10** plies (sampling only); log `metrics_first_moves.csv`; **100 sims** |
| **261** | **128** | **800** | **128** | **2**/4 | **200k** | **128 games** (Elo CI), **gate_sims=100** | **2.5e-4 flat** | same as 241 + **self-play sims 150** (gate stays 100); keep T=4 / 10 plies |
| **321** | **128** | **800** | **128** | **2**/4 | **200k** | **128 games** (Elo CI), **gate_sims=100** | **2.0e-4 flat** | same as 261; LR step-down 2.5e-4 → 2.0e-4 |
| **341** | **128** | **800** | **128** | **2**/4 | **200k** | **128 / 256 games** (Elo CI), **gate_sims=100** | **1.5e-4 flat** | same as 321; LR 2.0e-4 → 1.5e-4; gate **360 vs 340** PASS @256 (+45 Elo, LB +6.4) |
| **361** | **128** | **800** | **128** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | same as 341; LR → 1.0e-4; **no ply cap**; gate **380 vs 360** PASS (+67 Elo) |
| **381** | **128** | **800** | **128** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | **`value_target=q_z` @0.5** — **reverted** (gate 400 vs 380 FAIL −92 Elo; cold buffer + α shock) |
| **381**¶ | **128** | **1200** | **128** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | rewind 380; `root_q`; **train_steps→1200** — **weak** (gate 400 vs 380 INCONCLUSIVE +18 Elo; grads hotter) |
| **381**‖ | **128** | **800** | **128** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | rewind 380; `root_q`; steps **800**; **`value_coef=1.5`**; gate **400 vs 380** PASS (+67 Elo); **401–420** INC vs 400 — not kept |
| **401** | **128** | **800** | **128** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | rewind 400; `root_q`; **`value_coef` 1.5→1.0** — INC ~0.51 vs 400; not kept |
| **401**¶ | **128** | **800** | **128** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | rewind 400; **`policy_surprise_data_weight=0.5`** — INC near FAIL (−38 Elo); not kept |
| **401**‖ | **128** | **800** | **128** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | rewind 400; surprise **off**; **sims 150→200** (games/steps held); next gate **420 vs 400** |
| **481** | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | games 128→160 (steps held); gate **500 vs 480** PASS (+63 Elo) |
| **501** | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **1.0e-4 flat** | **`c_puct` 1.5→1.25** (gates keep 1.5); gate **520 vs 500** soft PASS (+41 Elo) |
| **521** | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **7.5e-5 flat** | one TRAIN knob: **LR / lr_min 1.0e-4→7.5e-5**; hold games/sims/c_puct/buffer; gate **540 vs 520** hard PASS (+84 Elo) |
| **541**¶ | **160** | **800** | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **7.5e-5 flat** | buffer/window 200k→150k — **discarded** (White first-move collapse; c2c4→~0.61 at tip 560; iters 541–580 removed from metrics) |
| **561**¶ | **160** | **800** | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **7.5e-5 flat** | `dirichlet_epsilon` 0.25→0.30 — **discarded** (diversity worsened; archived) |
| **561**§ | **160** | **800** | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **7.5e-5 flat** | `move_temperature` 4→5 — **discarded** (diversity still CRITICAL; lag tip erosion vs 520) |
| **561**‖ | **160** | **800** | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **7.5e-5 flat** | `random_opening_plies=1` — **discarded** (startpos sample starvation; gate 580 vs 560 −20 Elo INC) |
| **541** | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **5e-5 flat** | rewind tip **540**; restore buffer **200k** / `random_opening_plies=0`; one TRAIN knob: **LR / lr_min 7.5e-5→5e-5**; next gate **560 vs 540** |
| **561**¶¶ | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **5e-5 flat** | `dirichlet_alpha` **0.30→0.15** (ε held 0.25) — **discarded** (diversity CRITICAL: H≈1.64 / c2c4≈0.59 / 20/20 top1; gate **580 vs 560** +12 Elo INC; metrics 561–580 cleared) |
| **561** | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **5e-5 flat** | resume tip **560**; restore `dirichlet_alpha` **0.30** (**hygiene**, not a new knob); HOLD LR **5e-5** / sims **200** / buffer **200k**; washout canary then recovery block; next gate **580 vs 560** |
| **621** | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **5e-5 flat** | AZ-native mixture: `random_opening_plies=1` @ probability **0.30** (no human book); hold sims **200** / LR / buffer |
| **661**¶ | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **5e-5 flat** | sims **200→250** — **discarded** (soft-dud: 680vs660 −15 Elo INC + lag 680vs640 INC; metrics **661–680** cleared) |
| **661**¶¶ | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **5e-5 flat** | WDL coef **0.25** + one-time Adam — **discarded** (soft-dud: 680vs660 **−17.66 Elo INC**, lag 680vs640 INC; metrics **661–680** cleared) |
| **661**§ | **192** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **5e-5 flat** | games **160→192** — **discarded** (soft_dud: 680vs660 **+28.56 Elo INC**, lag **680vs640 INC** did not clear −40; metrics **661–680** cleared) |
| **661** | **160** | **800** | **160** | **2**/4 | **200k** | **256 games** (Elo CI), **gate_sims=100** | **7.5e-5 flat** | manual rewind tip **660**; **WDL off**; games restored **160**; LR 5e-5→7.5e-5 — **discarded** (FAIL −36.8 Elo vs 660 & 640; confirms 8×96 trunk capacity plateau) |
| **v2-0** | **160** | **350** (buffer-scaled) | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup) | **v2 cutover** (`immortalite_zero_checkpoints/v2` / `results/v2`): **10×128 SE-ResNet** (`se=32`, `policy=conv` `8×8×73`, `value=gap`, **3.35M params**), warm-started via `scripts/distill_shards.py` from `v1/` shards `<= 660` (**+163 Elo** over legacy 660 before RL!), **KataGo PCR** (`320/48 @ 0.35`), **FPU 0.25**, **`value_target=q_z` @ 0.5**, buffer-scaled `train_steps` during warm-up; **Block 1 (`20 vs 0`)** PASS **+123.0 Elo** (`20 vs legacy 660` **+201.9 Elo**); **Block 2 (`40 vs 20`)** INC **+28.6 Elo** (`40 vs 0` PASS **+80.1**, `40 vs legacy 660` PASS **+300.8 Elo**; steady-state `grad_norm` drifted to `14.3` / `62%` clipped) |
| **v2-41**† | **160** | **350** | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **cosine 4e-5→1.5e-5** AdamW (600 iters, 10 warmup) | **Block 3 attempt 1 — discarded** (`60 vs 40` **−5.4 Elo INC**, `60 vs 20` **+8.1 INC**, `60 vs legacy 660` dropped **+300.8→+211.4**): `--reuse-tree` left pre-noise `N`/`Q` in promoted roots (drowning Dirichlet, inflating Gumbel `σ`, collapsing target `H(π)` by −25%, and turning PCR fast plies into 0-sim PV playback), driving `policy_loss` `+0.10`, `grad_norm ≥ 40` spikes 10×, and `1.g3` opening drift; GPU inference speedups (`channels_last` + `CudaBatchExecutor`) were verified clean and kept; rewind tip to `v2/ckpt_iter_0040.pt` & drop `samples_iter_0041..0060.npz` |
| **v2-41** | **160** | **350** | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=25`** | **Block 3 clean retry (from `ckpt_iter_0040.pt`):** **`reuse_tree=False`**, **`lr=6e-5→2e-5`**, **`grad_clip=25`**, plus lossless **BN-folded pure-FP16 `FusedChessNet`** + zero-dead-wait broker (**~185s/iter**, 1.6× faster than Block 2). Gates: `60 vs 40` **+34.0 Elo INC** (`110-61-85`, LOS 96.4%), `60 vs 20` **+28.6 Elo INC**, `60 vs legacy 660` **+268.4 Elo PASS** (within noise of 40's +300.8). Forensic pass diagnosed 3 root causes of the Block 2–3 stall: PCR 48-sim `z` poisoning `q_z` endgames (`8-19` long TB) + 3.2× data starvation (`5.6k/iter`, 27-iter replay), `improved_policy` filling unvisited FPU moves with raw `root_value` + min-max distortion, and 51-bin HL-Gauss trunk gradient dominance (`2:1` vs policy) |
| **v2-61**† | **160** | **600** (buffer-scaled 61–70) | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=10`**, **`value_coef=0.5`** | **v2.1 experiment — discarded** (`80 vs 60` **−9.5 Elo INC**, `80 vs 40` **−29.9 Elo INC**, LOS `5.4%`; `80 vs legacy 660` fell **+268.4→+153.1**, `p=2.4e-4`, draws `17.2%→28.1%`, TB win conversion `18-35` vs 40): two regressions in `ad3de58`: (1) `value_target=root_q` discarded all game + Syzygy TB outcomes (TB probes live outside MCTS) and cold-bootstrapped `V_θ` on its own 200-sim Q, collapsing `value_std` `0.739→0.529` while faking `sign_acc` `0.824→0.927`; (2) `gumbel_c_scale=0.25` created a positive-feedback policy sharpening loop (`policy_entropy` fell monotonically `2.043→1.385`, `ρ=-1.000`). Uniform 200-sim data throughput (~17.9k samples/iter) and `v_mix` completion math were verified sound |
| **v2-41**‡ | **160** | **600** | **160** | **2**/4 | **150k** | **256 games** (Elo CI), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=25`**, **`value_coef=1.0`** | **v2.2-clean experiment — discarded (hard FAIL)** (`60 vs 40` **−85.9 Elo FAIL**, `63–68–125`, LOS `10⁻⁶`, `40–79 ply checkmates 10W–54L / −210 Elo`; `60 vs 20` **−42.3 Elo FAIL**; `60 vs legacy 660` plunged **+300.8→+187.3**, `−113.6 Elo`): keeping `q_z@0.5`, `value_coef=1.0`, `grad_clip=25`, and `minmax@0.10` proved `root_q` and `c_scale=0.25` were NOT the sole causes of v2.1's collapse. Only two changes differed from winning `496ba45` (`+34 Elo`): (1) **`v_mix` completion** cut unvisited legal-move mass `10%→4%`, removing the implicit entropy anchor and collapsing `policy_entropy` monotonically `2.10→1.55` (`r=−0.98`, effective moves `8.2→4.7`, blinding MCTS to middlegame tactics); (2) **dropping peak search `320→200` + raising `train_steps 350→600`** downgraded recorded tactical depth by 37.5% (pushing `value_loss` *up* `2.235→2.343` vs `496ba45`'s `2.235→2.110`) and accelerated the entropy collapse |
| **v2-41**§ | **160** | **350** | **160** | **2**/4 | **150k** | **512 games** (pentanomial Elo CI + wave SPRT), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=25`**, **`value_coef=1.0`** | **v2.3-proven recovery (from `ckpt_iter_0040.pt`, all-time legacy-660 peak `+300.8 Elo`):** exact revert to the proven **`496ba45`** RL recipe (`PCR 320/48 @ 0.35`, `train_steps=350`, proven min-max `c_scale=0.10`, `value_target=q_z @ 0.5`, `value_coef=1.0`, `grad_clip=25`, `reuse_tree=False`) + Fishtest pentanomial SPRT/CI & top-256 masters book (`gate_games=512`). Superseded by clean-slate **`v2.4-wdl-football`** below (archive old `v2/` → `v2_archive/` before running) |
| **v2.4-0** | **160** | **500** (buffer-scaled) | **160** | **2**/4 | **150k** | **512 games** (pentanomial Elo CI + wave SPRT), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (no decay on BN/bias, 600 iters, 10 warmup), **`grad_clip=10`**, **`value_coef=1.5`** | **Clean-slate `v2.4-wdl-football` (fresh WDL distillation from read-only `v1/` shards `<= 660`):** primary 3-class **WDL head** (`wdl_head=True`, `wdl_coef=0.0`, `value_target=wdl_q_z @ 0.5`, empirically calibrated `value_coef=1.5` for ~1:1 trunk grad RMS), **exact Football 3-1-0 MaxN search contempt** (`draw_penalty=1/3`, `football_contempt=True` — both sides score `P(W) - P(L) - P(D)/3` in search while `(W, D, L)` backups, `wdl_q_z` labels, gates, and `/analyze` stay pure zero-sum chess), **C++ & Python MCTS bug fixes** (`mcts_outcome` drops false 1-move 50-move/3-fold look-ahead + adds in-tree 2-fold repetition stop, `root.N=1` fixes sim-#1 argmax-0 bug, unvisited-Q clamp `min(root_value, max_visited_q)` in `improved_policy`), **uniform 200-sim MCTS** (PCR off, `fast_sims=0 / full_search_prob=1.0`, ~18k samples/iter, `train_steps=500`), **blunder-free visit sampling** (`sample_from_visits=True`, `exploration_moves=24`, `move_temperature=1.0` for 16 plies, `root_policy_temp=1.25`, `random_opening_plies=1 @ 0.15`), matched gate search (`c_puct=1.25`, `fpu_reduction=0.25`, `draw_contempt=0.0`), and BN-fused pure-FP16 WDL `FusedChessNet` + mixed-gen WDL-vs-scalar gating. **Block 1 (`20 vs 0`)** PASS **+72.3 Elo** (`277–63–172`, LOS `1.000`); **`20 vs legacy 660`** PASS **+331.9 Elo** (`214–18–24`, `87.1%`, new all-time project peak) |
| **v2.4-21** | **160** | **500** | **160** | **2**/4 | **150k** | **512 games** (pentanomial Elo CI + wave SPRT), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=10`**, **`value_coef=1.5`** | **`v2.4.1-ply0-diversity` (resumed from `v2/ckpt_iter_0020.pt`):** same recipe + **ply-0-only** `opening_root_policy_temp=2.5` (`opening_root_policy_plies=1`) during noisy self-play to break `1. c4` crowding (~71–78% of free games) and close White's −8.4 pp gate lag with zero human book and zero changes to plies 1+, stored `clean_priors`, or gates. **Block 2 (`40 vs 20`)** PASS **+28.6 Elo** (`40 vs 0` **+115.4**, `40 vs legacy 660` **+335.0**). **Block 3 (`v2.4.3-pingpong-seedfix`, iters 41–60):** added in-process 2-batch CUDA ping-pong (`selfplay_workers=1`, disjoint slot seeds `[s0, s0+n0)` / `[s0+n0, s0+N)`, +30% throughput to ~2,544 games/hr); **`60 vs 40`** PASS **+41.6 Elo** (LOS 99.81%), **`60 vs 20`** PASS **+57.5 Elo** (LOS 99.99%), **`60 vs legacy 660`** PASS **+328.9 Elo** (after discarding `v2.4.2` seed-collision attempt) |
| **v2.4-61**† | **160** | **500** | **160** | **1** | **150k** | **512 games** (pentanomial Elo CI + wave SPRT), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=10`**, **`value_coef=1.5`** | **Block 4 attempt 1 (`v2.4.3`, iters 61–80) — discarded:** `80 vs 60` **−2.7 Elo INC**, `80 vs 40` **+4.1 Elo INC**, `80 vs legacy 660` dropped **+328.9→+250.3 (−78.6 Elo)**: keeping `opening_root_policy_temp=2.5` on past iter 60 flattened all 20 ply-0 priors under Football `improved_policy`, starving main lines (`main_share` fell `57.8%→32.8%`, `1.d4` disappeared, `1.e4` fell to `~1%`, `1.b3`/`1.e3` took `37%` combined → `−11.4 pp` on `1.d4` masters lines) and tightening `policy_entropy` to `1.522`; rewind to `ckpt_iter_0060.pt` & drop `samples_iter_0061..0080.npz` |
| **v2.4-61**‡ | **160** | **500** | **160** | **1** | **150k** | **512 games** (pentanomial Elo CI + wave SPRT), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=10`**, **`value_coef=1.5`** | **Block 4 attempt 2 (`v2.4.4-no-ply0-temp`, iters 61–80) — superseded:** disabling `opening_root_policy_plies=0` recovered `80 vs 40` PASS (**+37.5 Elo**) and `80 vs legacy 660` PASS (**+335.0 Elo**), but `80 vs 60` was uneven (**+19.0 Elo INC**, White `57.4%` vs Black `48.1%`, `1.d4 −11.7 pp`, `1.Nf3 −15.0 pp`), `value_sign_acc` fell `0.771→0.758`, and startpos *still* collapsed to **`1.b3` (72% at iter 80)**. Empirical audit on all 80 shards + live 200-sim MCTS proved two interacting root causes: (1) Football `draw_penalty=1/3` (`W−L−D/3`) inverted startpos rankings (penalizing higher-draw `1.c4`/`1.Nf3` beneath lower-draw `1.b3`/`1.e3` despite 86–89% decisive games); (2) `cpp/mcts.cpp` min-max `improved_policy` divided tiny `span≈0.036` (`σ≈15`) to wipe `#1`-visited `c2c4` to `0.0000` in 33% of plies while `unvisited_q=min(root_u_d, max_visited_q)` gave 0-visit moves `qn=1.0` in 71% of plies (leaking 15.3% mass to unvisited moves) |
| **v2.4-51** | **160** | **500** | **160** | **1** | **200k** | **512 games** (pentanomial Elo CI + wave SPRT), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=10`**, **`value_coef=1.5`** | **`v2.4.5-zero-sum-visits` (resumed from cleanest pre-drift `v2/ckpt_iter_0050.pt`, buffer `40..50`):** pure zero-sum search (`draw_penalty=0.0`, `football_contempt=False`, matching AlphaZero / Lc0 v0.30+ / KataGo), AlphaZero normalized root visit-count policy targets **`policy_target=visits`** (`N / sum N`, zero min-max Q blowup, 0.0% unvisited leak, healthier `H`), widened `replay_buffer=200k` (~11 iters), and `random_opening_plies=1 @ 0.30` (pure zero-knowledge uniform ply-1 coverage, excluded from ply-0 policy targets). **Iters 51–60 gates:** **`60 vs 40`** PASS **+61.0 Elo** (`267–67–178`), **`60 vs 20`** PASS **+63.1 Elo**, **`60 vs legacy 660`** PASS **+424.1 Elo** (`230–11–15`, new all-time project peak!) |
| **v2.4-61**§ | **160** | **500** | **160** | **1** | **200k** | **512 games** (pentanomial Elo CI + wave SPRT), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=10`**, **`value_coef=1.5`** | **`v2.4.5` iters 61–80 — discarded:** `80 vs 60` **−5.4 Elo INC** (`217–70–225`), `80 vs 40` **+60.3 Elo**, `80 vs legacy 660` **+390.2 Elo**; root cause proven via shard variance + live MCTS ablation: holdover `root_policy_temp=1.25` + `policy_target=visits` flattened the prior every iter (`H: 1.323→1.504`), blowing up `H(pred)` to `2.07` / `startpos H(E[pi])=2.33` and dropping `top1` `0.628→0.551`, canceling out real value/WDL gains (`wdl_acc 0.704→0.737`, TB wins `57–50` vs checkmates `160–175`); rewind to `ckpt_iter_0060.pt` & drop `samples_iter_0061..0080.npz` |
| **v2.4-61** | **160** | **500** | **160** | **1** | **200k** | **512 games** (pentanomial Elo CI + wave SPRT), **gate_sims=100** | **cosine 6e-5→2e-5** AdamW (600 iters, 10 warmup), **`grad_clip=10`**, **`value_coef=1.5`** | **`v2.4.6-root-temp-1` (resumed from `v2/ckpt_iter_0060.pt`):** one TRAIN knob **`root_policy_temp: 1.25 → 1.0`** (live ablation flips the policy operator from `+0.181` flattening to `−0.068` gentle sharpening, `top1 0.566→0.644`) + automatic per-gate PGN recording (`gate_games/gate_*.pgn`). Hold `policy_target=visits`, `draw_penalty=0.0`, `football_contempt=False`, `replay_buffer=200k`, `sims=200`, `games=160`, `train_steps=500`, `random_opening_probability=0.30` |

**Current row (v2.4-61 / `v2.4.6-root-temp-1`):** resumed from `v2/ckpt_iter_0060.pt`. Primary 3-class **WDL head** (`wdl_head=True`, `wdl_coef=0.0`, `value_target=wdl_q_z @ 0.5`, `value_coef=1.5`), pure zero-sum search (`draw_penalty=0.0`, `football_contempt=False`), AlphaZero normalized root visit-count policy targets (`policy_target=visits`), uniform `sims=200` (`fast_sims=0`, `full_search_prob=1.0`), `games=160`, `train_steps=500`, `replay_buffer=200k`, `sample_from_visits=True`, `exploration_moves=24`, `move_temperature=1.0` (16 plies), **`root_policy_temp=1.0`** (pure AlphaZero/Lc0 root prior; `1.25` + visits caused a policy-flattening loop), `opening_root_policy_plies=0`, `random_opening_plies=1 @ 0.30`, `c_puct=1.25`, `fpu_reduction=0.25`, `grad_clip=10.0`, `lr=6e-5→2e-5` (AdamW no decay on BN/bias), in-process 2-batch CUDA ping-pong (`selfplay_workers=1`), BN-folded pure-FP16 WDL `FusedChessNet`, and automatic per-gate PGN recording (`gate_games/gate_*.pgn`). Manual gates (**512-game cap**, 256 prefix-free Lichess Masters lines × 2 colors, Fishtest pentanomial SPRT + CI, 2×256 wave early-stop, `c_puct=1.25`, `fpu_reduction=0.25`, `draw_contempt=0.0`): **Cell 6 (adjacent)**, **Cell 7 (lag)**, and **Cell 8 (`vs legacy 660` cross-gen WDL-vs-scalar)**.

---

## v2 Failure Postmortems — Do Not Retread

Every v2 regression happened when we changed the RL algorithm away from the proven `496ba45` recipe (which gained Elo on every single block `0→20→40→60`). Record of all failed experiments so we never repeat them:

| Version | What changed vs proven `496ba45` | Observed gate failure | Training symptom | Exact root cause | Permanent guardrail |
|---|---|---|---|---|---|
| **`v2.0` B3 attempt 1** (`6797aba`, iters `41–60`) | Enabled `--reuse-tree` + dropped `lr 6e-5→4e-5` | `60 vs 40` **−5.4 Elo INC**; `60 vs 660` **+300.8→+211.4** (`−89 Elo`) | `policy_loss` `+0.10`, `grad_norm ≥ 40` spikes 10×, `1.g3` opening drift | Promoted subtrees kept pre-noise `N`/`Q`, drowning Dirichlet noise, inflating Gumbel `σ`, collapsing target `H(π)` −25%, and turning 48-sim PCR fast plies into 0-sim PV playback | **Never enable `--reuse-tree`** without resetting root `N`/`W` and gating off PCR fast plies |
| **`v2.1-clean`** (`ad3de58`, iters `61–80`) | 5 simultaneous changes: `PCR off` (`sims 320→200`), `train_steps 350→600`, **`value_target=root_q`** (cold buffer), **`value_coef=0.5`**, **`v_mix` + raw-Q `c_scale=0.25`** | `80 vs 60` **−9.5 Elo**; `80 vs 40` **−29.9 Elo** (LOS 5.4%); `80 vs 660` **+268.4→+153.1** (`−115 Elo`, `p=2.4e-4`); `tablebase_win 18–35` vs 40 | `value_std` collapsed **`0.74→0.53`**, fake `sign_acc 0.82→0.93`, `policy_entropy` crashed **`2.04→1.38`** (`ρ=−1.000`) | (1) `root_q` discarded all game + Syzygy TB outcomes (TB probes live outside MCTS) and cold-bootstrapped `V_θ` on itself; (2) `c_scale=0.25` + `v_mix` drove runaway policy-entropy collapse | **Never drop outcome `z`** (`keep value_target=q_z`), **never raise `gumbel_c_scale > 0.10`**, and **never change >1 RL knob at once** |
| **`v2.2-clean`** (`10dd87c`, iters `41–60`) | Kept `q_z@0.5`, `value_coef=1.0`, `grad_clip=25`, `minmax@0.10`; changed ONLY **`v_mix` completion** + **PCR off (`sims 320→200`, `train_steps 350→600`)** | `60 vs 40` **−85.9 Elo FAIL** (`63–68–125`, LOS `10⁻⁶`); `60 vs 20` **−42.3 Elo FAIL**; `60 vs 660` **+300.8→+187.3** (`−114 Elo`); **`40–79 ply checkmates 10W–54L` (−210 Elo)** | `policy_entropy` crashed **`2.10→1.55`** (`r=−0.98`, never stopped; effective moves `8.2→4.7`); **`value_loss` worsened `2.235→2.343`** (vs `496ba45` `2.235→2.110`) | (1) `v_mix` cut unvisited legal-move mass `10%→4%`, stripping the implicit legal-move entropy floor that held `H(p)≈2.10` and blinding MCTS to middlegame tactics; (2) dropping peak search `320→200` downgraded tactical teacher depth by 37.5% while 600 steps/iter accelerated the collapse | **Never replace proven `old_minmax` with `v_mix`**, **never downgrade peak `sims` (`320→200`)**, and **never mistake a 256-game `+30 Elo INCONCLUSIVE` for a stall** |

**What actually works (proven `496ba45` baseline):** `PCR 320/48 @ 0.35`, `train_steps=350`, `value_target=q_z @ 0.5`, `value_coef=1.0`, `grad_clip=25`, `old_minmax @ 0.10`, `reuse_tree=False`, `fpu_reduction=0.25`, `c_puct=1.25`, `lr=6e-5→2e-5`. Only future scaling levers to consider *after* 2+ clean blocks: scale **compute**, not RL formulas (`games: 160→240`, `fast_sims: 48→64`, `sims: 320→400`, or `gate_games: 256→512`).

Resume keeps **checkpoint net architecture** (legacy `8×96 FC` and v2 `10×128 SE-Conv-GAP` coexist with full cross-generation gating compatibility under `ENCODING_VERSION = 2`).

---

## Major changes by start iter

### Iter 0 — baseline recipe

- Flat `TRAIN` dict in Colab; resume-on-by-default from `latest.pt`.
- **64 self-play games** per iteration, **400 train steps**, **128 batch** (~6× sample reuse).
- **100 MCTS sims** per move (training and gates); no sim ramp.
- **Draw penalty 1/3** in self-play (football 3-1-0); gates use normal WDL (draw contempt 0).
- **Resign off** during self-play and gates.
- **Syzygy** adjudication in self-play and gate matches.
- **Cosine LR** from 6e-4 down toward 1e-4 over the schedule horizon.
- **50k replay** buffer/window; grows to cap as shards accumulate.
- Auto-gate every 20 iters vs checkpoint 20 iters ago; **64 games**, winrate thresholds (~0.55 / 0.45).

### Iter 20 / 40 — hold steady

- No `TRAIN` dict changes; LR continues on the cosine schedule.
- Lets each 20-iter gate block compare nets trained on identical data scale.

### Iter 60 — throughput (label recipe unchanged)

- **Concurrency 128** so MCTS batches full GPU width while still playing 64 games/iter.
- **Replay buffer/window 200k** — more history without changing how positions are labeled.
- MCTS batching optimizations in the engine (faster eval throughput).
- Still 64 games / 400 steps until the scale-up row below.

### Iter 61 — data scale-up

- **128 games** and **800 train steps** scaled together with concurrency 128.
- Keeps ~6× sample reuse (more games → proportionally more train steps).
- Replay stays at 200k (~12 iters of history at 128 games/iter before later changes).

### Iter 80 — LR reset from anchor checkpoint

- Resume from **`ckpt_iter_0080`** with LR raised to a **flat ~6e-4** (end of previous cosine was too cold).
- Same 128 / 800 / 200k otherwise; grad clip 10.
- Intended as a consolidation block before the next LR drop.

### Iter 100 — cooler flat LR

- **LR and lr_min both 2.5e-4** — effective rate stays constant (no cosine decay).
- Same games, steps, replay, and 64-game winrate gates.
- Policy was still improving but loss/noise suggested the hotter 6e-4 block had run its course.

### Iter 120 — 256-game scale-up (reverted at 122)

- **256 games / 1600 train steps** — trial; ~17% slower per game vs 128 on T4 (see iter 121 metrics).
- **`selfplay_workers: 1`**, **`concurrency: 256`**, SPRT cap 512.

### Iter 122 — back to 128 + smaller SPRT cap

- **128 games / 800 train steps**, **concurrency 128**, **`selfplay_workers: 1`** — best measured s/game on single GPU.
- Gate cap **128**; LR 2.5e-4 flat; replay 200k (~12 iters at 128 games); draw 1/3; resign off; gate sims 100.

### Iter 161 — Phase 2A (reverted)

- Bundled LR warm restart, optimizer reset, and 120k replay — gate 180 vs 160 **−69 Elo**; training metrics improved but strength collapsed (entropy collapse). Run discarded; resume from **`ckpt_iter_0160`**.

### Iter 161 — sims 200 experiment (reverted)

- Rewind to **`ckpt_iter_0160`**; delete shards/checkpoints/metrics for iters 161–180.
- **Only change vs 141–160 recipe:** self-play and gate **200 MCTS sims** (was 100).
- **256-game SPRT cap** (was 128) for tighter gate estimates.
- **200k replay**, **2.5e-4 flat LR**, resign off, optimizer state preserved.

### Iter 161 — bug-fix restart with claim_draw=False (reverted)

- **Sims-200 run discarded:** two bugs introduced by the Jul 6 fix commit corrupted training targets. (1) Gumbel improved-policy collapsed to one-hot because `gumbel_c_scale` was set to 1.0 instead of 0.1 (argmax sigma dominates). (2) `searched_root_q` returned the worst child's value instead of the visit-weighted mean, corrupting truncation value labels. Both bugs are now fixed with regression tests.
- Rewound to **`ckpt_iter_0160`** with **100 sims**, workers **2**, vectorized encoding, Gumbel c_scale 0.1 + root-Q fixes.
- **`claim_draw=False` in MCTS search** (intended as a speedup) made search blind to threefold/fifty-move draws while the game loop still adjudicated them → 17× more repetition draws, corrupted value targets (−1/3 on winning positions), value_std collapse, gate 180 vs 160 **−112 Elo FAIL**.
- **Third discard of iters 161–180.** Resume from **`ckpt_iter_0160`**.

### Iter 161 — claim_draw restored (superseded by root_q labels)

- Same recipe as the bug-fix restart **except** search keeps **`claim_draw=True`** (Config default; no train.py override).
- Gate logging uses **Elo 95% CI verdict** (PASS if lower bound > 0, FAIL if upper bound < 0, else INCONCLUSIVE) — no H₀/H₁ LLR columns in `metrics_gates.csv`.
- **Resignation off**; workers 2; 200k replay; 2.5e-4 flat LR; 100 sims.

### Iter 161 — value_target=root_q

- **One change** vs claim_draw-restored recipe: self-play value labels use per-ply **`searched_root_q`** (`--value-target root_q`) instead of terminal game outcome (±1 / −draw_penalty).
- Policy targets unchanged (Gumbel improved policy). Search still uses `draw_contempt = draw_penalty` and `claim_draw=True`. Gates unchanged (WDL outcomes).
- Wired in `colab/train.ipynb` and `lightning-ai/run_train.py` TRAIN dicts.
- Abort watch: `value_std` should rise or stay high (not collapse toward 0); threefold count must stay ~2/128; do not trust train loss alone.

### Iter 241 — move temperature

- Same recipe as root_q row, plus early-ply **move sampling temperature T=4 for first 10 plies** (`--move-temperature 4 --move-temperature-plies 10`).
- Sampling only during exploration plies; stored policy targets stay untempered. Gate exploration / gate temperature unchanged.
- Each self-play iter appends `metrics_first_moves.csv`:
  `iter,n,entropy,top1..top5_uci/share,main_share,flank_share`
  (`main`={e4,d4,Nf3,c4}; `flank`=wing/fianchetto set). An older CSV header is rotated to
  `metrics_first_moves_legacy.csv` on first write after upgrade.

### Iter 261 — self-play sims 150

- Same as 241 (T=4 / 10 plies, root_q, claim_draw on) except **self-play `--sims 150`**.
- **`gate_sims` stays 100** for lag-20 Elo-CI gates (comparable protocol).
- Rationale: first-move diversity recovered under T=4; gate Elo near 128-game noise floor — raise search depth for stronger training targets without jumping to 200.
- Lightning: `lightning-ai/run_train.py` or combined `lightning-ai/run_train_and_gate.py` (train to next ×20, then gate vs −20).

### Iter 321 — LR 2.0e-4 flat

- Same as 261 except **LR / lr_min = 2.0e-4** (partial clip-cure step). Native One self-play throughput regime.

### Iter 341 — LR 1.5e-4 flat

- Same as 321 except **LR / lr_min = 1.5e-4** (finish the prior clip-cure step). Hold sims/T/buffer/games/steps.
- Gate **360 vs 340**: INCONCLUSIVE at 128 games; **PASS at 256** (+45.04 Elo, LB +6.36). Grad clip saturation did not cool (mean grad_norm ~12.35).

### Iter 361 — LR 1.0e-4 flat

- Same as 341 except **LR / lr_min = 1.0e-4** (last LR rung before floor; clip abort after 1.5e-4 failed to restore headroom).
- Hold sims 150 / gate_sims 100 / T=4 / buffer 200k / games 128 / steps 800 / `root_q`.
- **Remove training ply cap:** `max_game_moves` **200 → 10_000** (matches strength-gate policy). Games resolve by checkmate / Syzygy / fifty-move / threefold instead of `max_moves` truncation labels.
- **Gate concurrency 128 → 256** (native dual-net path; `gate_workers` still ignored).
- Gate **380 vs 360**: PASS (+67 Elo).

### Iter 381 — value_target=q_z (reverted)

- Soft Q+Z (`α=0.5`) + hard skip of stamped `root_q` shards (cold buffer).
- Gate **400 vs 380**: **FAIL** (−91.6 Elo, CI [−133, −53], 74–42–140). Train curves also aborted (vl late−early, top1 collapse, sign_acc drip). Not a label-path bug — α shock + flush confound.

### Iter 381 — rewind + train_steps 1200 (weak)

- Restore **`ckpt_iter_0380.pt`**; `root_q`; **train_steps 800→1200**.
- Gate **400 vs 380**: **INCONCLUSIVE** (+18 Elo, CI [−21, +57]). Mild vl cool; **grad_norm worse** (~16). Not kept.

### Iter 381 — rewind + value_coef 1.5

- Restore **`ckpt_iter_0380.pt`** as `latest.pt`. **`value_target=root_q`**, **`train_steps=800`** (reverted), sims **150**.
- **One TRAIN knob:** **`value_coef` 1.0 → 1.5** (`loss = policy_loss + 1.5 * value_loss`). Hold LR 1e-4 / grad_clip 10 / T=4 / buffer 200k / games 128.
- Gate **400 vs 380**: **PASS** (+67 Elo). Kept **400**.
- Block **401–420** under coef 1.5: gate **420 vs 400** **INCONCLUSIVE** twice (~+11 / +33 Elo). Flat policy, soft value drift, grad_norm ~25. Not kept; metrics/shards for 401–420 discarded.

### Iter 401 — rewind + value_coef 1.0

- Restore **`ckpt_iter_0400.pt`** as `latest.pt`. Hold `root_q` / steps 800 / sims 150 / LR 1e-4.
- **One TRAIN knob:** **`value_coef` 1.5 → 1.0** (equal policy/value weight).
- Gate **420 vs 400**: **INCONCLUSIVE** (~0.51). Not kept.

### Iter 401 — rewind + policy surprise 0.5 (weak)

- Restore **`ckpt_iter_0400.pt`** as `latest.pt`. Hold `value_coef=1.0` / `root_q` / steps 800 / sims 150.
- **One TRAIN knob:** **`policy_surprise_data_weight` 0 → 0.5** (KataGo write-time: half uniform, half ∝ `KL(π_target ‖ π_prior)`; replicate at ingest).
- Train curves looked healthier (pl/vl↓, top1↑; grad_norm ~16–17).
- Gate **420 vs 400**: **INCONCLUSIVE** near FAIL — **94–40–122**, score **0.445**, **−38 Elo**, CI **[−78, +0.8]**. Worse than prior 420-slot tries. Not kept.

### Iter 401 — rewind + sims 200

- Restore **`ckpt_iter_0400.pt`** as `latest.pt`. Surprise **off**. Hold `value_coef=1.0` / `root_q` / games 128 / steps 800 / LR 1e-4 / buffer **200k**.
- **One TRAIN knob:** **self-play `sims` 150→200** (gate stays **100**).
- Gate **420 vs 400**: PASS. Kept.

### Iter 481 — games 160

- **One TRAIN knob:** self-play **games 128→160** (concurrency 160; steps held at 800).
- Gate **500 vs 480**: PASS (+63 Elo).

### Iter 501 — c_puct 1.25

- **One TRAIN knob:** self-play **`c_puct` 1.5→1.25** (gates still force Config default 1.5).
- Gate **520 vs 500**: soft PASS (+41 Elo, CI LB +3.6).

### Iter 521 — LR 7.5e-5 flat

- Resume from tip **520**. Hold games 160 / sims 200 / steps 800 / buffer 200k / `c_puct=1.25` / `root_q`.
- **One TRAIN knob:** **LR / lr_min 1.0e-4 → 7.5e-5** (flat).
- Gate **540 vs 520**: hard PASS (+84 Elo, CI LB +47). Kept.

### Iter 541 — replay 150k (discarded)

- Resume from tip **540**. Hold games 160 / sims 200 / steps 800 / LR 7.5e-5 / `c_puct=1.25` / `root_q`.
- **One TRAIN knob:** **replay buffer + window 200k → 150k** (fresher root_q labels).
- Gate **560 vs 540**: INCONCLUSIVE (+27 Elo). Lag **560 vs 520**: hard PASS (+96 Elo).
- Opening diversity collapsed during the block (White first-move H ≈ 1.62, c2c4 ≈ 0.61 at tip 560 vs healthy H ≈ 2.29 / c2c4 ≈ 0.04 in 521–540). Discarded; rewind tip **540**, restore buffer **200k**. Metrics rows 541–580 cleared.

### Iter 561 — dirichlet_epsilon 0.30 (discarded)

- Ran from tip **560** under the 150k-buffer recipe. Diversity worsened (H ≈ 1.36, c2c4 ≈ 0.68). Archived with the 541+ scrap.

### Iter 561 — move temperature 5 (discarded)

- Ran from tip **560**. Diversity still CRITICAL; lag 580 vs 520 +73 vs 560's +96 tip erosion. Archived with the 541+ scrap.

### Iter 561 — random opening prefix k=1 (discarded)

- Ran from tip **560**. Prefix wrote no training samples → White startpos starvation. Gate **580 vs 560** −20 Elo INC. Archived with the 541+ scrap.

### Iter 541 — rewind tip 540 + LR 5e-5

- Restore **`ckpt_iter_0540.pt`** as `latest.pt`. Discard buffer-150k / ε / T=5 / opening-prefix branches (metrics cleared past 540).
- Hold games 160 / sims 200 / steps 800 / buffer **200k** / `c_puct=1.25` / T=4 / plies=10 / ε=0.25 / `random_opening_plies=0` / `root_q`.
- **One TRAIN knob:** **LR / lr_min 7.5e-5 → 5e-5** (flat).
- Watch White first-move diversity (abort if H ≲ 2.0 or c2c4 ≳ 0.40 sustained). Manual gate after the block: **560 vs 540**; lag hygiene **560 vs 520** if INC.

### Iter 561 — dirichlet_alpha 0.15 (discarded)

- Resume from tip **560**. Hold LR 5e-5 / sims 200 / buffer 200k / ε=0.25 / T=4.
- **One TRAIN knob:** `dirichlet_alpha` **0.30→0.15**.
- Gate **580 vs 560**: INCONCLUSIVE (+12 Elo). Diversity CRITICAL (block H≈1.64 / c2c4≈0.59 / top1=c2c4 20/20).
- Discarded; rewind tip **560**; restore α **0.30**. Metrics rows 561–580 cleared.

### Iter 561 — alpha restore washout / recovery

- Restore **`ckpt_iter_0560.pt`** as `latest.pt`.
- Hold games 160 / sims 200 / steps 800 / buffer **200k** / LR **5e-5** / `c_puct=1.25` / T=4 / plies=10 / ε=0.25 / `random_opening_plies=0` / `root_q`.
- **Hygiene (not an experiment):** `dirichlet_alpha` **0.15→0.30**.
- **No new TRAIN knob.** Canary through 565; if green, full recovery block to 580.
- Manual gate after the block: **580 vs 560**; if INC, champ context **580 vs 540** and optional lag **580 vs 520**.

### Iter 621 — AZ-native random-opening mixture

- Resume from tip **620**. Hold sims **200** / LR **5e-5** / buffer **200k** / α=0.30 / ε=0.25 / T=4.
- **One TRAIN knob:** `random_opening_plies=1` with probability **0.30** (uniform legal first ply; no human opening book).
- Diversity level-shift observed; mixture kept through tip **660**.

### Iter 661¶ — sims 250 (discarded)

- Resume tip **660**; raised self-play **`sims` 200→250** (gate stayed **100**).
- Gate **680 vs 660** soft-dud: adjacent **−14.9 Elo INC**, lag **680 vs 640 INC** (lost prior lag-PASS pattern).
- **Discarded:** metrics rows **661–680** cleared; tip restored to **660**.

### Iter 661¶¶ — WDL + root_q canary (discarded)

- Resume tip **660**; enabled terminal **WDL auxiliary head at coefficient 0.25** alongside `root_q`, with required one-time fresh Adam on the legacy checkpoint.
- Live tip gate **680 vs 660**: soft-dud — adjacent **−17.66 Elo INC** (W96/D51/L109), lag **680 vs 640 INC**.
- Attribution: sole live tip delta was `wdl_coef` 0→0.25 at sims=200 (prior sims↑ 200→250 canary already spent/rewound).
- **Discarded:** metrics rows **661–680** cleared; tip restored to **660**; WDL turned off for the next canary.

### Iter 661§ — games 192 (discarded)

- Resume tip **660**; raised self-play **games 160→192** (concurrency **160**; steps **800**; WDL off).
- Gate **680 vs 660** soft_dud under user lag−40 rule: adjacent **+28.56 Elo INC**, lag **680 vs 640 INC** (did not PASS).
- Train-fit in tip window worsened vs 641–660 (PL↑ / agree↓).
- **Discarded:** metrics rows **661–680** cleared; tip restored to **660**; games restored **160**.

### Iter 661 — LR 7.5e-5 (current)

- Resume tip **660** after a **manual** rewind (`ckpt_iter_0660.pt` → `latest.pt`; metrics trimmed above 660).
- **WDL off**. Games **160**. Do **not** pass `--reset-optimizer`.
- **One TRAIN knob:** **LR / lr_min 5e-5 → 7.5e-5** (flat).
- Hold games **160** / sims **200** / steps **800** / buffer **200k** / `c_puct=1.25` / α=0.30 / ε=0.25 / T=4 / plies=10 / mixture 1@0.30 / `root_q` / `value_coef=1.0` / surprise=0.
- Manual gates after the block: **680 vs 660**; if INC, lag **680 vs 640**.

Last updated: 2026-08-09.
