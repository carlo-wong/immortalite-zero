"""Central configuration. Tweak here rather than scattering magic numbers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class NetConfig:
    # "Light" by default: small enough to run on CPU, big enough to be sound.
    blocks: int = 6
    filters: int = 64
    value_bins: int = 51
    # Optional terminal WDL head [W, D, L]; off preserves baseline checkpoints.
    wdl_head: bool = False
    # v2 architecture knobs (defaults preserve 100% legacy checkpoint compatibility):
    #   se_channels: 0 = plain ResBlock; >0 = KataGo-style Squeeze-and-Excitation
    #   policy_head: "fc" (legacy 2048->4672) | "conv" (spatial 8x8x73 AlphaZero head)
    #   value_head:  "fc" (legacy 512->128) | "gap" (spatial 512 + global avg pool -> 128)
    se_channels: int = 0
    policy_head: str = "fc"
    value_head: str = "fc"


@dataclass
class MCTSConfig:
    # Also set from engine.train --sims so analyze/UCI match training depth.
    simulations: int = 100          # raise for stronger/slower analysis
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3    # root exploration noise (self-play only)
    dirichlet_epsilon: float = 0.25
    # Gumbel completed-Q policy-target scaling (proven 496ba45 min-max over q_values).
    # Keep at 0.1 — v_mix completion and higher c_scale both caused policy entropy collapse.
    gumbel_c_visit: float = 50.0
    gumbel_c_scale: float = 0.1
    # Search contempt during self-play/analysis: draw terminals penalized in search.
    # Gates override this to 0 for normal W/D/L strength metrics.
    draw_contempt: float = 1 / 3
    # false = root-relative contempt (root hates draws -c*D, opponent seeks +c*D).
    # true  = exact Football 3-1-0 MaxN (both players maximize W - L - c*D).
    football_contempt: bool = False
    # Root prior softmax temperature for self-play exploration (>1 softens PUCT priors;
    # clean_priors stay untempered; ignored when add_noise == False).
    root_policy_temp: float = 1.0
    # claim_draw=True catches threefold/50-move draws inside search, but is
    # a bit more expensive than plain terminal checks.
    claim_draw: bool = True
    # First-Play Urgency (FPU) reduction for unvisited children.
    # <0 = legacy FPU (0.0); >=0 = clamp(parent_eval - fpu_reduction, -1, 1).
    fpu_reduction: float = -1.0
    # Lc0 StickyEndgames (visited-only): once PUCT visits a proven checkmate-winning
    # child, later selection at that node is restricted to visited proven mates.
    # No unvisited depth-1 lookahead. Default False keeps oracle parity bit-exact.
    sticky_checkmates: bool = False


@dataclass
class BeautyConfig:
    """Beauty-bias selector. 'balanced': prefer beauty unless it clearly loses."""
    enabled: bool = False
    # Soundness window in win-probability units [0,1]. Moves within this of the
    # best move are considered "sound enough" to be eligible for beauty bias.
    soundness_window: float = 0.05
    # Relative weights of the beauty ingredients.
    w_sacrifice: float = 1.0
    w_attack: float = 0.7
    w_tactical: float = 0.5
    w_surprise: float = 0.6


@dataclass
class TrainConfig:
    games_per_iteration: int = 25
    selfplay_concurrency: int = 32
    train_steps_per_iteration: int = 200
    batch_size: int = 128
    learning_rate: float = 1e-3
    lr_min: float = 2e-4
    lr_warmup_iters: int = 2
    lr_total_iters: int = 100
    weight_decay: float = 1e-4
    replay_buffer_size: int = 50_000
    replay_window: int = 50_000
    # Soft safety ceiling only — not a training target. Real games end via
    # checkmate / Syzygy / 50-move / threefold (same spirit as strength gates).
    max_game_moves: int = 10_000
    syzygy_path: str | None = None
    tb_max_pieces: int = 5
    # Football 3-1-0 shaping: draw target = -1/3 (draw worth ~one-third of a win).
    draw_penalty: float = 1 / 3
    # Value label source for self-play samples:
    #   "outcome" — classic AZ: terminal z (±1 / -draw_penalty) for every ply
    #   "root_q"  — per-ply MCTS searched_root_q (side-to-move POV)
    #   "q_z"     — soft blend: value_q_ratio·root_q + (1-value_q_ratio)·z
    #   "wdl_q_z" — soft WDL blend: value_q_ratio·root_wdl + (1-value_q_ratio)·z_wdl
    value_target: str = "outcome"
    # Weight on root_q when value_target="q_z" (1 = pure Q, 0 = pure Z).
    value_q_ratio: float = 0.5
    # Optional self-play resignation. Disabled by default.
    resign_threshold: float = -1.1  # enable with value in [-1, 1]
    resign_plies: int = 0            # consecutive plies below threshold before resign
    resign_min_moves: int = 0        # do not allow resignation before this many plies
    fast_mate_bonus: float = 0.0    # >0 rewards quicker checkmates
    sims_per_move: int = 100        # fixed MCTS sims/move (no ramp)
    checkpoint_dir: str = "checkpoints"
    grad_clip_norm: float = 10.0
    # loss = policy_loss + value_coef * value_loss (1.0 = classic equal weight).
    value_coef: float = 1.0
    # Optional WDL CE weight when NetConfig.wdl_head is enabled (0 = unused).
    wdl_coef: float = 0.0
    # Early-ply move-selection temperature (sampling only; stored targets stay untempered).
    move_temperature: float = 1.0       # 1.0 = no tempering
    move_temperature_plies: int = 0     # 0 = disabled; apply T while move_count < this
    exploration_moves: int = 20         # sample moves while move_count < this, then argmax
    # Self-play only: force the first N plies with uniform-random legal moves
    # (zero human knowledge). Prefix plies write no training samples; MCTS starts
    # after the prefix. Probability preserves start-position training mass;
    # 1.0 retains the historical all-games behavior. Gates keep both disabled.
    random_opening_plies: int = 0
    random_opening_probability: float = 1.0
    # KataGo-style write-time policy surprise weight alpha in [0, 1].
    # 0 = off (uniform). 0.5 = half uniform / half proportional to KL(target||prior).
    policy_surprise_data_weight: float = 0.0
    # KataGo Playout Cap Randomization (self-play only; gates always disable):
    # fast_sims=0 disables PCR. When fast_sims>0 and full_search_prob<1.0, each
    # ply runs full sims_per_move with probability full_search_prob (with noise
    # and sample recording) and fast_sims otherwise (no noise, not recorded).
    fast_sims: int = 0
    full_search_prob: float = 1.0
    # Reuse the chosen child's MCTS subtree across consecutive self-play plies
    # (native GameActorBatch only; dual-net gates always keep this disabled).
    reuse_tree: bool = False
    # Blunder-free opening exploration: sample moves strictly from visit counts
    # (0-visit moves get exact 0.0 probability) instead of improved_policy.
    sample_from_visits: bool = False
    # Early-ply root prior softmax temperature override during noisy self-play
    # (e.g. temp=2.5, plies=1 softens only White move 1 from startpos without
    # adding any human book or disturbing plies >= 1 / stored clean_priors).
    opening_root_policy_temp: float = 1.0
    opening_root_policy_plies: int = 0
    # Policy training target recorded into self-play shards:
    # "gumbel" = Gumbel min-max improved_policy (legacy default);
    # "visits" = AlphaZero/Lc0 normalized root visit counts N / sum(N) (no min-max Q stretch, 0-visit = 0).
    policy_target: str = "gumbel"


@dataclass
class Config:
    net: NetConfig = field(default_factory=NetConfig)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    beauty: BeautyConfig = field(default_factory=BeautyConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


DEFAULT = Config()
