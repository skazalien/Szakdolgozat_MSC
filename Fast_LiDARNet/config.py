# =============================================================
# config.py  —  All hyperparameters for Fast-LiDARNet training
# =============================================================

# --- CARLA connection ---
HOST             = 'localhost'
PORT             = 2000
TIMEOUT          = 10.0
DELTA_SECONDS    = 0.05        # 20 Hz fixed timestep (synchronous mode)
NO_RENDERING     = False       # set True during headless training

# --- Map ---
MAP       = 'Campus_Final'
# MAP       = 'Town01'

_CARLA_XODR = r'C:\carla\Unreal\CarlaUE4\Content\Carla\Maps\OpenDrive'
XODR_PATHS = {
    'Town01'       : _CARLA_XODR + r'\Town01.xodr',
    'Town02'       : _CARLA_XODR + r'\Town02.xodr',
    'Town03'       : _CARLA_XODR + r'\Town03.xodr',
    'Town04'       : _CARLA_XODR + r'\Town04.xodr',
    'Town05'       : _CARLA_XODR + r'\Town05.xodr',
    'Town06'       : _CARLA_XODR + r'\Town06.xodr',
    'Town07'       : _CARLA_XODR + r'\Town07.xodr',
    'Campus_Final' : r'C:\carla\Unreal\CarlaUE4\Content\Campus_Final\Maps\Campus_Final\OpenDrive\Campus_Final.xodr',
    'Campus'       : r'C:\carla\Unreal\CarlaUE4\Content\Campus\Maps\Campus\OpenDrive\Campus.xodr',
}
XODR_PATH = XODR_PATHS[MAP]

# --- Straight road selection ---
MIN_STRAIGHT_LENGTH_M = 3.0   # roads shorter than this are excluded

# --- Continuous road selection (any geometry, no branching junctions) ---
MIN_ROAD_LENGTH_M = 3.0       # same default; tune independently if needed

# --- Corridor selection (chained roads following successor links) ---
MIN_CORRIDOR_LENGTH_M  = 3.0  # minimum total corridor length to qualify
# EXCLUDED_CORRIDOR_IDS resolved per-MAP at the bottom of this file
# (after the corridor_chains import; defined alongside CHAINS there).
# --- LiDAR sensor ---
LIDAR_CHANNELS             = 64
LIDAR_RANGE_M              = 80.0
LIDAR_POINTS_PER_SECOND    = 2_240_000  # 64ch × 35k pts/ch/s → 1750 pts/ch/rotation @20Hz
LIDAR_ROTATION_FREQUENCY   = 20.0      # Hz  — must equal 1/DELTA_SECONDS for full 360° per tick
LIDAR_UPPER_FOV_DEG        = 10.0
LIDAR_LOWER_FOV_DEG        = -30.0
LIDAR_NOISE_STDDEV         = 0.0     # set > 0 to simulate sensor noise

# --- Point cloud preprocessing (from paper §IV-B) ---
LIDAR_MIN_RANGE_M     = 3.0    # discard points closer than 3 m to sensor
VOXEL_SIZE_M          = 0.2    # quantisation grid (0.2 m as in paper)

# --- 3D voxel feature encoding ---
# Single channel: mean intensity per occupied voxel (Backup_2 baseline).
VOXEL_FEATURE_CHANNELS = 1

# --- BEV projection (Tier A — 2-D CNN backbone) ---
# BEV_SIZE × BEV_RESOLUTION must cover LIDAR_RANGE_M to use the full scan.
# 400 × 0.2 m = 80 m × 80 m FOV — matches the new LiDAR range.
# NOTE: changing BEV_SIZE requires retraining the model from scratch.
BEV_SIZE        = 400          # output grid: BEV_SIZE × BEV_SIZE pixels
BEV_RESOLUTION  = 0.2          # metres per pixel  →  80.0 m × 80.0 m FOV
BEV_CHANNELS    = 3            # max-height, log-point-count, mean-intensity

# --- Model ---
K_LOOKAHEAD  = 5                # number of future curvature heads (matches actualbest checkpoint)

# --- Data filtering ---
FILTER_SPEED_MS = 1.0          # discard frames with speed < 1 m/s (paper §IV-B)

# --- Perturbation during recording (recovery data collection) ---
# 2026-04-23 softening pass — earlier [0.10/0.20/0.30] @ 0.025 prob produced
# sharp PID-recovery spikes that k=1..4 lookahead heads couldn't predict
# (perturbation onset is random → invisible in LiDAR +1..+5m ahead). Smaller
# magnitudes + lower frequency → softer recovery curvature → mild label-smoothing
# below can do its job for fusion modes without erasing the recovery signal.
PERTURB_PROB        = 0.010    # probability per tick of triggering a nudge (was 0.025)
PERTURB_STEER_MAGS  = [0.05, 0.08, 0.12]   # candidate magnitudes (was [0.10, 0.20, 0.30])
PERTURB_TICKS       = 5        # how many ticks to hold the nudge (was 8)
PERTURB_SETTLE_TICKS = 2       # extra ticks tagged as nudge after release.
                               # Was 8 (sized for the OLD large-amplitude nudges
                               # whose angular momentum genuinely needed ~8 ticks
                               # to decay before observed yaw rate stabilised).
                               # With softened PERTURB_STEER_MAGS [0.05..0.12]
                               # AND PID-curvature labels (commanded, not observed)
                               # 3 ticks (~150 ms) is enough to absorb the
                               # steer-command transition — and we recover
                               # ~5 ticks (~2 m) of clean PID-recovery signal
                               # per perturb event that was previously discarded.
PERTURB_RECOVER_TICKS = 30     # how many ticks to record after nudge (PID recovery)

# --- STRONG perturbation tier (mid-corridor large-offset recovery) ---
# A second perturbation channel with much larger amplitude, designed to teach
# the model recovery from |lat|=1.5-2m offsets MID-STRAIGHT (not at spawn).
# The standard PERTURB above produces |lat|<0.5m offsets; this tier fills in
# the missing training class for "vehicle drifted significantly off-center on
# a long straight, needs sustained recovery curvature" — observed as a deploy
# failure mode after blackout-induced large lat drift, where the model
# confidently outputs ~0 because it has no training example for this scene.
#
# Triggered only on long straights (>30m to nearest junction) and rate-limited
# by minimum distance between events (cooldown). Recovery phase is recorded in
# the dataset, providing explicit training labels for this scenario.
STRONG_PERTURB_PROB           = 0.003   # 0.3% per tick (~125m on average at 30 km/h)
STRONG_PERTURB_STEER_MAGS     = [0.25, 0.30, 0.35]   # large magnitudes (vs PERTURB_STEER_MAGS [0.05..0.12])
STRONG_PERTURB_TICKS          = 8       # ~0.4s nudge → ~1.5-2m lateral displacement
STRONG_PERTURB_RECOVER_TICKS  = 60      # ~3s recovery (vs PERTURB_RECOVER_TICKS=30)
STRONG_PERTURB_MIN_JUNC_DIST_M = 30.0   # require >30m clear straight ahead of trigger
STRONG_PERTURB_COOLDOWN_M     = 100.0   # min distance between strong events (per episode)
STRONG_PERTURB_MIN_SPEED_MS   = 5.0     # need momentum for big nudge to actually displace

# --- Spawn-time lateral offset (large-recovery training data) ---
# At episode start, the vehicle is spawned with a random lateral offset
# relative to the lane centreline, from a two-tier mixture distribution:
#   - with probability (1 - SPAWN_RADICAL_FRACTION): uniform in ±STANDARD range
#   - with probability      SPAWN_RADICAL_FRACTION : uniform in ±RADICAL  range
# The PID then has to steer back to centre from the start, and those first N
# ticks produce large-correction (|curv|>0.03) labels that in-episode PERTURB
# cannot generate (mid-lane offsets are bounded by ±0.5m even at MAG=0.12).
# Addresses the deploy failure mode where the model does not correct from
# |lat|>2m excursions because it never saw them at train time.
#
# Set SPAWN_LATERAL_OFFSET_MAX_M = 0.0 to disable both tiers (legacy spawn).
SPAWN_LATERAL_OFFSET_MAX_M       = 1.0    # standard-tier ± range (metres)
SPAWN_LATERAL_OFFSET_RADICAL_M   = 2.0    # radical-tier  ± range (metres)
SPAWN_RADICAL_FRACTION           = 0.2    # P(episode uses radical tier) ∈ [0, 1]

# --- Corridor chains (user-defined multi-corridor sequences for turns) ---
# Each entry is an ordered list of corridor IDs to drive through in sequence.
# The path follows each corridor then navigates the connecting junction to the next.
# Corridors can be excluded from the regular pool but still used here.


from corridor_chains import CHAINS as _CHAINS, EXCLUDED as _EXCLUDED
CORRIDOR_CHAINS       = _CHAINS.get(MAP, [])     # list of chain defs for the active map
EXCLUDED_CORRIDOR_IDS = _EXCLUDED.get(MAP, [])   # excluded from FWD/OPP pool, still usable in CHAINS
CHAIN_JUNCTION_SPEED_KMH    = 8.0    # target speed while traversing junction connectors
CHAIN_JUNCTION_APPROACH_M   = 5.0    # metres before junction to start braking
N_CHAIN_EPISODES_PER_CHAIN  = 4      # episodes recorded per chain entry

# --- BC training (from paper §IV-C) ---
N_DEMO_EPISODES  = 10         # PID episodes to record
BC_EPOCHS        = 100
BC_LR            = 3e-3
BC_BATCH_SIZE    = 128    # 2026-04-25: bumped 64 → 128 for ~30% wall-time reduction +
                          # better statistical sample for per-head NIG variance learning.
                          # Paper §IV-C uses 64; Adam's adaptive second-moment normalization
                          # tolerates the batch increase without LR scaling. The sparse 3D
                          # tensors (typically 2000-8000 active voxels per scan) keep memory
                          # well within 12 GB VRAM even at this batch size.
BC_WEIGHT_DECAY  = 1e-4

# Evidential loss scaling (paper eq. 5: L = Σ_k [α·L_MAE + L_NLL + L_R])
# 2026-04-25 — α=1000 retrain produced per-head val uncert in [0.166, 0.168]
# (≤1% spread across k=0..4), which makes 1/Var fusion weighting trivially
# uniform → `evidential` mode degenerates to `uniform`, both fail closed-loop
# while `none` survives. Root cause: with α=1000 the L_MAE gradient on γ
# dominates by ~3 orders of magnitude, leaving the NIG (ν, α, β) heads with
# negligible learning signal. Reverting to Amini DER's recommended range so
# the heteroscedastic heads can actually learn — this is a precondition for
# the paper's Algorithm 1 (variance-weighted fusion) to have any meaning.
# Success criterion for the new run: train_3d_per_head.csv val `uncert` and
# `gamma_std` columns must show measurable head-to-head spread (target: ≥10%
# variation, ideally monotonically growing with k). val_gamma_l1 may worsen
# vs the α=1000 baseline — that is expected, not a regression.
ALPHA_MAE        = 1.0         # α in paper eq. 5 (α·L_MAE term)
SIGMA_CURVATURE  = 1.0 / 15.0  # per-frame importance scaling  (σ in paper)
LAMBDA_DET       = 0.0         # paper has no separate deterministic auxiliary loss

# --- Curvature-bin balanced sampler ---
# 'sqrt'  — 5 magnitude bins, weight = 1/sqrt(count) (legacy; soft balancing).
# 'wayve' — 8 SIGNED bins after Bewley et al. 2019 (Wayve), weight = 1/count
#           (hard upsampling: every bin contributes equal expected sample count
#           per epoch).  Edges scale Bewley's normalised steering [-1, 1] onto
#           our curvature axis, with dense bins around 0 to break the straight-
#           road dominance that biases all heads to a slight left-curvature
#           output on straights (root cause of the uniform/evidential drift).
BIN_STRATEGY     = 'sqrt'
WAYVE_BIN_EDGES  = [-0.075, -0.05, -0.025, 0.0, 0.025, 0.05, 0.075]  # 7 internal edges → 8 bins (only used when BIN_STRATEGY='wayve')

# Meter-based lookahead label spacing (Solution 2)
LABEL_DELTA_M    = 1.0         # metres between successive lookahead labels

# Label-smoothing window — applied SYMMETRICALLY to every kk in 1..K_LOOKAHEAD
# (record.py uses _smooth_label_at with this half-window for all heads).
# 2026-04-23 redesign: the earlier asymmetric ramp (kk=1 sharp, kk=K full)
# left k=1..4 heads with smoothed labels that converged to ~0 on straight
# roads — fusion modes (uniform / evidential) then output ~0 even at large
# lateral offsets, since smoothed heads dominate (low variance → high 1/var
# weight in evidential). The fix is upstream: softer PERTURB above produces
# intrinsically less spiky recovery labels, so a SMALL symmetric window can
# smooth all heads consistently without erasing recovery in any of them.
#   0.0 — disabled (paper-faithful pure linear interp)
#   0.3 — mild symmetric smoothing (current default; works with softened PERTURB)
#   0.5 — stronger smoothing if 0.3 still leaves fusion noisy
LABEL_SMOOTH_WINDOW_M = 0.0

# --- Driving ---
# TARGET_SPEED_KMH = 30.0 if not MAP == 'Campus_Final' else 22.0
TARGET_SPEED_KMH = 27.5
# Steering anticipation: query the fusion buffer for the predicted curvature
# this many metres AHEAD of the current odometry position, instead of for
# "where I am now".  Compensates for the steer→wheel→yaw→lateral physical
# response lag (~0.3-0.5 s) AND samples the curvature near the corner apex
# rather than the still-straight pre-corner region. K_LOOKAHEAD heads cover
# 1-5 m, so 4 m queries roughly the apex of a 10 m-radius corner at entry.
# At 30 km/h ≈ 8.3 m/s, 4 m ≈ 480 ms anticipation.
DRIVE_LOOKAHEAD_M = 1.0
# Scalar multiplier applied to the fused model curvature before steering.
# Compensates for the model's systematic under-prediction on tight corners
# (observed |mdl|/|geom| ≈ 0.5-0.6 in log_07 sharp turns). 1.0 = passthrough,
# > 1.0 = sharper turn-in. Tune live: oscillation → lower; running wide → raise.
CURVATURE_GAIN   = 1.0
# Constant additive bias applied to the fused curvature before steering.
# Compensates for the model's systematic per-head γ_mean ≈ -0.005 on the val
# set (slight LEFT-curvature bias on straights → cumulative left-drift in
# closed-loop). Set to ZERO to disable. Sign convention: positive offset
# produces a slight right-turn nudge that counters left-drift. This is a
# deploy-time correction; root-cause (loss-scale × straight-frame dominance)
# is addressed separately by retraining with scale=1 (paper-deviation §7).
CURVATURE_BIAS_OFFSET = 0.00
# Curvature-aware speed cap.  v² ≤ A_LAT_MAX_MS2 / |curv|, so the vehicle
# slows down before tight corners instead of running wide.  3.0 m/s² is a
# comfortable cornering acceleration (well below the ~7 m/s² tyre grip limit).
# Lower → safer/slower; higher → faster but more understeer.
THROTTLE_KP      = 0.5         # P gain for deploy-time longitudinal control
                               # (was 0.5 → ~27 km/h steady-state at 30 target;
                               #  P-only has irreducible drag-residual error,
                               #  raising kp shrinks but doesn't eliminate it)
THROTTLE_KI      = 0.05        # dormant — _throttle_brake is P-only
THROTTLE_KD      = 0.1         # dormant — _throttle_brake is P-only
STEER_KP         = 1.0
STEER_KI         = 0.0
STEER_KD         = 0.1

# --- Hybrid Evidential Fusion (Liu et al. Algorithm 1, pure 1/Var[mu] weighting) ---
FUSION_METHOD = 'evidential'   # 'none' | 'uniform' | 'evidential'

# Buffer-query tolerance window (metres) — fusion.query() collects all buffer
# entries whose target distance is within ±FUSION_QUERY_TOLERANCE_M of the
# queried distance. Paper's original 0.5m (half of LABEL_DELTA_M=1.0) let
# multiple past-frame entries into each query, and averaging across them
# amplified stale-LiDAR noise on straights. 0.25m restricts the query to the
# single nearest bucket (given LABEL_DELTA_M=1.0 and frame spacing ≈0.42m at
# 30 km/h × 20Hz) → one fresh k=0..4 set per tick, no stale pileup.
FUSION_QUERY_TOLERANCE_M = 0.1    # 2026-04-26: paper-faithful baseline (Liu §III-B default ½·LABEL_DELTA_M)

# Frame-age decay constant for the `evidential` branch (in ticks of the
# synchronous loop, so 1 tick = DELTA_SECONDS = 0.05 s at 20 Hz). Each buffer
# entry's 1/Var weight is multiplied by exp(-age_in_ticks / FUSION_TAU_TICKS).
# Motivates: under BC labels, a past-frame head k>0's prediction was made
# without seeing the current ego pose, so it grows stale as the vehicle
# diverges. Time-decaying its weight smoothly downweights stale predictions
# while preserving the paper's 1/Var ensemble structure (no anomaly gate, no
# discontinuous fallback). Tunable knob:
#   = 1   (~0.05s) → effectively `none` (only freshest entry matters)
#   = 5   (~0.25s) → fresh dominates; junction stale-bias damped (default)
#   = 20  (~1.0s)  → ~1s memory horizon; preserves blackout-claim of paper
#   = inf          → original Algorithm 1 (no decay) — was crashing on Town01
# Set to math.inf in fusion.py to disable decay entirely.
# FUSION_TAU_TICKS = float('inf')
FUSION_TAU_TICKS = 5.0

# --- Variance-trigger anomaly detector (G.7 mitigation) ---
# Detects sensor-failure regimes (LiDAR blackout) using the paper's own
# epistemic uncertainty signal — the per-frame mean uncert (sqrt of mean
# epistemic variance across K heads, matching drive_3d._mean_uncertainty).
# Mechanism: maintain a rolling-window median of normal-regime uncert; when
# the current frame's uncert exceeds FUSION_VAR_ANOMALY_RATIO × median,
# enter "anomaly" state and STOP inserting new entries into the buffer
# (pre-anomaly entries continue to be queried; TAU age-decay handles their
# graceful fade). Exit when uncert drops below FUSION_VAR_RECOVERY_RATIO ×
# median; resume normal insertion.
#
# Set FUSION_VAR_ANOMALY_RATIO = math.inf to disable the detector entirely
# (paper-original behaviour — buffer accepts every prediction).
#
# Empirical motivation (G.7): in log_08 (1.5 s blackout), the per-frame
# uncert jumps 24× during blackout (0.538 vs 0.023 normal), while the head
# disagreement DROPS to 0.07× (the heads agree on the empty-input prior bias)
# — so uncert, not disagreement, is the correct trigger signal.
# FUSION_VAR_ANOMALY_RATIO     = float('inf')     # ablation control: paper-original (no flush)
FUSION_VAR_ANOMALY_RATIO     = 5.0     # uncert > N × median → enter anomaly (math.inf disables)
FUSION_VAR_RECOVERY_RATIO    = 2.0     # uncert < N × median → exit anomaly
                                       # 2026-04-26 calibration: 2.0 was too strict — post-blackout
                                       # uncert hovers at 2-3× median for ~30 frames during the
                                       # network's "OOD recovery" transient, which kept the
                                       # detector stuck in anomaly → buffer-empty dead zone →
                                       # vehicle coasted off-center for ~1 s. Looser 4.0 keeps a
                                       # 4-5× hysteresis dead-band but exits on the first frame
                                       # the network is back near normal-regime variance.
FUSION_VAR_MEDIAN_WINDOW     = 200     # rolling history size for the median tracker
FUSION_VAR_WARMUP_TICKS      = 30      # min normal-regime samples before detector activates
FUSION_VAR_RETRO_FLUSH_TICKS = 3       # on anomaly entry, also drop entries from the last N ticks
                                       # (variance signal often lags real sensor failure by 1-3 frames)

# --- Lateral correction (safety overlay on top of model curvature) ---
# Adds K_LAT * lateral_offset_m to the fused curvature each tick.
# This corrects slow lane drift when the model predicts near-zero curvature.
# Tune this: too high → oscillation, too low → still drifts.
# --- Stanley lane-keeping overlay ---
# Combines heading error + speed-scaled crosstrack error; replaces the pure-P LAT_KP.
# δ_corr = -(ψ_e + atan(K_STANLEY * lat_off / max(speed, K_STANLEY_SOFT)))
# Converted to normalised steer and added on top of the model steer output.
K_STANLEY      = 0.5    # 0.0 = fully disabled (pure LiDAR, no HD-map assist) via hard gate
                        # in drive_3d._stanley_steer_correction; > 0 enables both the heading
                        # correction and the crosstrack term (with this gain on crosstrack).
K_STANLEY_SOFT = 2.0    # softening speed (m/s) — prevents blow-up at near-zero speed
LAT_DEADBAND_M = 0.05   # metres — ignore tiny offsets (sensor noise)

# --- Uncertainty-based speed cap (safety fallback) ---
# When mean epistemic uncertainty exceeds UNCERT_THRESHOLD, the target speed is
# reduced to UNCERT_SPEED_KMH.  Set UNCERT_THRESHOLD = inf to disable.
UNCERT_THRESHOLD = 0.020      # inter-head disagreement above this → slow down (top ~5% observed)
UNCERT_SPEED_KMH = 5.0        # crawl speed when uncertain

# --- I/O paths ---
MAIN_PATH       = r'C:\carla\LiDAR\Fast_LiDARNet'
DEMO_PATH       = MAIN_PATH + r'\demos\demonstrations.pkl'
CHECKPOINT_DIR  = MAIN_PATH + r'\checkpoints'
LOG_DIR         = MAIN_PATH + r'\logs'
MODEL_PATH      = MAIN_PATH + r'\checkpoints\fast_lidarnet_best.pt'
