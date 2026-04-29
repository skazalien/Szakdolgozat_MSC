"""
fusion.py
---------
Hybrid Evidential Fusion (paper §III-B, Algorithm 1) + frame-age decay
+ variance-trigger anomaly detector.

At each frame the model outputs K predictions, each with an associated
epistemic uncertainty.  Predictions from the current and recent past frames
are accumulated in an odometry-indexed buffer.  At query time the buffer
entries that correspond to the current travel distance d are retrieved and
combined using confidence-weighted averaging.

Three fusion modes are supported:
    'none'       — instantaneous: return x_0 only (no fusion)
    'uniform'    — equal-weight average, downweighted by frame age via
                   exp(-age/TAU) (no 1/Var term)
    'evidential' — weight each prediction by inverse epistemic variance,
                   downweighted by frame age via exp(-age/TAU)

Frame-age decay (cfg.FUSION_TAU_TICKS) addresses a BC-specific failure mode:
under behavioural-cloning labels, a past-frame head k>0's prediction was made
without seeing the current ego pose, so it grows stale as the vehicle diverges.
The decay smoothly downweights stale predictions while preserving the paper's
1/Var ensemble structure (no anomaly gate, no discontinuous fallback). Setting
TAU = inf recovers the original Algorithm 1 (and the original uniform baseline).
The decay is applied identically to BOTH non-trivial modes — the only
difference between `uniform` and `evidential` is the presence of the 1/Var
factor — making the two modes differ ONLY in confidence-weighting, with
matching age-decay dynamics for clean ablation.

Variance-trigger anomaly detector (cfg.FUSION_VAR_ANOMALY_RATIO) addresses
the buffer-saturation regime documented in G.7: during prolonged sensor
failure (LiDAR blackout), every new prediction has high epistemic variance,
so the paper's relative 1/Var weighting degenerates once the buffer fills
exclusively with high-Var entries (normalised weights become uniform). The
detector compares per-frame uncertainty against a rolling-window median of
normal-regime uncertainty; on anomaly entry, it stops inserting new entries
(pre-anomaly entries continue to be queried, TAU age-decay handles their
fade); on recovery, normal insertion resumes. Setting FUSION_VAR_ANOMALY_RATIO
to math.inf disables the detector entirely (paper-original behaviour) — kept
as ablation control.

Usage
-----
    fusion = EvidentialFusion(method='evidential')
    ...
    # each tick:
    fusion.update(distance_m, preds)    # preds: list of K tensors (1, 5)
    steer = fusion.query(distance_m)    # returns fused curvature float
"""

import collections
import math
import torch

import config as cfg
from model_3d import epistemic_variance


class EvidentialFusion:
    """
    Rolling buffer implementing Hybrid Evidential Fusion.

    Parameters
    ----------
    method : str
        One of 'none', 'uniform', 'evidential'.
    k_lookahead : int
        Must match the model's K_LOOKAHEAD.
    """

    def __init__(self,
                 method:      str = cfg.FUSION_METHOD,
                 k_lookahead: int = cfg.K_LOOKAHEAD):
        assert method in ('none', 'uniform', 'evidential'), \
            f"Unknown fusion method: {method!r}"
        self.method = method
        self.k      = k_lookahead

        # buffer: future_distance -> list of (curvature, confidence, tick)
        # future_distance = d_recorded + (k+1) * LABEL_DELTA_M.
        # tick = monotonically-increasing per-update counter, used by the
        # evidential branch to apply exp(-age/TAU) decay to stale entries.
        self._buffer: dict[float, list] = collections.defaultdict(list)
        self._tick:   int = 0

        # Variance-trigger anomaly detector state.
        # `_uncert_history` accumulates per-frame mean uncertainty values from
        # NORMAL-regime frames only (anomaly frames are excluded so the median
        # baseline is not contaminated by blackout spikes).
        self._uncert_history: collections.deque = collections.deque(
            maxlen=cfg.FUSION_VAR_MEDIAN_WINDOW)
        self._in_anomaly:        bool = False
        self._n_anomalies:       int  = 0   # diagnostic: anomaly entry count
        self._last_anomaly_tick: int  = -1  # diagnostic: tick of most recent entry

    def reset(self) -> None:
        """Clear the buffer (call at episode start)."""
        self._buffer.clear()
        self._tick = 0
        self._uncert_history.clear()
        self._in_anomaly = False
        self._n_anomalies = 0
        self._last_anomaly_tick = -1

    def in_anomaly(self) -> bool:
        """Whether the variance-trigger detector currently considers the
        sensor input anomalous (e.g., LiDAR blackout). Exposed for logging."""
        return self._in_anomaly

    def update(self, dist_m: float, preds: list) -> None:
        """
        Store predictions from the current frame.

        Parameters
        ----------
        dist_m : float
            Cumulative odometry distance at the current frame (metres).
        preds  : list of K tensors, each (1, 5)
            [gamma, nu, alpha, beta, x_det] per lookahead.
        """
        self._tick += 1

        # Compute per-prediction epistemic variance (used for both per-entry
        # 1/Var confidence and the anomaly detector).
        pred_vars = []
        for pred in preds:
            nu    = pred[0, 1]
            alpha = pred[0, 2]
            beta  = pred[0, 3]
            pred_vars.append(epistemic_variance(nu, alpha, beta).item())

        # Per-frame mean uncertainty as STD (sqrt-then-mean), matching
        # drive_3d._mean_uncertainty and the log files' 'uncert' column.
        frame_uncert = sum(math.sqrt(max(v, 1e-12)) for v in pred_vars) \
                       / max(len(pred_vars), 1)

        # ---- Variance-trigger anomaly detector ---------------------------
        # Disabled by setting cfg.FUSION_VAR_ANOMALY_RATIO = math.inf
        # (paper-original Algorithm 1 behaviour).
        anomaly_ratio    = cfg.FUSION_VAR_ANOMALY_RATIO
        detector_enabled = math.isfinite(anomaly_ratio) and anomaly_ratio > 0
        detector_warm    = len(self._uncert_history) >= cfg.FUSION_VAR_WARMUP_TICKS

        if detector_enabled and detector_warm:
            # O(n log n) per tick — n=200 trivially fine for 30 Hz; could be
            # replaced by a streaming median sketch if it ever becomes hot.
            sorted_h   = sorted(self._uncert_history)
            median_un  = max(sorted_h[len(sorted_h) // 2], 1e-12)

            if not self._in_anomaly:
                if frame_uncert > anomaly_ratio * median_un:
                    # Anomaly entry: also retroactively drop the last few ticks'
                    # worth of entries, since uncert may lag behind real sensor
                    # failure by 1-3 frames (network needs a tick or two to
                    # recognise the empty input as OOD).
                    self._in_anomaly        = True
                    self._n_anomalies      += 1
                    self._last_anomaly_tick = self._tick
                    cutoff_tick = self._tick - cfg.FUSION_VAR_RETRO_FLUSH_TICKS
                    for d in list(self._buffer.keys()):
                        kept = [e for e in self._buffer[d] if e[2] < cutoff_tick]
                        if kept:
                            self._buffer[d] = kept
                        else:
                            del self._buffer[d]
            else:
                if frame_uncert < cfg.FUSION_VAR_RECOVERY_RATIO * median_un:
                    self._in_anomaly = False

        # Update the median-tracker history ONLY in the normal regime — keeps
        # the baseline a faithful representation of normal-regime variance.
        if not self._in_anomaly:
            self._uncert_history.append(frame_uncert)

        # Always prune stale entries (more than K lookahead-metres behind
        # current dist). Done even during anomaly so the buffer doesn't grow
        # unbounded over a long blackout.
        stale_cutoff = dist_m - 1.0
        for d in list(self._buffer.keys()):
            if d < stale_cutoff:
                del self._buffer[d]

        # ---- Insert new entries (skipped during anomaly) -----------------
        # During anomaly the buffer keeps its pre-blackout entries; the TAU
        # age-decay naturally fades them if blackout exceeds tau ticks. This
        # is the core mechanism: we never let high-variance blackout entries
        # into the buffer, so the relative 1/Var weighting cannot degenerate
        # via buffer saturation (G.7).
        if self._in_anomaly:
            return

        for k, pred in enumerate(preds):
            gamma      = pred[0, 0].item()
            confidence = 1.0 / max(pred_vars[k], 1e-9)
            # Head k is trained against label at past + (k+1) * LABEL_DELTA_M
            # (record.py uses range(1, K+1)), so it predicts curvature
            # (k+1) metres AHEAD of the LiDAR snapshot, not k metres.
            future_d   = dist_m + float(k + 1) * cfg.LABEL_DELTA_M
            self._buffer[round(future_d, 2)].append(
                (gamma, confidence, self._tick))

    def query(self, dist_m: float) -> float:
        """
        Return the fused curvature estimate at the current travel distance.

        Parameters
        ----------
        dist_m : float
            Current cumulative odometry distance.

        Returns
        -------
        float  — fused curvature value.
        """
        # Collect all predictions whose target distance is close to dist_m.
        # Paper's default is ±0.5m (half of LABEL_DELTA_M), but that lets
        # multiple past-frame entries into each query, averaging in stale-LiDAR
        # noise. cfg.FUSION_QUERY_TOLERANCE_M (default 0.25m) restricts to the
        # nearest bucket only.
        tolerance = cfg.FUSION_QUERY_TOLERANCE_M
        candidates = []
        for d, entries in self._buffer.items():
            if abs(d - dist_m) <= tolerance:
                candidates.extend(entries)

        if not candidates:
            return 0.0

        if self.method == 'none':
            # Instantaneous — return the freshest k=0 entry by tick (robust to
            # dict iteration order). Pre-decay behavior unchanged.
            return max(candidates, key=lambda e: e[2])[0]

        curvatures = [entry[0] for entry in candidates]

        # Frame-age decay shared by both `uniform` and `evidential` ages — the
        # two modes differ ONLY in whether the 1/Var confidence factor is
        # multiplied in. exp(-age/TAU) downweights stale predictions whose ego
        # pose has diverged from the current frame (BC-specific failure mode:
        # past-frame heads encode a stale ego pose, so an over-aged equal-weight
        # average washes out the current frame's recovery signal — drove the
        # uniform-mode straight-road drift crash).
        tau = cfg.FUSION_TAU_TICKS
        if math.isinf(tau) or tau <= 0:
            # Decay disabled — recovers the paper-original baselines:
            #   uniform   → equal-weight mean (Algorithm 1, w_i = 1)
            #   evidential→ confidence-weighted mean (Algorithm 1, w_i = 1/Var)
            decay = [1.0] * len(candidates)
        else:
            decay = [math.exp(-(self._tick - entry[2]) / tau)
                     for entry in candidates]

        if self.method == 'uniform':
            # Time-weighted equal-weight average — no confidence term.
            total_w = sum(decay)
            if total_w < 1e-12:
                return sum(curvatures) / len(curvatures)
            return sum(c * d for c, d in zip(curvatures, decay)) / total_w

        # evidential: confidence × age-decay weighting.
        weights = [entry[1] * d for entry, d in zip(candidates, decay)]
        total_w = sum(weights)
        if total_w < 1e-12:
            return sum(curvatures) / len(curvatures)
        return sum(c * w for c, w in zip(curvatures, weights)) / total_w
