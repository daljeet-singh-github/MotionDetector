"""
Signal Processor — quad-channel (RSSI + RTT + Jitter + Loss)
=============================================================
Each signal goes through an independent processing pipeline:

  RSSI, RTT, Jitter  →  Hampel → EMA baseline → residual → rolling variance → energy
  Loss %             →  direct energy (33/67/100 % maps to 33/67/100 energy units)

After auto-calibration the idle variance for RSSI and RTT channels is measured
and used to normalise them onto the 0–100 "energy" scale.  Jitter uses the same
normalisation as RTT (shares threshold).  Loss is already 0–100 so it maps
directly.

Combined energy = max(rssi_energy, rtt_energy, jitter_energy × 0.8, loss_energy)

Why multiple channels help on Windows
--------------------------------------
Windows RSSI has 2 % steps ≈ 2 dBm — a walk-past of 1–3 dBm is invisible.
Ping RTT has 1 ms resolution; jitter and packet-loss spike reliably when
someone blocks the WiFi path.  Using all four channels gives much earlier
and more reliable detection.
"""

import numpy as np
from collections import deque


class SignalProcessor:

    def __init__(
        self,
        window_size: int = 60,
        hampel_half_win: int = 5,
        hampel_sigma: float = 3.0,
        rssi_ema_alpha: float = 0.02,   # slow: tracks ~50-sample drift
        rtt_ema_alpha: float = 0.08,    # faster: RTT baseline shifts sooner
        jitter_ema_alpha: float = 0.1,
        variance_window: int = 6,       # narrow: catch transient walk-past events
        calibration_samples: int = 40,
    ):
        self._hk    = hampel_half_win
        self._ht    = hampel_sigma
        self._win   = window_size
        self._var_w = variance_window
        self._cal_n = calibration_samples

        # ── RSSI channel ──────────────────────────────────────────────
        self._rssi_raw  : deque = deque(maxlen=window_size * 2)
        self._rssi_filt : deque = deque(maxlen=window_size)
        self._rssi_var  : deque = deque(maxlen=window_size)
        self._rssi_ema  : float | None = None
        self._rssi_alpha = rssi_ema_alpha

        # ── RTT channel ───────────────────────────────────────────────
        self._rtt_raw   : deque = deque(maxlen=window_size * 2)
        self._rtt_filt  : deque = deque(maxlen=window_size)
        self._rtt_var   : deque = deque(maxlen=window_size)
        self._rtt_ema   : float | None = None
        self._rtt_alpha  = rtt_ema_alpha

        # ── Jitter channel (std-dev of burst pings) ───────────────────
        self._jitter_raw  : deque = deque(maxlen=window_size * 2)
        self._jitter_filt : deque = deque(maxlen=window_size)
        self._jitter_var  : deque = deque(maxlen=window_size)
        self._jitter_ema  : float | None = None
        self._jitter_alpha = jitter_ema_alpha

        # ── Combined energy history (for chart) ───────────────────────
        self._energy_buf: deque = deque(maxlen=window_size)

        # ── Calibration ───────────────────────────────────────────────
        self._cal_rssi_var   : list = []
        self._cal_rtt_var    : list = []
        self._cal_jitter_var : list = []
        self._calibrated     : bool = False
        self._rssi_thresh    : float = 1.0
        self._rtt_thresh     : float = 10.0
        self._jitter_thresh  : float = 1.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        rssi: float,
        rtt_ms: float = 0.0,
        rtt_jitter: float = 0.0,
        rtt_loss_pct: float = 0.0,
        rtt_valid: bool = False,
    ) -> dict:
        """
        Ingest one sample; returns features including combined_energy (0–100).
        combined_energy is what the MotionDetector should consume.
        """
        # ── RSSI pipeline ─────────────────────────────────────────────
        self._rssi_raw.append(rssi)
        rssi_f = self._hampel(rssi, self._rssi_raw)
        self._rssi_filt.append(rssi_f)

        if self._rssi_ema is None:
            self._rssi_ema = rssi_f
        else:
            self._rssi_ema = self._rssi_alpha * rssi_f + (1 - self._rssi_alpha) * self._rssi_ema

        rssi_var = self._rolling_var(self._rssi_filt)
        self._rssi_var.append(rssi_var)

        # ── RTT + Jitter + Loss pipelines ─────────────────────────────
        rtt_var    = 0.0
        jitter_var = 0.0
        loss_energy = 0.0
        rtt_has_data = False

        if rtt_valid and 0 < rtt_ms < 900:
            # RTT mean pipeline
            self._rtt_raw.append(rtt_ms)
            rtt_f = self._hampel(rtt_ms, self._rtt_raw)
            self._rtt_filt.append(rtt_f)

            if self._rtt_ema is None:
                self._rtt_ema = rtt_f
            else:
                self._rtt_ema = self._rtt_alpha * rtt_f + (1 - self._rtt_alpha) * self._rtt_ema

            rtt_var = self._rolling_var(self._rtt_filt)
            self._rtt_var.append(rtt_var)

            # Jitter pipeline
            if rtt_jitter >= 0:
                self._jitter_raw.append(rtt_jitter)
                jitter_f = self._hampel(rtt_jitter, self._jitter_raw)
                self._jitter_filt.append(jitter_f)

                if self._jitter_ema is None:
                    self._jitter_ema = jitter_f
                else:
                    self._jitter_ema = (self._jitter_alpha * jitter_f
                                        + (1 - self._jitter_alpha) * self._jitter_ema)

                jitter_var = self._rolling_var(self._jitter_filt)
                self._jitter_var.append(jitter_var)

            # Loss: direct energy (already 0 / 33.3 / 66.7 / 100.0)
            loss_energy = min(rtt_loss_pct, 100.0)

            rtt_has_data = True

        # ── Calibration ───────────────────────────────────────────────
        if not self._calibrated:
            self._cal_rssi_var.append(rssi_var)
            if rtt_has_data:
                self._cal_rtt_var.append(rtt_var)
                self._cal_jitter_var.append(jitter_var)
            if len(self._cal_rssi_var) >= self._cal_n:
                self._finish_calibration()

        # ── Normalise to 0–100 energy scale ───────────────────────────
        # 50 = exactly at the motion threshold; >50 = motion
        rssi_energy   = min(rssi_var   / max(self._rssi_thresh,   1e-6) * 50.0, 100.0)
        rtt_energy    = min(rtt_var    / max(self._rtt_thresh,    1e-6) * 50.0, 100.0) if rtt_has_data else 0.0
        jitter_energy = min(jitter_var / max(self._jitter_thresh, 1e-6) * 50.0, 100.0) if rtt_has_data else 0.0

        combined = max(rssi_energy, rtt_energy, jitter_energy * 0.8, loss_energy)
        self._energy_buf.append(combined)

        return {
            "raw"           : rssi,
            "filtered"      : round(rssi_f, 2),
            "baseline"      : round(self._rssi_ema or rssi, 2),
            "deviation"     : round(rssi_f - (self._rssi_ema or rssi), 2),
            "variance"      : round(rssi_var, 4),
            "rtt_ms"        : round(rtt_ms, 1),
            "rtt_var"       : round(rtt_var, 4),
            "rtt_jitter"    : round(rtt_jitter, 2),
            "rtt_loss_pct"  : round(rtt_loss_pct, 1),
            "rssi_energy"   : round(rssi_energy, 1),
            "rtt_energy"    : round(rtt_energy, 1),
            "jitter_energy" : round(jitter_energy, 1),
            "loss_energy"   : round(loss_energy, 1),
            "combined_energy": round(combined, 1),
            # legacy alias used by dashboard
            "motion_energy" : round(combined, 1),
        }

    def get_history(self) -> dict:
        return {
            "raw"      : [round(x, 1)  for x in list(self._rssi_raw)[-60:]],
            "filtered" : [round(x, 2)  for x in list(self._rssi_filt)[-60:]],
            "variance" : [round(x, 4)  for x in list(self._rssi_var)[-60:]],
            "rtt_var"  : [round(x, 4)  for x in list(self._rtt_var)[-60:]],
            "energy"   : [round(x, 1)  for x in list(self._energy_buf)[-60:]],
            "baseline" : round(self._rssi_ema, 2) if self._rssi_ema else 0.0,
        }

    def recalibrate(self):
        self._cal_rssi_var.clear()
        self._cal_rtt_var.clear()
        self._cal_jitter_var.clear()
        self._calibrated   = False
        self._rssi_ema     = None
        self._rtt_ema      = None
        self._jitter_ema   = None
        self._rssi_thresh  = 1.0
        self._rtt_thresh   = 10.0
        self._jitter_thresh = 1.0
        for buf in (self._rssi_raw, self._rssi_filt, self._rssi_var,
                    self._rtt_raw,  self._rtt_filt,  self._rtt_var,
                    self._jitter_raw, self._jitter_filt, self._jitter_var,
                    self._energy_buf):
            buf.clear()

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def calibration_progress(self) -> float:
        if self._calibrated:
            return 1.0
        return min(1.0, len(self._cal_rssi_var) / self._cal_n)

    @property
    def suggested_threshold(self) -> float:
        # After normalisation, 50 is always "at threshold".
        return 50.0

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _rolling_var(self, buf: deque) -> float:
        recent = list(buf)[-self._var_w:]
        return float(np.var(recent)) if len(recent) >= 3 else 0.0

    def _hampel(self, value: float, raw_buf: deque) -> float:
        buf = list(raw_buf)
        if len(buf) < 3:
            return value
        window = buf[-min(self._hk * 2 + 1, len(buf)):]
        median = float(np.median(window))
        mad    = float(np.median(np.abs(np.array(window) - median)))
        if mad == 0.0 or abs(value - median) <= self._ht * 1.4826 * mad:
            return value
        return median

    def _finish_calibration(self):
        arr = np.array(self._cal_rssi_var)
        rssi_mean = float(np.mean(arr))
        rssi_std  = float(np.std(arr))
        self._rssi_thresh = max(0.02, min(20.0, rssi_mean + 3.0 * rssi_std))

        if self._cal_rtt_var:
            rtt_arr  = np.array(self._cal_rtt_var)
            rtt_mean = float(np.mean(rtt_arr))
            rtt_std  = float(np.std(rtt_arr))
            self._rtt_thresh = max(0.5, min(5000.0, rtt_mean + 3.0 * rtt_std))

        if self._cal_jitter_var:
            j_arr  = np.array(self._cal_jitter_var)
            j_mean = float(np.mean(j_arr))
            j_std  = float(np.std(j_arr))
            self._jitter_thresh = max(0.1, min(500.0, j_mean + 3.0 * j_std))

        self._calibrated = True
