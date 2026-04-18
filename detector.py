"""
Motion Detector — with proximity (distance) filtering
======================================================
Hysteresis state machine converts combined_energy (0–100) into a clean
MOTION / NO_MOTION / COOLDOWN state, but with a proximity ceiling:

  Energy < clear_threshold          → idle, no motion
  clear_threshold ≤ energy < 50    → building up toward confirm
  50 ≤ energy ≤ max_energy         → IN_RANGE — counts toward detection ✓
  energy > max_energy              → NEAR — too close, suppressed ✗

The idea: objects close to the WiFi path cause very large signal disruptions
(high energy).  A person sitting at their desk ~1 m away will regularly spike
above max_energy.  A person 3 m+ away produces medium energy that falls in
the [50, max_energy] window.

Zone calibration
----------------
Call start_zone_calibration().  For the next ~30 s the user should move
normally at their desk.  The detector records the peak combined_energy seen
during that window and sets max_energy = peak × 1.2 (20 % headroom).
Progress is reported via zone_cal_progress (0.0 → 1.0).

State machine
-------------

  NO_MOTION ──(energy ≥ threshold AND energy ≤ max_energy for N samples)──►
  MOTION_DETECTED ──(energy < clear_threshold for N samples)──►
  COOLDOWN ──(timer expires)──► NO_MOTION

  NEAR zone hit resets the consecutive counter so it never triggers.
"""

import time
from enum import Enum
from dataclasses import dataclass
from typing import Optional
from datetime import datetime


class MotionState(str, Enum):
    NO_MOTION        = "no_motion"
    MOTION_DETECTED  = "motion_detected"
    COOLDOWN         = "cooldown"


class ProximityZone(str, Enum):
    NEAR     = "near"       # energy > max_energy  → too close, suppressed
    IN_RANGE = "in_range"   # threshold ≤ energy ≤ max_energy → detect
    FAR      = "far"        # energy < threshold   → no motion


@dataclass
class MotionEvent:
    timestamp:  float
    event_type: str           # "start" | "end"
    duration:   Optional[float] = None

    @property
    def time_str(self) -> str:
        return datetime.fromtimestamp(self.timestamp).strftime("%H:%M:%S")


# Zone calibration takes 30 s × 2 samples/s = 60 samples
_ZONE_CAL_SAMPLES = 60


class MotionDetector:

    def __init__(
        self,
        motion_threshold: float = 50.0,
        clear_threshold:  float = 20.0,
        max_energy:       float = 100.0,   # proximity ceiling; 100 = disabled
        confirm_count:    int   = 3,
        cooldown_sec:     float = 3.0,
        max_events:       int   = 200,
    ):
        self.motion_threshold = motion_threshold
        self.clear_threshold  = clear_threshold
        self.max_energy       = max_energy
        self.confirm_count    = confirm_count
        self.cooldown_sec     = cooldown_sec

        self.state = MotionState.NO_MOTION
        self._consecutive:    int            = 0
        self._motion_start:   Optional[float] = None
        self._cooldown_start: Optional[float] = None

        self._events:    list[MotionEvent] = []
        self._max_events = max_events
        self.total_motions: int = 0
        self._session_start: float = time.time()

        # Zone calibration state
        self._zone_cal_active:  bool  = False
        self._zone_cal_samples: int   = 0
        self._zone_cal_buf:     list  = []   # all energy values during cal window
        self._zone_cal_result:  str   = ""   # "success" | "low_movement" | ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, energy: float) -> dict:
        """Process one energy sample and return current state dict."""
        now  = time.time()
        prev = self.state

        # Feed zone calibration
        if self._zone_cal_active:
            self._zone_cal_buf.append(energy)
            self._zone_cal_samples += 1
            if self._zone_cal_samples >= _ZONE_CAL_SAMPLES:
                self._finish_zone_calibration()

        # Determine proximity zone.
        # Guard: if max_energy <= motion_threshold (bad calibration or disabled),
        # skip the NEAR ceiling so detection still works.
        proximity_active = self.max_energy > self.motion_threshold
        if proximity_active and energy > self.max_energy:
            zone = ProximityZone.NEAR
        elif energy >= self.motion_threshold:
            zone = ProximityZone.IN_RANGE
        else:
            zone = ProximityZone.FAR

        # State machine ────────────────────────────────────────────────
        if self.state == MotionState.NO_MOTION:
            if zone == ProximityZone.IN_RANGE:
                self._consecutive += 1
                if self._consecutive >= self.confirm_count:
                    self.state = MotionState.MOTION_DETECTED
                    self._motion_start = now
                    self._consecutive = 0
                    self._append_event("start")
                    self.total_motions += 1
            else:
                # NEAR resets so a close-by person never triggers
                self._consecutive = max(0, self._consecutive - 1)

        elif self.state == MotionState.MOTION_DETECTED:
            if energy < self.clear_threshold:
                self._consecutive += 1
                if self._consecutive >= self.confirm_count:
                    duration = now - (self._motion_start or now)
                    self.state = MotionState.COOLDOWN
                    self._cooldown_start = now
                    self._consecutive = 0
                    self._append_event("end", duration=round(duration, 1))
            else:
                self._consecutive = 0

        elif self.state == MotionState.COOLDOWN:
            elapsed = now - (self._cooldown_start or now)
            if elapsed >= self.cooldown_sec:
                self.state = MotionState.NO_MOTION
                self._consecutive = 0

        return {
            "state":            self.state.value,
            "motion_detected":  self.state == MotionState.MOTION_DETECTED,
            "state_changed":    prev != self.state,
            "zone":             zone.value,
            "energy":           round(energy, 1),
            "total_motions":    self.total_motions,
            "uptime_sec":       int(now - self._session_start),
            "events":           self._recent_events(10),
            "zone_cal_active":   self._zone_cal_active,
            "zone_cal_progress": round(
                min(1.0, self._zone_cal_samples / _ZONE_CAL_SAMPLES), 2
            ) if self._zone_cal_active else 0.0,
            "zone_cal_result":   self._zone_cal_result,
            "proximity_active":  self.max_energy > self.motion_threshold,
        }

    def start_zone_calibration(self):
        """Begin 30-second proximity zone calibration window."""
        self._zone_cal_active  = True
        self._zone_cal_samples = 0
        self._zone_cal_buf     = []
        self._zone_cal_result  = ""

    def reset(self):
        self.state = MotionState.NO_MOTION
        self._consecutive    = 0
        self._motion_start   = None
        self._cooldown_start = None
        self.total_motions   = 0
        self._events.clear()
        self._session_start = time.time()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _finish_zone_calibration(self):
        import numpy as np

        if not self._zone_cal_buf:
            self._zone_cal_result = "low_movement"
            self._zone_cal_active  = False
            self._zone_cal_samples = 0
            return

        arr = np.array(self._zone_cal_buf)

        # Use the 75th-percentile of desk energy as the ceiling.
        # Setting max_energy = p75 means ~75 % of your desk movements
        # exceed the ceiling and are suppressed as NEAR.
        # Far-away motion (which causes smaller disruptions) stays below
        # the ceiling and falls in the IN_RANGE detection band.
        p75 = float(np.percentile(arr, 75))

        # Need a meaningful detection window: [motion_threshold, max_energy]
        # must be at least 5 units wide, and max_energy must be above threshold.
        candidate = round(p75, 1)
        if candidate > self.motion_threshold + 5:
            self.max_energy       = candidate
            self._zone_cal_result = "success"
        else:
            # Desk activity too quiet to distinguish from far motion.
            # Keep filtering disabled so detection still works.
            self.max_energy       = 100.0
            self._zone_cal_result = "low_movement"

        self._zone_cal_active  = False
        self._zone_cal_samples = 0
        self._zone_cal_buf     = []

    def _append_event(self, kind: str, duration: Optional[float] = None):
        self._events.append(MotionEvent(
            timestamp=time.time(),
            event_type=kind,
            duration=duration,
        ))
        if len(self._events) > self._max_events:
            self._events.pop(0)

    def _recent_events(self, n: int) -> list:
        return [
            {
                "time":     e.time_str,
                "type":     e.event_type,
                "duration": e.duration,
            }
            for e in self._events[-n:]
        ]
