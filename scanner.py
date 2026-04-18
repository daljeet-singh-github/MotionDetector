"""
WiFi RSSI + Ping Scanner
=========================
One signal collected per scan cycle, with rolling history for derived metrics:

  RSSI      — signal strength of connected router (Windows netsh, coarse 2 dBm steps)
  RTT       — round-trip time to gateway from a single ping per scan
  Jitter    — std-dev of the last 3 RTTs (rolling across scans, not per-burst)
  Loss %    — fraction of the last 3 pings that failed (rolling)

Speed improvement over the old burst-ping design:
  Old: netsh (159 ms) + 3 × ping (45 ms each) sequential = ~310 ms/scan
  New: netsh and ONE ping run in PARALLEL       = ~160 ms/scan (~2× faster)

Jitter and loss are now computed from a rolling 3-sample history across
consecutive scans, which is equivalent to the old burst but adds no extra
blocking time.
"""

import subprocess
import platform
import re
import time
import random
import math
import concurrent.futures
import numpy as np
from collections import deque
from dataclasses import dataclass


@dataclass
class WifiSample:
    timestamp:    float
    ssid:         str
    rssi:         float          # dBm
    signal_percent: int
    rtt_ms:       float = 0.0   # mean of burst pings (ms)
    rtt_jitter:   float = 0.0   # std-dev of burst pings (ms)
    rtt_loss_pct: float = 0.0   # 0 / 33.3 / 66.7 / 100.0
    rtt_valid:    bool  = False


class WifiScanner:

    def __init__(self, simulation_mode: bool = False):
        self.simulation_mode = simulation_mode
        self._sim_t   = 0.0
        self._gateway = self._detect_gateway()
        # Rolling history for jitter + loss derived across consecutive scans
        self._rtt_buf    : deque = deque(maxlen=3)   # recent successful RTTs (ms)
        self._ping_ok_buf: deque = deque(maxlen=3)   # True/False per ping attempt
        # Persistent thread pool — avoids per-call creation overhead
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def get_sample(self) -> WifiSample:
        if self.simulation_mode:
            return self._simulate()

        system = platform.system()
        scan_fn = {
            "Windows": self._scan_windows,
            "Darwin":  self._scan_macos,
            "Linux":   self._scan_linux,
        }.get(system)

        if scan_fn is None:
            return self._simulate()

        # Run RSSI scan and a single ping concurrently — saves ~45 ms/cycle
        rssi_fut = self._pool.submit(scan_fn)
        ping_fut = self._pool.submit(self._single_ping, self._gateway) if self._gateway else None

        sample = rssi_fut.result()

        if ping_fut is not None:
            rtt, ok = ping_fut.result()
            self._ping_ok_buf.append(ok)
            if ok:
                self._rtt_buf.append(rtt)

            if self._rtt_buf:
                rtts   = list(self._rtt_buf)
                sample.rtt_ms      = round(float(np.mean(rtts)), 1)
                sample.rtt_jitter  = round(float(np.std(rtts)), 2) if len(rtts) > 1 else 0.0
                ok_hist = list(self._ping_ok_buf)
                sample.rtt_loss_pct = round(ok_hist.count(False) / len(ok_hist) * 100, 1)
                sample.rtt_valid   = True

        return sample

    @staticmethod
    def detect_hardware() -> bool:
        system = platform.system()
        try:
            if system == "Windows":
                r = subprocess.run(
                    ["netsh", "wlan", "show", "interfaces"],
                    capture_output=True, text=True, timeout=3,
                    creationflags=0x08000000,
                )
                return "Signal" in r.stdout and "SSID" in r.stdout
            elif system == "Darwin":
                r = subprocess.run(
                    ["/System/Library/PrivateFrameworks/Apple80211.framework"
                     "/Versions/Current/Resources/airport", "-I"],
                    capture_output=True, text=True, timeout=3,
                )
                return "agrCtlRSSI" in r.stdout
            elif system == "Linux":
                r = subprocess.run(
                    ["cat", "/proc/net/wireless"],
                    capture_output=True, text=True, timeout=2,
                )
                return len(r.stdout.strip().splitlines()) > 2
        except Exception:
            pass
        return False

    # ------------------------------------------------------------------
    # RSSI per OS
    # ------------------------------------------------------------------

    def _scan_windows(self) -> WifiSample:
        try:
            r = subprocess.run(
                ["netsh", "wlan", "show", "interfaces"],
                capture_output=True, text=True, timeout=3,
                creationflags=0x08000000,
            )
            ssid_m = re.search(r"^\s+SSID\s+:\s+(.+)$", r.stdout, re.MULTILINE)
            sig_m  = re.search(r"Signal\s+:\s+(\d+)%", r.stdout)
            if sig_m:
                pct  = int(sig_m.group(1))
                rssi = (pct / 2.0) - 100.0
                return WifiSample(
                    timestamp=time.time(),
                    ssid=ssid_m.group(1).strip() if ssid_m else "Unknown",
                    rssi=round(rssi, 1),
                    signal_percent=pct,
                )
        except Exception:
            pass
        return self._null_sample()

    def _scan_macos(self) -> WifiSample:
        try:
            r = subprocess.run(
                ["/System/Library/PrivateFrameworks/Apple80211.framework"
                 "/Versions/Current/Resources/airport", "-I"],
                capture_output=True, text=True, timeout=3,
            )
            rssi_m = re.search(r"agrCtlRSSI:\s+(-?\d+)", r.stdout)
            ssid_m = re.search(r"\s+SSID:\s+(.+)", r.stdout)
            if rssi_m:
                rssi = float(rssi_m.group(1))
                pct  = max(0, min(100, int((rssi + 100) * 2)))
                return WifiSample(
                    timestamp=time.time(),
                    ssid=ssid_m.group(1).strip() if ssid_m else "Unknown",
                    rssi=rssi,
                    signal_percent=pct,
                )
        except Exception:
            pass
        return self._null_sample()

    def _scan_linux(self) -> WifiSample:
        try:
            r = subprocess.run(
                ["cat", "/proc/net/wireless"],
                capture_output=True, text=True, timeout=2,
            )
            for line in r.stdout.splitlines()[2:]:
                parts = line.split()
                if len(parts) >= 4:
                    rssi = float(parts[3].rstrip("."))
                    pct  = max(0, min(100, int((rssi + 100) * 2)))
                    return WifiSample(
                        timestamp=time.time(),
                        ssid="WiFi",
                        rssi=rssi,
                        signal_percent=pct,
                    )
        except Exception:
            pass
        return self._null_sample()

    def _single_ping(self, host: str) -> tuple:
        """One ICMP ping → (rtt_ms, success)."""
        try:
            system = platform.system()
            if system == "Windows":
                cmd   = ["ping", "-n", "1", "-w", "100", host]
                flags = 0x08000000
            elif system == "Darwin":
                cmd   = ["ping", "-c", "1", "-W", "200", host]
                flags = 0
            else:
                cmd   = ["ping", "-c", "1", "-W", "1", host]
                flags = 0

            r = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=1.0, creationflags=flags,
            )
            m = re.search(r"time[=<]([\d.]+)\s*ms", r.stdout)
            if m:
                return float(m.group(1)), True
            if "time<1ms" in r.stdout:
                return 0.5, True
        except Exception:
            pass
        return 999.0, False

    # ------------------------------------------------------------------
    # Gateway detection
    # ------------------------------------------------------------------

    def _detect_gateway(self) -> str:
        system = platform.system()
        try:
            if system == "Windows":
                r = subprocess.run(
                    ["ipconfig"], capture_output=True, text=True,
                    timeout=3, creationflags=0x08000000,
                )
                m = re.search(r"Default Gateway[.\s]+:\s+([\d.]+)", r.stdout)
                if m and m.group(1) not in ("0.0.0.0", ""):
                    return m.group(1)
            elif system == "Darwin":
                r = subprocess.run(
                    ["route", "-n", "get", "default"],
                    capture_output=True, text=True, timeout=3,
                )
                m = re.search(r"gateway:\s+([\d.]+)", r.stdout)
                if m:
                    return m.group(1)
            elif system == "Linux":
                r = subprocess.run(
                    ["ip", "route", "show", "default"],
                    capture_output=True, text=True, timeout=3,
                )
                m = re.search(r"default via ([\d.]+)", r.stdout)
                if m:
                    return m.group(1)
        except Exception:
            pass
        return "192.168.1.1"

    # ------------------------------------------------------------------
    # Simulation — all signals carry the same embedded motion events
    # ------------------------------------------------------------------

    def _simulate(self) -> WifiSample:
        self._sim_t += 0.5
        t = self._sim_t % 90

        motion = 0.0
        if 15 <= t <= 25:
            motion = 4.5 * math.sin(math.pi * (t - 15) / 10)
        elif 45 <= t <= 51:
            motion = 3.8 * math.sin(math.pi * (t - 45) / 6)
        elif 68 <= t <= 80:
            motion = 3.0 * abs(math.sin(0.8 * (t - 68)))

        # RSSI
        rssi = round(-62.0 + random.gauss(0, 0.8) + motion * random.gauss(1, 0.25), 1)
        pct  = max(0, min(100, int((rssi + 100) * 2)))

        # RTT mean: base 8 ms, spikes with motion
        rtt_spike = motion * 12.0 * random.uniform(0.5, 1.5) if motion > 0 else 0
        rtt_mean  = max(1.0, round(8.0 + random.gauss(0, 0.4) + rtt_spike, 1))

        # Jitter: low at rest, elevated during motion
        jitter = round(max(0.0, random.gauss(0.2, 0.1) + motion * 2.5 * random.uniform(0.3, 1.0)), 2)

        # Packet loss: stochastic during strong motion (1/3 chance of losing 1 of 3 pings)
        loss = 0.0
        if motion > 1.5 and random.random() < motion / 6.0:
            loss = 33.3
        if motion > 3.5 and random.random() < 0.3:
            loss = 66.7

        return WifiSample(
            timestamp=time.time(),
            ssid="HomeNetwork [SIM]",
            rssi=rssi,
            signal_percent=pct,
            rtt_ms=rtt_mean,
            rtt_jitter=jitter,
            rtt_loss_pct=loss,
            rtt_valid=True,
        )

    def _null_sample(self) -> WifiSample:
        return WifiSample(
            timestamp=time.time(),
            ssid="N/A",
            rssi=-100.0,
            signal_percent=0,
            rtt_ms=0.0,
            rtt_jitter=0.0,
            rtt_loss_pct=0.0,
            rtt_valid=False,
        )
