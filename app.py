"""
FastAPI Application
===================
- Serves the dashboard at /
- WebSocket at /ws broadcasts live detection data every 500 ms
- REST API: /api/status  /api/config  /api/recalibrate  /api/calibrate-zone
"""

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

from scanner import WifiScanner
from processor import SignalProcessor
from detector import MotionDetector

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Home Motion Detector", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Global state (initialised on startup)
# ---------------------------------------------------------------------------

scanner:   WifiScanner    | None = None
processor: SignalProcessor | None = None
detector:  MotionDetector  | None = None
ws_clients: Set[WebSocket] = set()
latest_data: dict = {}

config: dict = {
    "simulation_mode":  False,
    "scan_interval":    0.25,
    "motion_threshold": 50.0,   # combined_energy 0-100 scale; 50 = "at threshold"
    "clear_threshold":  20.0,
    "max_energy":       100.0,  # proximity ceiling; 100 = disabled
}

# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def on_startup():
    global scanner, processor, detector, config

    force_sim = os.environ.get("FORCE_SIMULATION", "").lower() in ("1", "true", "yes")

    if not force_sim:
        has_hw = WifiScanner.detect_hardware()
    else:
        has_hw = False

    config["simulation_mode"] = not has_hw

    scanner   = WifiScanner(simulation_mode=config["simulation_mode"])
    processor = SignalProcessor(calibration_samples=60)
    detector  = MotionDetector(
        motion_threshold=config["motion_threshold"],
        clear_threshold=config["clear_threshold"],
        max_energy=config["max_energy"],
    )

    if config["simulation_mode"]:
        print("  [INFO] No live WiFi adapter detected - running in simulation mode.")
    else:
        print("  [INFO] Live WiFi adapter found - monitoring real signal.")

    asyncio.create_task(detection_loop())


# ---------------------------------------------------------------------------
# Detection loop (runs as background asyncio task)
# ---------------------------------------------------------------------------

async def detection_loop():
    """
    Runs every scan_interval seconds.
    1. Poll WiFi RSSI (blocking call pushed to thread pool)
    2. Process signal (quad channel: RSSI, RTT, Jitter, Loss)
    3. Detect motion (with proximity zone filtering)
    4. Broadcast to all WebSocket clients
    """
    global latest_data
    was_calibrated = False
    loop = asyncio.get_event_loop()

    while True:
        try:
            sample   = await loop.run_in_executor(None, scanner.get_sample)
            features = processor.process(
                sample.rssi,
                rtt_ms=sample.rtt_ms,
                rtt_jitter=sample.rtt_jitter,
                rtt_loss_pct=sample.rtt_loss_pct,
                rtt_valid=sample.rtt_valid,
            )

            # Auto-apply calibrated threshold once ready
            if processor.is_calibrated and not was_calibrated:
                was_calibrated = True
                thr = processor.suggested_threshold
                detector.motion_threshold = thr
                detector.clear_threshold  = thr * 0.4
                config["motion_threshold"] = thr
                config["clear_threshold"]  = thr * 0.4

            status = detector.update(features["combined_energy"])

            # Keep config in sync with detector's live max_energy
            # (zone calibration may change it)
            config["max_energy"] = detector.max_energy

            latest_data = {
                "timestamp":          sample.timestamp,
                "ssid":               sample.ssid,
                "rssi":               sample.rssi,
                "signal_percent":     sample.signal_percent,
                "rtt_ms":             sample.rtt_ms,
                "rtt_jitter":         sample.rtt_jitter,
                "rtt_loss_pct":       sample.rtt_loss_pct,
                "rtt_valid":          sample.rtt_valid,
                "rssi_energy":        features["rssi_energy"],
                "rtt_energy":         features["rtt_energy"],
                "jitter_energy":      features["jitter_energy"],
                "loss_energy":        features["loss_energy"],
                "filtered":           features["filtered"],
                "baseline":           features["baseline"],
                "deviation":          features["deviation"],
                "variance":           features["variance"],
                "motion_energy":      features["motion_energy"],
                "motion_detected":    status["motion_detected"],
                "state_changed":      status["state_changed"],
                "state":              status["state"],
                "zone":               status["zone"],
                "total_motions":      status["total_motions"],
                "uptime_sec":         status["uptime_sec"],
                "events":             status["events"],
                "zone_cal_active":    status["zone_cal_active"],
                "zone_cal_progress":  status["zone_cal_progress"],
                "zone_cal_result":    status["zone_cal_result"],
                "proximity_active":   status["proximity_active"],
                "simulation_mode":    config["simulation_mode"],
                "calibration_done":   processor.is_calibrated,
                "calibration_progress": round(processor.calibration_progress, 2),
                "motion_threshold":   round(detector.motion_threshold, 3),
                "clear_threshold":    round(detector.clear_threshold, 3),
                "max_energy":         round(detector.max_energy, 1),
                "history":            processor.get_history(),
            }

            if ws_clients:
                dead: Set[WebSocket] = set()
                msg = json.dumps(latest_data)
                for ws in list(ws_clients):
                    try:
                        await ws.send_text(msg)
                    except Exception:
                        dead.add(ws)
                ws_clients.difference_update(dead)

        except Exception as exc:
            print(f"  [WARN] Detection loop error: {exc}")

        await asyncio.sleep(config["scan_interval"])


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    html_path = Path(__file__).parent / "dashboard.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    ws_clients.add(websocket)
    try:
        if latest_data:
            await websocket.send_text(json.dumps(latest_data))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        ws_clients.discard(websocket)


@app.get("/api/status")
async def api_status():
    return latest_data or {"error": "not ready"}


@app.get("/api/config")
async def api_get_config():
    return config


@app.post("/api/config")
async def api_set_config(request: Request):
    global scanner, detector
    body: dict = await request.json()
    config.update(body)

    if "simulation_mode" in body:
        scanner = WifiScanner(simulation_mode=body["simulation_mode"])
        processor.recalibrate()
        detector.reset()

    if "motion_threshold" in body:
        detector.motion_threshold = float(body["motion_threshold"])
    if "clear_threshold" in body:
        detector.clear_threshold = float(body["clear_threshold"])
    if "max_energy" in body:
        detector.max_energy = float(body["max_energy"])

    return {"ok": True, "config": config}


@app.post("/api/recalibrate")
async def api_recalibrate():
    processor.recalibrate()
    detector.reset()
    return {"ok": True, "message": "Recalibration started - keep the area clear for 20 seconds."}


@app.post("/api/calibrate-zone")
async def api_calibrate_zone():
    """
    Begin 30-second proximity zone calibration.
    Ask the user to move normally at their desk during this window.
    The detector records the energy distribution and sets max_energy at the
    75th-percentile so ~75% of desk movements are suppressed as NEAR.
    """
    if detector._zone_cal_active:
        return {"ok": False, "message": "Zone calibration already in progress."}
    detector.start_zone_calibration()
    return {"ok": True, "message": "Zone calibration started - move normally at your desk for 30 seconds."}
