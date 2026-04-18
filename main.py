#!/usr/bin/env python3
"""
Home Motion Detector
====================
WiFi-based passive motion sensing powered by RuView signal processing.
No extra hardware required — uses your existing WiFi adapter.

Usage:
    python main.py                  # auto-detect hardware
    python main.py --sim            # force simulation mode
    python main.py --port 8080      # change port (default 8000)
    python main.py --host 0.0.0.0   # expose on LAN
"""

import argparse
import os
import sys
import webbrowser
import threading
import time


BANNER = """
+--------------------------------------------------+
|         Home Motion Detector  v1.0.0             |
|         Powered by RuView WiFi Sensing           |
+--------------------------------------------------+
"""


def open_browser(url: str, delay: float = 1.5):
    """Open the dashboard in the default browser after a short delay."""
    def _open():
        time.sleep(delay)
        webbrowser.open(url)
    threading.Thread(target=_open, daemon=True).start()


def main():
    parser = argparse.ArgumentParser(
        description="Home Motion Detector — WiFi-based passive sensing"
    )
    parser.add_argument("--sim", action="store_true",
                        help="Force simulation mode (no hardware needed)")
    parser.add_argument("--port", type=int, default=8000,
                        help="HTTP port (default: 8000)")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not open browser automatically")
    args = parser.parse_args()

    print(BANNER)

    if args.sim:
        os.environ["FORCE_SIMULATION"] = "1"
        print("  Mode     : Simulation (--sim flag)")
    else:
        print("  Mode     : Auto-detect hardware")

    url = f"http://{args.host}:{args.port}"
    print(f"  Dashboard: {url}")
    print(f"  API docs : {url}/docs")
    print()
    print("  Press Ctrl+C to stop.\n")

    if not args.no_browser:
        open_browser(url)

    try:
        import uvicorn
        uvicorn.run(
            "app:app",
            host=args.host,
            port=args.port,
            reload=False,
            log_level="warning",
        )
    except KeyboardInterrupt:
        print("\n  Stopped.")
        sys.exit(0)


if __name__ == "__main__":
    main()
