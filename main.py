"""
TAU Subnet — Entry Point
==========================

Run the full subnet simulation or start the API server.

Usage:
    python main.py simulate     # Run 10-epoch simulation
    python main.py serve        # Start FastAPI task server
    python main.py              # Default: simulate
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        _start_server()
    else:
        _run_simulation()


def _run_simulation():
    from simulation.simulate_epoch import run_simulation
    run_simulation()


def _start_server():
    try:
        import uvicorn
    except ImportError:
        print("ERROR: uvicorn not installed. Run: pip install uvicorn")
        sys.exit(1)

    print("Starting TAU Subnet Task Server on http://0.0.0.0:8000")
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    main()
