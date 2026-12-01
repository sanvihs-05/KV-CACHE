#!/usr/bin/env bash
# Start the live GPU dashboard (WSL), then open http://localhost:8765 in the Windows browser.
#   bash linux/dashboard.sh [--port 8765]
cd "$(dirname "$0")/.."
exec bash linux/cuda_env.sh python -m kvwear.dashboard "$@"
