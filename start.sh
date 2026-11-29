#!/usr/bin/env bash
set -e

# Export backend path
export PYTHONPATH="${PYTHONPATH:-./backend}"

# Use PORT from environment or default to 8001
PORT="${PORT:-8001}"
HOST="${HOST:-0.0.0.0}"
WORKERS="${API_WORKERS:-1}"

echo "Starting MarketResearchAI on ${HOST}:${PORT} with ${WORKERS} worker(s)..."
exec uvicorn app.main:app --host "${HOST}" --port "${PORT}" --workers "${WORKERS}"
