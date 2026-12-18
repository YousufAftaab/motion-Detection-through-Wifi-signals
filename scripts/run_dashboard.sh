#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$ROOT_DIR"
exec "$ROOT_DIR/.venv/bin/uvicorn" backend.server:app --host 127.0.0.1 --port 8000
