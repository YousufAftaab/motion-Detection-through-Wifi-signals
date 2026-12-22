#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
UVICORN="$ROOT_DIR/.venv/bin/uvicorn"

if [[ ! -x "$UVICORN" ]]; then
  echo "Error: Virtual environment not found at $ROOT_DIR/.venv" >&2
  echo "Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

cd "$ROOT_DIR"
exec "$UVICORN" backend.server:app --host 127.0.0.1 --port 8000 "$@"
