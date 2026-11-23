#!/usr/bin/env bash
# Sobe a API localmente com SQLite (sem Docker). Na primeira execução carrega o MovieLens.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --reload
