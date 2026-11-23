#!/usr/bin/env bash
# Roda os testes unitários e de integração com relatório de cobertura.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && source .venv/bin/activate
pytest -q --cov=app --cov-report=term-missing "$@"
