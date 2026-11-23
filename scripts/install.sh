#!/usr/bin/env bash
# Cria um ambiente virtual e instala as dependências (execução sem Docker).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
echo "Pronto. Ative o ambiente com: source .venv/bin/activate"
