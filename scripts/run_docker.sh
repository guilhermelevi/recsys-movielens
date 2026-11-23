#!/usr/bin/env bash
# Sobe API + Postgres com Docker Compose e espera a API ficar saudável.
set -euo pipefail
cd "$(dirname "$0")/.."
docker compose up -d --build
echo -n "Aguardando a API"
for _ in $(seq 1 60); do
  if curl -fs http://localhost:8000/health > /dev/null; then
    echo; echo "API no ar: http://localhost:8000/docs"; exit 0
  fi
  echo -n "."; sleep 2
done
echo; echo "A API não respondeu a tempo. Veja os logs com: docker compose logs api"; exit 1
