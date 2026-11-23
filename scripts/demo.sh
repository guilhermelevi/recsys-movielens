#!/usr/bin/env bash
# Demonstração ponta a ponta com curl (API precisa estar rodando).
set -euo pipefail
API="${API:-http://localhost:8000}"
j() { python3 -m json.tool --no-ensure-ascii; }

echo "== 1. Usuário novo, só com gêneros favoritos (cold start)"
USER_ID=$(curl -s -X POST "$API/users" -H 'Content-Type: application/json' \
  -d '{"name":"Demo","favorite_genres":["Sci-Fi","Thriller"]}' | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
echo "usuario criado: $USER_ID"
curl -s "$API/users/$USER_ID/recommendations?k=5" | j

echo "== 2. Avalia alguns filmes (Matrix, Inception, Interstellar) e pede de novo"
curl -s -X PUT "$API/users/$USER_ID/preferences" -H 'Content-Type: application/json' \
  -d '{"ratings":[{"item_id":2571,"rating":5},{"item_id":79132,"rating":5},{"item_id":109487,"rating":4.5}]}' | j
curl -s "$API/users/$USER_ID/recommendations?k=5" | j

echo "== 3. Cadastra um filme novo e retreina"
curl -s -X POST "$API/items" -H 'Content-Type: application/json' \
  -d '{"title":"Dune: Part Two (2024)","genres":["Sci-Fi","Adventure"],"tags":["desert","epic","space"]}' | j
curl -s -X POST "$API/admin/retrain" | j
