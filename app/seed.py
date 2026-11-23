"""Carga inicial do MovieLens no banco (executa só se o banco estiver vazio)."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import func, insert, select, text
from sqlalchemy.engine import Engine

from .dataset import ensure_dataset
from .models import Item, Rating, User
from .recommender.data import load_movielens

log = logging.getLogger(__name__)
CHUNK = 5000


def _chunks(rows: list[dict], size: int = CHUNK):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def seed_if_empty(engine: Engine, data_dir: Path) -> bool:
    with engine.begin() as conn:
        if conn.execute(select(func.count()).select_from(Item)).scalar_one() > 0:
            return False

        items, ratings = load_movielens(ensure_dataset(data_dir))
        log.info("Carregando %d itens e %d avaliações do MovieLens...", len(items), len(ratings))

        item_rows = [
            {"id": int(r.item_id), "title": r.title, "genres": "|".join(r.genres), "tags": r.tags}
            for r in items.itertuples()
        ]
        user_rows = [{"id": int(u), "name": None} for u in sorted(ratings["user_id"].unique())]
        rating_rows = [
            {
                "user_id": int(r.user_id),
                "item_id": int(r.item_id),
                "rating": float(r.rating),
                "timestamp": int(r.timestamp),
            }
            for r in ratings.itertuples()
        ]
        for table, rows in ((Item, item_rows), (User, user_rows), (Rating, rating_rows)):
            for chunk in _chunks(rows):
                conn.execute(insert(table), chunk)

        # Inserimos ids explícitos; no Postgres a sequência precisa ser avançada
        # para que novos usuários/itens não colidam com os ids do MovieLens.
        if engine.dialect.name == "postgresql":
            for table in ("users", "items"):
                conn.execute(
                    text(f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), (SELECT MAX(id) FROM {table}))")
                )
    log.info("Carga concluída.")
    return True
