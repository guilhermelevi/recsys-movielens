"""Mantém o modelo em memória e faz a ponte entre o banco e o recomendador."""

from __future__ import annotations

import logging
import threading
import time

import pandas as pd
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from .models import Rating, User
from .recommender import HybridRecommender, RecommendationResult

log = logging.getLogger(__name__)


class RecommenderService:
    def __init__(
        self,
        engine: Engine,
        n_factors: int,
        shrinkage: float,
        content_share: float,
        svd_center: bool = False,
    ) -> None:
        self.engine = engine
        self.params = {
            "n_factors": n_factors,
            "shrinkage": shrinkage,
            "content_share": content_share,
            "svd_center": svd_center,
        }
        self._model: HybridRecommender | None = None
        self._lock = threading.Lock()
        self.stats: dict = {}

    @property
    def model(self) -> HybridRecommender:
        if self._model is None:
            raise RuntimeError("modelo ainda não treinado")
        return self._model

    def train(self) -> dict:
        """Lê o banco inteiro e treina um modelo novo; troca o atual de forma atômica."""
        start = time.time()
        with self.engine.connect() as conn:
            items = pd.read_sql("SELECT id AS item_id, title, genres, tags FROM items", conn)
            ratings = pd.read_sql("SELECT user_id, item_id, rating FROM ratings", conn)
            n_users = pd.read_sql("SELECT COUNT(*) AS n FROM users", conn)["n"].iloc[0]
        items["genres"] = items["genres"].fillna("").apply(lambda g: [x for x in g.split("|") if x])
        items["tags"] = items["tags"].fillna("")

        model = HybridRecommender(**self.params).fit(items, ratings)
        with self._lock:
            self._model = model
        self.stats = {
            "users": int(n_users),
            "items": len(items),
            "ratings": len(ratings),
            "seconds": round(time.time() - start, 3),
        }
        log.info("Modelo treinado: %s", self.stats)
        return self.stats

    def add_item(self, item_id: int, title: str, genres: list[str], tags: str) -> None:
        with self._lock:
            self.model.add_item(item_id, title, genres, tags)

    def known_genres(self) -> list[str]:
        return sorted({g for meta in self.model.items.values() for g in meta["genres"]})

    def recommend(self, db: Session, user: User, k: int, strategy: str) -> RecommendationResult:
        rows = db.execute(select(Rating.item_id, Rating.rating).where(Rating.user_id == user.id)).all()
        user_ratings = {item_id: rating for item_id, rating in rows}
        favorite = [g.genre for g in user.favorite_genres]
        return self.model.recommend(user_ratings, k=k, strategy=strategy, favorite_genres=favorite)

    def similar(self, item_id: int, k: int, strategy: str) -> RecommendationResult:
        return self.model.similar_items(item_id, k=k, strategy=strategy)
