"""Filtragem baseada em conteúdo com TF-IDF sobre gêneros e tags.

Cada filme vira um documento com tokens de gênero (prefixados com ``g_``)
e as tags que os usuários atribuíram a ele. O perfil do usuário é a soma
ponderada dos vetores dos filmes avaliados (nota alta puxa a favor, nota
baixa puxa contra), somada aos gêneros favoritos declarados. É o que
resolve o cold start: funciona para usuários com poucas avaliações e para
itens novos que ninguém avaliou ainda.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

GENRE_WEIGHT = 2  # gêneros aparecem repetidos para pesarem mais que tags soltas
NEUTRAL_RATING = 2.75  # notas acima disso contam a favor, abaixo contra
FAVORITE_GENRE_WEIGHT = 3.0


def genre_token(genre: str) -> str:
    return "g_" + re.sub(r"[^a-z0-9]+", "_", genre.strip().lower()).strip("_")


def build_document(genres: list[str], tags: str | None) -> str:
    genre_tokens = [genre_token(g) for g in genres if g and g != "(no genres listed)"]
    parts = genre_tokens * GENRE_WEIGHT
    if tags:
        parts.append(tags.lower())
    return " ".join(parts)


class ContentModel:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[\w-]+\b", stop_words="english", sublinear_tf=True)
        self.item_ids: list[int] = []
        self.item_index: dict[int, int] = {}
        self.matrix: csr_matrix | None = None

    def fit(self, items: pd.DataFrame) -> ContentModel:
        """`items` precisa das colunas item_id, genres (lista) e tags (texto)."""
        docs = [build_document(g, t) for g, t in zip(items["genres"], items["tags"])]
        self.matrix = normalize(self.vectorizer.fit_transform(docs)).tocsr()
        self.item_ids = items["item_id"].astype(int).tolist()
        self.item_index = {it: i for i, it in enumerate(self.item_ids)}
        return self

    def add_item(self, item_id: int, genres: list[str], tags: str | None = None) -> None:
        """Inclui um item novo sem refazer o vocabulário (termos inéditos são ignorados
        até o próximo retreino)."""
        row = normalize(self.vectorizer.transform([build_document(genres, tags)]))
        if item_id in self.item_index:
            rows = self.matrix.tolil()
            rows[self.item_index[item_id]] = row
            self.matrix = rows.tocsr()
            return
        self.matrix = vstack([self.matrix, row]).tocsr()
        self.item_index[item_id] = len(self.item_ids)
        self.item_ids.append(item_id)

    def user_profile(
        self, user_ratings: dict[int, float], favorite_genres: list[str] | None = None
    ) -> np.ndarray | None:
        weights = np.zeros(self.matrix.shape[0])
        for item_id, rating in user_ratings.items():
            i = self.item_index.get(item_id)
            if i is not None:
                weights[i] = rating - NEUTRAL_RATING
        profile = np.asarray(self.matrix.T @ weights).ravel()
        if favorite_genres:
            doc = " ".join(genre_token(g) for g in favorite_genres)
            fav = normalize(self.vectorizer.transform([doc])).toarray().ravel()
            profile += FAVORITE_GENRE_WEIGHT * fav
        if not profile.any():
            return None
        return profile

    def score(self, user_ratings: dict[int, float], favorite_genres: list[str] | None = None) -> dict[int, float]:
        profile = self.user_profile(user_ratings, favorite_genres)
        if profile is None:
            return {}
        scores = self.matrix @ profile
        return dict(zip(self.item_ids, np.asarray(scores).ravel().tolist()))

    def item_similarity(self, item_id: int, other_ids: list[int]) -> dict[int, float]:
        i = self.item_index.get(item_id)
        if i is None:
            return {}
        idx = [self.item_index[o] for o in other_ids if o in self.item_index]
        ids = [o for o in other_ids if o in self.item_index]
        if not idx:
            return {}
        sims = (self.matrix[idx] @ self.matrix[i].T).toarray().ravel()
        return dict(zip(ids, sims.tolist()))
