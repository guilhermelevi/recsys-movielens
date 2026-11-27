"""Recomendador híbrido: colaborativo + conteúdo + popularidade.

Peso de cada componente para um usuário com n avaliações:

    w_cf      = n / (n + shrinkage)                 # cresce com o histórico
    w_content = (1 - w_cf) * content_share          # personaliza o cold start
    w_pop     = (1 - w_cf) * (1 - content_share)    # base segura no cold start

Se o usuário declarou gêneros favoritos, content_share sobe para pelo menos
FAVORITE_CONTENT_SHARE: preferência explícita merece mais peso.

O score de conteúdo é multiplicado pela confiança de popularidade do item
(log do nº de avaliações, normalizado). Sem isso, o conteúdo puro empurra
filmes obscuros que só "batem" no gênero; a avaliação offline mostrou que
esse ajuste melhora bastante o NDCG (ver docs/MODELO.md).

Cada componente é normalizado (min-max) entre os candidatos antes da soma,
porque as escalas dos scores são diferentes. Usuário sem avaliações e sem
gêneros favoritos recebe só popularidade.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .collaborative import PureSVDModel
from .content import ContentModel
from .popularity import PopularityModel

STRATEGIES = ("hybrid", "collaborative", "content", "popular")
SIMILAR_STRATEGIES = ("hybrid", "collaborative", "content")
LIKED_THRESHOLD = 4.0
FAVORITE_CONTENT_SHARE = 0.6
NEW_ITEM_CONFIDENCE = 0.3  # item sem nenhuma avaliação ainda não é descartado


@dataclass
class Recommendation:
    item_id: int
    title: str
    genres: list[str]
    score: float
    reason: str
    components: dict[str, float] = field(default_factory=dict)


@dataclass
class RecommendationResult:
    strategy_requested: str
    strategy_used: str
    weights: dict[str, float]
    items: list[Recommendation]


def _minmax(scores: dict[int, float], candidates: np.ndarray) -> np.ndarray:
    """Normaliza os scores dos candidatos para [0, 1]; ausentes viram 0."""
    values = np.array([scores.get(int(i), np.nan) for i in candidates], dtype=float)
    present = ~np.isnan(values)
    if not present.any():
        return np.zeros(len(candidates))
    lo, hi = values[present].min(), values[present].max()
    out = np.zeros(len(candidates))
    out[present] = (values[present] - lo) / (hi - lo) if hi > lo else 1.0
    return out


class HybridRecommender:
    def __init__(
        self,
        n_factors: int = 50,
        shrinkage: float = 10.0,
        content_share: float = 0.2,
        svd_center: bool = False,
    ) -> None:
        self.n_factors = n_factors
        self.svd_center = svd_center
        self.shrinkage = shrinkage
        self.content_share = content_share
        self.cf = PureSVDModel(n_factors=n_factors, center=svd_center)
        self.content = ContentModel()
        self.popularity = PopularityModel()
        self.items: dict[int, dict] = {}
        self.item_ids = np.array([], dtype=int)

    # ------------------------------------------------------------------ treino
    def fit(self, items: pd.DataFrame, ratings: pd.DataFrame) -> HybridRecommender:
        """`items`: item_id, title, genres (lista), tags. `ratings`: user_id, item_id, rating."""
        self.items = {int(r.item_id): {"title": r.title, "genres": list(r.genres)} for r in items.itertuples()}
        self.item_ids = np.array(sorted(self.items), dtype=int)
        self.content.fit(items)
        self.cf.fit(ratings)
        self.popularity.fit(ratings)
        return self

    def add_item(self, item_id: int, title: str, genres: list[str], tags: str | None = None) -> None:
        self.items[item_id] = {"title": title, "genres": list(genres)}
        self.item_ids = np.array(sorted(self.items), dtype=int)
        self.content.add_item(item_id, genres, tags)

    # ------------------------------------------------------------ recomendação
    def weights_for(
        self, user_ratings: dict[int, float], strategy: str, favorite_genres: list[str]
    ) -> tuple[str, dict]:
        n_cf = sum(1 for i in user_ratings if i in self.cf.item_index)
        has_content_signal = bool(user_ratings) or bool(favorite_genres)

        if strategy == "collaborative" and n_cf > 0:
            return "collaborative", {"collaborative": 1.0, "content": 0.0, "popularity": 0.0}
        if strategy == "content" and has_content_signal:
            return "content", {"collaborative": 0.0, "content": 1.0, "popularity": 0.0}
        if strategy == "hybrid" and has_content_signal:
            w_cf = n_cf / (n_cf + self.shrinkage)
            share = max(self.content_share, FAVORITE_CONTENT_SHARE) if favorite_genres else self.content_share
            return "hybrid", {
                "collaborative": round(w_cf, 4),
                "content": round((1.0 - w_cf) * share, 4),
                "popularity": round((1.0 - w_cf) * (1.0 - share), 4),
            }
        # Sem sinal suficiente para a estratégia pedida: cai para popularidade.
        return "popular", {"collaborative": 0.0, "content": 0.0, "popularity": 1.0}

    def recommend(
        self,
        user_ratings: dict[int, float],
        k: int = 10,
        strategy: str = "hybrid",
        favorite_genres: list[str] | None = None,
        explain: bool = True,
    ) -> RecommendationResult:
        if strategy not in STRATEGIES:
            raise ValueError(f"estratégia inválida: {strategy}")
        favorite_genres = favorite_genres or []
        used, weights = self.weights_for(user_ratings, strategy, favorite_genres)

        rated = np.fromiter(user_ratings.keys(), dtype=int, count=len(user_ratings))
        candidates = self.item_ids[~np.isin(self.item_ids, rated)]
        if len(candidates) == 0:
            return RecommendationResult(strategy, used, weights, [])

        components: dict[str, np.ndarray] = {}
        total = np.zeros(len(candidates))
        if weights["collaborative"]:
            components["collaborative"] = _minmax(self.cf.score(user_ratings), candidates)
        if weights["content"]:
            components["content"] = _minmax(self._content_scores(user_ratings, favorite_genres), candidates)
        if weights["popularity"]:
            components["popularity"] = _minmax(self.popularity.score(), candidates)
        for name, values in components.items():
            total += weights[name] * values

        top = np.argsort(-total, kind="stable")[:k]
        liked = self._liked_items(user_ratings)
        recs = []
        for idx in top:
            item_id = int(candidates[idx])
            comp = {name: round(float(v[idx]), 4) for name, v in components.items()}
            reason = self.explain(item_id, comp, weights, liked, favorite_genres) if explain else ""
            recs.append(
                Recommendation(
                    item_id=item_id,
                    title=self.items[item_id]["title"],
                    genres=self.items[item_id]["genres"],
                    score=round(float(total[idx]), 4),
                    reason=reason,
                    components=comp,
                )
            )
        return RecommendationResult(strategy, used, weights, recs)

    # --------------------------------------------------------- itens similares
    def similar_weights(self, item_id: int, strategy: str) -> tuple[str, dict]:
        """Pesos para "filmes parecidos com este".

        Mesma ideia do encolhimento usado para usuários: o colaborativo só é
        confiável quando o filme tem notas suficientes, então
        w_cf = n / (n + shrinkage), com n = nº de avaliações do filme. Filme sem
        avaliações (fora da SVD) usa só conteúdo.
        """
        n = self.popularity.stats.get(item_id, (None, 0))[1]
        in_cf = item_id in self.cf.item_index
        if strategy == "collaborative" and in_cf:
            return "collaborative", {"collaborative": 1.0, "content": 0.0}
        if strategy == "hybrid" and in_cf:
            w_cf = n / (n + self.shrinkage)
            return "hybrid", {"collaborative": round(w_cf, 4), "content": round(1.0 - w_cf, 4)}
        return "content", {"collaborative": 0.0, "content": 1.0}

    def similar_items(self, item_id: int, k: int = 10, strategy: str = "hybrid") -> RecommendationResult:
        """Top-k filmes parecidos com `item_id`, cada um com o motivo.

        - conteúdo: cosseno do TF-IDF de gêneros/tags;
        - colaborativo: cosseno entre os fatores latentes da SVD ("quem viu
          também viu").
        Nos dois, a similaridade é multiplicada pela confiança de popularidade
        do candidato (como na recomendação). Sem isso, filmes com 1 ou 2 notas
        dominam o colaborativo: o vetor deles na SVD é quase ruído e o cosseno
        ignora isso. Só entram filmes com similaridade positiva.
        """
        if strategy not in SIMILAR_STRATEGIES:
            raise ValueError(f"estratégia inválida: {strategy}")
        if item_id not in self.items:
            return RecommendationResult(strategy, strategy, {}, [])
        used, weights = self.similar_weights(item_id, strategy)

        candidates = self.item_ids[self.item_ids != item_id]
        others = candidates.tolist()
        conf = self.popularity.confidence
        sources = {"collaborative": self.cf, "content": self.content}
        raw: dict[str, dict[int, float]] = {
            name: {
                i: s * conf.get(i, NEW_ITEM_CONFIDENCE)
                for i, s in sources[name].item_similarity(item_id, others).items()
                if s > 0
            }
            for name in ("collaborative", "content")
            if weights[name]
        }

        components = {name: _minmax(scores, candidates) for name, scores in raw.items()}
        total = np.zeros(len(candidates))
        for name, values in components.items():
            total += weights[name] * values
        has_signal = np.array([any(raw[n].get(i, 0.0) > 0 for n in raw) for i in others], dtype=bool)

        recs = []
        for idx in np.argsort(-total, kind="stable"):
            if len(recs) == k:
                break
            if not has_signal[idx]:
                continue
            other = int(candidates[idx])
            comp = {name: round(float(v[idx]), 4) for name, v in components.items()}
            recs.append(
                Recommendation(
                    item_id=other,
                    title=self.items[other]["title"],
                    genres=self.items[other]["genres"],
                    score=round(float(total[idx]), 4),
                    reason=self._similar_reason(item_id, other, comp, weights),
                    components=comp,
                )
            )
        return RecommendationResult(strategy, used, weights, recs)

    def _similar_reason(self, item_id: int, other: int, components: dict[str, float], weights: dict) -> str:
        contrib = {n: weights[n] * v for n, v in components.items()}
        dominant = max(contrib, key=contrib.get)
        if dominant == "collaborative":
            return f"Quem viu '{self.items[item_id]['title']}' também viu este."
        base_genres = self.items[item_id]["genres"]
        shared = [g for g in self.items[other]["genres"] if g in base_genres]
        if shared:
            return f"Gêneros em comum: {', '.join(shared)}."
        return "Tags parecidas."

    def _content_scores(self, user_ratings: dict[int, float], favorite_genres: list[str]) -> dict[int, float]:
        conf = self.popularity.confidence
        return {
            i: max(sim, 0.0) * conf.get(i, NEW_ITEM_CONFIDENCE)
            for i, sim in self.content.score(user_ratings, favorite_genres).items()
        }

    # ---------------------------------------------------------------- explicação
    @staticmethod
    def _liked_items(user_ratings: dict[int, float], limit: int = 50) -> list[int]:
        liked = [i for i, r in user_ratings.items() if r >= LIKED_THRESHOLD]
        if not liked and user_ratings:
            best = max(user_ratings.values())
            liked = [i for i, r in user_ratings.items() if r == best and r > 2.75]
        liked.sort(key=lambda i: -user_ratings[i])
        return liked[:limit]

    def explain(
        self,
        item_id: int,
        components: dict[str, float],
        weights: dict[str, float],
        liked: list[int],
        favorite_genres: list[str],
    ) -> str:
        contrib = {n: weights[n] * v for n, v in components.items()}
        dominant = max(contrib, key=contrib.get) if contrib else "popularity"
        genres = self.items[item_id]["genres"]

        if dominant in ("collaborative", "content") and liked:
            model = self.cf if dominant == "collaborative" else self.content
            sims = model.item_similarity(item_id, liked)
            if sims:
                anchor = max(sims, key=sims.get)
                title = self.items.get(anchor, {}).get("title", f"item {anchor}")
                if dominant == "collaborative":
                    return f"Quem gostou de '{title}' também gostou deste."
                shared = [g for g in genres if g in self.items.get(anchor, {}).get("genres", [])]
                extra = f" (em comum: {', '.join(shared)})" if shared else ""
                return f"Parecido com '{title}', que você avaliou bem{extra}."

        fav_match = [g for g in genres if g.lower() in {f.lower() for f in favorite_genres}]
        if dominant == "content" and fav_match:
            return f"Combina com seus gêneros favoritos: {', '.join(fav_match)}."

        mean, count = self.popularity.stats.get(item_id, (None, 0))
        if count:
            return f"Popular na base: nota média {mean:.1f} em {count} avaliações."
        return "Item recente, recomendado pelo conteúdo."
