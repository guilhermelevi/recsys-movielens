"""Filtragem colaborativa com PureSVD.

PureSVD (Cremonesi et al., 2010) fatora a matriz usuário x item, preenchendo
as avaliações ausentes com zero, e usa a reconstrução de baixo posto como
score de relevância. Para top-N costuma superar modelos que tentam prever a
nota exata, e tem uma propriedade útil para a API: o vetor de um usuário pode
ser calculado por projeção ("fold-in") a partir das avaliações atuais dele,
sem retreinar o modelo. Assim, novas avaliações e usuários novos passam a
influenciar as recomendações imediatamente.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


class PureSVDModel:
    def __init__(self, n_factors: int = 50, random_state: int = 42) -> None:
        self.n_factors = n_factors
        self.random_state = random_state
        self.item_ids: np.ndarray = np.array([], dtype=int)
        self.item_index: dict[int, int] = {}
        self.Vt: np.ndarray | None = None  # (k, n_itens)
        self._item_factors_norm: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.Vt is not None

    def fit(self, ratings: pd.DataFrame) -> PureSVDModel:
        """`ratings` precisa das colunas user_id, item_id, rating."""
        if ratings.empty:
            self.Vt = None
            return self

        user_ids = np.sort(ratings["user_id"].unique())
        self.item_ids = np.sort(ratings["item_id"].unique())
        user_index = {u: i for i, u in enumerate(user_ids)}
        self.item_index = {it: j for j, it in enumerate(self.item_ids)}

        rows = ratings["user_id"].map(user_index).to_numpy()
        cols = ratings["item_id"].map(self.item_index).to_numpy()
        matrix = csr_matrix(
            (ratings["rating"].to_numpy(dtype=float), (rows, cols)),
            shape=(len(user_ids), len(self.item_ids)),
        )

        # O posto da SVD não pode passar do menor lado da matriz.
        k = max(1, min(self.n_factors, min(matrix.shape) - 1))
        svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        svd.fit(matrix)
        self.Vt = svd.components_

        factors = self.Vt.T
        norms = np.linalg.norm(factors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._item_factors_norm = factors / norms
        return self

    def _user_vector(self, user_ratings: dict[int, float]) -> np.ndarray:
        r = np.zeros(len(self.item_ids))
        for item_id, rating in user_ratings.items():
            j = self.item_index.get(item_id)
            if j is not None:
                r[j] = rating
        return r

    def score(self, user_ratings: dict[int, float]) -> dict[int, float]:
        """Score de relevância para cada item conhecido pelo modelo.

        Fold-in: u = r · V ; score = u · Vᵀ  (equivale a r · V · Vᵀ).
        Itens criados depois do último treino ficam de fora; quem cobre
        esses itens é o modelo de conteúdo.
        """
        if not self.is_fitted:
            return {}
        r = self._user_vector(user_ratings)
        if not r.any():
            return {}
        scores = (r @ self.Vt.T) @ self.Vt
        return dict(zip(self.item_ids.tolist(), scores.tolist()))

    def item_similarity(self, item_id: int, other_ids: list[int]) -> dict[int, float]:
        """Similaridade de cosseno entre itens no espaço latente."""
        if not self.is_fitted or item_id not in self.item_index:
            return {}
        base = self._item_factors_norm[self.item_index[item_id]]
        out = {}
        for other in other_ids:
            j = self.item_index.get(other)
            if j is not None:
                out[other] = float(self._item_factors_norm[j] @ base)
        return out
