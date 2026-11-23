"""Baseline de popularidade com média bayesiana.

A média bayesiana puxa a nota de filmes com poucas avaliações para a média
global, evitando que um filme com uma única nota 5 apareça no topo. O score
final multiplica essa média por log(1 + nº de avaliações), favorecendo
filmes que são ao mesmo tempo bem avaliados e muito vistos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class PopularityModel:
    def __init__(self, prior_weight: int = 20) -> None:
        self.prior_weight = prior_weight
        self.scores: dict[int, float] = {}
        self.confidence: dict[int, float] = {}
        self.stats: dict[int, tuple[float, int]] = {}

    def fit(self, ratings: pd.DataFrame) -> PopularityModel:
        if ratings.empty:
            self.scores, self.confidence, self.stats = {}, {}, {}
            return self
        global_mean = ratings["rating"].mean()
        grouped = ratings.groupby("item_id")["rating"].agg(["sum", "count", "mean"])
        c = self.prior_weight
        bayes = (grouped["sum"] + c * global_mean) / (grouped["count"] + c)
        score = bayes * np.log1p(grouped["count"])
        self.scores = score.to_dict()
        # Confiança em [0, 1]: quão "estabelecido" o item é na base.
        log_count = np.log1p(grouped["count"])
        self.confidence = (log_count / log_count.max()).to_dict()
        self.stats = {int(i): (float(m), int(n)) for i, m, n in zip(grouped.index, grouped["mean"], grouped["count"])}
        return self

    def score(self) -> dict[int, float]:
        return self.scores
