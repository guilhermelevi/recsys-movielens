"""Fixtures compartilhadas.

Os testes usam um mini-MovieLens sintético com estrutura conhecida:
fãs de ficção científica (usuários 1-10) e fãs de romance (11-20). Assim dá
para afirmar coisas como "um fã de sci-fi recebe sci-fi" sem depender do
dataset real, e a suíte roda em poucos segundos.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.recommender import HybridRecommender
from app.recommender.data import load_movielens

SCIFI = list(range(1, 7))
ROMANCE = list(range(7, 13))
HORROR = [13]

MOVIES = (
    [(i, f"Space Movie {i} (2000)", "Sci-Fi|Action") for i in SCIFI]
    + [(i, f"Love Story {i} (2001)", "Romance|Drama") for i in ROMANCE]
    + [(13, "Scary Night (1999)", "Horror")]
)


def _ratings() -> list[tuple[int, int, float, int]]:
    rows, ts = [], 1_000_000_000
    for user in range(1, 21):
        fan_of, other = (SCIFI, ROMANCE) if user <= 10 else (ROMANCE, SCIFI)
        # Cada usuário deixa de avaliar um item "do seu lado" para que haja o que recomendar.
        skip = fan_of[user % len(fan_of)]
        for item in fan_of:
            if item != skip:
                rows.append((user, item, 5.0, ts))
        for item in other[:2]:
            rows.append((user, item, 1.5, ts))
        ts += 1
    return rows


def write_dataset(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "movies.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "title", "genres"])
        w.writerows(MOVIES)
    with open(directory / "ratings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        w.writerows(_ratings())
    with open(directory / "tags.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "tag", "timestamp"])
        w.writerows([(1, 1, "spaceship", 1), (1, 2, "spaceship", 1), (11, 7, "wedding", 1)])
    return directory


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    return write_dataset(tmp_path_factory.mktemp("data"))


@pytest.fixture(scope="session")
def dataset(data_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_movielens(data_dir)


# A base sintética tem só dois "gostos" (sci-fi e romance), ou seja, posto ~2.
# Por isso os fixtures usam 2 fatores na SVD: com mais fatores o modelo passa a
# ajustar ruído e o resultado dos testes fica dependente da versão do scikit-learn.
@pytest.fixture()
def model(dataset) -> HybridRecommender:
    items, ratings = dataset
    return HybridRecommender(n_factors=2, shrinkage=5, content_share=0.2).fit(items, ratings)


@pytest.fixture()
def client(tmp_path, data_dir):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        data_dir=data_dir,
        seed_on_startup=True,
        n_factors=2,
        shrinkage=5,
        content_share=0.2,
    )
    with TestClient(create_app(settings)) as c:
        yield c
