"""Leitura dos CSVs do MovieLens para DataFrames no formato usado pelo recomendador."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_movielens(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    tags_path = data_dir / "tags.csv"

    if tags_path.exists():
        tags = pd.read_csv(tags_path)
        tags["tag"] = tags["tag"].astype(str).str.strip().str.lower()
        tags_per_movie = tags.groupby("movieId")["tag"].apply(lambda t: " ".join(sorted(set(t))))
    else:
        tags_per_movie = pd.Series(dtype=str)

    items = pd.DataFrame(
        {
            "item_id": movies["movieId"].astype(int),
            "title": movies["title"],
            "genres": movies["genres"].fillna("").str.split("|"),
            "tags": movies["movieId"].map(tags_per_movie).fillna(""),
        }
    )
    items["genres"] = items["genres"].apply(lambda gs: [g for g in gs if g and g != "(no genres listed)"])

    ratings = ratings.rename(columns={"userId": "user_id", "movieId": "item_id"})
    return items, ratings[["user_id", "item_id", "rating", "timestamp"]]
