"""Avaliação offline do recomendador.

Protocolo
---------
1. Para cada usuário, 20% das avaliações vão para TESTE (sorteio com semente
   fixa). O restante é TREINO.
2. Do treino, mais 20% por usuário vão para VALIDAÇÃO. Os hiperparâmetros
   (nº de fatores da SVD, shrinkage e fatia do conteúdo) são escolhidos
   olhando só a validação, para não "vazar" o teste para a escolha do modelo.
   O critério é a média do NDCG@10 em dois cenários: "completo" (o usuário
   com todo o histórico de treino) e "cold start" (o usuário com só 3
   avaliações), porque a API precisa servir bem os dois casos.
3. Com os hiperparâmetros escolhidos, o modelo é retreinado no treino completo
   e medido no teste.

Um item do conjunto avaliado é relevante se o usuário deu nota >= 4.
Métricas em top-10: Precision@K, Recall@K, NDCG@K, além de cobertura do
catálogo (fração de filmes distintos que aparecem em alguma recomendação).

Uso:  python -m evaluation.evaluate [--quick]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.dataset import ensure_dataset
from app.recommender import HybridRecommender
from app.recommender.data import load_movielens

ROOT = Path(__file__).resolve().parents[1]
K = 10
RELEVANT_THRESHOLD = 4.0
SEED = 42


def split_per_user(ratings: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    held = np.zeros(len(ratings), dtype=bool)
    for _, idx in ratings.groupby("user_id").indices.items():
        n_hold = int(round(len(idx) * frac))
        if len(idx) >= 5 and n_hold > 0:
            held[rng.choice(idx, size=n_hold, replace=False)] = True
    return ratings[~held].reset_index(drop=True), ratings[held].reset_index(drop=True)


def cold_profiles(train: pd.DataFrame, n: int = 3, seed: int = SEED) -> pd.DataFrame:
    """Simula usuários novos: cada um fica com só `n` avaliações no perfil."""
    return train.groupby("user_id").sample(n=n, random_state=seed)


def evaluate(model: HybridRecommender, train: pd.DataFrame, test: pd.DataFrame, strategy: str) -> dict:
    relevant = test[test["rating"] >= RELEVANT_THRESHOLD].groupby("user_id")["item_id"].apply(set).to_dict()
    train_by_user = {u: dict(zip(g["item_id"], g["rating"])) for u, g in train.groupby("user_id")}
    discounts = 1.0 / np.log2(np.arange(2, K + 2))
    precisions, recalls, ndcgs, recommended = [], [], [], set()

    for user, rel in relevant.items():
        result = model.recommend(train_by_user.get(user, {}), k=K, strategy=strategy, explain=False)
        top = [r.item_id for r in result.items]
        recommended.update(top)
        hits = np.array([1.0 if i in rel else 0.0 for i in top])
        precisions.append(hits.sum() / K)
        recalls.append(hits.sum() / len(rel))
        ideal = discounts[: min(len(rel), K)].sum()
        ndcgs.append(float((hits * discounts[: len(hits)]).sum() / ideal))

    return {
        "precision@10": float(np.mean(precisions)),
        "recall@10": float(np.mean(recalls)),
        "ndcg@10": float(np.mean(ndcgs)),
        "coverage": len(recommended) / len(model.item_ids),
        "users": len(relevant),
    }


def tune(items: pd.DataFrame, train: pd.DataFrame, quick: bool) -> tuple[dict, list[dict]]:
    sub_train, valid = split_per_user(train, 0.2, SEED + 1)
    sub_cold = cold_profiles(sub_train)
    grid = {
        "n_factors": [50] if quick else [20, 50, 100],
        "shrinkage": [10.0] if quick else [5.0, 10.0, 20.0],
        "content_share": [0.2, 0.5] if quick else [0.0, 0.2, 0.35, 0.5],
    }
    rows = []
    for nf in grid["n_factors"]:
        model = HybridRecommender(n_factors=nf).fit(items, sub_train)
        for sh, cs in itertools.product(grid["shrinkage"], grid["content_share"]):
            model.shrinkage, model.content_share = sh, cs
            warm = evaluate(model, sub_train, valid, "hybrid")["ndcg@10"]
            cold = evaluate(model, sub_cold, valid, "hybrid")["ndcg@10"]
            rows.append(
                {
                    "n_factors": nf,
                    "shrinkage": sh,
                    "content_share": cs,
                    "ndcg_warm": warm,
                    "ndcg_cold": cold,
                    "objective": (warm + cold) / 2,
                }
            )
            print(f"  validação nf={nf:<3} sh={sh:<4} cs={cs:<4} completo={warm:.4f} cold={cold:.4f}")
    best = max(rows, key=lambda r: r["objective"])
    return {k: best[k] for k in ("n_factors", "shrinkage", "content_share")}, rows


def _table(results: dict) -> list[str]:
    lines = [
        "| Estratégia | Precision@10 | Recall@10 | NDCG@10 | Cobertura do catálogo |",
        "|---|---|---|---|---|",
    ]
    base = results["popular"]["ndcg@10"]
    for name, m in results.items():
        lift = "" if name == "popular" else f" ({(m['ndcg@10'] / base - 1) * 100:+.0f}% vs popular)"
        lines.append(
            f"| {name} | {m['precision@10']:.4f} | {m['recall@10']:.4f} | "
            f"{m['ndcg@10']:.4f}{lift} | {m['coverage']:.1%} |"
        )
    return lines


def to_markdown(results: dict, cold_results: dict, params: dict, grid_rows: list[dict], elapsed: float) -> str:
    lines = [
        "# Avaliação offline",
        "",
        "Gerado por `python -m evaluation.evaluate`. Protocolo descrito em `docs/MODELO.md`.",
        "",
        f"Hiperparâmetros escolhidos na validação: `n_factors={params['n_factors']}`, "
        f"`shrinkage={params['shrinkage']}`, `content_share={params['content_share']}`.",
        "",
        "## Teste: usuário com histórico completo (top-10)",
        "",
        *_table(results),
        "",
        "## Teste: cold start, usuário com só 3 avaliações (top-10)",
        "",
        *_table(cold_results),
        "",
        f"Usuários avaliados: {results['hybrid']['users']}. Tempo total: {elapsed:.0f}s.",
        "",
        "## Busca de hiperparâmetros (validação, estratégia híbrida)",
        "",
        "Objetivo = média do NDCG@10 nos cenários completo e cold start.",
        "",
        "| n_factors | shrinkage | content_share | NDCG completo | NDCG cold start | Objetivo |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(grid_rows, key=lambda r: -r["objective"]):
        lines.append(
            f"| {r['n_factors']} | {r['shrinkage']} | {r['content_share']} | "
            f"{r['ndcg_warm']:.4f} | {r['ndcg_cold']:.4f} | {r['objective']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="grade de busca reduzida")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    args = parser.parse_args()

    start = time.time()
    items, ratings = load_movielens(ensure_dataset(Path(args.data_dir)))
    train, test = split_per_user(ratings, 0.2, SEED)
    print(f"treino={len(train)} teste={len(test)}")

    print("Escolhendo hiperparâmetros na validação...")
    params, grid_rows = tune(items, train, args.quick)
    print(f"Melhor: {params}")

    model = HybridRecommender(**params).fit(items, train)
    strategies = ("popular", "content", "collaborative", "hybrid")
    cold_train = cold_profiles(train)
    results = {s: evaluate(model, train, test, s) for s in strategies}
    cold_results = {s: evaluate(model, cold_train, test, s) for s in strategies}
    for label, res in (("completo", results), ("cold start", cold_results)):
        print(f"--- {label}")
        for name, m in res.items():
            print(
                f"{name:<14} P@10={m['precision@10']:.4f} R@10={m['recall@10']:.4f} "
                f"NDCG@10={m['ndcg@10']:.4f} cobertura={m['coverage']:.1%}"
            )

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(
        json.dumps({"params": params, "test": results, "test_cold_start": cold_results}, indent=2)
    )
    (reports / "metrics.md").write_text(to_markdown(results, cold_results, params, grid_rows, time.time() - start))
    print(f"Relatório salvo em {reports / 'metrics.md'}")


if __name__ == "__main__":
    main()
