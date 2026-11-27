"""Avaliação offline do recomendador.

Protocolo
---------
1. Para cada usuário, 20% das avaliações vão para TESTE (sorteio com semente
   fixa). O restante é TREINO.
2. Do treino, mais 20% por usuário vão para VALIDAÇÃO. Os hiperparâmetros
   (nº de fatores da SVD, shrinkage, fatia do conteúdo e centralização das
   notas na SVD) são escolhidos
   olhando só a validação, para não "vazar" o teste para a escolha do modelo.
   O critério é a média do NDCG@10 em dois cenários: "completo" (o usuário
   com todo o histórico de treino) e "cold start" (o usuário com só 3
   avaliações), porque a API precisa servir bem os dois casos.
3. Com os hiperparâmetros escolhidos, o modelo é retreinado no treino completo
   e medido no teste. Para documentar a decisão sobre a centralização, a melhor
   configuração de cada valor de ``svd_center`` também é medida no teste.

Um item do conjunto avaliado é relevante se o usuário deu nota >= 4.
Métricas em top-10: Precision@K, Recall@K, NDCG@K, além de cobertura do
catálogo (fração de filmes distintos que aparecem em alguma recomendação) e
"recomendações ruins" (fração do top-10 que o usuário avaliou com nota <= 2
no teste, ou seja, filmes que ele viu e não gostou).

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
DISLIKED_THRESHOLD = 2.0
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
    disliked = test[test["rating"] <= DISLIKED_THRESHOLD].groupby("user_id")["item_id"].apply(set).to_dict()
    train_by_user = {u: dict(zip(g["item_id"], g["rating"])) for u, g in train.groupby("user_id")}
    discounts = 1.0 / np.log2(np.arange(2, K + 2))
    precisions, recalls, ndcgs, bads, recommended = [], [], [], [], set()

    for user, rel in relevant.items():
        result = model.recommend(train_by_user.get(user, {}), k=K, strategy=strategy, explain=False)
        top = [r.item_id for r in result.items]
        recommended.update(top)
        hits = np.array([1.0 if i in rel else 0.0 for i in top])
        precisions.append(hits.sum() / K)
        recalls.append(hits.sum() / len(rel))
        ideal = discounts[: min(len(rel), K)].sum()
        ndcgs.append(float((hits * discounts[: len(hits)]).sum() / ideal))
        bads.append(sum(1 for i in top if i in disliked.get(user, ())) / K)

    return {
        "precision@10": float(np.mean(precisions)),
        "recall@10": float(np.mean(recalls)),
        "ndcg@10": float(np.mean(ndcgs)),
        "coverage": len(recommended) / len(model.item_ids),
        "bad@10": float(np.mean(bads)),
        "users": len(relevant),
    }


PARAM_NAMES = ("n_factors", "shrinkage", "content_share", "svd_center")


def tune(items: pd.DataFrame, train: pd.DataFrame, quick: bool) -> tuple[dict, list[dict]]:
    sub_train, valid = split_per_user(train, 0.2, SEED + 1)
    sub_cold = cold_profiles(sub_train)
    grid = {
        "n_factors": [50] if quick else [20, 50, 100],
        "shrinkage": [10.0] if quick else [5.0, 10.0, 20.0],
        "content_share": [0.2, 0.5] if quick else [0.0, 0.2, 0.35, 0.5],
        "svd_center": [False, True],
    }
    rows = []
    for nf, center in itertools.product(grid["n_factors"], grid["svd_center"]):
        model = HybridRecommender(n_factors=nf, svd_center=center).fit(items, sub_train)
        for sh, cs in itertools.product(grid["shrinkage"], grid["content_share"]):
            model.shrinkage, model.content_share = sh, cs
            warm = evaluate(model, sub_train, valid, "hybrid")["ndcg@10"]
            cold = evaluate(model, sub_cold, valid, "hybrid")["ndcg@10"]
            rows.append(
                {
                    "n_factors": nf,
                    "shrinkage": sh,
                    "content_share": cs,
                    "svd_center": center,
                    "ndcg_warm": warm,
                    "ndcg_cold": cold,
                    "objective": (warm + cold) / 2,
                }
            )
            print(
                f"  validação nf={nf:<3} center={center!s:<5} sh={sh:<4} cs={cs:<4} completo={warm:.4f} cold={cold:.4f}"
            )
    return best_params(rows), rows


def best_params(rows: list[dict], **fixed) -> dict:
    """Melhor configuração pelo objetivo, opcionalmente fixando algum parâmetro."""
    candidates = [r for r in rows if all(r[k] == v for k, v in fixed.items())]
    best = max(candidates, key=lambda r: r["objective"])
    return {k: best[k] for k in PARAM_NAMES}


def compare_center(items: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, rows: list[dict]) -> list[dict]:
    """Mede no teste a melhor configuração com e sem centralização."""
    cold_train = cold_profiles(train)
    out = []
    for center in (False, True):
        params = best_params(rows, svd_center=center)
        model = HybridRecommender(**params).fit(items, train)
        for strategy in ("collaborative", "hybrid"):
            warm = evaluate(model, train, test, strategy)
            cold = evaluate(model, cold_train, test, strategy)
            out.append({"params": params, "strategy": strategy, "warm": warm, "cold": cold})
    return out


def _fmt_params(p: dict) -> str:
    return ", ".join(f"`{k}={p[k]}`" for k in PARAM_NAMES)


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


def to_markdown(
    results: dict,
    cold_results: dict,
    params: dict,
    grid_rows: list[dict],
    center_rows: list[dict],
    elapsed: float,
) -> str:
    lines = [
        "# Avaliação offline",
        "",
        "Gerado por `python -m evaluation.evaluate`. Protocolo descrito em `docs/MODELO.md`.",
        "",
        f"Hiperparâmetros escolhidos na validação: {_fmt_params(params)}.",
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
        "## Teste: SVD centralizado vs PureSVD",
        "",
        "Melhor configuração da validação para cada valor de `svd_center`, medida no teste.",
        "",
        "| svd_center | Estratégia | NDCG@10 completo | Recall@10 completo | Recs ruins@10 completo | "
        "NDCG@10 cold start | Recall@10 cold start | Cobertura completo |",
        "|---|---|---|---|---|---|---|---|",
        *[
            f"| {r['params']['svd_center']} | {r['strategy']} | {r['warm']['ndcg@10']:.4f} | "
            f"{r['warm']['recall@10']:.4f} | {r['warm']['bad@10']:.2%} | {r['cold']['ndcg@10']:.4f} | "
            f"{r['cold']['recall@10']:.4f} | {r['warm']['coverage']:.1%} |"
            for r in center_rows
        ],
        "",
        "Recs ruins@10 = fração do top-10 que o usuário avaliou com nota <= 2 no teste.",
        "",
        *[f"- `svd_center={c}`: {_fmt_params(best_params(grid_rows, svd_center=c))}" for c in (False, True)],
        "",
        "## Busca de hiperparâmetros (validação, estratégia híbrida)",
        "",
        "Objetivo = média do NDCG@10 nos cenários completo e cold start.",
        "",
        "| svd_center | n_factors | shrinkage | content_share | NDCG completo | NDCG cold start | Objetivo |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(grid_rows, key=lambda r: -r["objective"]):
        lines.append(
            f"| {r['svd_center']} | {r['n_factors']} | {r['shrinkage']} | {r['content_share']} | "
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

    print("Comparando SVD centralizado vs PureSVD no teste...")
    center_rows = compare_center(items, train, test, grid_rows)
    for r in center_rows:
        print(
            f"center={r['params']['svd_center']!s:<5} {r['strategy']:<14} "
            f"completo={r['warm']['ndcg@10']:.4f} cold={r['cold']['ndcg@10']:.4f} ruins={r['warm']['bad@10']:.2%}"
        )

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "metrics.json").write_text(
        json.dumps(
            {
                "params": params,
                "test": results,
                "test_cold_start": cold_results,
                "svd_center_comparison": center_rows,
            },
            indent=2,
        )
    )
    report = to_markdown(results, cold_results, params, grid_rows, center_rows, time.time() - start)
    (reports / "metrics.md").write_text(report)
    print(f"Relatório salvo em {reports / 'metrics.md'}")


if __name__ == "__main__":
    main()
