"""Testes unitários dos componentes do recomendador (sem API e sem banco)."""

from __future__ import annotations

import pandas as pd
import pytest

from app.recommender import HybridRecommender
from app.recommender.collaborative import PureSVDModel
from app.recommender.content import ContentModel, build_document, genre_token
from app.recommender.popularity import PopularityModel
from tests.conftest import HORROR, ROMANCE, SCIFI


# ---------------------------------------------------------------- conteúdo
def test_genre_token_normaliza():
    assert genre_token("Sci-Fi") == "g_sci_fi"
    assert genre_token(" Film-Noir ") == "g_film_noir"


def test_build_document_ignora_sem_genero_e_inclui_tags():
    doc = build_document(["(no genres listed)", "Drama"], "Twist Ending")
    assert "g_drama" in doc and "twist ending" in doc
    assert "no_genres" not in doc


def test_conteudo_prefere_mesmo_genero(dataset):
    items, _ = dataset
    content = ContentModel().fit(items)
    scores = content.score({1: 5.0})
    assert scores[2] > scores[7]  # sci-fi > romance para quem gostou de sci-fi


def test_conteudo_nota_baixa_afasta(dataset):
    items, _ = dataset
    content = ContentModel().fit(items)
    scores = content.score({7: 0.5})
    assert scores[8] < 0  # odiou um romance → outros romances ficam negativos


def test_conteudo_generos_favoritos_sem_avaliacoes(dataset):
    items, _ = dataset
    scores = ContentModel().fit(items).score({}, favorite_genres=["Horror"])
    assert max(scores, key=scores.get) == HORROR[0]


def test_conteudo_sem_sinal_retorna_vazio(dataset):
    items, _ = dataset
    assert ContentModel().fit(items).score({}) == {}


def test_conteudo_add_item(dataset):
    items, _ = dataset
    content = ContentModel().fit(items)
    content.add_item(999, ["Sci-Fi"], "spaceship")
    scores = content.score({1: 5.0})
    assert 999 in scores and scores[999] > scores[7]


# ------------------------------------------------------------- colaborativo
def test_svd_fold_in_recomenda_item_do_cluster(dataset):
    _, ratings = dataset
    cf = PureSVDModel(n_factors=4).fit(ratings)
    # Usuário novo que só avaliou sci-fi: o maior score fora do que ele viu deve ser sci-fi.
    seen = {1: 5.0, 2: 5.0}
    scores = {i: s for i, s in cf.score(seen).items() if i not in seen}
    assert max(scores, key=scores.get) in SCIFI


def test_svd_sem_avaliacoes_conhecidas(dataset):
    _, ratings = dataset
    cf = PureSVDModel(n_factors=4).fit(ratings)
    assert cf.score({}) == {}
    assert cf.score({HORROR[0]: 5.0}) == {}  # item sem avaliações não está na matriz


def test_svd_similaridade_entre_itens(dataset):
    _, ratings = dataset
    cf = PureSVDModel(n_factors=4).fit(ratings)
    sims = cf.item_similarity(1, [2, 7])
    assert sims[2] > sims[7]


def test_svd_ratings_vazio():
    cf = PureSVDModel().fit(pd.DataFrame(columns=["user_id", "item_id", "rating"]))
    assert not cf.is_fitted and cf.score({1: 5.0}) == {}


# -------------------------------------------------------------- popularidade
def test_media_bayesiana_penaliza_poucas_avaliacoes():
    ratings = pd.DataFrame(
        {
            "user_id": [1] + list(range(1, 51)),
            "item_id": [1] + [2] * 50,
            "rating": [5.0] + [4.5] * 50,
        }
    )
    pop = PopularityModel(prior_weight=20).fit(ratings)
    assert pop.scores[2] > pop.scores[1]  # 50 notas 4.5 > uma única nota 5
    assert pop.confidence[2] == pytest.approx(1.0)


# ------------------------------------------------------------------- híbrido
def test_hibrido_nao_recomenda_itens_avaliados(model):
    rated = {1: 5.0, 2: 5.0, 7: 1.0}
    result = model.recommend(rated, k=20)
    assert not {r.item_id for r in result.items} & rated.keys()


def test_hibrido_peso_colaborativo_cresce_com_historico(model):
    _, few = model.weights_for({1: 5.0}, "hybrid", [])
    _, many = model.weights_for({i: 5.0 for i in SCIFI}, "hybrid", [])
    assert many["collaborative"] > few["collaborative"]
    assert sum(few.values()) == pytest.approx(1.0, abs=1e-3)


def test_hibrido_fa_de_scifi_recebe_scifi(model):
    result = model.recommend({1: 5.0, 2: 5.0, 3: 5.0}, k=3)
    assert result.strategy_used == "hybrid"
    assert result.items[0].item_id in SCIFI


def test_fallback_para_popular_sem_historico(model):
    result = model.recommend({}, k=3, strategy="collaborative")
    assert result.strategy_used == "popular"
    assert result.weights == {"collaborative": 0.0, "content": 0.0, "popularity": 1.0}


def test_generos_favoritos_aumentam_peso_do_conteudo(model):
    _, without = model.weights_for({1: 5.0}, "hybrid", [])
    _, with_fav = model.weights_for({1: 5.0}, "hybrid", ["Romance"])
    assert with_fav["content"] > without["content"]


def test_cold_start_com_genero_favorito(model):
    result = model.recommend({}, k=1, favorite_genres=["Romance"])
    assert result.items[0].item_id in ROMANCE


def test_explicacao_cita_item_avaliado(model):
    result = model.recommend({1: 5.0, 2: 5.0, 3: 5.0}, k=1, strategy="collaborative")
    assert "Space Movie" in result.items[0].reason


def test_estrategia_invalida(model):
    with pytest.raises(ValueError):
        model.recommend({}, strategy="aleatoria")


def test_item_novo_entra_pelo_conteudo(model):
    model.add_item(500, "New Space Saga (2026)", ["Sci-Fi", "Action"], "spaceship")
    rated = {i: 5.0 for i in SCIFI}
    result = model.recommend(rated, k=3, strategy="content")
    assert 500 in [r.item_id for r in result.items]


# ------------------------------------------------------ SVD centralizado (C1)
def test_svd_centralizado_nota_baixa_nao_puxa_parecidos(dataset):
    _, ratings = dataset
    hated_romance = {7: 1.0, 8: 1.0}

    plain = PureSVDModel(n_factors=4).fit(ratings).score(hated_romance)
    centered = PureSVDModel(n_factors=4, center=True).fit(ratings).score(hated_romance)
    for scores in (plain, centered):
        for item in hated_romance:
            scores.pop(item)

    # Sem centralizar, nota 1 ainda conta como "gostou": o topo é romance.
    assert max(plain, key=plain.get) in ROMANCE
    # Centralizando, nota abaixo da média do usuário puxa contra.
    assert max(centered, key=centered.get) in SCIFI
    romance = [centered[i] for i in ROMANCE if i in centered]
    scifi = [centered[i] for i in SCIFI]
    assert max(romance) < min(scifi)


def test_svd_centralizado_uma_unica_nota_ainda_gera_sinal(dataset):
    _, ratings = dataset
    cf = PureSVDModel(n_factors=4, center=True).fit(ratings)
    # A média do usuário é encolhida para a média global, então o desvio não zera.
    assert cf.user_mean({1: 5.0}) < 5.0
    scores = {i: s for i, s in cf.score({1: 5.0}).items() if i != 1}
    assert max(scores, key=scores.get) in SCIFI


def test_svd_centralizado_desligado_por_padrao(dataset):
    items, ratings = dataset
    assert not HybridRecommender().cf.center
    model = HybridRecommender(n_factors=4, svd_center=True).fit(items, ratings)
    assert model.cf.center and model.cf.global_mean > 0
    assert model.recommend({7: 1.0, 8: 1.0}, k=1, strategy="collaborative").items[0].item_id in SCIFI


@pytest.fixture()
def reload_config(monkeypatch):
    import importlib

    import app.config as config

    yield lambda: importlib.reload(config)
    monkeypatch.undo()
    importlib.reload(config)


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("1", True), ("false", False), (None, False)])
def test_variavel_de_ambiente_svd_center(monkeypatch, reload_config, value, expected):
    if value is None:
        monkeypatch.delenv("SVD_CENTER", raising=False)
    else:
        monkeypatch.setenv("SVD_CENTER", value)
    assert reload_config().Settings().svd_center is expected


# ---------------------------------------------------------- itens similares
def test_similares_de_scifi_sao_scifi_em_todas_as_estrategias(model):
    for strategy in ("hybrid", "collaborative", "content"):
        result = model.similar_items(SCIFI[0], k=5, strategy=strategy)
        ids = [r.item_id for r in result.items]
        assert result.strategy_used == strategy
        assert SCIFI[0] not in ids  # o próprio filme não aparece
        assert set(ids) == set(SCIFI[1:]), strategy


def test_similares_motivo_conforme_componente_dominante(model):
    content = model.similar_items(SCIFI[0], k=1, strategy="content").items[0]
    assert content.reason == "Gêneros em comum: Sci-Fi, Action."
    collab = model.similar_items(SCIFI[0], k=1, strategy="collaborative").items[0]
    assert collab.reason == f"Quem viu '{model.items[SCIFI[0]]['title']}' também viu este."


def test_similares_peso_colaborativo_cresce_com_avaliacoes_do_filme(model):
    n = model.popularity.stats[SCIFI[0]][1]
    _, weights = model.similar_weights(SCIFI[0], "hybrid")
    assert weights["collaborative"] == round(n / (n + model.shrinkage), 4)
    assert weights["collaborative"] + weights["content"] == pytest.approx(1.0)


def test_similares_filme_sem_avaliacoes_cai_para_conteudo(model):
    result = model.similar_items(HORROR[0], k=5, strategy="collaborative")
    assert result.strategy_used == "content"
    assert result.items == []  # nenhum outro filme de terror na base


def test_similares_item_novo_e_estrategia_invalida(model):
    model.add_item(501, "Space Saga II (2026)", ["Sci-Fi"], None)
    result = model.similar_items(501, k=3, strategy="hybrid")
    assert result.strategy_used == "content"
    assert all(r.item_id in SCIFI for r in result.items) and result.items
    assert model.similar_items(9999).items == []
    with pytest.raises(ValueError):
        model.similar_items(SCIFI[0], strategy="popular")
