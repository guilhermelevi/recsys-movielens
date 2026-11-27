"""Testes de integração: API + banco SQLite + modelo, de ponta a ponta."""

from __future__ import annotations

from tests.conftest import ROMANCE, SCIFI


def test_health_e_carga_inicial(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"]["users"] == 20 and body["model"]["items"] == 13


def test_swagger_documenta_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for path in [
        "/users",
        "/users/{user_id}/recommendations",
        "/users/{user_id}/preferences",
        "/items",
        "/admin/retrain",
    ]:
        assert path in paths
    assert client.get("/docs").status_code == 200


def test_listar_generos(client):
    assert client.get("/genres").json() == ["Action", "Drama", "Horror", "Romance", "Sci-Fi"]


# ------------------------------------------------------------------ usuários
def test_criar_usuario_e_detalhar(client):
    resp = client.post("/users", json={"name": "Ana", "favorite_genres": ["sci-fi"]})
    assert resp.status_code == 201
    user = resp.json()
    assert user["favorite_genres"] == ["Sci-Fi"]  # normalizado para a grafia oficial
    assert client.get(f"/users/{user['id']}").json()["n_ratings"] == 0
    assert user["id"] > 20  # não colide com os ids do dataset


def test_genero_desconhecido_retorna_422(client):
    resp = client.post("/users", json={"favorite_genres": ["Faroeste Espacial"]})
    assert resp.status_code == 422
    assert "GET /genres" in resp.json()["detail"]


def test_usuario_inexistente_retorna_404(client):
    assert client.get("/users/9999").status_code == 404
    assert client.get("/users/9999/recommendations").status_code == 404


def test_criar_usuario_com_avaliacoes_iniciais(client):
    resp = client.post("/users", json={"ratings": [{"item_id": 1, "rating": 5}, {"item_id": 2, "rating": 4.5}]})
    assert resp.json()["n_ratings"] == 2


def test_avaliacao_em_item_inexistente_retorna_404(client):
    uid = client.post("/users", json={}).json()["id"]
    assert client.put(f"/users/{uid}/ratings/9999", json={"rating": 4}).status_code == 404


def test_nota_invalida_retorna_422(client):
    uid = client.post("/users", json={}).json()["id"]
    assert client.put(f"/users/{uid}/ratings/1", json={"rating": 4.3}).status_code == 422
    assert client.put(f"/users/{uid}/ratings/1", json={"rating": 6}).status_code == 422


# ------------------------------------------------------------- preferências
def test_atualizar_preferencias_em_lote(client):
    uid = client.post("/users", json={"favorite_genres": ["Horror"]}).json()["id"]
    resp = client.put(
        f"/users/{uid}/preferences",
        json={"favorite_genres": ["Romance"], "ratings": [{"item_id": 7, "rating": 5}, {"item_id": 8, "rating": 4}]},
    )
    assert resp.json()["favorite_genres"] == ["Romance"] and resp.json()["n_ratings"] == 2

    resp = client.put(
        f"/users/{uid}/preferences", json={"remove_ratings": [7], "ratings": [{"item_id": 8, "rating": 2}]}
    )
    assert resp.json()["n_ratings"] == 1
    ratings = client.get(f"/users/{uid}/ratings").json()
    assert ratings == [
        {"item_id": 8, "title": "Love Story 8 (2001)", "rating": 2.0, "timestamp": ratings[0]["timestamp"]}
    ]


def test_remover_avaliacao(client):
    uid = client.post("/users", json={"ratings": [{"item_id": 1, "rating": 5}]}).json()["id"]
    assert client.delete(f"/users/{uid}/ratings/1").status_code == 204
    assert client.delete(f"/users/{uid}/ratings/1").status_code == 404


# ------------------------------------------------------------ recomendações
def test_usuario_novo_sem_dados_recebe_populares(client):
    uid = client.post("/users", json={}).json()["id"]
    body = client.get(f"/users/{uid}/recommendations", params={"k": 5}).json()
    assert body["strategy_used"] == "popular" and len(body["items"]) == 5
    assert all("Popular na base" in r["reason"] for r in body["items"])


def test_cold_start_por_genero_favorito(client):
    uid = client.post("/users", json={"favorite_genres": ["Romance"]}).json()["id"]
    body = client.get(f"/users/{uid}/recommendations", params={"k": 3}).json()
    assert body["strategy_used"] == "hybrid"
    assert all(r["item_id"] in ROMANCE for r in body["items"])


def test_avaliacoes_mudam_recomendacao_sem_retreino(client):
    uid = client.post("/users", json={}).json()["id"]
    for item in SCIFI[:3]:
        client.put(f"/users/{uid}/ratings/{item}", json={"rating": 5})
    body = client.get(f"/users/{uid}/recommendations", params={"k": 3}).json()
    ids = [r["item_id"] for r in body["items"]]
    assert ids[0] in SCIFI
    assert not set(ids) & set(SCIFI[:3])  # nunca recomenda o que já foi avaliado
    assert body["weights"]["collaborative"] > 0


def test_estrategia_colaborativa_e_explicacao(client):
    body = client.get("/users/1/recommendations", params={"k": 1, "strategy": "collaborative"}).json()
    rec = body["items"][0]
    assert body["strategy_used"] == "collaborative"
    assert rec["item_id"] in SCIFI and "Space Movie" in rec["reason"]
    assert set(rec["components"]) == {"collaborative"}


def test_estrategia_invalida_retorna_422(client):
    assert client.get("/users/1/recommendations", params={"strategy": "aleatoria"}).status_code == 422


# --------------------------------------------------------------------- itens
def test_item_novo_e_recomendado_pelo_conteudo_e_entra_no_svd_apos_retreino(client):
    resp = client.post(
        "/items", json={"title": "Galaxy Quest II (2026)", "genres": ["Sci-Fi", "Action"], "tags": ["Spaceship"]}
    )
    assert resp.status_code == 201
    item = resp.json()
    assert item["tags"] == ["spaceship"] and item["n_ratings"] == 0

    uid = client.post("/users", json={"ratings": [{"item_id": i, "rating": 5} for i in SCIFI]}).json()["id"]
    recs = client.get(f"/users/{uid}/recommendations", params={"k": 3, "strategy": "content"}).json()["items"]
    assert item["id"] in [r["item_id"] for r in recs]

    client.put(f"/users/{uid}/ratings/{item['id']}", json={"rating": 5})
    retrain = client.post("/admin/retrain").json()
    assert retrain["items"] == 14 and retrain["ratings"] > 0
    assert client.get(f"/items/{item['id']}").json()["n_ratings"] == 1


def test_buscar_itens(client):
    page = client.get("/items", params={"search": "love", "limit": 2}).json()
    assert page["total"] == len(ROMANCE) and len(page["items"]) == 2
    page = client.get("/items", params={"genre": "Horror"}).json()
    assert [i["title"] for i in page["items"]] == ["Scary Night (1999)"]


def test_item_inexistente(client):
    assert client.get("/items/12345").status_code == 404


def test_criar_item_sem_genero_retorna_422(client):
    assert client.post("/items", json={"title": "X", "genres": []}).status_code == 422


def test_api_com_svd_centralizado(tmp_path, data_dir):
    from fastapi.testclient import TestClient

    from app.config import Settings
    from app.main import create_app

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'center.db'}",
        data_dir=data_dir,
        n_factors=4,
        shrinkage=5,
        svd_center=True,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        assert app.state.service.model.cf.center
        uid = client.post(
            "/users", json={"ratings": [{"item_id": 7, "rating": 1}, {"item_id": 8, "rating": 1}]}
        ).json()["id"]
        body = client.get(f"/users/{uid}/recommendations", params={"k": 1, "strategy": "collaborative"}).json()
        assert body["items"][0]["item_id"] in SCIFI


def test_criar_item_com_genero_desconhecido_retorna_422_com_generos_validos(client):
    resp = client.post("/items", json={"title": "Duna (2021)", "genres": ["Sci-Fi", "scifi"]})
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert "scifi" in detail
    assert all(g in detail for g in ["Action", "Drama", "Horror", "Romance", "Sci-Fi"])
    # nada foi gravado e nenhum gênero novo apareceu
    assert client.get("/items", params={"search": "Duna"}).json()["total"] == 0
    assert client.get("/genres").json() == ["Action", "Drama", "Horror", "Romance", "Sci-Fi"]


def test_criar_item_normaliza_maiusculas_e_minusculas_dos_generos(client):
    resp = client.post("/items", json={"title": "Duna (2021)", "genres": [" sci-fi ", "ACTION", "Sci-Fi"]})
    assert resp.status_code == 201
    assert resp.json()["genres"] == ["Action", "Sci-Fi"]  # grafia oficial, sem repetição
    assert client.get("/genres").json() == ["Action", "Drama", "Horror", "Romance", "Sci-Fi"]


def test_filmes_similares(client):
    resp = client.get(f"/items/{SCIFI[0]}/similar", params={"k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["item_id"] == SCIFI[0] and body["strategy_used"] == "hybrid"
    assert len(body["items"]) == 3
    assert all(i["item_id"] in SCIFI[1:] and i["reason"] for i in body["items"])

    content = client.get(f"/items/{ROMANCE[0]}/similar", params={"strategy": "content", "k": 1}).json()
    assert content["items"][0]["reason"] == "Gêneros em comum: Romance, Drama."


def test_filmes_similares_erros(client):
    assert client.get("/items/12345/similar").status_code == 404
    assert client.get(f"/items/{SCIFI[0]}/similar", params={"strategy": "popular"}).status_code == 422
    assert client.get(f"/items/{SCIFI[0]}/similar", params={"k": 0}).status_code == 422
    assert "/items/{item_id}/similar" in client.get("/openapi.json").json()["paths"]
