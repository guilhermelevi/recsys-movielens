"""Ponto de entrada da API.

    uvicorn app.main:app --reload

Documentação interativa em /docs (Swagger UI) e /redoc.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from .config import Settings
from .config import settings as default_settings
from .database import Database
from .routers import admin, items, users
from .seed import seed_if_empty
from .service import RecommenderService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

DESCRIPTION = """
Sistema de recomendação de filmes sobre o **MovieLens (ml-latest-small)**.

O modelo é **híbrido**:

* **Colaborativo (PureSVD)**: "quem gostou do que você gostou também gostou de...".
  O vetor do usuário é recalculado a cada requisição (*fold-in*), então novas
  avaliações valem na hora, sem retreino.
* **Conteúdo (TF-IDF de gêneros + tags)**: resolve o *cold start* de usuários
  novos e de itens recém-cadastrados.
* **Popularidade (média bayesiana)**: base segura quando ainda não há histórico.

O peso do colaborativo cresce com o número de avaliações do usuário. Toda
recomendação vem com uma **explicação** em `reason`.
"""


def create_app(settings: Settings = default_settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(settings.database_url)
        db.create_all()
        if settings.seed_on_startup:
            seed_if_empty(db.engine, settings.data_dir)
        service = RecommenderService(
            db.engine,
            n_factors=settings.n_factors,
            shrinkage=settings.shrinkage,
            content_share=settings.content_share,
            svd_center=settings.svd_center,
        )
        service.train()
        app.state.db, app.state.service = db, service
        yield
        db.engine.dispose()

    app = FastAPI(
        title="Recomendador de Filmes – MovieLens",
        version="1.0.0",
        description=DESCRIPTION,
        lifespan=lifespan,
    )
    app.include_router(users.router)
    app.include_router(items.router)
    app.include_router(admin.router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    return app


app = create_app()
