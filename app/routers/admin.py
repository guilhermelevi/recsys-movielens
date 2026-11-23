from __future__ import annotations

from fastapi import APIRouter, Depends

from ..deps import get_service
from ..schemas import RetrainOut
from ..service import RecommenderService

router = APIRouter(tags=["Administração"])


@router.post("/admin/retrain", response_model=RetrainOut, summary="Retreinar o modelo")
def retrain(service: RecommenderService = Depends(get_service)) -> RetrainOut:
    """Retreina SVD, conteúdo e popularidade com o estado atual do banco.
    Necessário para que itens novos entrem no componente colaborativo."""
    return RetrainOut(**service.train())


@router.get("/health", tags=["Administração"], summary="Health check")
def health(service: RecommenderService = Depends(get_service)) -> dict:
    return {"status": "ok", "model": service.stats}
