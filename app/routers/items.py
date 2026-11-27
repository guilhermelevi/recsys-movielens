from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..deps import canonical_genres, get_db, get_service, require_item
from ..models import Item, Rating
from ..schemas import ItemCreate, ItemOut, ItemPage, RecommendationOut, SimilarItemsResponse, SimilarStrategy
from ..service import RecommenderService

router = APIRouter(tags=["Itens"])


def _to_out(item: Item, n: int, mean: float | None) -> ItemOut:
    return ItemOut(
        id=item.id,
        title=item.title,
        genres=item.genre_list,
        tags=[t for t in item.tags.split(" ") if t] if item.tags else [],
        n_ratings=n,
        mean_rating=round(mean, 3) if mean is not None else None,
    )


def _stats(db: Session, item_ids: list[int]) -> dict[int, tuple[int, float | None]]:
    if not item_ids:
        return {}
    rows = db.execute(
        select(Rating.item_id, func.count(), func.avg(Rating.rating))
        .where(Rating.item_id.in_(item_ids))
        .group_by(Rating.item_id)
    ).all()
    return {i: (n, float(m)) for i, n, m in rows}


@router.post("/items", response_model=ItemOut, status_code=status.HTTP_201_CREATED, summary="Adicionar item")
def create_item(
    payload: ItemCreate,
    db: Session = Depends(get_db),
    service: RecommenderService = Depends(get_service),
) -> ItemOut:
    """Cadastra um filme novo. Ele entra no recomendador na hora pelo componente
    de conteúdo (gêneros e tags); o colaborativo passa a considerá-lo após
    receber avaliações e o modelo ser retreinado (`POST /admin/retrain`).
    Os gêneros precisam existir em `GET /genres` (maiúsculas e minúsculas são
    normalizadas); um gênero desconhecido retorna 422."""
    genres = canonical_genres(payload.genres, service)
    tags = " ".join(t.strip().lower() for t in payload.tags if t.strip())
    item = Item(title=payload.title.strip(), genres="|".join(genres), tags=tags)
    db.add(item)
    db.commit()
    db.refresh(item)
    service.add_item(item.id, item.title, item.genre_list, tags)
    return _to_out(item, 0, None)


@router.get("/items", response_model=ItemPage, summary="Buscar itens")
def list_items(
    search: str | None = Query(None, description="Trecho do título"),
    genre: str | None = Query(None, description="Filtra por gênero"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> ItemPage:
    query = select(Item)
    if search:
        query = query.where(Item.title.ilike(f"%{search}%"))
    if genre:
        query = query.where(("|" + Item.genres + "|").ilike(f"%|{genre}|%"))
    total = db.execute(select(func.count()).select_from(query.subquery())).scalar_one()
    items = db.execute(query.order_by(Item.id).limit(limit).offset(offset)).scalars().all()
    stats = _stats(db, [i.id for i in items])
    return ItemPage(total=total, items=[_to_out(i, *stats.get(i.id, (0, None))) for i in items])


@router.get("/items/{item_id}", response_model=ItemOut, summary="Detalhar item")
def get_item(item_id: int, db: Session = Depends(get_db)) -> ItemOut:
    item = require_item(db, item_id)
    return _to_out(item, *_stats(db, [item_id]).get(item_id, (0, None)))


@router.get("/items/{item_id}/similar", response_model=SimilarItemsResponse, summary="Filmes similares")
def similar_items(
    item_id: int,
    k: int = Query(10, ge=1, le=100, description="Quantidade de itens"),
    strategy: SimilarStrategy = Query("hybrid", description="hybrid, collaborative ou content"),
    db: Session = Depends(get_db),
    service: RecommenderService = Depends(get_service),
) -> SimilarItemsResponse:
    """Filmes parecidos com este, cada um com o motivo: gêneros em comum
    (conteúdo) ou "quem viu também viu" (colaborativo). No híbrido, o peso do
    colaborativo cresce com o nº de avaliações do filme; filme sem avaliações
    usa só conteúdo e informa isso em `strategy_used`."""
    item = require_item(db, item_id)
    result = service.similar(item_id, k=k, strategy=strategy)
    return SimilarItemsResponse(
        item_id=item.id,
        title=item.title,
        strategy_requested=result.strategy_requested,
        strategy_used=result.strategy_used,
        weights=result.weights,
        items=[RecommendationOut(**r.__dict__) for r in result.items],
    )


@router.get("/genres", response_model=list[str], summary="Listar gêneros conhecidos")
def list_genres(service: RecommenderService = Depends(get_service)) -> list[str]:
    return service.known_genres()
