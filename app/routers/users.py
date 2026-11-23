from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..deps import get_db, get_service, get_user, require_item
from ..models import Item, Rating, User, UserGenre
from ..schemas import (
    PreferencesUpdate,
    RatingIn,
    RatingItemIn,
    RatingOut,
    RecommendationOut,
    RecommendationsResponse,
    Strategy,
    UserCreate,
    UserOut,
)
from ..service import RecommenderService

router = APIRouter(tags=["Usuários"])


# ------------------------------------------------------------------ helpers
def _user_out(db: Session, user: User) -> UserOut:
    n = db.execute(select(func.count()).select_from(Rating).where(Rating.user_id == user.id)).scalar_one()
    return UserOut(
        id=user.id,
        name=user.name,
        favorite_genres=sorted(g.genre for g in user.favorite_genres),
        n_ratings=n,
    )


def _canonical_genres(genres: list[str], service: RecommenderService) -> list[str]:
    known = {g.lower(): g for g in service.known_genres()}
    unknown = [g for g in genres if g.strip().lower() not in known]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Gêneros desconhecidos: {unknown}. Consulte GET /genres.",
        )
    return sorted({known[g.strip().lower()] for g in genres})


def _upsert_rating(db: Session, user_id: int, rating: RatingItemIn) -> Rating:
    require_item(db, rating.item_id)
    row = db.get(Rating, (user_id, rating.item_id))
    now = int(time.time())
    if row is None:
        row = Rating(user_id=user_id, item_id=rating.item_id, rating=rating.rating, timestamp=now)
        db.add(row)
    else:
        row.rating, row.timestamp = rating.rating, now
    return row


def _set_genres(user: User, genres: list[str]) -> None:
    user.favorite_genres.clear()
    user.favorite_genres.extend(UserGenre(genre=g) for g in genres)


# ---------------------------------------------------------------- endpoints
@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED, summary="Adicionar usuário")
def create_user(
    payload: UserCreate,
    db: Session = Depends(get_db),
    service: RecommenderService = Depends(get_service),
) -> UserOut:
    """Cria um usuário. Gêneros favoritos e avaliações iniciais são opcionais,
    mas ajudam a sair do cold start logo na primeira recomendação."""
    genres = _canonical_genres(payload.favorite_genres, service)
    user = User(name=payload.name)
    db.add(user)
    db.flush()
    _set_genres(user, genres)
    for r in payload.ratings:
        _upsert_rating(db, user.id, r)
    db.commit()
    db.refresh(user)
    return _user_out(db, user)


@router.get("/users/{user_id}", response_model=UserOut, summary="Detalhar usuário")
def read_user(user: User = Depends(get_user), db: Session = Depends(get_db)) -> UserOut:
    return _user_out(db, user)


@router.get("/users/{user_id}/ratings", response_model=list[RatingOut], summary="Listar avaliações do usuário")
def list_ratings(user: User = Depends(get_user), db: Session = Depends(get_db)) -> list[RatingOut]:
    rows = db.execute(
        select(Rating.item_id, Item.title, Rating.rating, Rating.timestamp)
        .join(Item, Item.id == Rating.item_id)
        .where(Rating.user_id == user.id)
        .order_by(Rating.timestamp.desc())
    ).all()
    return [RatingOut(item_id=i, title=t, rating=r, timestamp=ts) for i, t, r, ts in rows]


@router.put("/users/{user_id}/ratings/{item_id}", response_model=UserOut, summary="Avaliar um item")
def rate_item(
    item_id: int,
    payload: RatingIn,
    user: User = Depends(get_user),
    db: Session = Depends(get_db),
) -> UserOut:
    """Cria ou atualiza a nota do usuário para um item. Vale na próxima
    recomendação, sem retreino (o vetor do usuário é recalculado por fold-in)."""
    _upsert_rating(db, user.id, RatingItemIn(item_id=item_id, rating=payload.rating))
    db.commit()
    return _user_out(db, user)


@router.delete(
    "/users/{user_id}/ratings/{item_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Remover avaliação"
)
def delete_rating(item_id: int, user: User = Depends(get_user), db: Session = Depends(get_db)) -> Response:
    row = db.get(Rating, (user.id, item_id))
    if row is None:
        raise HTTPException(status_code=404, detail="Avaliação não encontrada")
    db.delete(row)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.put("/users/{user_id}/preferences", response_model=UserOut, summary="Atualizar preferências")
def update_preferences(
    payload: PreferencesUpdate,
    user: User = Depends(get_user),
    db: Session = Depends(get_db),
    service: RecommenderService = Depends(get_service),
) -> UserOut:
    """Atualiza gêneros favoritos e/ou várias avaliações de uma vez."""
    if payload.favorite_genres is not None:
        _set_genres(user, _canonical_genres(payload.favorite_genres, service))
    for r in payload.ratings:
        _upsert_rating(db, user.id, r)
    for item_id in payload.remove_ratings:
        row = db.get(Rating, (user.id, item_id))
        if row is not None:
            db.delete(row)
    db.commit()
    db.refresh(user)
    return _user_out(db, user)


@router.get(
    "/users/{user_id}/recommendations",
    response_model=RecommendationsResponse,
    summary="Obter recomendações",
)
def recommendations(
    k: int = Query(10, ge=1, le=100, description="Quantidade de itens"),
    strategy: Strategy = Query("hybrid", description="hybrid, collaborative, content ou popular"),
    user: User = Depends(get_user),
    db: Session = Depends(get_db),
    service: RecommenderService = Depends(get_service),
) -> RecommendationsResponse:
    """Top-k itens que o usuário ainda não avaliou, cada um com a explicação
    do porquê foi recomendado. Se a estratégia pedida não tiver dados
    suficientes (ex.: colaborativo para usuário sem avaliações), a resposta
    cai para popularidade e informa isso em `strategy_used`."""
    result = service.recommend(db, user, k=k, strategy=strategy)
    return RecommendationsResponse(
        user_id=user.id,
        strategy_requested=result.strategy_requested,
        strategy_used=result.strategy_used,
        weights=result.weights,
        items=[RecommendationOut(**r.__dict__) for r in result.items],
    )
