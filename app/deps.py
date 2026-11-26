from __future__ import annotations

from collections.abc import Iterator

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from .models import Item, User
from .service import RecommenderService


def get_db(request: Request) -> Iterator[Session]:
    yield from request.app.state.db.session()


def get_service(request: Request) -> RecommenderService:
    return request.app.state.service


def get_user(user_id: int, db: Session = Depends(get_db)) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail=f"Usuário {user_id} não encontrado")
    return user


def canonical_genres(genres: list[str], service: RecommenderService) -> list[str]:
    """Valida gêneros contra os conhecidos pelo modelo e devolve a grafia oficial.

    Usado no cadastro de usuário e de item, para que "sci-fi" vire "Sci-Fi" e
    um gênero inexistente (ex.: "scifi") seja recusado em vez de criar um novo.
    """
    valid = service.known_genres()
    known = {g.lower(): g for g in valid}
    unknown = [g for g in genres if g.strip().lower() not in known]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Gêneros desconhecidos: {unknown}. Gêneros válidos: {valid}. Consulte GET /genres.",
        )
    return sorted({known[g.strip().lower()] for g in genres})


def require_item(db: Session, item_id: int) -> Item:
    item = db.get(Item, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Item {item_id} não encontrado")
    return item
