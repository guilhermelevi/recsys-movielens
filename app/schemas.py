"""Schemas Pydantic de entrada e saída da API (aparecem no Swagger em /docs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Strategy = Literal["hybrid", "collaborative", "content", "popular"]
SimilarStrategy = Literal["hybrid", "collaborative", "content"]


def _check_half_step(value: float) -> float:
    if round(value * 2) != value * 2:
        raise ValueError("a nota deve ser múltipla de 0.5")
    return value


# ---------------------------------------------------------------- avaliações
class RatingIn(BaseModel):
    rating: float = Field(..., ge=0.5, le=5.0, description="Nota de 0.5 a 5, de meio em meio ponto")

    _half = field_validator("rating")(_check_half_step)


class RatingItemIn(RatingIn):
    item_id: int


class RatingOut(BaseModel):
    item_id: int
    title: str
    rating: float
    timestamp: int


# ------------------------------------------------------------------ usuários
class UserCreate(BaseModel):
    name: str | None = Field(None, max_length=120, examples=["Caio"])
    favorite_genres: list[str] = Field(default_factory=list, examples=[["Sci-Fi", "Thriller"]])
    ratings: list[RatingItemIn] = Field(default_factory=list, description="Avaliações iniciais (opcional)")


class PreferencesUpdate(BaseModel):
    """Atualiza as preferências do usuário.

    - `favorite_genres`: se enviado, substitui a lista atual (envie `[]` para limpar).
    - `ratings`: avaliações a inserir ou atualizar (upsert).
    - `remove_ratings`: ids de itens cujas avaliações serão apagadas.
    """

    favorite_genres: list[str] | None = Field(None, examples=[["Comedy", "Romance"]])
    ratings: list[RatingItemIn] = Field(default_factory=list)
    remove_ratings: list[int] = Field(default_factory=list)


class UserOut(BaseModel):
    id: int
    name: str | None
    favorite_genres: list[str]
    n_ratings: int


# --------------------------------------------------------------------- itens
class ItemCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=300, examples=["Duna: Parte Dois (2024)"])
    genres: list[str] = Field(..., min_length=1, examples=[["Sci-Fi", "Adventure"]])
    tags: list[str] = Field(default_factory=list, examples=[["space", "desert", "epic"]])


class ItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    genres: list[str]
    tags: list[str]
    n_ratings: int
    mean_rating: float | None


class ItemPage(BaseModel):
    total: int
    items: list[ItemOut]


# ------------------------------------------------------------ recomendações
class RecommendationOut(BaseModel):
    item_id: int
    title: str
    genres: list[str]
    score: float = Field(..., description="Score híbrido (soma ponderada dos componentes)")
    reason: str = Field(..., description="Explicação em linguagem natural")
    components: dict[str, float] = Field(..., description="Score normalizado de cada componente")


class RecommendationsResponse(BaseModel):
    user_id: int
    strategy_requested: Strategy
    strategy_used: Strategy = Field(..., description="Pode cair para 'popular' se faltar histórico")
    weights: dict[str, float]
    items: list[RecommendationOut]


class SimilarItemsResponse(BaseModel):
    item_id: int
    title: str
    strategy_requested: SimilarStrategy
    strategy_used: SimilarStrategy = Field(
        ..., description="Cai para 'content' se o filme ainda não tem avaliações (fora da SVD)"
    )
    weights: dict[str, float]
    items: list[RecommendationOut]


class RetrainOut(BaseModel):
    users: int
    items: int
    ratings: int
    seconds: float
