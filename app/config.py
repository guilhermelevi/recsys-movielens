"""Configuração via variáveis de ambiente (com valores padrão para rodar localmente)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "sim"}


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'recsys.db'}")
    data_dir: Path = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
    seed_on_startup: bool = _bool(os.getenv("SEED_ON_STARTUP"), True)
    # Hiperparâmetros escolhidos na avaliação offline (reports/metrics.md).
    n_factors: int = int(os.getenv("N_FACTORS", "50"))
    shrinkage: float = float(os.getenv("SHRINKAGE", "5"))
    content_share: float = float(os.getenv("CONTENT_SHARE", "0.2"))
    # SVD com notas centralizadas pela média de cada usuário (docs/MODELO.md, seção 3.1).
    svd_center: bool = _bool(os.getenv("SVD_CENTER"), False)


settings = Settings()
