"""Garante que os CSVs do MovieLens existam, baixando-os da GroupLens se preciso.

A licença do MovieLens não permite redistribuir os dados, por isso eles não
são versionados no Git: o download acontece na primeira execução (ou via
`python -m app.dataset`).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

log = logging.getLogger(__name__)

DATA_URL = os.getenv("DATA_URL", "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip")
FILES = ("movies.csv", "ratings.csv", "tags.csv")


def ensure_dataset(data_dir: Path, url: str = DATA_URL) -> Path:
    data_dir = Path(data_dir)
    if all((data_dir / f).exists() for f in FILES):
        return data_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    log.info("Baixando MovieLens de %s ...", url)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "ml.zip"
        with urllib.request.urlopen(url, timeout=120) as resp, open(archive, "wb") as out:
            shutil.copyfileobj(resp, out)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                name = Path(member).name
                if name in FILES:
                    with zf.open(member) as src, open(data_dir / name, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    missing = [f for f in FILES if not (data_dir / f).exists()]
    if missing:
        raise RuntimeError(f"Download incompleto, faltando: {missing}")
    log.info("MovieLens salvo em %s", data_dir)
    return data_dir


if __name__ == "__main__":
    from .config import settings

    logging.basicConfig(level=logging.INFO)
    print(ensure_dataset(settings.data_dir))
