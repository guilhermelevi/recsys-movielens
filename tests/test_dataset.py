"""Testes do download/extração do MovieLens (sem rede: usa um zip local via file://)."""

from __future__ import annotations

import zipfile

import pytest

from app.dataset import FILES, ensure_dataset


def _zip(tmp_path, data_dir, files=FILES):
    archive = tmp_path / "ml.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in files:
            zf.write(data_dir / name, f"ml-latest-small/{name}")
    return archive.as_uri()


def test_baixa_e_extrai(tmp_path, data_dir):
    target = ensure_dataset(tmp_path / "data", url=_zip(tmp_path, data_dir))
    assert sorted(p.name for p in target.iterdir()) == sorted(FILES)


def test_nao_baixa_se_ja_existe(data_dir):
    assert ensure_dataset(data_dir, url="file:///nao/existe.zip") == data_dir


def test_zip_incompleto_falha(tmp_path, data_dir):
    with pytest.raises(RuntimeError, match="faltando"):
        ensure_dataset(tmp_path / "data", url=_zip(tmp_path, data_dir, files=("movies.csv",)))
