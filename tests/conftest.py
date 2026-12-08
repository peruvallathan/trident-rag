from pathlib import Path

import pytest

from trident.config import Settings
from trident.engine import Engine
from trident.llm import HashEmbedder, StubLLM

CORPUS = Path(__file__).resolve().parent.parent / "eval" / "corpus"


@pytest.fixture()
def cfg(tmp_path):
    return Settings(data_dir=tmp_path, web_enabled=False)


@pytest.fixture()
def engine(cfg):
    return Engine(cfg, llm=StubLLM(), embedder=HashEmbedder(), web_fn=lambda q, c: [])


@pytest.fixture()
def loaded(engine):
    for f in sorted(CORPUS.iterdir()):
        engine.ingest_bytes(f.name, f.read_bytes())
    return engine
