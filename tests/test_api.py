from datetime import date

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel

from puls_events_rag import api as api_module
from puls_events_rag.api import create_app
from puls_events_rag.config import Settings
from puls_events_rag.indexing import build_documents, build_index
from puls_events_rag.rag import RAGService


@pytest.fixture
def service(events, fake_embeddings):
    store = build_index(build_documents(events), fake_embeddings)
    return RAGService(store, FakeListChatModel(responses=["Voici un concert."]), k=2, today=lambda: date(2026, 12, 6))


def make_client(service, **settings):
    app = create_app(Settings(_env_file=None, **settings), loader=lambda s: service)
    return TestClient(app)


def test_ask_renvoie_une_reponse_et_ses_sources(service):
    with make_client(service) as client:
        r = client.post("/ask", json={"question": "Un concert ce week-end ?", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Voici un concert."
    assert len(body["sources"]) == 2
    assert {"title", "url", "daterange"} <= body["sources"][0].keys()


@pytest.mark.parametrize(
    "payload", [{}, {"question": ""}, {"question": "ab"}, {"question": "x" * 501}, {"question": "ok ?", "k": 0}]
)
def test_ask_refuse_les_requetes_invalides(service, payload):
    with make_client(service) as client:
        assert client.post("/ask", json=payload).status_code == 422


def test_ask_question_blanche(service):
    with make_client(service) as client:
        assert client.post("/ask", json={"question": "      "}).status_code == 422


def test_ask_503_si_index_absent():
    def failing_loader(settings):
        raise FileNotFoundError("Index Faiss absent")

    with TestClient(create_app(Settings(_env_file=None), loader=failing_loader)) as client:
        assert client.post("/ask", json={"question": "Un concert ?"}).status_code == 503
        health = client.get("/health").json()
    assert health["status"] == "degraded" and "Index Faiss absent" in health["detail"]


def test_health(service):
    with make_client(service) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["n_vectors"] > 0


def test_rebuild_protege_par_jeton(service, monkeypatch):
    calls = []
    monkeypatch.setattr(
        api_module,
        "rebuild",
        lambda fetch, settings: calls.append(fetch) or {"events": 3, "chunks": 4, "index_dir": "index"},
    )
    with make_client(service) as client:  # pas de jeton configuré : route désactivée
        assert client.post("/rebuild").status_code == 403
    with make_client(service, rebuild_token="secret") as client:
        assert client.post("/rebuild").status_code == 401
        assert client.post("/rebuild", headers={"X-Rebuild-Token": "mauvais"}).status_code == 401
        r = client.post("/rebuild?fetch=true", headers={"X-Rebuild-Token": "secret"})
    assert r.status_code == 200 and r.json()["chunks"] == 4
    assert calls == [True]
