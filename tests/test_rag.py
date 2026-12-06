from datetime import date

import pytest
from langchain_core.language_models import FakeListChatModel

from puls_events_rag.indexing import build_documents, build_index
from puls_events_rag.rag import PROMPT, RAGService, format_context


@pytest.fixture
def service(events, fake_embeddings):
    store = build_index(build_documents(events, chunk_size=300, chunk_overlap=0), fake_embeddings)
    llm = FakeListChatModel(responses=["Je vous recommande le Concert de jazz le 12/12/2026."])
    return RAGService(store, llm, k=2, today=lambda: date(2026, 12, 6))


def test_ask_renvoie_reponse_sources_et_contextes(service):
    result = service.ask("  Un concert de jazz ?  ")
    assert result.question == "Un concert de jazz ?"
    assert result.answer.startswith("Je vous recommande")
    assert len(result.sources) == 2 == len(result.contexts)
    assert all(s["url"].startswith("https://openagenda.com/") for s in result.sources)
    assert result.latency_s >= 0


def test_retrieve_ne_renvoie_qu_un_chunk_par_evenement(service):
    docs = service.retrieve("Photographies", k=3)
    uids = [d.metadata["uid"] for d in docs]
    assert len(uids) == len(set(uids))


def test_question_vide_refusee(service):
    with pytest.raises(ValueError):
        service.ask("   ")


def test_prompt_contient_date_ville_et_contexte(events):
    docs = build_documents(events)
    messages = PROMPT.format_messages(
        question="Que faire ?", context=format_context(docs), city="Montpellier", today="06/12/2026"
    )
    system = messages[0].content
    assert "06/12/2026" in system and "Montpellier" in system
    assert "[1] Événement :" in system
    assert "UNIQUEMENT" in system


def test_les_evenements_a_venir_passent_devant(events, fake_embeddings):
    store = build_index(build_documents(events), fake_embeddings)
    llm = FakeListChatModel(responses=["ok"])
    # Au 01/01/2027, seule l'exposition (uid 2, jusqu'au 31/01/2027) n'est pas terminée
    service = RAGService(store, llm, k=3, today=lambda: date(2027, 1, 1), past_penalty=100.0)
    uids = [d.metadata["uid"] for d in service.retrieve("Concert de jazz")]
    assert uids[0] == "2" and sorted(uids) == ["1", "2", "3"]
