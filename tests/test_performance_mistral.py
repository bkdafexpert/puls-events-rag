"""Tests de bout en bout sur le vrai index et l'API Mistral (ignorés sans clé ni index).

Lancement : uv run pytest -m mistral
"""

import pytest

from puls_events_rag.config import get_settings

settings = get_settings()
pytestmark = [
    pytest.mark.mistral,
    pytest.mark.skipif(settings.mistral_api_key is None, reason="MISTRAL_API_KEY absente"),
    pytest.mark.skipif(not (settings.index_dir / "index.faiss").exists(), reason="index Faiss non construit"),
]


@pytest.fixture(scope="module")
def service():
    from puls_events_rag.rag import load_service

    return load_service(settings)


def test_recherche_retrouve_un_evenement_connu(service):
    docs = service.retrieve("exposition Lucien Hervé au Pavillon Populaire")
    assert "51480428" in [d.metadata["uid"] for d in docs]


def test_latence_de_bout_en_bout(service):
    result = service.ask("Quels concerts sont prévus au Rockstore ?")
    assert result.answer and result.sources
    assert result.latency_s < 15  # recherche Faiss + génération Mistral


def test_question_hors_perimetre(service):
    from puls_events_rag.evaluation import is_refusal

    assert is_refusal(service.ask("Quels matchs de football joue le Montpellier HSC en décembre ?").answer)
