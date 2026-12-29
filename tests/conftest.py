import pandas as pd
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from puls_events_rag.data import clean_events


def _record(uid, title, long_description, first, last, lieu="Opéra Comédie"):
    return {
        "uid": uid,
        "title_fr": title,
        "description_fr": "",
        "longdescription_fr": long_description,
        "keywords_fr": None,
        "daterange_fr": "date",
        "firstdate_begin": first,
        "lastdate_end": last,
        "location_name": lieu,
        "location_address": "Montpellier",
        "location_city": "Montpellier",
        "originagenda_title": "Test",
        "canonicalurl": f"https://openagenda.com/{uid}",
    }


@pytest.fixture
def events() -> pd.DataFrame:
    records = [
        _record(
            "1", "Concert de jazz", "Un trio de jazz au Jam.", "2026-12-12T19:00:00+00:00", "2026-12-12T21:00:00+00:00"
        ),
        _record(
            "2", "Exposition photo", "Photographies " * 300, "2026-11-01T09:00:00+00:00", "2027-01-31T18:00:00+00:00"
        ),
        _record("3", "Visite du jardin", "", "2026-06-06T08:00:00+00:00", "2026-06-07T16:00:00+00:00"),
    ]
    return clean_events(records)


@pytest.fixture
def fake_embeddings():
    return DeterministicFakeEmbedding(size=64)
