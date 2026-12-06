from datetime import date

from puls_events_rag.data import build_where, clean_events, strip_html


def record(**kw):
    base = {
        "uid": "1",
        "title_fr": "Concert de jazz",
        "description_fr": "Un trio",
        "longdescription_fr": "<p>Un trio de jazz &amp; blues.</p><p>Entrée libre</p>",
        "keywords_fr": '["jazz", "challenge-id=1"]',
        "daterange_fr": "Samedi 12 décembre, 20h",
        "firstdate_begin": "2026-12-12T19:00:00+00:00",
        "lastdate_end": "2026-12-12T21:00:00+00:00",
        "location_name": "Le Jam",
        "location_address": "100 rue Ferdinand de Lesseps, Montpellier",
        "location_city": "Montpellier",
        "originagenda_title": "Agenda test",
        "canonicalurl": "https://openagenda.com/x",
    }
    return base | kw


def test_strip_html_retire_balises_et_entites():
    assert strip_html("<p>Jazz &amp; blues</p><br/>Ce soir") == "Jazz & blues\nCe soir"
    assert strip_html(None) == ""


def test_build_where_filtre_ville_periode_et_agendas():
    where = build_where("Montpellier", date(2025, 12, 6), ("Agenda emploi",))
    assert 'location_city="Montpellier"' in where
    assert "lastdate_end>='2025-12-06'" in where
    assert 'originagenda_title!="Agenda emploi"' in where


def test_clean_events_nettoie_et_dedoublonne():
    records = [record(), record(), record(uid="2", title_fr=""), record(uid="3", description_fr="Un trio de jazz")]
    df = clean_events(records)
    assert list(df["uid"]) == ["1", "3"]  # doublon et événement sans titre supprimés
    first = df.iloc[0]
    assert first["long_description"] == "Un trio de jazz & blues.\nEntrée libre"
    assert list(first["keywords"]) == ["jazz"]  # identifiant technique écarté
    # description courte identique au début de la description longue : non répétée
    assert df.iloc[1]["description"] == ""
