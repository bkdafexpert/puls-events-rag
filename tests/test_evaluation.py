import json
from pathlib import Path

import pytest

from puls_events_rag.evaluation import hit_at_k, is_refusal, load_qa, mean, recall_at_k, reciprocal_rank

QA_PATH = Path(__file__).parents[1] / "eval" / "qa_reference.jsonl"


def test_jeu_de_test_annote_valide():
    items = load_qa(QA_PATH)
    assert len(items) >= 15
    categories = {i.category for i in items}
    assert categories == {"factuel", "recommandation", "hors_perimetre"}
    assert all(i.reference and i.question.endswith("?") for i in items)


def test_load_qa_refuse_une_categorie_inconnue(tmp_path):
    path = tmp_path / "qa.jsonl"
    path.write_text(json.dumps({"id": "x", "category": "autre", "question": "?", "reference": "r"}) + "\n")
    with pytest.raises(ValueError, match="catégorie"):
        load_qa(path)


def test_load_qa_refuse_les_doublons(tmp_path):
    line = json.dumps({"id": "x", "category": "hors_perimetre", "question": "?", "reference": "r"})
    path = tmp_path / "qa.jsonl"
    path.write_text(f"{line}\n{line}\n")
    with pytest.raises(ValueError, match="double"):
        load_qa(path)


def test_metriques_de_recherche():
    retrieved = ["a", "b", "c", "d"]
    assert hit_at_k(retrieved, ["c"], k=3) == 1.0
    assert hit_at_k(retrieved, ["d"], k=3) == 0.0
    assert recall_at_k(retrieved, ["a", "d", "z"]) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, ["c", "z"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(retrieved, ["z"]) == 0.0
    # Question hors périmètre : pas d'événement attendu, la métrique ne s'applique pas
    assert hit_at_k(retrieved, []) is None and recall_at_k(retrieved, []) is None


@pytest.mark.parametrize(
    "answer",
    [
        "Je n'ai pas d'information sur les matchs du MHSC.",
        "Je ne dispose que d’événements à Montpellier.",
        "Aucun événement ne correspond à votre demande.",
    ],
)
def test_refus_detecte(answer):
    assert is_refusal(answer)


def test_reponse_normale_n_est_pas_un_refus():
    assert not is_refusal("Je vous recommande le concert de Pony Pony Run Run au Rockstore le 25 mars 2027.")


def test_moyenne_ignore_les_valeurs_absentes():
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None
    assert mean([float("nan"), 1.0]) == 1.0
