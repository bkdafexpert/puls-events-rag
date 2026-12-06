"""Évaluation du système RAG : chargement du jeu de test annoté et métriques calculées sans LLM.

Les métriques Ragas (qui utilisent Mistral comme juge) sont lancées par `scripts/evaluate_rag.py` ;
ce module contient les mesures déterministes, testées unitairement :

- `hit_at_k` : au moins un événement attendu figure parmi les k événements récupérés ;
- `recall_at_k` : part des événements attendus retrouvés ;
- `reciprocal_rank` : 1 / rang du premier événement attendu (MRR une fois moyenné) ;
- `is_refusal` : la réponse reconnaît ne pas avoir l'information (attendu pour les questions hors périmètre).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

CATEGORIES = {"factuel", "recommandation", "hors_perimetre"}

REFUSAL_PATTERNS = [
    r"je n'ai pas d'information",
    r"je ne dispose (pas|que)",
    r"aucun evenement",
    r"pas d'evenement",
    r"ne (trouve|connais) pas",
    r"n'ai (pas|aucune) (trouve|information)",
    r"ne figure pas",
    r"pas (de|d') ?(information|donnee)s? (sur|concernant)",
]


@dataclass
class QAItem:
    id: str
    category: str
    question: str
    reference: str
    expected_uids: list[str] = field(default_factory=list)


def load_qa(path: str | Path) -> list[QAItem]:
    """Lit le jeu de test JSONL et vérifie sa cohérence (identifiants uniques, catégories connues)."""
    items = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = QAItem(**json.loads(line))
        if item.category not in CATEGORIES:
            raise ValueError(f"Ligne {line_no} : catégorie inconnue {item.category!r}")
        if item.category != "hors_perimetre" and not item.expected_uids:
            raise ValueError(f"Ligne {line_no} : expected_uids vide pour une question {item.category}")
        items.append(item)
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Identifiants de questions en double")
    return items


def hit_at_k(retrieved: list[str], expected: list[str], k: int | None = None) -> float | None:
    if not expected:
        return None
    return float(bool(set(retrieved[:k]) & set(expected)))


def recall_at_k(retrieved: list[str], expected: list[str], k: int | None = None) -> float | None:
    if not expected:
        return None
    return len(set(retrieved[:k]) & set(expected)) / len(set(expected))


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float | None:
    if not expected:
        return None
    for rank, uid in enumerate(retrieved, start=1):
        if uid in expected:
            return 1 / rank
    return 0.0


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c))


def is_refusal(answer: str) -> bool:
    text = _normalize(answer)
    return any(re.search(p, text) for p in REFUSAL_PATTERNS)


def mean(values) -> float | None:
    """Moyenne en ignorant les valeurs absentes (None ou NaN : métrique non applicable ou échec du juge)."""
    values = [float(v) for v in values if v is not None and v == v]
    return sum(values) / len(values) if values else None
