"""Récupération des événements OpenAgenda et nettoyage.

Source : le jeu de données public « evenements-publics-openagenda » diffusé par Opendatasoft, qui agrège les
agendas OpenAgenda (API sans clé). On filtre par ville et par période (un an d'historique et tous les événements
à venir), on écarte les agendas hors sujet (événements emploi) et on produit une table propre, une ligne par
événement, prête à être indexée.
"""

from __future__ import annotations

import html
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from puls_events_rag.config import Settings

COLUMNS = [
    "uid",
    "title",
    "description",
    "long_description",
    "keywords",
    "daterange",
    "first_date",
    "last_date",
    "location_name",
    "location_address",
    "city",
    "conditions",
    "age_min",
    "age_max",
    "agenda",
    "url",
]


def build_where(city: str, since: date, excluded_agendas: tuple[str, ...] = ()) -> str:
    """Filtre ODSQL : ville, événements dont la dernière date est postérieure à ``since``, agendas exclus."""
    clauses = [f'location_city="{city}"', f"lastdate_end>='{since.isoformat()}'"]
    clauses += [f'originagenda_title!="{agenda}"' for agenda in excluded_agendas]
    return " and ".join(clauses)


def fetch_events(settings: Settings, today: date | None = None) -> list[dict]:
    """Télécharge les événements bruts (format JSON de l'export Opendatasoft)."""
    since = (today or date.today()) - timedelta(days=settings.history_days)
    params = {"where": build_where(settings.city, since, settings.excluded_agendas)}
    response = httpx.get(settings.opendatasoft_url, params=params, timeout=120)
    response.raise_for_status()
    return response.json()


def save_raw(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def strip_html(text: str | None) -> str:
    """Retire les balises HTML et normalise les espaces."""
    if not text:
        return ""
    text = re.sub(r"<br\s*/?>|</p>|</li>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def _keywords(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return [value]
    # Les identifiants techniques (« challenge-id=209439 ») n'apportent rien au sens : on les écarte
    return [str(k).strip() for k in value if str(k).strip() and "=" not in str(k)]


def clean_events(records: list[dict]) -> pd.DataFrame:
    """Une ligne par événement, textes nettoyés, doublons et événements sans titre supprimés."""
    rows = []
    for r in records:
        title = strip_html(r.get("title_fr"))
        if not title:
            continue
        description = strip_html(r.get("description_fr"))
        long_description = strip_html(r.get("longdescription_fr"))
        if long_description.startswith(description):  # la description courte est souvent répétée
            description = ""
        rows.append(
            {
                "uid": str(r.get("uid")),
                "title": title,
                "description": description,
                "long_description": long_description,
                "keywords": _keywords(r.get("keywords_fr")),
                "daterange": strip_html(r.get("daterange_fr")),
                "first_date": r.get("firstdate_begin"),
                "last_date": r.get("lastdate_end"),
                "location_name": strip_html(r.get("location_name")),
                "location_address": strip_html(r.get("location_address")),
                "city": r.get("location_city") or "",
                "conditions": strip_html(r.get("conditions_fr")),
                "age_min": r.get("age_min"),
                "age_max": r.get("age_max"),
                "agenda": r.get("originagenda_title") or "",
                "url": r.get("canonicalurl") or "",
            }
        )
    df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("uid")
    for col in ["first_date", "last_date"]:
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df.sort_values("first_date").reset_index(drop=True)


def load_events(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def save_events(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def now_utc() -> datetime:
    return datetime.now(UTC)
