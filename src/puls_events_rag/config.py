"""Configuration centralisée, lue depuis les variables d'environnement ou le fichier ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # Mistral
    mistral_api_key: SecretStr | None = None
    embedding_model: str = "mistral-embed"
    chat_model: str = "mistral-small-latest"
    temperature: float = 0.2

    # Données OpenAgenda (jeu public « evenements-publics-openagenda » sur Opendatasoft)
    opendatasoft_url: str = (
        "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda/exports/json"
    )
    city: str = "Montpellier"
    history_days: int = 365  # événements terminés depuis moins d'un an, plus tous les événements à venir
    excluded_agendas: tuple[str, ...] = ("Mes événements France Travail",)  # agendas emploi, hors culture

    # Découpage et recherche
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    fetch_k: int = 60  # candidats récupérés dans Faiss avant dédoublonnage et pénalité
    past_penalty: float = 0.05  # distance ajoutée aux événements terminés (0 = désactivé), calibrée sur eval/

    # Chemins
    raw_path: Path = ROOT / "data" / "raw" / "events.json"
    processed_path: Path = ROOT / "data" / "processed" / "events.parquet"
    index_dir: Path = ROOT / "index"

    # API
    rebuild_token: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
