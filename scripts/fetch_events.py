"""Étape 1 du pipeline : télécharge les événements OpenAgenda et produit data/processed/events.parquet."""

from puls_events_rag.config import get_settings
from puls_events_rag.data import clean_events, fetch_events, save_events, save_raw


def main() -> None:
    settings = get_settings()
    records = fetch_events(settings)
    save_raw(records, settings.raw_path)
    df = clean_events(records)
    save_events(df, settings.processed_path)
    print(f"{len(records)} événements bruts -> {len(df)} événements propres ({settings.city})")
    print(f"Période : {df['first_date'].min():%d/%m/%Y} -> {df['last_date'].max():%d/%m/%Y}")
    print(f"Enregistré : {settings.processed_path}")


if __name__ == "__main__":
    main()
