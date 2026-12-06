"""Chaîne complète de reconstruction : collecte (optionnelle) → nettoyage → chunks → embeddings → index Faiss."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from puls_events_rag.config import Settings, get_settings
from puls_events_rag.data import clean_events, fetch_events, load_events, save_events, save_raw
from puls_events_rag.indexing import build_documents, build_index, get_embeddings, indexed_event_ids, save_index


def rebuild(fetch: bool = False, settings: Settings | None = None, embeddings: Embeddings | None = None) -> dict:
    settings = settings or get_settings()
    if fetch or not settings.processed_path.exists():
        records = fetch_events(settings)
        save_raw(records, settings.raw_path)
        save_events(clean_events(records), settings.processed_path)
    events = load_events(settings.processed_path)
    documents = build_documents(events, settings.chunk_size, settings.chunk_overlap)
    store = build_index(documents, embeddings or get_embeddings(settings))
    missing = set(events["uid"]) - indexed_event_ids(store)
    if missing:
        raise RuntimeError(f"{len(missing)} événements absents de l'index : {sorted(missing)[:5]}")
    save_index(store, settings.index_dir)
    return {"events": len(events), "chunks": len(documents), "index_dir": str(settings.index_dir)}
