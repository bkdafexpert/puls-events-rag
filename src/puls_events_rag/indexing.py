"""Découpage des événements en chunks, vectorisation et index Faiss.

Chaque événement devient un texte structuré (titre, dates, lieu, mots-clés, description). Les descriptions longues
sont découpées en chunks ; chaque chunk reprend l'en-tête de l'événement (titre, dates, lieu) pour rester
compréhensible seul, et porte les métadonnées de l'événement (uid, dates, lieu, lien) pour citer les sources.

L'index est un ``IndexFlatL2`` Faiss (recherche exacte) : avec quelques milliers de vecteurs, la recherche prend
moins d'une milliseconde. Les vecteurs ``mistral-embed`` étant normalisés, la distance L2 classe les chunks
comme la similarité cosinus. Pour des millions d'événements, on passerait à un index approché (IVF, HNSW).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from puls_events_rag.config import Settings

FRENCH_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]


def _fmt_date(value) -> str:
    return "" if pd.isna(value) else pd.Timestamp(value).tz_convert("Europe/Paris").strftime("%d/%m/%Y")


def event_header(event: pd.Series) -> str:
    """En-tête répété dans chaque chunk : de quoi identifier l'événement sans le reste du texte."""
    first, last = _fmt_date(event["first_date"]), _fmt_date(event["last_date"])
    period = first if first == last else f"du {first} au {last}"
    lieu = ", ".join(p for p in [event["location_name"], event["location_address"]] if p)
    lines = [f"Événement : {event['title']}", f"Dates : {event['daterange']} ({period})", f"Lieu : {lieu}"]
    return "\n".join(lines)


def event_body(event: pd.Series) -> str:
    parts = []
    keywords = list(event["keywords"]) if event["keywords"] is not None else []
    if keywords:
        parts.append("Mots-clés : " + ", ".join(keywords))
    if event["description"]:
        parts.append(event["description"])
    if event["long_description"]:
        parts.append(event["long_description"])
    if event["conditions"]:
        parts.append("Conditions : " + event["conditions"])
    if pd.notna(event["age_min"]) or pd.notna(event["age_max"]):
        parts.append(
            f"Âge : {event['age_min'] if pd.notna(event['age_min']) else '?'}-"
            f"{event['age_max'] if pd.notna(event['age_max']) else '?'} ans"
        )
    return "\n\n".join(parts)


def event_metadata(event: pd.Series) -> dict:
    return {
        "uid": event["uid"],
        "title": event["title"],
        "daterange": event["daterange"],
        "first_date": pd.Timestamp(event["first_date"]).isoformat() if pd.notna(event["first_date"]) else None,
        "last_date": pd.Timestamp(event["last_date"]).isoformat() if pd.notna(event["last_date"]) else None,
        "location_name": event["location_name"],
        "city": event["city"],
        "agenda": event["agenda"],
        "url": event["url"],
    }


def build_documents(events: pd.DataFrame, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Document]:
    """Un ou plusieurs chunks par événement, chacun préfixé de l'en-tête de l'événement."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=FRENCH_SEPARATORS
    )
    documents = []
    for _, event in events.iterrows():
        header = event_header(event)
        body = event_body(event)
        chunks = splitter.split_text(body) if body else [""]
        metadata = event_metadata(event)
        for i, chunk in enumerate(chunks):
            text = f"{header}\n\n{chunk}".strip()
            documents.append(Document(page_content=text, metadata=metadata | {"chunk": i, "n_chunks": len(chunks)}))
    return documents


def get_embeddings(settings: Settings) -> Embeddings:
    from langchain_mistralai import MistralAIEmbeddings

    if settings.mistral_api_key is None:
        raise RuntimeError("MISTRAL_API_KEY manquante : copiez .env.example en .env et renseignez la clé.")
    return MistralAIEmbeddings(model=settings.embedding_model, api_key=settings.mistral_api_key)


def build_index(documents: list[Document], embeddings: Embeddings) -> FAISS:
    return FAISS.from_documents(documents, embeddings)


def save_index(store: FAISS, index_dir: Path) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir))


def load_index(index_dir: Path, embeddings: Embeddings) -> FAISS:
    if not (index_dir / "index.faiss").exists():
        raise FileNotFoundError(f"Index Faiss absent dans {index_dir} : lancez scripts/build_index.py")
    # Le fichier de métadonnées est un pickle : on ne charge que l'index que l'on a construit soi-même
    return FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)


def indexed_event_ids(store: FAISS) -> set[str]:
    return {doc.metadata["uid"] for doc in store.docstore._dict.values()}
