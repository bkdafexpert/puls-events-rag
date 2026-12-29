import time

from puls_events_rag.config import Settings
from puls_events_rag.indexing import build_documents, build_index, indexed_event_ids, load_index, save_index
from puls_events_rag.pipeline import rebuild


def test_chaque_chunk_porte_l_en_tete_et_les_metadonnees(events):
    docs = build_documents(events, chunk_size=500, chunk_overlap=50)
    for doc in docs:
        assert doc.page_content.startswith(f"Événement : {doc.metadata['title']}")
        assert doc.metadata["url"].startswith("https://openagenda.com/")
        assert doc.metadata["first_date"] is not None
    # La description longue de l'exposition est découpée en plusieurs chunks
    expo = [d for d in docs if d.metadata["uid"] == "2"]
    assert len(expo) > 1 and all(d.metadata["n_chunks"] == len(expo) for d in expo)
    # Un événement sans description est quand même indexé (titre, dates, lieu)
    assert any(d.metadata["uid"] == "3" for d in docs)


def test_tous_les_evenements_sont_indexes(events, fake_embeddings):
    store = build_index(build_documents(events), fake_embeddings)
    assert indexed_event_ids(store) == set(events["uid"])


def test_sauvegarde_et_rechargement_de_l_index(events, fake_embeddings, tmp_path):
    docs = build_documents(events)
    save_index(build_index(docs, fake_embeddings), tmp_path)
    store = load_index(tmp_path, fake_embeddings)
    assert store.index.ntotal == len(docs)
    # Recherche exacte : un texte indexé est son propre plus proche voisin
    hit = store.similarity_search(docs[0].page_content, k=1)[0]
    assert hit.metadata["uid"] == docs[0].metadata["uid"]


def test_recherche_rapide(events, fake_embeddings):
    store = build_index(build_documents(events), fake_embeddings)
    start = time.perf_counter()
    for _ in range(50):
        store.similarity_search("concert", k=3)
    assert (time.perf_counter() - start) / 50 < 0.05


def test_rebuild_complet_sans_reseau(events, fake_embeddings, tmp_path):
    processed = tmp_path / "events.parquet"
    events.to_parquet(processed, index=False)
    settings = Settings(processed_path=processed, index_dir=tmp_path / "index", raw_path=tmp_path / "raw.json")
    stats = rebuild(settings=settings, embeddings=fake_embeddings)
    assert stats["events"] == 3
    assert (tmp_path / "index" / "index.faiss").exists()
