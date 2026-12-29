"""Reconstruit l'index Faiss à partir des événements (data/processed/events.parquet).

Usage :
    uv run python scripts/build_index.py            # index à partir des données déjà téléchargées
    uv run python scripts/build_index.py --fetch    # retélécharge d'abord les événements OpenAgenda
"""

import argparse
import time

from puls_events_rag.pipeline import rebuild


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch", action="store_true", help="retélécharger les événements avant d'indexer")
    args = parser.parse_args()
    start = time.perf_counter()
    stats = rebuild(fetch=args.fetch)
    print(f"{stats['events']} événements -> {stats['chunks']} chunks indexés dans {stats['index_dir']}")
    print(f"Durée : {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
