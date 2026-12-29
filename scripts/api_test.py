"""Test fonctionnel de l'API en marche (locale ou dans le conteneur Docker).

Usage :
    uv run python scripts/api_test.py                       # http://localhost:8000
    API_URL=http://localhost:8080 uv run python scripts/api_test.py
"""

import os
import sys

import httpx

API_URL = os.environ.get("API_URL", "http://localhost:8000")

SCENARIOS = [
    "Quels concerts sont prévus à Montpellier ?",
    "Je cherche une sortie en famille avec des enfants, que me conseilles-tu ?",
    "Y a-t-il des visites de monuments pendant les Journées du patrimoine ?",
]


def main() -> int:
    with httpx.Client(base_url=API_URL, timeout=60) as client:
        health = client.get("/health").json()
        print(f"GET /health -> {health['status']} ({health['n_vectors']} vecteurs, modèle {health['chat_model']})")
        if not health["index_loaded"]:
            print(f"Système RAG non chargé : {health['detail']}")
            return 1

        bad = client.post("/ask", json={"question": ""})
        print(f"POST /ask (question vide) -> HTTP {bad.status_code} (attendu : 422)")
        ok = bad.status_code == 422

        for question in SCENARIOS:
            r = client.post("/ask", json={"question": question})
            print(f"\n=== {question}\nHTTP {r.status_code}")
            if r.status_code != 200:
                ok = False
                print(r.text)
                continue
            body = r.json()
            print(body["answer"])
            print(f"-- {len(body['sources'])} sources, {body['latency_s']} s :")
            for s in body["sources"]:
                print(f"   • {s['title']} ({s['daterange']}) — {s['location_name']}")
            ok = ok and bool(body["answer"]) and len(body["sources"]) > 0
    print("\nRÉSULTAT :", "OK" if ok else "ÉCHEC")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
