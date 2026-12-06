# Puls-Events — assistant RAG de recommandation d'événements culturels

Ce dépôt contient le POC (preuve de concept) d'un chatbot pour Puls-Events. Le chatbot répond en langage naturel à des questions sur les événements culturels de **Montpellier**. Il s'appuie sur les données publiques **OpenAgenda**, en suivant une architecture **RAG** (Retrieval-Augmented Generation) :

- **LangChain** orchestre la chaîne ;
- **Faiss** sert de base vectorielle ;
- **Mistral** fournit les embeddings `mistral-embed` et la génération `mistral-small-latest` ;
- **FastAPI** expose l'API REST.

```
OpenAgenda (Opendatasoft) ─► collecte + nettoyage ─► découpage en chunks ─► mistral-embed ─► index Faiss
                                                                                                  │
Question ─► POST /ask ─► embedding de la question ─► k plus proches voisins (1 chunk / événement) ┘
                                   │
                                   └─► prompt (contexte + date du jour + consignes) ─► Mistral ─► réponse + sources
```

## Démarrage rapide

Prérequis : Python 3.13, [uv](https://docs.astral.sh/uv/) et une clé API Mistral ([console.mistral.ai](https://console.mistral.ai)).

```bash
uv sync                                  # installe les dépendances (dev + eval)
cp .env.example .env                     # puis renseigner MISTRAL_API_KEY (et REBUILD_TOKEN)
uv run python scripts/fetch_events.py    # collecte des événements OpenAgenda (~1 Mo)
uv run python scripts/build_index.py     # vectorisation et index Faiss (index/)
uv run puls-events-api                   # API sur http://localhost:8000, Swagger sur /docs
uv run python scripts/api_test.py        # test fonctionnel de l'API en marche
```

Sans uv, il est possible d'installer avec `pip install -r requirements.txt && pip install -e .`.

### Avec Docker

L'index doit avoir été construit au préalable. Les dossiers `data/` et `index/` sont montés en volumes. La clé est lue dans `.env` au lancement et n'est jamais copiée dans l'image.

```bash
docker compose up --build
```

## Structure

| Chemin | Rôle |
|---|---|
| `src/puls_events_rag/config.py` | Paramètres (pydantic-settings, lecture de `.env`) |
| `src/puls_events_rag/data.py` | Collecte (API Opendatasoft), nettoyage, sauvegarde parquet |
| `src/puls_events_rag/indexing.py` | Mise en forme des événements, découpage, embeddings, index Faiss |
| `src/puls_events_rag/pipeline.py` | Reconstruction complète de la base vectorielle |
| `src/puls_events_rag/rag.py` | Prompt, recherche, chaîne LangChain, `RAGService` |
| `src/puls_events_rag/api.py` | API FastAPI : `/ask`, `/rebuild`, `/health` |
| `src/puls_events_rag/evaluation.py` | Chargement du jeu de test, métriques de recherche, détection des refus |
| `scripts/` | `fetch_events.py`, `build_index.py`, `api_test.py`, `evaluate_rag.py` |
| `eval/qa_reference.jsonl` | Jeu de test annoté (18 questions) |
| `tests/` | Tests unitaires (Pytest) |
| `Dockerfile`, `docker-compose.yml` | Conteneurisation de l'API |

## Données

- **Source** : jeu de données [`evenements-publics-openagenda`](https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/) sur Opendatasoft, interrogé via son API d'export JSON, sans clé.
- **Périmètre** : la ville de Montpellier, avec les événements dont la dernière date est postérieure à J − 365 jours (moins d'un an d'historique, conformément au cahier des charges) et les événements à venir.
- **Exclusions** : l'agenda « Mes événements France Travail » (ateliers et forums emploi, environ la moitié des résultats bruts) est exclu, car il est hors du sujet culturel. La liste est configurable (`excluded_agendas`).
- **Nettoyage** :
  - suppression du HTML ;
  - suppression des événements sans titre et des doublons (uid) ;
  - suppression de la description courte quand elle répète le début de la description longue ;
  - mots-clés techniques (`clé=valeur`) écartés ;
  - dates converties en UTC.
- **Résultat** : 660 événements bruts donnent 659 événements, du 10/12/2025 au 09/10/2027. Les principaux agendas sont les Journées européennes du patrimoine (179), Shotgun (98, concerts Rockstore), SCARE (82, cinéma), Geovelo, la Semaine de l'industrie, le MAOM et la Saison Méditerranée.

## Vectorisation

- **Texte indexé** : un en-tête (titre, dates en clair et période jj/mm/aaaa, lieu et adresse) suivi du corps de l'événement (mots-clés, descriptions, conditions, âge).
- **Découpage** : `RecursiveCharacterTextSplitter` avec des chunks de 1 000 caractères et un chevauchement de 150. L'en-tête est répété dans **chaque** chunk, pour qu'un fragment de description reste rattaché à sa date et à son lieu.
- **Volume** : 659 événements donnent 1 094 chunks.
- **Métadonnées** : chaque chunk conserve uid, titre, dates ISO, lieu, agenda et URL OpenAgenda. Ces informations servent aux sources renvoyées par l'API et au contrôle d'intégrité (tous les événements doivent être indexés, sinon la reconstruction échoue).
- **Embeddings et index** : `mistral-embed` (1 024 dimensions), stockés dans un index Faiss `IndexFlatL2`. La recherche est exacte, ce qui convient au volume (environ 1 000 vecteurs, quelques ms par requête).

## Chaîne RAG

1. **Recherche** : on récupère les 20 chunks les plus proches, puis on garde **un seul chunk par événement** jusqu'à k = 5 événements distincts. On obtient ainsi des recommandations variées au lieu de 5 morceaux de la même exposition.
2. **Prompt** :
   - le message système en français fixe le rôle (assistant Puls-Events), la ville et la **date du jour** ;
   - il impose de répondre uniquement à partir du contexte, de distinguer les événements passés et à venir, de citer nom, dates, lieu et lien, et de dire franchement quand rien ne correspond.
3. **Génération** : `mistral-small-latest` à une température de 0,2, avec 3 nouvelles tentatives en cas d'erreur.
4. **Réponse** : texte de la réponse, sources (événements utilisés) et latence.

## API REST

| Route | Description |
|---|---|
| `POST /ask` | `{"question": "...", "k": 5}` renvoie `answer`, `sources[]` et `latency_s`. Une question vide ou trop longue renvoie 422 ; un index absent, 503 ; une erreur Mistral, 502. |
| `POST /rebuild?fetch=true` | Reconstruit l'index (et recollecte si `fetch`), puis recharge le service. Elle exige l'en-tête `X-Rebuild-Token` (variable `REBUILD_TOKEN`) : sans jeton configuré, elle renvoie 403 ; avec un mauvais jeton, 401 ; pendant une reconstruction déjà en cours, 409. |
| `GET /health` | État du service (index chargé, nombre de vecteurs, modèles, cause d'indisponibilité). |

La documentation interactive Swagger est disponible sur `/docs`.

## Évaluation

- **Jeu de test** : `eval/qa_reference.jsonl` contient 18 questions annotées à la main à partir des données réelles. Chaque question a une réponse de référence et les uid des événements attendus :
  - 7 questions factuelles ;
  - 9 recommandations ;
  - 2 questions hors périmètre (football, autre ville).
- **Lancement** :

  ```bash
  uv run python scripts/evaluate_rag.py   # écrit reports/eval_details.csv et reports/eval_summary.json
  ```

| Famille | Métrique | Ce qu'elle mesure |
|---|---|---|
| Recherche | hit@5, rappel@5, MRR | Les événements attendus sont-ils récupérés, et à quel rang ? |
| Ragas | context_precision, context_recall | Le contexte récupéré est-il pertinent et complet par rapport à la référence ? |
| Ragas | faithfulness | La réponse est-elle fidèle au contexte (absence d'hallucination) ? |
| Ragas | answer_relevancy | La réponse répond-elle à la question ? |
| Ragas | answer_correctness | La réponse est-elle d'accord avec la réponse de référence ? |
| Comportement | taux de refus hors périmètre | L'assistant reconnaît-il ne pas savoir ? |
| Performance | latence moyenne et p95 | Temps de réponse de bout en bout |

Les métriques Ragas utilisent Mistral comme juge, à une température de 0.

*Les résultats seront ajoutés ici après la première évaluation sur l'index réel.*

## Tests

```bash
uv run pytest            # tests unitaires, sans réseau ni clé (embeddings et LLM factices)
uv run pytest -m mistral # tests de bout en bout sur l'index réel (clé Mistral requise)
uv run ruff check .
```

Les tests couvrent :

- le nettoyage des données ;
- l'indexation : en-têtes, métadonnées, tous les événements indexés, sauvegarde et rechargement, recherche en moins de 50 ms ;
- la chaîne RAG : sources dédupliquées, prompt, question vide ;
- l'API : codes HTTP, protection de `/rebuild` ;
- les métriques d'évaluation et la validité du jeu de test ;
- la latence réelle et le comportement hors périmètre (tests marqués `mistral`).

## Sécurité

- La clé Mistral et le jeton de reconstruction sont lus dans `.env`, qui est exclu de git et de l'image Docker.
- La route `/rebuild` est désactivée tant qu'aucun jeton n'est défini. Le jeton est comparé en temps constant.
- Le conteneur tourne avec un utilisateur sans privilèges.

## Limites et pistes

- **Données** : la qualité dépend de ce que publient les organisateurs : descriptions parfois vides, et agendas non culturels encore présents (industrie, IA).
- **Événements à venir** : le jeu contient beaucoup d'événements passés (moins d'un an d'historique). La date du jour injectée dans le prompt permet de les signaler, mais une recherche filtrée par date (métadonnées) améliorerait les recommandations.
- **Recherche** : la recherche est purement sémantique. Une recherche hybride (BM25 + vecteurs) ou un reranker aiderait pour les noms propres (artistes, lieux).
- **Mise à jour** : il faut planifier `POST /rebuild?fetch=true` (cron) ; un index incrémental éviterait de tout revectoriser.
- **Production** : il faudrait ajouter de l'authentification sur `/ask`, du cache, du suivi des coûts et des retours utilisateurs, et éventuellement passer à une base vectorielle managée.
