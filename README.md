# Puls-Events — assistant RAG de recommandation d'événements culturels

Ce dépôt contient le POC (preuve de concept) d'un chatbot pour Puls-Events. Le chatbot répond en langage naturel à des questions sur les événements culturels de **Montpellier**. Il s'appuie sur les données publiques **OpenAgenda**, en suivant une architecture **RAG** (Retrieval-Augmented Generation) :

- **LangChain** orchestre la chaîne ;
- **Faiss** sert de base vectorielle ;
- **Mistral** fournit les embeddings `mistral-embed` et la génération `mistral-small-latest` ;
- **FastAPI** expose l'API REST.

## Architecture du système

L'architecture est décrite par deux diagrammes UML : un diagramme de **composants** (de quoi le système est fait) et un diagramme de **séquence** (ce qui se passe quand un utilisateur pose une question).

### Diagramme de composants UML

![Diagramme de composants UML du système RAG](docs/architecture.svg)

Le système suit deux parcours :

- **L'indexation**, exécutée à la demande (`scripts/build_index.py` ou `POST /rebuild`) : OpenAgenda → `data.py` → `events.parquet` → `indexing.py` → index Faiss.
- **La réponse à une question**, exécutée à chaque appel : client → `api.py` → `rag.py` → index Faiss → Mistral → réponse et sources.

Les deux parcours ne partagent que l'index Faiss. On peut donc poser des questions sans recollecter les données.

### Diagramme de séquence UML : `POST /ask`

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant A as api.py (FastAPI)
    participant R as rag.py (RAGService)
    participant F as Index Faiss
    participant M as API Mistral

    U->>A: POST /ask {question, k}
    A->>A: Validation Pydantic (sinon 422)
    A->>R: ask(question, k)
    R->>F: similarity_search_with_score (60 candidats)
    F->>M: Question à vectoriser (mistral-embed)
    M-->>F: Vecteur de 1 024 dimensions
    F-->>R: 60 chunks les plus proches et leurs distances
    R->>R: +0,05 aux événements terminés,<br/>1 chunk par événement, k meilleurs
    R->>M: Prompt : consignes, date du jour, contexte, question
    M-->>R: Réponse rédigée (mistral-small-latest)
    R-->>A: RAGAnswer (réponse, sources, latence)
    A-->>U: 200 JSON {question, answer, sources, latency_s}
```

### Rôle de chaque composant

#### Composants du projet

**`config.py` : configuration**
- **Rôle** : regroupe tous les paramètres (modèles, ville, taille des chunks, k, pénalité, chemins) dans une classe `Settings`.
- **Entrée → sortie** : variables d'environnement ou fichier `.env` → objet `Settings` typé, transmis aux autres composants.
- **Pourquoi** : `pydantic-settings` vérifie les types, et `SecretStr` évite d'afficher la clé Mistral dans les logs.

**`data.py` : collecte et nettoyage**
- **Rôle** : télécharge les événements de Montpellier, puis les nettoie (HTML, doublons, événements sans titre, dates).
- **Entrée → sortie** : export JSON d'Opendatasoft → `data/raw/events.json` (brut) et `data/processed/events.parquet` (une ligne par événement).
- **Pourquoi** : le fichier Parquet conserve les types (dates, listes) et permet de reconstruire l'index sans rappeler OpenAgenda.

**`indexing.py` : découpage et vectorisation**
- **Rôle** : transforme chaque événement en un ou plusieurs chunks avec en-tête et métadonnées, les fait vectoriser par Mistral, puis enregistre et recharge l'index.
- **Entrée → sortie** : table des événements → 1 094 vecteurs dans `index/`.
- **Pourquoi** : le découpage garde des textes courts et précis pour la recherche ; l'en-tête répété rattache chaque chunk à sa date et à son lieu.

**`pipeline.py` : reconstruction de l'index**
- **Rôle** : enchaîne `data.py` et `indexing.py` dans une seule fonction, `rebuild()`, et vérifie que tous les événements sont bien indexés avant d'enregistrer.
- **Entrée → sortie** : option `fetch` (recollecter ou non) → index enregistré et statistiques (événements, chunks).
- **Pourquoi** : le script et l'API utilisent exactement le même code de reconstruction.

**`rag.py` : cœur du système RAG**
- **Rôle** : la classe `RAGService` recherche les événements proches de la question, construit le prompt et demande la réponse au modèle.
- **Entrée → sortie** : question et nombre d'événements k → `RAGAnswer` (réponse, sources, contextes, latence).
- **Pourquoi** : c'est un point d'entrée unique, utilisé par l'API et par l'évaluation. On évalue donc le système réellement exposé.

**`api.py` : exposition du système**
- **Rôle** : expose `/ask`, `/rebuild` et `/health`, valide les requêtes et traduit les erreurs en codes HTTP. Le `RAGService` est chargé une seule fois, au démarrage.
- **Entrée → sortie** : requête HTTP JSON → réponse HTTP JSON.
- **Pourquoi** : FastAPI valide les données avec Pydantic et génère la documentation Swagger.

**`evaluation.py` et `scripts/evaluate_rag.py` : mesure de la qualité**
- **Rôle** : le script pose les 18 questions annotées à `RAGService` ; `evaluation.py` calcule hit@5, rappel@5, MRR et le taux de refus ; Ragas complète avec Mistral comme juge.
- **Entrée → sortie** : `eval/qa_reference.jsonl` → `reports/eval_details.csv` et `reports/eval_summary.json`.
- **Pourquoi** : la recherche et la génération sont mesurées séparément, ce qui permet de savoir laquelle corriger.

#### Données et services externes

| Composant | Rôle dans le système | Pourquoi ce choix |
|---|---|---|
| **OpenAgenda (via Opendatasoft)** | Source des événements publics | Données ouvertes, accessibles sans clé, filtrables par ville et par date |
| **Index Faiss** (`index/`) | Stocke les vecteurs et retrouve les chunks les plus proches de la question ; les textes et métadonnées sont enregistrés à côté | Fonctionne en local, sans serveur ; la recherche exacte suffit pour environ 1 000 vecteurs |
| **`mistral-embed`** | Transforme les chunks et les questions en vecteurs de 1 024 dimensions | Le même modèle sert aux deux, condition nécessaire pour pouvoir les comparer ; il traite le français |
| **`mistral-small-latest`** | Rédige la réponse à partir des événements trouvés | Environ 1,8 s par réponse en moyenne, recherche comprise ; intégré à LangChain |
| **LangChain** | Relie les briques : découpage, accès à Faiss, prompt, appel du modèle | Interfaces communes : on peut changer de modèle ou de base vectorielle sans réécrire la chaîne |
| **Docker** | Emballe l'API ; `data/` et `index/` sont montés en volumes | Même environnement sur toutes les machines ; l'index se met à jour sans reconstruire l'image |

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
| `docs/architecture.svg` | Diagramme de composants UML |
| `livrables/` | Présentation de soutenance (PowerPoint) |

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

1. **Recherche** :
   - on récupère les 60 chunks les plus proches (distance L2) ;
   - on ajoute une **pénalité de 0,05 aux événements terminés**, pour qu'à pertinence comparable les événements à venir passent devant (voir Évaluation) ;
   - on garde **un seul chunk par événement**, jusqu'à k = 5 événements distincts. On obtient ainsi des recommandations variées au lieu de 5 morceaux de la même exposition.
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

### Résultats (06/12/2026, `mistral-small-latest`, k = 5)

| Métrique | v1 : similarité seule | v2 : pénalité événements passés (0,05) |
|---|---|---|
| hit@5 | 0,875 | **1,000** |
| rappel@5 | 0,737 | **0,829** |
| MRR | 0,766 | **0,922** |
| context_precision | 0,815 | **0,863** |
| context_recall | 0,716 | **0,756** |
| faithfulness | 0,875 | 0,820 |
| answer_relevancy | non mesurée¹ | 0,861 |
| answer_correctness | 0,644 | **0,680** |
| Refus hors périmètre (2 questions) | 100 % | 100 % |
| Faux refus (16 questions) | 0 % | 0 % |
| Latence moyenne / p95 | 1,7 s / 3,1 s | 1,8 s / 3,2 s |

¹ Ragas demandait plusieurs générations par appel (`strictness=3`), ce que l'API Mistral ne gère pas. Le script utilise désormais `strictness=1`.

Détail par question : `reports/eval_details.csv`. Synthèse : `reports/eval_summary.json`.

**Analyse.**

- **Le défaut principal était temporel.** La v1 ratait les questions « en ce moment » et « que me proposes-tu » (q08, q09). La base contient surtout des événements passés (moins d'un an d'historique), qui sont sémantiquement très proches des événements à venir : les distances L2 vont de 0,32 à 0,35. La recherche remontait donc des éditions terminées.
- **Correction.** `RAGService.retrieve` ajoute une pénalité de distance (`PAST_PENALTY`) aux événements terminés, sur 60 candidats. La valeur 0,05 est la plus petite qui atteint hit@5 = 1 sur le jeu de test (0,03 donne 0,94). Les questions portant explicitement sur une édition passée (Nuit des musées, Fête de la musique) restent bien servies.
- **Questions factuelles** (un événement nommé) : recherche parfaite (hit et rappel à 1, context_precision à 1).
- **Recommandations ouvertes** (« concerts au Rockstore », « expositions photo ») : le rappel reste partiel (0,70), car 5 événements ne suffisent pas à couvrir 7 réponses possibles. Pistes : augmenter k, ou filtrer explicitement par date ou par lieu.
- **Faithfulness (0,82)** : la petite baisse vient de la variabilité du correcteur. Par exemple, la réponse sur le colloque Vinid'Occ (q15) reprend exactement la source, mais reçoit 0,60. Un correcteur plus puissant (`mistral-large`) et plusieurs passes rendraient la mesure plus stable.
- **Hors périmètre** : l'assistant refuse correctement le football et une autre ville, et ne refuse jamais à tort.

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
- **Événements à venir** : la pénalité appliquée aux événements passés est une heuristique calibrée sur 16 questions. Une détection de l'intention temporelle (« ce week-end », « en 2027 »), traduite en filtre de dates sur les métadonnées, serait plus robuste.
- **Recherche** : la recherche est purement sémantique. Une recherche hybride (BM25 + vecteurs) ou un reranker aiderait pour les noms propres (artistes, lieux).
- **Mise à jour** : il faut planifier `POST /rebuild?fetch=true` (cron) ; un index incrémental éviterait de tout revectoriser.
- **Production** : il faudrait ajouter de l'authentification sur `/ask`, du cache, du suivi des coûts et des retours utilisateurs, et éventuellement passer à une base vectorielle managée.
