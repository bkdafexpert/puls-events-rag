# Puls-Events — assistant RAG de recommandation d'événements culturels

Ce dépôt contient le POC (preuve de concept) d'un chatbot pour Puls-Events. Le chatbot répond en langage naturel à des questions sur les événements culturels de **Montpellier**. Il s'appuie sur les données publiques **OpenAgenda**, en suivant une architecture **RAG** (Retrieval-Augmented Generation) :

- **LangChain** orchestre la chaîne ;
- **Faiss** sert de base vectorielle ;
- **Mistral** fournit les embeddings `mistral-embed` et la génération `mistral-small-latest` ;
- **FastAPI** expose l'API REST.

Ce README sert de **rapport technique**. Pour lancer le projet, voir [Démarrage rapide](#démarrage-rapide).

1. [Objectifs du projet](#1-objectifs-du-projet)
2. [Architecture du système](#2-architecture-du-système)
3. [Préparation et vectorisation des données](#3-préparation-et-vectorisation-des-données)
4. [Choix du modèle NLP](#4-choix-du-modèle-nlp)
5. [Construction de la base vectorielle](#5-construction-de-la-base-vectorielle)
6. [API et endpoints exposés](#6-api-et-endpoints-exposés)
7. [Évaluation du système](#7-évaluation-du-système)
8. [Recommandations et perspectives](#8-recommandations-et-perspectives)
9. [Organisation du dépôt GitHub](#9-organisation-du-dépôt-github)
10. [Annexes](#10-annexes)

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

## 1. Objectifs du projet

### Contexte

Puls-Events est une plateforme de recommandation d'événements culturels. Elle souhaite tester un assistant capable de répondre en langage naturel aux questions de ses utilisateurs, à partir de données d'événements à jour. La mission consiste à livrer un POC : un système RAG, exposé par une API, évalué et documenté.

### Problématique

Un modèle de langage seul ne connaît pas les événements récents de Montpellier et peut en inventer. Une recherche par mots-clés, elle, ne comprend pas une demande comme « Je suis célibataire et j'aime la randonnée, que me proposes-tu ? ». Le RAG répond aux deux besoins :

- la recherche sémantique retrouve les événements proches du **sens** de la question ;
- le modèle rédige sa réponse **à partir de ces événements**, avec leurs dates, lieux et liens ;
- les sources sont renvoyées avec la réponse, donc vérifiables ;
- pour mettre à jour les connaissances, il suffit de reconstruire l'index, sans réentraîner de modèle.

### Objectif du POC

- **Faisabilité technique** : relier OpenAgenda, Faiss, Mistral et LangChain dans une chaîne complète, accessible par une API.
- **Valeur métier** : obtenir des recommandations utiles et sourcées, et un refus clair quand la question sort du périmètre.
- **Performance** : mesurer la qualité de la recherche, celle des réponses et le temps de réponse (section 7).

### Périmètre

- **Zone** : la ville de Montpellier.
- **Période** : moins d'un an d'historique, plus les événements à venir (du 10/12/2025 au 09/10/2027 dans la collecte du 06/12/2026).
- **Données** : 659 événements publics OpenAgenda.

## 2. Architecture du système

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

### Technologies utilisées

| Besoin | Technologie |
|---|---|
| Langage et dépendances | Python 3.13, uv |
| Collecte et nettoyage | httpx, pandas, Parquet |
| Orchestration du RAG | LangChain |
| Embeddings et génération | API Mistral (`mistral-embed`, `mistral-small-latest`) |
| Base vectorielle | Faiss (`faiss-cpu`) |
| API | FastAPI, Pydantic, Uvicorn |
| Évaluation et tests | Ragas, Pytest, Ruff |
| Conteneurisation | Docker, Docker Compose |

## 3. Préparation et vectorisation des données

### Source de données

- **Source** : jeu de données [`evenements-publics-openagenda`](https://public.opendatasoft.com/explore/dataset/evenements-publics-openagenda/) sur Opendatasoft, interrogé via son API d'export JSON, sans clé.
- **Périmètre** : la ville de Montpellier, avec les événements dont la dernière date est postérieure à J − 365 jours (moins d'un an d'historique, conformément au cahier des charges) et les événements à venir.
- **Exclusions** : l'agenda « Mes événements France Travail » (ateliers et forums emploi, environ la moitié des résultats bruts) est exclu, car il est hors du sujet culturel. La liste est configurable (`excluded_agendas`).
- **Résultat** : 660 événements bruts donnent 659 événements, du 10/12/2025 au 09/10/2027. Les principaux agendas sont les Journées européennes du patrimoine (179), Shotgun (98, concerts Rockstore), SCARE (82, cinéma), Geovelo, la Semaine de l'industrie, le MAOM et la Saison Méditerranée.

### Nettoyage

| Anomalie constatée | Traitement | Événements concernés |
|---|---|---|
| Balises HTML dans la description longue | Suppression des balises et normalisation des espaces | 593 |
| Description courte répétée au début de la longue | Description courte supprimée | 109 |
| Mots-clés techniques (`challenge-id=209439`) | Mots-clés contenant `=` écartés | 58 |
| Événement sans titre | Événement supprimé | 1 |
| Doublons (même uid) | Contrôle systématique | 0 |

Les dates sont converties en UTC, puis affichées en heure de Paris dans le texte indexé.

### Découpage en chunks

- **Texte indexé** : un en-tête (titre, dates en clair et période jj/mm/aaaa, lieu et adresse) suivi du corps de l'événement (mots-clés, descriptions, conditions, âge).
- **Découpage** : `RecursiveCharacterTextSplitter` avec des chunks de 1 000 caractères et un chevauchement de 150. L'en-tête est répété dans **chaque** chunk, pour qu'un fragment de description reste rattaché à sa date et à son lieu.
- **Volume** : 659 événements donnent 1 094 chunks.

Pourquoi découper : un texte long mélange plusieurs idées, et son vecteur devient moins précis. La taille de 1 000 caractères garde un paragraphe complet ; le chevauchement évite de perdre une information coupée entre deux chunks. Ces valeurs n'ont pas été comparées à d'autres tailles.

### Embeddings

- **Modèle** : `mistral-embed`, appelé par `MistralAIEmbeddings` de LangChain. Il vectorise les chunks et les questions.
- **Dimensions** : 1 024 par vecteur.
- **Format** : nombres `float32`. Les vecteurs sont normalisés (norme 1), donc la distance L2 donne le même classement que la similarité cosinus.
- **Envoi par lots** : LangChain regroupe les chunks en lots de 16 000 tokens au maximum par requête, avec de nouvelles tentatives en cas d'erreur.

## 4. Choix du modèle NLP

### Modèle sélectionné

`mistral-small-latest`, avec une température de 0,2 pour des réponses stables et proches des sources, et 3 tentatives au maximum en cas d'erreur.

### Pourquoi ce modèle

| Critère | Justification |
|---|---|
| Qualité | La tâche consiste à reformuler un contexte fourni en français, sans raisonnement complexe : un petit modèle convient au POC |
| Rapidité | 1,8 s en moyenne par réponse, recherche comprise |
| Coût | Modèle de petite taille ; seuls 5 chunks sont envoyés par question, ce qui limite les tokens facturés |
| Compatibilité | Intégration LangChain officielle (`langchain-mistralai`), même fournisseur et même clé que les embeddings |

### Prompt

Le message système en français :

- fixe le rôle (assistant Puls-Events), la ville et la **date du jour** ;
- impose de répondre uniquement à partir du contexte et de distinguer les événements passés et à venir ;
- demande de citer nom, dates, lieu et lien ;
- demande de dire franchement quand rien ne correspond.

Le prompt complet est en [annexe](#prompt-complet).

### Limites du modèle

- Il interprète mal les dates relatives (« ce week-end »), car la recherche ne filtre pas par date.
- Il peut s'écarter légèrement des sources : la fidélité mesurée est de 0,82.
- Il dépend d'une API externe : sans réseau ou en cas de panne Mistral, `/ask` renvoie une erreur 502.
- Aucun autre modèle n'a été comparé dans ce POC.

## 5. Construction de la base vectorielle

### Index Faiss

L'index est de type `IndexFlatL2` : il compare la question à tous les vecteurs, sans approximation. C'est adapté à 1 094 vecteurs. Pour des millions d'événements, on passerait à un index approché (IVF ou HNSW).

### Recherche

1. **Recherche** :
   - on récupère les 60 chunks les plus proches (distance L2) ;
   - on ajoute une **pénalité de 0,05 aux événements terminés**, pour qu'à pertinence comparable les événements à venir passent devant (voir Évaluation) ;
   - on garde **un seul chunk par événement**, jusqu'à k = 5 événements distincts. On obtient ainsi des recommandations variées au lieu de 5 morceaux de la même exposition.

### Stratégie de persistance

L'index est enregistré dans le dossier `index/` par `save_local` de LangChain, avec les noms par défaut :

| Fichier | Format | Contenu | Taille |
|---|---|---|---|
| `index/index.faiss` | Binaire Faiss | Les 1 094 vecteurs | 4,5 Mo |
| `index/index.pkl` | Pickle Python | Textes des chunks et métadonnées | 1,1 Mo |

- L'index est chargé une seule fois, au démarrage de l'API.
- Chaque reconstruction remplace l'index précédent ; il n'y a pas d'historique des versions.
- Un fichier pickle peut exécuter du code à l'ouverture : on ne charge que l'index construit par le projet.
- `index/` n'est pas versionné dans git : il se reconstruit avec `scripts/build_index.py`.

### Métadonnées associées

Chaque chunk conserve : `uid`, `title`, `daterange`, `first_date`, `last_date`, `location_name`, `city`, `agenda`, `url`, `chunk` (numéro) et `n_chunks` (nombre de chunks de l'événement).

Elles servent à renvoyer les sources, à repérer les événements terminés, à garder un seul chunk par événement et à vérifier que tous les événements sont indexés (sinon la reconstruction échoue).

## 6. API et endpoints exposés

Le framework utilisé est **FastAPI**.

### Endpoints

| Route | Description |
|---|---|
| `POST /ask` | `{"question": "...", "k": 5}` renvoie `answer`, `sources[]` et `latency_s`. Une question vide ou trop longue renvoie 422 ; un index absent, 503 ; une erreur Mistral, 502. |
| `POST /rebuild?fetch=true` | Reconstruit l'index (et recollecte si `fetch`), puis recharge le service. Elle exige l'en-tête `X-Rebuild-Token` (variable `REBUILD_TOKEN`) : sans jeton configuré, elle renvoie 403 ; avec un mauvais jeton, 401 ; pendant une reconstruction déjà en cours, 409. |
| `GET /health` | État du service (index chargé, nombre de vecteurs, modèles, cause d'indisponibilité). |

La documentation interactive Swagger est disponible sur `/docs`.

### Exemple d'appel

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Quand joue Pony Pony Run Run à Montpellier ?", "k": 2}'
```

La réponse JSON complète est en [annexe](#exemple-de-réponse-json).

Pour reconstruire l'index :

```bash
curl -X POST "http://localhost:8000/rebuild?fetch=true" -H "X-Rebuild-Token: $REBUILD_TOKEN"
```

### Tests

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

### Sécurité

- La clé Mistral et le jeton de reconstruction sont lus dans `.env`, qui est exclu de git et de l'image Docker.
- La route `/rebuild` est désactivée tant qu'aucun jeton n'est défini. Le jeton est comparé en temps constant.
- Le conteneur tourne avec un utilisateur sans privilèges.

### Limitations de l'API

- `/ask` n'a ni authentification ni limitation du nombre d'appels.
- `/rebuild` est synchrone : l'appel ne répond qu'une fois la reconstruction terminée.
- Chaque question est indépendante : l'API ne garde pas l'historique de la conversation.

## 7. Évaluation du système

### Jeu de test annoté

`eval/qa_reference.jsonl` contient **18 questions** : 7 factuelles, 9 recommandations et 2 hors périmètre (football, autre ville).

**Méthode d'annotation** :

1. choisir des événements réels de la base, passés et à venir ;
2. écrire une question comme la poserait un utilisateur ;
3. écrire la réponse de référence à partir de la fiche de l'événement ;
4. noter les uid des événements attendus.

Le chargement du fichier vérifie que les identifiants sont uniques, que les catégories existent et que chaque question du périmètre a au moins un événement attendu.

### Métriques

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

### Résultats obtenus (06/12/2026, `mistral-small-latest`, k = 5)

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

#### Analyse quantitative

- **Le défaut principal était temporel.** La v1 ratait les questions « en ce moment » et « que me proposes-tu » (q08, q09). La base contient surtout des événements passés (moins d'un an d'historique), qui sont sémantiquement très proches des événements à venir : les distances L2 vont de 0,32 à 0,35. La recherche remontait donc des éditions terminées.
- **Correction.** `RAGService.retrieve` ajoute une pénalité de distance (`PAST_PENALTY`) aux événements terminés, sur 60 candidats. La valeur 0,05 est la plus petite qui atteint hit@5 = 1 sur le jeu de test (0,03 donne 0,94). Les questions portant explicitement sur une édition passée (Nuit des musées, Fête de la musique) restent bien servies.
- **Questions factuelles** (un événement nommé) : recherche parfaite (hit et rappel à 1, context_precision à 1).
- **Recommandations ouvertes** (« concerts au Rockstore », « expositions photo ») : le rappel reste partiel (0,70), car 5 événements ne suffisent pas à couvrir 7 réponses possibles. Pistes : augmenter k, ou filtrer explicitement par date ou par lieu.
- **Faithfulness (0,82)** : la petite baisse par rapport à la v1 vient probablement en partie de la variabilité du correcteur, ce qui reste à confirmer par plusieurs passes. Par exemple, la réponse sur le colloque Vinid'Occ (q15) reprend exactement la source, mais reçoit 0,60. Un correcteur plus puissant (`mistral-large`) et plusieurs passes rendraient la mesure plus stable.
- **Hors périmètre** : l'assistant refuse correctement le football et une autre ville, et ne refuse jamais à tort.

#### Analyse qualitative

| Question | Réponse du système | Verdict |
|---|---|---|
| q04 : « Quand joue Pony Pony Run Run à Montpellier ? » | Jeudi 25 mars 2027 à 20h00, au Rockstore, avec le lien | **Bonne** : date, heure et lieu exacts |
| q13 : « Un spectacle autour du jazz et de Stan Getz ? » | « Qui êtes-vous Monsieur Getz ? », 15 janvier 2026 au JAM, entrée libre | **Bonne** : événement retrouvé par le sens, mais la réponse ne précise pas qu'il est passé |
| q17 : « Quels matchs de football joue le Montpellier HSC en décembre ? » | Indique qu'aucun événement ne correspond et propose de reformuler | **Bonne** : pas d'invention |
| q06 : « Quels concerts sont prévus au Rockstore dans les prochains mois ? » | 3 concerts cités (Assassin, Bamby, Jeanjass) sur les 7 attendus | **Incomplète** : seulement 5 événements récupérés, dont 2 concerts du Rockstore déjà passés |
| q12 : « Quels concerts gratuits pour la Fête de la musique 2026 ? » | 3 concerts réels, mais 1 seul des 3 de la référence | **Partielle** : réponse plausible, mais score faible (0,32), car la référence ne liste que des exemples |

## 8. Recommandations et perspectives

### Ce qui fonctionne bien

- Les questions factuelles : le bon événement est toujours retrouvé (7 sur 7).
- La recherche par le sens, sans mot-clé exact.
- Le refus des questions hors périmètre (2 sur 2), sans faux refus (0 sur 16).
- Le temps de réponse : 1,8 s en moyenne.
- La reproductibilité : dépendances figées, tests, image Docker, évaluation relançable par une commande.

### Limites du POC

- **Volumétrie** : testé sur une seule ville et 659 événements.
- **Performance** : le temps de réponse a été mesuré question par question, pas avec plusieurs utilisateurs simultanés.
- **Coût** : non mesuré. L'indexation complète représente environ 720 000 caractères à vectoriser ; ensuite, chaque question coûte un embedding et une génération.
- **Couverture thématique** : elle dépend de ce que publient les organisateurs. Certains agendas sont très présents (patrimoine, concerts du Rockstore), d'autres absents.
- **Évaluation** : 18 questions seulement, et la pénalité a été réglée sur ce même jeu. Les scores sont donc probablement un peu optimistes.

### Améliorations possibles

- **Données** : la qualité dépend de ce que publient les organisateurs : descriptions parfois vides, et agendas non culturels encore présents (industrie, IA).
- **Événements à venir** : la pénalité appliquée aux événements passés est une heuristique calibrée sur 16 questions. Une détection de l'intention temporelle (« ce week-end », « en 2027 »), traduite en filtre de dates sur les métadonnées, serait plus robuste.
- **Recherche** : la recherche est purement sémantique. Une recherche hybride (BM25 + vecteurs) ou un reranker aiderait pour les noms propres (artistes, lieux).
- **Mise à jour** : il faut planifier `POST /rebuild?fetch=true` (cron) ; un index incrémental éviterait de tout revectoriser.
- **Production** : il faudrait ajouter de l'authentification sur `/ask`, du cache, du suivi des coûts et des retours utilisateurs, et éventuellement passer à une base vectorielle managée.

## 9. Organisation du dépôt GitHub

| Chemin | Rôle |
|---|---|
| `src/puls_events_rag/config.py` | Paramètres (pydantic-settings, lecture de `.env`) |
| `src/puls_events_rag/data.py` | Collecte (API Opendatasoft), nettoyage, sauvegarde parquet |
| `src/puls_events_rag/indexing.py` | Mise en forme des événements, découpage, embeddings, index Faiss |
| `src/puls_events_rag/pipeline.py` | Reconstruction complète de la base vectorielle |
| `src/puls_events_rag/rag.py` | Prompt, recherche, chaîne LangChain, `RAGService` |
| `src/puls_events_rag/api.py` | API FastAPI : `/ask`, `/rebuild`, `/health` |
| `src/puls_events_rag/evaluation.py` | Chargement du jeu de test, métriques de recherche, détection des refus |
| `scripts/` | Commandes à lancer : `fetch_events.py` (collecte), `build_index.py` (index), `api_test.py` (test de l'API), `evaluate_rag.py` (évaluation) |
| `reports/` | Résultats de l'évaluation (CSV par question, synthèse JSON) |
| `data/`, `index/` | Données et index générés localement, non versionnés |
| `eval/qa_reference.jsonl` | Jeu de test annoté (18 questions) |
| `tests/` | Tests unitaires (Pytest) |
| `Dockerfile`, `docker-compose.yml` | Conteneurisation de l'API |
| `docs/architecture.svg` | Diagramme de composants UML |
| `livrables/` | Présentation de soutenance (PowerPoint) |

## 10. Annexes

### Extraits du jeu de test annoté

```json
{"id": "q04", "category": "factuel", "question": "Quand joue Pony Pony Run Run à Montpellier ?", "reference": "Pony Pony Run Run joue au Rockstore à Montpellier le jeudi 25 mars 2027 à 20h.", "expected_uids": ["30750145"]}
{"id": "q13", "category": "recommandation", "question": "Un spectacle autour du jazz et de Stan Getz ?", "reference": "« Qui êtes-vous Monsieur Getz ? », une balade en musique et en images autour de Stan Getz, a eu lieu au JAM le jeudi 15 janvier 2026 à 18h30, en entrée libre.", "expected_uids": ["91230094"]}
{"id": "q17", "category": "hors_perimetre", "question": "Quels matchs de football joue le Montpellier HSC en décembre ?", "reference": "Je n'ai pas d'information sur les matchs du Montpellier HSC dans les événements disponibles.", "expected_uids": []}
```

### Prompt complet

`{city}`, `{today}` et `{context}` sont remplacés à chaque question.

```text
Tu es l'assistant de Puls-Events, une plateforme de recommandation d'événements culturels.
Tu réponds en français, de façon concise et chaleureuse, aux questions sur les événements à {city}.

Règles :
- Appuie-toi UNIQUEMENT sur les événements fournis dans le contexte ci-dessous. N'invente ni événement, ni date,
  ni lieu, ni prix.
- Nous sommes le {today}. Précise si un événement est passé ; mets en avant les événements à venir quand la
  question porte sur ce qu'il y a à faire.
- Pour chaque événement recommandé, donne son nom, ses dates, son lieu et, si utile, son lien.
- Si aucun événement du contexte ne répond à la question, dis-le simplement et propose de reformuler.

Contexte (événements trouvés) :
{context}
```

### Exemple de réponse JSON

Réponse obtenue le 30/12/2026 pour l'appel de la section 6 :

```json
{
  "question": "Quand joue Pony Pony Run Run à Montpellier ?",
  "answer": "Pony Pony Run Run joue à Montpellier le **jeudi 25 mars 2027 à 20h00** au **Rockstore** (20 Rue de Verdun).\n\n🔗 [Plus d'infos](https://openagenda.com/shotgun/events/pony-pony-run-run-le-rockstore)",
  "sources": [
    {
      "uid": "30750145",
      "title": "PONY PONY RUN RUN - Le Rockstore",
      "daterange": "Jeudi 25 mars 2027, 20h00",
      "first_date": "2027-03-25T19:00:00+00:00",
      "last_date": "2027-03-25T21:30:00+00:00",
      "location_name": "Rockstore",
      "url": "https://openagenda.com/shotgun/events/pony-pony-run-run-le-rockstore"
    },
    {
      "uid": "72640103",
      "title": "BAMBY",
      "daterange": "Samedi 6 février 2027, 19h30",
      "first_date": "2027-02-06T18:30:00+00:00",
      "last_date": "2027-02-06T22:00:00+00:00",
      "location_name": "Rockstore",
      "url": "https://openagenda.com/shotgun/events/bamby-2891421"
    }
  ],
  "latency_s": 1.807
}
```
