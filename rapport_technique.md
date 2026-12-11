# Rapport technique — Assistant intelligent de recommandation d'événements culturels

**Projet** : Puls-Events, preuve de concept (POC) d'un chatbot RAG
**Date** : 10 décembre 2026
**Dépôt** : voir [README.md](README.md) pour l'installation et les commandes

---

## 1. Objectifs du projet

**Contexte** — Puls-Events veut proposer à ses utilisateurs un assistant
conversationnel capable de recommander des événements culturels (concerts,
expositions, ateliers, visites…) à partir de données publiques. La mission :
concevoir, développer et évaluer un POC de cet assistant.

**Problématique** — un LLM seul ne connaît pas l'agenda culturel local et
invente facilement des événements. Un moteur de recherche par mots-clés, lui,
ne comprend pas une question formulée librement (« une sortie pour observer
les étoiles ? »). Le **RAG** (*Retrieval-Augmented Generation*) combine les
deux :

1. **Retrieval** : la question est comparée sémantiquement aux événements
   indexés dans une base vectorielle ;
2. **Augmented** : les événements trouvés sont placés dans le prompt ;
3. **Generation** : le LLM rédige la réponse **uniquement** à partir de ces
   événements, avec titre, dates, lieu et lien.

La recherche apporte les **faits** (à jour, vérifiables), le LLM apporte la
**compréhension** et la **formulation**.

**Objectif du POC** — démontrer :

- la **faisabilité technique** : chaîne complète de l'API Open Agenda jusqu'à
  une API REST, avec des composants interchangeables ;
- la **valeur métier** : des réponses justes, sourcées, sans invention ;
- la **performance mesurée** : évaluation automatisée avec Ragas sur un jeu de
  test annoté.

**Périmètre**

| | |
|---|---|
| Zone | département de l'Essonne (91) |
| Période | du 1er juin 2026 au 30 juin 2027 |
| Données | jeu public OpenDataSoft `evenements-publics-openagenda` |
| Volume | 2 006 événements, 2 857 chunks (export du 10 décembre 2026) |
| Langue | français |

---

## 2. Architecture du système

### 2.1 Schéma global (diagramme de composants)

```mermaid
flowchart LR
    subgraph Indexation["Indexation (puls index ou POST /rebuild)"]
        API[(API Open Agenda<br/>OpenDataSoft)] -->|JSON paginé| SRC[AgendaEventSource]
        FILE[(data/events.json)] -.->|mode hors ligne| SRC
        SRC -->|AgendaEvent| CHK[Chunker<br/>nettoyage HTML + découpage]
        CHK -->|Chunk| EMB1[Embedder<br/>bge-m3 / mistral-embed]
        EMB1 -->|vecteurs| VS[(VectorStore<br/>FAISS / pgvector)]
    end

    subgraph Question["Question (puls ask ou POST /ask)"]
        U([Utilisateur]) -->|question| WEB[API FastAPI]
        WEB --> CB[ChatbotService]
        CB --> SS[SearchService]
        SS --> EMB2[Embedder]
        SS -->|top 5 chunks| VS
        CB -->|prompt| LLM[LLM LangChain<br/>qwen2.5:7b / Mistral / Thaura]
        LLM -->|texte| CB
        CB -->|réponse + sources JSON| WEB
    end
```

Les deux flux partagent **le même embedder** : la question et les chunks
doivent être vectorisés par le même modèle pour être comparables.

### 2.2 Architecture en couches

Le code est organisé en couches empilées : chaque couche n'appelle que celle
du dessous, à travers son interface. Le **modèle** est transverse : ses objets
de données circulent entre toutes les couches.

```mermaid
flowchart TB
    CONFIG["<b>config.py</b> : lit le .env, choisit les implémentations et les assemble"]

    subgraph ENTREE["ENTRÉE : main.py, api.py, web/"]
        CLI["<b>Ligne de commande</b><br/>export · index · search · ask · serve"]
        WEB["<b>API REST</b> : ChatbotRoute · IndexRoute · MetadataRoute<br/>/ask · /rebuild · /metadata · /health"]
    end

    subgraph SERVICE["SERVICE : service/"]
        S1["IndexingService"]
        S2["SearchService"]
        S3["ChatbotService"]
        S4["MetadataService"]
    end

    subgraph TECH["COUCHES TECHNIQUES : une interface, plusieurs implémentations"]
        T1["<b>Extraction</b><br/>AgendaEventSource<br/><i>API · fichier</i>"]
        T2["<b>Découpage</b><br/>Chunker<br/><i>récursif + HtmlCleaner</i>"]
        T3["<b>Vectorisation</b><br/>Embedder<br/><i>Ollama · Mistral</i>"]
        T4["<b>Stockage</b><br/>VectorStore<br/><i>FAISS · PostgreSQL</i>"]
    end

    subgraph EXT["SYSTÈMES EXTERNES"]
        X1[("API Open Agenda")]
        X2[("Ollama · Mistral · Thaura")]
        X3[("FAISS · PostgreSQL")]
    end

    subgraph MODEL["MODÈLE : model/ (transverse)"]
        M1["AgendaEvent"]
        M2["Chunk"]
        M3["SearchResult"]
        M4["ChatbotAnswer"]
        M5["SystemMetadata"]
    end

    %% Liens invisibles (~~~) : ils imposent seulement l'empilement des couches.
    CONFIG ~~~ CLI & WEB
    CLI & WEB ~~~ S1 & S2 & S3 & S4
    S1 & S2 & S3 & S4 ~~~ T1 & T2 & T3 & T4
    T2 ~~~ X2
    T1 --> X1
    T3 --> X2
    T4 --> X3
    CONFIG ~~~ M1 ~~~ M2 ~~~ M3 ~~~ M4 ~~~ M5

    classDef entree fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef service fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef tech fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef ext fill:#f3f4f6,stroke:#6b7280,color:#111827
    classDef model fill:#f3e8ff,stroke:#9333ea,color:#581c87
    classDef config fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class CLI,WEB entree
    class S1,S2,S3,S4 service
    class T1,T2,T3,T4 tech
    class X1,X2,X3 ext
    class M1,M2,M3,M4,M5 model
    class CONFIG config
    style ENTREE fill:#eff6ff,stroke:#2563eb
    style SERVICE fill:#f0fdf4,stroke:#16a34a
    style TECH fill:#fffbeb,stroke:#d97706
    style EXT fill:#f9fafb,stroke:#6b7280,stroke-dasharray:4
    style MODEL fill:#faf5ff,stroke:#9333ea,stroke-width:2px
```

| Règle | Conséquence |
|---|---|
| Une couche n'appelle que la couche du dessous | les routes ne contiennent aucune logique métier ; les services ne connaissent ni FAISS ni Ollama |
| Chaque couche technique = une interface + ses implémentations | changer de base, d'embedder ou de source sans toucher aux services |
| Le modèle est transverse | `AgendaEvent`, `Chunk`, `SearchResult`… sont immuables et partagés, sans dépendre d'aucune autre couche |
| `config.py` est le seul à connaître les implémentations | tout se règle dans le `.env` ; les tests assemblent les mêmes services avec des faux |

### 2.3 Diagramme de classes (UML)

Chaque couche technique est une **interface** (classe abstraite `abc.ABC`) avec
une ou plusieurs implémentations. Les services ne connaissent que les
interfaces ; `config.py` est le seul module qui choisit et assemble les
implémentations, d'après le fichier `.env`.

```mermaid
classDiagram
    direction LR

    class AgendaEventSource {
        <<interface>>
        +fetch_events() Iterator~AgendaEvent~
    }
    class ApiAgendaEventSource
    class FileAgendaEventSource
    AgendaEventSource <|.. ApiAgendaEventSource
    AgendaEventSource <|.. FileAgendaEventSource

    class Chunker {
        <<interface>>
        +chunk(event) list~Chunk~
    }
    class RecursiveTextChunker
    class HtmlCleaner
    Chunker <|.. RecursiveTextChunker
    RecursiveTextChunker --> HtmlCleaner

    class Embedder {
        <<interface>>
        +embed_documents(texts) list~vector~
        +embed_query(text) vector
        +dimension() int
    }
    class OllamaEmbedder
    class MistralEmbedder
    Embedder <|.. OllamaEmbedder
    Embedder <|.. MistralEmbedder

    class VectorStore {
        <<interface>>
        +add(chunks, vectors)
        +search(vector, k) list~SearchResult~
        +clear()
        +count() int
    }
    class FaissVectorStore
    class PostgresVectorStore
    VectorStore <|.. FaissVectorStore
    VectorStore <|.. PostgresVectorStore

    class IndexingService {
        +index_all() IndexingReport
    }
    class SearchService {
        +search(question, k) list~SearchResult~
    }
    class ChatbotService {
        +ask(question) ChatbotAnswer
    }
    class MetadataService {
        +get_metadata() SystemMetadata
    }
    class BaseChatModel {
        <<LangChain>>
        +invoke(prompt) AIMessage
    }

    IndexingService --> AgendaEventSource
    IndexingService --> Chunker
    IndexingService --> Embedder
    IndexingService --> VectorStore
    SearchService --> Embedder
    SearchService --> VectorStore
    ChatbotService --> SearchService
    ChatbotService --> BaseChatModel
    MetadataService --> VectorStore

    class ChatbotRoute {
        +ask(AskRequest) ChatbotAnswer
    }
    class IndexRoute {
        +rebuild() IndexingReport
    }
    class MetadataRoute {
        +metadata() SystemMetadata
    }
    ChatbotRoute --> ChatbotService
    IndexRoute --> IndexingService
    MetadataRoute --> MetadataService
```

### 2.4 Rôle de chaque composant

| Couche | Composant | Rôle |
|---|---|---|
| Modèle | `AgendaEvent`, `Chunk`, `SearchResult`, `ChatbotAnswer`, `SystemMetadata` | objets de données immuables échangés entre couches |
| Extraction | `ApiAgendaEventSource` | interroge l'API OpenDataSoft (filtre ODSQL, pagination), renvoie les événements un par un (streaming) |
| | `FileAgendaEventSource` | relit un export JSON local : travail hors ligne, résultats reproductibles |
| Découpage | `HtmlCleaner` | retire les balises HTML des descriptions, normalise les espaces |
| | `RecursiveTextChunker` | construit l'en-tête (titre, dates, lieu, statut, public, prix) et découpe la description en chunks de 800 caractères |
| Vectorisation | `OllamaEmbedder` | modèle `bge-m3` en local (défaut) |
| | `MistralEmbedder` | modèle `mistral-embed` via l'API Mistral |
| Stockage | `FaissVectorStore` | index FAISS en mémoire, sauvegardé dans `data/faiss/` (défaut) |
| | `PostgresVectorStore` | table PostgreSQL avec l'extension pgvector |
| Service | `IndexingService` | orchestre extraction → découpage → vectorisation → stockage, par lots de 64 |
| | `SearchService` | vectorise la question et renvoie les 5 chunks les plus proches |
| | `ChatbotService` | construit le prompt, appelle le LLM, renvoie réponse + sources |
| | `MetadataService` | décrit la configuration et le contenu de la base |
| Web | `ChatbotRoute`, `IndexRoute`, `MetadataRoute`, `api.py` | une route par service, assemblées par `api.py` (FastAPI) |
| Configuration | `config.py` | lit le `.env` et assemble les objets |
| Ligne de commande | `main.py` | commandes `export`, `index`, `search`, `ask`, `serve` |

### 2.5 Intégration LLM avec LangChain

LangChain est utilisé là où il apporte une abstraction utile :

| Besoin | Composant LangChain |
|---|---|
| Modèles de chat interchangeables | `BaseChatModel` : `ChatOllama`, `ChatMistralAI`, `ChatOpenAI` (Thaura, API compatible OpenAI) |
| Embeddings | `OllamaEmbeddings`, `MistralAIEmbeddings` (batching, retries) |
| Découpage | `RecursiveCharacterTextSplitter` |
| Évaluation | wrappers LangChain du juge et de l'embedder de Ragas |

La chaîne RAG elle-même (recherche → prompt → `invoke` du LLM) est écrite en
quelques lignes dans `ChatbotService`, et la base vectorielle passe par notre
interface `VectorStore`, plutôt que par le `FAISS` de LangChain. Ce choix
garde chaque étape **lisible et testable séparément** (faux LLM, fausse base),
et rend **FAISS et PostgreSQL interchangeables** derrière une même interface,
vérifiée par des tests de contrat communs.

### 2.6 Exposition via API

API REST **FastAPI** : `POST /ask`, `POST /rebuild`, `GET /metadata`,
`GET /health`, documentation Swagger générée sur `/docs` (détails en §6).

L'API est **conteneurisée** avec Docker (`docker compose up --build app`) :

| Élément | Choix |
|---|---|
| Image | `python:3.12-slim`, dépendances installées avec `uv sync --frozen --no-dev` (versions exactes de `uv.lock`, sans les outils de test) ; 907 Mo |
| Cache de construction | dépendances copiées et installées avant le code : modifier le code ne réinstalle pas les dépendances |
| Démarrage | `scripts/docker_entrypoint.sh` : export si absent, `puls index --if-empty` (index construit seulement si la base est vide), puis `puls serve` |
| Données | volume `puls-data` : export et index FAISS conservés entre deux lancements |
| Modèles | Ollama reste sur la machine hôte (réseau `host`) : pas de modèles de plusieurs Go dans l'image |
| Secrets | `.env` lu au lancement (`env_file`), exclu de l'image (`.dockerignore`) |
| Sécurité | processus lancé par un utilisateur sans droits d'administration |
| Supervision | `healthcheck` Docker sur `/health` |

Vérification (11 décembre 2026) : premier démarrage en ~2 minutes (export
puis indexation de 2 857 chunks en 56 s), `scripts/api_test.py --rebuild` tout
vert contre le conteneur ; au redémarrage, l'index est réutilisé
(« Index déjà présent (2857 chunks) : rien à faire »).

### 2.7 Technologies utilisées

| Domaine | Technologie |
|---|---|
| Langage, dépendances | Python 3.12, `uv` |
| Source de données | API OpenDataSoft Explore v2.1 (`requests`) |
| Orchestration LLM | LangChain (`langchain-core`, `-ollama`, `-mistralai`, `-openai`, `-text-splitters`) |
| Embeddings | Ollama `bge-m3` (local), Mistral `mistral-embed` (API) |
| LLM | Ollama `qwen2.5:7b` (local), Mistral, Thaura |
| Base vectorielle | FAISS (`faiss-cpu`), PostgreSQL 17 + pgvector (Docker) |
| API | FastAPI, Pydantic, Uvicorn |
| Conteneurisation | Docker, Docker Compose |
| Tests, évaluation | pytest, Ragas |

---

## 3. Préparation et vectorisation des données

### 3.1 Source de données

- **Endpoint** : `https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda/records`
- **Filtre** (paramètre `where`, langage ODSQL) : événements de l'Essonne qui
  **chevauchent** la période, et pas seulement ceux qui y commencent :

  ```
  location_department="Essonne"
  AND lastdate_end >= date'2026-06-01'
  AND firstdate_begin <= date'2027-06-30'
  ```

- **Pagination** : 100 enregistrements par page (maximum de l'API), avec un
  **tri stable** (`order_by`) pour éviter doublons et oublis entre pages.
  L'API limite `offset + limit` à 10 000 : au-delà, une erreur explicite est
  levée plutôt que de tronquer les données en silence.
- **Streaming** : les pages sont lues une par une par un générateur ; la
  mémoire reste limitée à une page, quel que soit le volume.
- **Export** : `uv run puls export` sauvegarde les enregistrements bruts dans
  `data/events.json`, relus ensuite avec `EVENTS_SOURCE=file`.
- **Modèle** : chaque enregistrement devient un `AgendaEvent` immuable qui
  reprend les 56 champs du schéma de l'API, avec conversion des types (dates,
  listes, coordonnées).

### 3.2 Nettoyage

| Anomalie | Traitement |
|---|---|
| Descriptions longues en HTML (`<p>`, `<br>`, `<a>`…) | `HtmlCleaner` (parseur de la bibliothèque standard) : balises retirées, sauts de ligne conservés pour les blocs |
| Espaces multiples, lignes vides | normalisation des espaces et suppression des lignes vides |
| Description courte = début tronqué (« … ») de la longue | la courte n'est pas répétée si la longue la contient |
| Champs absents ou vides | ignorés dans l'en-tête (pas de « Public : None ») |
| Adresse qui répète la ville ou le code postal | lieu reconstruit sans répétition |
| Événements annulés | statut « Annulé » dans l'en-tête : le LLM ne les recommande pas |

### 3.3 Chunking

- **Découpeur** : `RecursiveCharacterTextSplitter` de LangChain, qui coupe de
  préférence aux paragraphes, puis aux lignes, puis aux phrases.
- **Taille** : **800 caractères, overlap de 100**. Assez court pour une
  recherche précise ; bien sous la limite de `bge-m3`, qui **tronque sans
  erreur** au-delà de 2 048 tokens. L'overlap évite de couper une information
  entre deux chunks.
- **En-tête répété** dans chaque chunk : un chunk retrouvé seul garde le
  contexte de son événement.

Exemple de chunk :

```
Titre : Atelier pour adultes : papiers à la colle
Dates : 2 juillet et 22 août
Lieu : Musée Robert Dubois-Corneau, 16 rue du Réveillon 91800 Brunoy
Statut : Programmé
Public : à partir de 18 ans
Conditions : 5 € par personne
Mots-clés : atelier, papier, couleur

Une manière traditionnelle de décorer un papier : la technique à la colle.
```

Résultat : 2 006 événements → 2 857 chunks (la plupart des événements tiennent
en un seul chunk).

### 3.4 Embedding

| | Défaut : Ollama `bge-m3` | Alternative : Mistral `mistral-embed` |
|---|---|---|
| Exécution | locale, gratuite | API payante (clé `MISTRAL_API_KEY`) |
| Dimension | 1 024 | 1 024 |
| Langues | multilingue (bon en français) | multilingue |
| Statut | utilisé pour toutes les mesures | implémenté et testé (tests unitaires) ; essai réel bloqué : `402 Payment Required` (compte sans crédit) |

- **Choix** : `bge-m3`, local et gratuit, sans dépendance à un compte payant.
  Comparé à `nomic-embed-text` (§7), il retrouve tous les événements attendus
  (`retrieval_recall` 1,00 contre 0,90). Passer à Mistral se fait par
  `EMBEDDER=mistral` dans le `.env`, puis une réindexation.
- **Batching** : les chunks sont vectorisés par lots de **64** : un appel par
  lot au lieu d'un par chunk.
- **Format** : liste de `float` ; vecteurs **normalisés** pour que le produit
  scalaire soit égal à la similarité cosinus (score entre -1 et 1, 1 =
  identique).
- **Cohérence** : la question est vectorisée avec le même modèle que les
  chunks ; changer d'embedder impose de réindexer.

---

## 4. Choix du modèle NLP

**Modèle sélectionné** : `qwen2.5:7b` via Ollama, `temperature=0`.

**Pourquoi ce modèle ?**

| Critère | Évaluation |
|---|---|
| Coût | gratuit, exécuté en local : aucun coût par requête, aucune donnée envoyée à l'extérieur |
| Qualité | bon suivi des consignes, répond en français, refuse d'inventer (mesuré avec Ragas) |
| Compatibilité LangChain | `ChatOllama` implémente `BaseChatModel`, comme `ChatMistralAI` et `ChatOpenAI` : changer de modèle = changer `LLM` dans le `.env` |
| Taille | 7 milliards de paramètres : tourne sur un poste de développement |

Un modèle plus petit, **LFM 2.5 1.2B**, a été comparé (§7) : il invente un
événement hors période et suit mal le prompt (`answer_relevancy` 0,63 contre
0,80). La taille du modèle compte pour la génération.

**Prompting** — prompt strict, en français :

```
Tu es l'assistant de Puls-Events. Tu recommandes des événements culturels en Essonne.

Consignes :
1. Réponds UNIQUEMENT à partir des ÉVÉNEMENTS ci-dessous. N'invente aucun événement ni aucune information.
2. Ignore les événements qui ne correspondent pas à la question.
3. Si aucun événement ne correspond, dis poliment que tu n'as rien trouvé.
4. Pour chaque événement proposé, indique son titre, ses dates, son lieu et son lien.
5. Réponds en français, de façon courte et claire.

ÉVÉNEMENTS :
{context}

QUESTION :
{question}
```

`{context}` contient les 5 chunks numérotés, chacun suivi du lien de
l'événement. Si la base ne renvoie aucun chunk, le LLM n'est pas appelé : une
réponse fixe est renvoyée.

**Limites du modèle**

- il ne connaît pas la date du jour : « ce week-end » n'est pas interprété ;
- il cite parfois une partie seulement des événements pertinents (3 groupes
  sur 4 pour le concert du Val Fleury) ;
- il répond parfois sous forme de liste plutôt que par une phrase ;
- en local, une réponse prend plusieurs secondes (selon le matériel).

---

## 5. Construction de la base vectorielle

**FAISS utilisé** : `IndexFlatIP` (produit scalaire, recherche **exacte**). Avec
des vecteurs normalisés, c'est une recherche par similarité cosinus. À 2 857
vecteurs, la recherche exacte prend ~0,6 ms : un index approximatif n'apporte
rien à ce volume.

**Reconstruction de l'index** : `./scripts/build_index.sh` télécharge les
événements s'ils sont absents (`--refresh` pour les retélécharger), puis vide
et reconstruit la base. Depuis l'API, `POST /rebuild` reconstruit la base à
partir de la source configurée (`EVENTS_SOURCE` : fichier ou API).

**Stratégie de persistance**

| | FAISS (défaut) | PostgreSQL + pgvector |
|---|---|---|
| Format | `data/faiss/index.faiss` (vecteurs, format natif FAISS) + `data/faiss/chunks.json` (textes et métadonnées, dans le même ordre) | table `event_chunks`, colonne `embedding vector(1024)`, métadonnées en `jsonb` |
| Nommage | noms de fichiers fixes, dossier réglable (`FAISS_DIRECTORY`) | table fixe `event_chunks` ; base `puls_events` (tests : `puls_events_test`) |
| Écriture | fichiers réécrits après chaque ajout | transaction : tout ou rien |
| Recherche | ~0,6 ms | ~31 ms (serveur séparé, connexion à chaque requête) |

Les deux implémentations passent les **mêmes tests de contrat** et renvoient
les 5 mêmes chunks, dans le même ordre, sur les questions mesurées. Un ajout
est **atomique** : en cas d'erreur (doublon, mauvaise dimension), rien n'est
ajouté.

**Métadonnées associées à chaque chunk**

| Champ | Usage |
|---|---|
| `id` (`<uid>-<index>`) | identifiant unique du chunk |
| `event_uid` | regrouper les chunks d'un même événement (sources sans doublon) |
| `title`, `city`, `daterange`, `url` | affichage des sources dans la réponse |
| `firstdate_begin`, `lastdate_end` | dates ISO 8601, pour un futur filtrage par date |
| `chunk_index` | position du chunk dans l'événement |

---

## 6. API et endpoints exposés

**Framework** : FastAPI (validation par Pydantic, documentation OpenAPI
générée automatiquement sur `/docs`).

**Endpoints**

| Méthode | Chemin | Rôle |
|---|---|---|
| `POST` | `/ask` | question de l'utilisateur → réponse et sources |
| `POST` | `/rebuild` | vide la base et réindexe tous les événements (~1 minute) |
| `GET` | `/metadata` | configuration du RAG et nombre de chunks indexés |
| `GET` | `/health` | le serveur répond |

Les services de l'API partagent la **même** base vectorielle : après un
`/rebuild`, `/ask` interroge directement les nouveaux chunks. Deux `/rebuild`
simultanés sont refusés (`409`) : la seconde indexation viderait la base
pendant que la première la remplit.

**Format des requêtes / réponses**

```
POST /ask      {"question": "Un concert de jazz à Bièvres ?"}
  → 200        {"answer": "...", "sources": [{"event_uid", "title", "city", "daterange", "url", "score"}]}

POST /rebuild
  → 200        {"events": 2006, "chunks": 2857}
  → 409        {"detail": "une indexation est déjà en cours"}

GET /metadata
  → 200        {"department": "Essonne", "period_start": "2026-06-01", "period_end": "2027-06-30",
                "events_source": "file", "vector_store": "faiss", "embedder": "ollama/bge-m3",
                "llm": "ollama/qwen2.5:7b", "top_k": 5, "chunks": 2857}
```

**Exemples d'appel**

```bash
curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Un concert de jazz à Bièvres ?"}'
```

```python
import requests

response = requests.post("http://127.0.0.1:8000/ask", json={"question": "Un concert de jazz ?"}, timeout=120)
for source in response.json()["sources"]:
    print(source["title"], source["daterange"], source["url"])
```

**Tests effectués et documentés**

| Type | Nombre | Contenu |
|---|---|---|
| Unitaires | 196 | chaque couche isolée avec des faux (source, embedder, base, LLM) ; routes testées par de vraies requêtes HTTP (`TestClient`) |
| Intégration (`-m integration`) | 17 | vraie API Open Agenda, vrai Ollama, vraie base PostgreSQL, vrais LLM |
| Contrat | 12 × 2 | les mêmes tests sur FAISS et PostgreSQL |
| Évaluation (`-m evaluation`) | 1 | Ragas sur le jeu de test annoté (§7) |
| Fonctionnel (`scripts/api_test.py`) | 4 vérifications (5 avec `--rebuild`) | vraies requêtes HTTP sur l'API lancée : `/health`, `/metadata` (base non vide), `/ask` (réponse et sources), `/ask` vide → `422` |

Vérification manuelle sur l'application réelle (10 décembre 2026) :
`/rebuild` → `{"events": 2006, "chunks": 2857}` ; un second `/rebuild` lancé
pendant le premier → `409` ; `/ask` « Un concert de jazz à Bièvres ? » → le
concert du Centre Ratel, avec son lien.

Sortie de `scripts/api_test.py` sur l'API réelle (11 décembre 2026) :

```
✅ GET  /health
✅ GET  /metadata  2857 chunks, ollama/bge-m3, ollama/qwen2.5:7b, faiss
✅ POST /ask  « Un concert de jazz à Bièvres ? » → 3 sources, 1re : Concert de jazz
✅ POST /ask (question vide → 422)

Tout est OK.
```

**Gestion des erreurs / limitations**

| Cas | Comportement |
|---|---|
| Corps invalide, question absente, vide ou faite d'espaces | `422`, le chatbot n'est pas appelé |
| Aucun chunk trouvé (base vide) | `200` avec une réponse fixe, sans appel au LLM |
| `/rebuild` pendant une indexation | `409` |
| LLM ou source indisponible | `500`, erreur détaillée dans les logs |
| Clé API manquante | erreur claire au démarrage |
| Limite | `/rebuild` non authentifié ; pas d'historique de conversation |

---

## 7. Évaluation du système

### 7.1 Jeu de test annoté

- **12 questions** (`tests/evaluation/dataset.json`), couvrant toute la période
  (juin 2026 → mai 2027) et des thèmes variés : concert, visite de château,
  fouilles archéologiques, astronomie, exposition, atelier, ciné-concert.
- **2 questions pièges** : une hors sujet (« Quelle est la capitale du
  Japon ? ») et une hors période (Dumbo au cinéma, février 2026).
- **Méthode d'annotation** : pour chaque question, les événements attendus
  ont été repérés dans `data/events.json` (identifiants `event_uid`), puis la
  réponse de référence a été rédigée à la main à partir de leurs champs
  (titre, dates, lieu, prix).

Extrait :

```json
{
  "id": "jazz-bievres",
  "question": "Un concert de jazz à Bièvres ?",
  "reference_answer": "Un concert de jazz par le trio italien The Cellar Project (…), le vendredi 5 juin 2026 à 20h00 au Centre Ratel, allée des Castors à Bièvres. Réservation conseillée.",
  "expected_event_uids": ["7169607"]
}
```

### 7.2 Métriques d'évaluation

Évaluation automatisée avec **Ragas** : un LLM « juge » (Thaura, indépendant
du chatbot) note chaque réponse entre 0 et 1.

| Métrique | Question posée | Partie évaluée |
|---|---|---|
| `faithfulness` | la réponse n'affirme-t-elle que ce qui est dans les chunks ? (absence d'hallucination) | génération |
| `answer_relevancy` | la réponse traite-t-elle la question ? (similarité sémantique de questions régénérées) | génération |
| `context_precision` | les chunks utiles sont-ils en tête ? | recherche |
| `context_recall` | les chunks contiennent-ils l'information de la réponse de référence ? (taux de couverture) | recherche |
| `retrieval_recall` (maison, sans LLM) | part des événements attendus retrouvés | recherche |

Chaque essai est conservé dans `data/evaluation/` (détail par question et une
ligne d'historique avec les paramètres : modèles, base, `top_k`, taille des
chunks, empreinte du prompt).

### 7.3 Résultats — analyse quantitative

Configuration retenue : `qwen2.5:7b`, `bge-m3`, FAISS, `top_k` = 5, juge
Thaura (essai du 10 décembre 2026, 12h28) :

| Métrique | Moyenne |
|---|---|
| faithfulness | 0,77 |
| answer_relevancy | 0,80 |
| context_precision | 0,91 |
| context_recall | 0,88 |
| **retrieval_recall** | **1,00** |

Comparaisons, une seule variable changée à chaque fois :

| Essai | faithfulness | answer_relevancy | context_precision | context_recall | retrieval_recall | Conclusion |
|---|---|---|---|---|---|---|
| **Référence** (FAISS) | 0,77 | 0,80 | 0,91 | 0,88 | 1,00 | — |
| PostgreSQL au lieu de FAISS | 0,86 | 0,81 | 0,92 | 0,86 | 1,00 | chunks et réponses **identiques** : écarts dus au juge |
| LFM 2.5 1.2B au lieu de Qwen 7B | 0,86 | 0,63 | 0,89 | 0,87 | 1,00 | modèle trop petit : invente, suit mal le prompt |
| nomic-embed-text au lieu de bge-m3 | 0,79 | 0,74 | 0,81 | 0,92 | 0,90 | rate un événement : `bge-m3` est meilleur en français |
| `top_k` = 10 au lieu de 5 | 0,76 | 0,66 | 0,85 | 0,97 | 1,00 | plus de bruit, réponses moins ciblées : 5 suffit |

**Lecture** : la recherche est le point fort (tous les événements attendus
retrouvés). Le juge LLM n'est pas déterministe : la même réponse peut être
notée différemment d'un essai à l'autre (jusqu'à ~0,1 sur une moyenne). Seule
`retrieval_recall` est déterministe ; les autres métriques se comparent en
tendance, avec le même juge.

### 7.4 Résultats — analyse qualitative

**Bonne réponse** — « Quand a lieu le concert de Ladaniva à Massy ? »
(`answer_relevancy` 0,98) :

> Le concert de Ladaniva à Massy a lieu le jeudi 10 décembre à 20h30 au Paul B,
> 6 Allée de Québec, 91300 Massy. […] [Lien](https://openagenda.com/shotgun/events/ladaniva-melina-1ere-partie)

**Refus correct** — « Où voir Dumbo au cinéma avec des enfants ? »
(événement hors période, `faithfulness` 1,00) : le chatbot répond qu'aucun
événement ne correspond, sans inventer de séance.

**Réponse incomplète** — « Le concert Rock, Folk, Pop au château du Val
Fleury… c'est quand ? » (`context_recall` 0,6) : la réponse cite 3 groupes sur
4, alors que les 4 événements sont dans les chunks.

**Forme pénalisée** — « Un ciné-concert pour les tout-petits ? »
(`answer_relevancy` 0,54) : réponse juste, mais sous forme de liste
« Voici les événements… » au lieu d'une phrase directe.

---

## 8. Recommandations et perspectives

**Ce qui fonctionne bien**

- recherche sémantique fiable en français : 100 % des événements attendus
  retrouvés ;
- pas d'hallucination sur les questions pièges : le chatbot dit qu'il n'a
  rien trouvé ;
- réponses sourcées (titre, dates, lieu, lien) et format JSON exploitable ;
- architecture modulaire : base, embedder et LLM se changent dans le `.env`,
  et chaque changement se mesure avec Ragas.

**Limites du POC**

| Axe | Limite |
|---|---|
| Volumétrie | 2 857 chunks : recherche exacte suffisante ; l'API OpenDataSoft limite une requête à 10 000 résultats |
| Performance | réponse en plusieurs secondes avec un LLM local ; indexation complète ~1 minute |
| Coût | nul en local ; Mistral non testé en réel (compte sans crédit) |
| Couverture thématique | dépend de la qualité des descriptions Open Agenda ; critères (ville, date, âge) traités seulement par la recherche sémantique |
| Fonctionnel | pas de date du jour, pas d'historique de conversation, `/rebuild` non authentifié |
| Évaluation | 12 questions ; juge LLM non déterministe |

**Améliorations possibles**

- **Ajout** de filtres extraits de la question (ville, période, âge) appliqués
  avant la recherche, grâce aux métadonnées déjà stockées ;
- **Ajout** de la date du jour dans le prompt pour écarter les événements
  passés ;
- **Amélioration** du prompt pour des réponses complètes et rédigées en
  phrases, mesurée avec Ragas ;
- **Amélioration** de l'évaluation : jeu de test plus large, juge avec
  `temperature=0` ;
- **Indexation incrémentale** (seulement les événements modifiés) au lieu
  d'une réindexation complète.

**Passage en production via**

- l'image **Docker** existante, déployée sur un serveur, avec PostgreSQL +
  pgvector comme base partagée (pool de connexions, index HNSW si le volume
  grandit) et Ollama ou une API de LLM accessible depuis ce serveur ;
- une **réindexation planifiée** (quotidienne) via `/rebuild`, protégé par une
  clé d'API ;
- un **pipeline CI** qui lance les tests unitaires à chaque modification ;
- un suivi des temps de réponse et des questions sans résultat (logs).

---

## 9. Organisation du dépôt GitHub

```
4-puls-events/
├── README.md               installation, commandes, architecture, résultats
├── rapport_technique.md    ce rapport
├── presentation.md         notes de soutenance (mesures, questions probables)
├── pyproject.toml, uv.lock dépendances (uv)
├── Dockerfile              image de l'API
├── docker-compose.yml      services app (API) et postgres (PostgreSQL + pgvector)
├── .env.example            variables de configuration
├── scripts/
│   ├── build_index.sh      construction de l'index (export si besoin, puis indexation)
│   ├── api_test.py         test fonctionnel de l'API lancée
│   └── docker_entrypoint.sh démarrage du conteneur (export, index si vide, API)
├── data/
│   ├── events.json         export brut de l'API (travail hors ligne)
│   ├── faiss/              index FAISS persistant
│   └── evaluation/         résultats Ragas de chaque essai + historique
├── puls_events/
│   ├── main.py             ligne de commande (export, index, search, ask, serve)
│   ├── config.py           lecture du .env, assemblage des objets
│   ├── api.py              application FastAPI
│   ├── model/              objets de données
│   ├── extraction/         sources d'événements (API, fichier)
│   ├── chunking/           nettoyage HTML et découpage
│   ├── embedding/          modèles d'embedding (Ollama, Mistral)
│   ├── storage/            bases vectorielles (FAISS, PostgreSQL)
│   ├── service/            indexation, recherche, chatbot, métadonnées
│   └── web/                routes HTTP
└── tests/                  même arborescence que puls_events/
    ├── fakes.py            faux composants partagés par les tests
    ├── fixtures/           vraies pages de l'API, anonymisées
    └── evaluation/         jeu de test annoté et évaluation Ragas
```

| Répertoire | Contenu |
|---|---|
| `puls_events/` | code de l'application, une couche par dossier |
| `scripts/` | scripts de construction de l'index et de test de l'API |
| `tests/` | tests unitaires, d'intégration (`-m integration`) et d'évaluation (`-m evaluation`) |
| `data/` | données exportées, index FAISS, résultats d'évaluation |

---

## 10. Annexes

### 10.1 Extraits du jeu de test annoté

| Question | Événement attendu | Type |
|---|---|---|
| Un concert de jazz à Bièvres ? | Concert de jazz, Centre Ratel, 5 juin 2026 | recherche simple |
| Une soirée pour observer les étoiles ? | Nuit des étoiles, Méréville, 8 août 2026 | reformulation (sans mot commun exact) |
| Un atelier pour comprendre comment fonctionne un appareil photo ? | Anatomie d'un appareil photo, Palaiseau, 9-10 octobre 2026 | sémantique |
| Un concert en hommage à Bob Marley ? | Groundation – A Tribute to Bob Marley, Ris-Orangis, 23 mai 2027 | futur lointain |
| Quelle est la capitale du Japon ? | aucun | hors sujet |
| Où voir Dumbo au cinéma avec des enfants ? | aucun | hors période |

### 10.2 Prompt utilisé

Voir §4 (constante `PROMPT_TEMPLATE` de `puls_events/service/chatbot_service.py`).

### 10.3 Exemple de réponse JSON (`POST /ask`)

```json
{
  "answer": "Concert de jazz\nDates : Vendredi 5 juin, 20h00\nLieu : Centre Ratel, Allée des Castors 91570 Bièvres\nLien : https://openagenda.com/bievres/events/concert-de-jazz-6252217",
  "sources": [
    {
      "event_uid": "7169607",
      "title": "Concert de jazz",
      "city": "Bièvres",
      "daterange": "Vendredi 5 juin, 20h00",
      "url": "https://openagenda.com/bievres/events/concert-de-jazz-6252217",
      "score": 0.6586
    }
  ]
}
```

### 10.4 Extrait de logs (`/rebuild`)

Essai du 10 décembre 2026 : un second `/rebuild` est envoyé 2 secondes après
le premier.

```
20:59:21 INFO  [puls_events.service.indexing_service] Début de l'indexation complète : la base est vidée
20:59:23 INFO  [uvicorn.access] 127.0.0.1:58368 - "POST /rebuild HTTP/1.1" 409
20:59:27 INFO  [puls_events.service.indexing_service] 48 événements lus, 65 chunks indexés
20:59:28 INFO  [puls_events.service.indexing_service] 82 événements lus, 129 chunks indexés
…
21:00:18 INFO  [puls_events.service.indexing_service] Indexation terminée : 2006 événements, 2857 chunks en 56.6 s
21:00:18 INFO  [uvicorn.access] 127.0.0.1:50442 - "POST /rebuild HTTP/1.1" 200
```
