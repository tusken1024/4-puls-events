# Puls-Events — RAG sur les événements culturels

Assistant qui répond à des questions sur les événements culturels (Essonne) en
s'appuyant sur les données **Open Agenda**. RAG = *Retrieval-Augmented
Generation* : on retrouve d'abord les événements pertinents dans une base
vectorielle, puis un LLM rédige la réponse à partir de ces événements.

Ce README est écrit pour un·e développeur·se **Java / Spring Boot** qui découvre
Python : chaque notion est rapprochée de son équivalent Spring. Le code suit
volontairement une organisation « à la Java » (une interface, des
implémentations, une classe par fichier), même quand ce n'est pas 100 %
idiomatique en Python. Les encadrés **Approche Python** expliquent ces écarts.

---

## 1. Démarrage rapide

```bash
uv sync
```

```bash
cp .env.example .env
```

Dans `.env`, choisis le modèle d'embedding :
- `EMBEDDER=ollama` : modèle local, gratuit, sans clé (installer une fois le
  modèle avec `ollama pull bge-m3`) ;
- `EMBEDDER=mistral` : API Mistral, renseigne alors `MISTRAL_API_KEY` ;
- `EMBEDDER=sentence-transformers` : modèle chargé directement dans Python
  (bibliothèque Sentence Transformers), sans serveur ni clé ; téléchargé
  depuis Hugging Face au premier usage.

Puis le LLM qui rédige les réponses du chatbot :
- `LLM=ollama` : modèle local `OLLAMA_CHAT_MODEL` (défaut `qwen2.5:7b`, à
  installer avec `ollama pull qwen2.5:7b`) ;
- `LLM=mistral` : API Mistral, modèle `MISTRAL_CHAT_MODEL` (défaut
  `mistral-small-latest`), avec `MISTRAL_API_KEY`.

```bash
uv run pytest -v
```

Pour PostgreSQL et les tests d'intégration (réseau + base) :

```bash
docker compose up -d
```

```bash
uv run pytest -m integration -v
```

Utilisation :

```bash
uv run 4-puls-events export
```

```bash
uv run 4-puls-events index
```

```bash
uv run 4-puls-events search "un concert de jazz ce week-end ?"
```

```bash
uv run 4-puls-events ask "Je cherche un concert pour ce week-end en Essonne"
```

```bash
uv run pytest -m evaluation -s
```

| Commande | Rôle | Équivalent Maven / Spring |
|---|---|---|
| `uv sync` | crée `.venv/` et installe les dépendances du lockfile | `mvn dependency:resolve` |
| `uv add psycopg` / `uv add --dev responses` | ajoute une dépendance (prod / test) | `<dependency>` / `<scope>test</scope>` |
| `uv run pytest` | tests unitaires | `mvn test` |
| `uv run pytest -m integration` | tests d'intégration | `mvn verify -Dgroups=integration` |
| `uv run pytest -m evaluation -s` | évalue le chatbot sur `tests/evaluation/dataset.json` → `data/evaluation/results.csv` | `mvn verify -Pevaluation` (profil dédié) |
| `uv run 4-puls-events export` | API → `data/events.json` | — |
| `uv run 4-puls-events index` | source → chunks → vecteurs → base | un `CommandLineRunner` |
| `uv run 4-puls-events search "…"` | recherche sémantique (chunks bruts) | — |
| `uv run 4-puls-events ask "…"` | réponse du chatbot (RAG) à une question | — |
| `docker compose up -d` | PostgreSQL + pgvector | idem |

---

## 2. L'outillage Python vs Java

| Python | Java / Spring | Remarque |
|---|---|---|
| **uv** | Maven / Gradle + SDKMAN | gère la version de Python, les dépendances et l'exécution |
| `pyproject.toml` | `pom.xml` / `build.gradle` | commenté section par section |
| `uv.lock` | `gradle.lockfile` | versions exactes figées, à commiter |
| `.python-version` | `<java.version>` / `.sdkmanrc` | ici `3.12` |
| `.venv/` | `~/.m2/repository`, mais **propre au projet** | non commité |
| package = dossier avec `__init__.py` | package Java | |
| module = un fichier `.py` | un fichier `.java` | un module peut contenir plusieurs classes et des fonctions libres |
| `pytest` | JUnit 5 | |
| `requests` | `RestTemplate` / `RestClient` | |
| `psycopg` | driver JDBC PostgreSQL | |
| `.env` + `python-dotenv` | `application.properties` + variables d'environnement | `.env` contient la clé Mistral : jamais commité |

---

## 3. Architecture en couches

Chaque couche = **une interface + une ou plusieurs implémentations**, comme
en Spring. Les couches du dessus ne connaissent que les interfaces des couches
du dessous.

```
                      main.py  (ligne de commande ≈ CommandLineRunner)
                         │
                      config.py  (choisit les implémentations ≈ @Configuration)
                         │
        ┌────────────────┴────────────────┐
        │                          ChatbotService ──► BaseChatModel (LangChain)
        │                                 │              ├─ ChatOllama   (qwen2.5:7b)
        │                                 ▼              └─ ChatMistralAI (API Mistral)
   IndexingService                   SearchService            ← couche SERVICE (≈ @Service)
        │                                 │
        ├─► AgendaEventSource             │                   ← EXTRACTION
        │     ├─ ApiAgendaEventSource     │                      (appel web)
        │     └─ FileAgendaEventSource    │                      (fichier JSON)
        │                                 │
        ├─► Chunker                       │                   ← DÉCOUPAGE
        │     └─ RecursiveTextChunker ─► HtmlCleaner
        │                                 │
        ├─► Embedder ◄────────────────────┤                   ← VECTORISATION
        │     ├─ MistralEmbedder          │                      (API Mistral)
        │     ├─ OllamaEmbedder           │                      (serveur local)
        │     └─ SentenceTransformerEmbedder                     (modèle dans le process)
        │                                 │
        └─► VectorStore ◄─────────────────┘                   ← STOCKAGE
              ├─ FaissVectorStore           (fichiers locaux)
              └─ PostgresVectorStore        (PostgreSQL + pgvector)

   model/ : AgendaEvent, Chunk, SearchResult — utilisés par toutes les couches
```

```
puls_events/                                    ≈ com.example.pulsevents
├── main.py                                     ≈ CommandLineRunner
├── config.py                                   ≈ @Configuration + @ConfigurationProperties
├── model/
│   ├── agenda_event.py                         AgendaEvent (+ GeoPoint, Timing, CodedLabel, Registration)
│   ├── chunk.py                                Chunk
│   └── search_result.py                        SearchResult
├── extraction/
│   ├── agenda_event_source.py                  interface AgendaEventSource
│   ├── api_agenda_event_source.py              impl : appel web OpenDataSoft
│   └── file_agenda_event_source.py             impl : fichier JSON
├── chunking/
│   ├── chunker.py                              interface Chunker
│   ├── recursive_text_chunker.py               impl : découpeur récursif LangChain
│   └── html_cleaner.py                         composant utilitaire (pas d'interface)
├── embedding/
│   ├── embedder.py                             interface Embedder
│   ├── mistral_embedder.py                     impl : mistral-embed (API)
│   ├── ollama_embedder.py                      impl : bge-m3 via Ollama (local)
│   └── sentence_transformer_embedder.py        impl : bge-m3 via Sentence Transformers (dans Python)
├── storage/
│   ├── vector_store.py                         interface VectorStore
│   ├── faiss_vector_store.py                   impl : FAISS
│   └── postgres_vector_store.py                impl : PostgreSQL + pgvector
├── service/
│   ├── indexing_service.py                     IndexingService
│   ├── search_service.py                       SearchService
│   └── chatbot_service.py                      ChatbotService (RAG : recherche + LLM)

tests/evaluation/                               ≈ src/test/java : code de TEST, absent du paquet livré
├── dataset.json                                questions annotées (≈ src/test/resources)
├── model/evaluation_*.py                       EvaluationCase, EvaluationDataset, EvaluationResult, EvaluationSummary
├── dataset_loader.py                           lecture de dataset.json
├── metrics.py                                  similarité, correspondance exacte, événement retrouvé
├── report.py                                   moyennes + CSV pour le classement manuel
├── evaluation_service.py                       EvaluationService (questions de test → scores)
└── test_chatbot_evaluation.py                  l'évaluation réelle (marqueur `evaluation`)
```

### Changer d'implémentation sans toucher au code

Dans `.env` (≈ `application.properties`) :

```
EVENTS_SOURCE=api       # ou file
EMBEDDER=mistral        # ou ollama, sentence-transformers
VECTOR_STORE=faiss      # ou postgres
LLM=ollama              # ou mistral
```

`config.py` lit ces valeurs et instancie la bonne classe :

```python
def create_vector_store(settings: Settings, dimension: int) -> VectorStore:
    match settings.vector_store:              # ≈ switch Java
        case "faiss":
            return FaissVectorStore(dimension, settings.faiss_directory)
        case "postgres":
            return PostgresVectorStore(lambda: psycopg.connect(settings.postgres_dsn), dimension)
```

> **Approche Python — pourquoi ces choix**
>
> - **Interfaces = `abc.ABC` + `@abstractmethod`.** Python n'a pas de mot-clé
>   `interface`. En Python « pur », on se contenterait souvent du *duck typing*
>   (tout objet qui a la bonne méthode convient) ou de `typing.Protocol`. ABC
>   rend le contrat explicite, et une implémentation incomplète ne peut pas
>   être instanciée (`TypeError`). Différence avec Java : c'est vérifié à
>   l'exécution, pas à la compilation.
> - **Pas de conteneur IoC.** Pas d'`@Autowired` ni de scan de composants en
>   Python standard. L'injection se fait par constructeur, à la main, et
>   `config.py` joue le rôle des méthodes `@Bean`. C'est le **seul** fichier
>   qui connaît les classes d'implémentation.
> - **Une classe par fichier.** Habituel en Java, moins en Python, où l'on
>   regroupe souvent une interface et ses implémentations dans un seul module.
>   On garde le style Java pour la lisibilité ; les `__init__.py` ré-exportent
>   les classes (`from puls_events.storage import VectorStore`).
> - **Pas d'interface partout.** `HtmlCleaner`, `IndexingService` et
>   `SearchService` n'ont qu'une implémentation prévue : pas d'interface,
>   comme un `@Service` sans interface en Spring.

---

## 4. Le flux d'indexation

```
AgendaEventSource.fetch_events()        →  AgendaEvent, AgendaEvent, …   (un par un, paresseux)
   Chunker.chunk(event)                 →  [Chunk, Chunk]                (texte + métadonnées)
   Embedder.embed_documents(textes)     →  [[0.12, -0.03, …], …]         (1024 nombres par chunk)
   VectorStore.add(chunks, vecteurs)    →  stockés
```

`IndexingService.index_all()` vide d'abord la base (réindexation complète), puis
traite les chunks **par lots de 64** : un seul appel à l'API Mistral par lot.

Recherche : `SearchService.search(question)` vectorise la question avec le
**même** modèle, puis `VectorStore.search(vecteur, k)` renvoie les `k` chunks
les plus proches, avec un score de similarité cosinus (1 = identique).

---

## 5. Couche MODÈLE (`model/`)

| Python | Java |
|---|---|
| `@dataclass(frozen=True) class AgendaEvent` | `record AgendaEvent(...)` / Lombok `@Value` |
| `title_fr: str \| None` | `@Nullable String titleFr` |
| `keywords_fr: tuple[str, ...]` | `List<String>` immuable (`List.copyOf`) |
| `lastdate_end: datetime \| None` | `OffsetDateTime` (le fuseau est conservé) |
| `AgendaEvent.from_record(dict)` (`@classmethod`) | fabrique statique `AgendaEvent.of(JsonNode)` / mapper |

- `AgendaEvent` reprend **les 57 champs** de l'API ; ceux utiles au RAG sont
  marqués ⭐. Les champs JSON stockés dans une chaîne (`timings`, `status`,
  `attendancemode`, `registration`, `links`) sont décodés ; les champs `a;b;c`
  deviennent des tuples.
- `Chunk` (≈ `Document` de Spring AI) : `id`, `event_uid`, `text`, `metadata`.
- `SearchResult` : un `Chunk` + son `score`.

---

## 6. Couche EXTRACTION (`extraction/`)

Interface `AgendaEventSource.fetch_events() -> Iterator[AgendaEvent]`
(≈ `Stream<AgendaEvent>`), deux implémentations.

### `ApiAgendaEventSource` — appel web

- Dataset OpenDataSoft `evenements-publics-openagenda`.
- Filtre ODSQL (≈ clause `WHERE`) :
  ```
  location_department="Essonne"
  AND lastdate_end >= date'<aujourd'hui - 365 jours>'
  AND lastdate_end <= date'2028-01-01'
  ```
  Chaînes entre guillemets doubles, dates `date'…'` entre guillemets simples.
  La borne 2028 écarte les dates aberrantes.
- Pagination : 100 par page, tri `"lastdate_end, uid"` (tri total, sinon des
  pages peuvent se chevaucher, comme avec `Pageable` en Spring Data).
  `OpenAgendaError` si plus de 10 000 résultats (limite de l'API).
- `requests.Session` ≈ `RestTemplate`. Deux pièges : pas de timeout par défaut
  (on en met un de 30 s), et pas d'exception sur un 4xx/5xx (on appelle
  `raise_for_status()`).
- `today` (≈ `java.time.Clock` injecté) rend la date du jour testable.
- `fetch_records()` (hors interface) renvoie les enregistrements bruts : c'est
  ce qu'utilise la commande `export`.

### `FileAgendaEventSource` — fichier JSON

Relit un fichier d'enregistrements bruts (créé par `export`), pour travailler
sans réseau. Accepte une liste `[...]` ou une page d'API `{"results": [...]}`.

> **Approche Python — les générateurs.** `fetch_events` utilise `yield` : la
> méthode ne s'exécute qu'au fur et à mesure que l'appelant consomme les
> événements. Une page HTTP n'est demandée que quand la précédente a été lue.
> C'est l'équivalent d'un `Stream` Java paresseux, sans en écrire la mécanique.

---

## 7. Couche DÉCOUPAGE (`chunking/`)

Interface `Chunker.chunk(event) -> list[Chunk]` (≈ `TextSplitter` de Spring AI).

`RecursiveTextChunker` construit pour chaque événement :

1. un **en-tête** : titre, dates, lieu, statut, public, conditions, mots-clés ;
2. un **corps** : description courte + description longue nettoyée du HTML
   (la courte est omise si c'est juste le début tronqué de la longue) ;
3. découpe le corps en morceaux de **800 caractères** max (chevauchement de
   100) avec `RecursiveCharacterTextSplitter` de LangChain, qui coupe d'abord
   entre paragraphes, puis entre lignes, puis entre mots ;
4. **répète l'en-tête** dans chaque chunk : un chunk isolé sait toujours de
   quel événement, de quel lieu et de quelle date il parle.

Exemple de chunk réel :

```
Titre : Atelier pour adultes : papiers à la colle
Dates : 2 juillet et 22 août
Lieu : Musée Robert Dubois-Corneau, 16 rue du Réveillon 91800 Brunoy
Statut : Programmé
Public : à partir de 18 ans
Conditions : 5 € par personne
Mots-clés : atelier, papier, couleur

Technique de décoration du papier

Une manière traditionnelle de décorer un papier : la technique à la colle.
```

Métadonnées : `event_uid`, `title`, `city`, `url`, `daterange`,
`firstdate_begin`, `lastdate_end`, `chunk_index` (pour citer la source dans la
réponse). Le statut « Annulé » est dans le texte, pour que le RAG ne
recommande pas un événement annulé.

`HtmlCleaner` (≈ `Jsoup.parse(html).text()`) utilise `html.parser` de la
bibliothèque standard : paragraphes et `<br>` → retours à la ligne, entités
décodées, `<script>`/`<style>` ignorés.

---

## 8. Couche VECTORISATION (`embedding/`)

Interface `Embedder` (≈ `EmbeddingModel` de Spring AI) : `dimension()`,
`embed_documents(textes)`, `embed_query(question)`.

Trois implémentations, choisies par `EMBEDDER` dans le `.env` :

| | `MistralEmbedder` | `OllamaEmbedder` | `SentenceTransformerEmbedder` |
|---|---|---|---|
| Modèle | `mistral-embed` | `bge-m3` (configurable : `OLLAMA_MODEL`) | `BAAI/bge-m3` (configurable : `SENTENCE_TRANSFORMER_MODEL`) |
| Où ? | API Mistral (internet) | serveur Ollama local (`http://localhost:11434`) | dans le process Python (GPU CUDA si dispo, sinon CPU) |
| Coût / clé | payant, `MISTRAL_API_KEY` | gratuit, sans clé | gratuit, sans clé, sans serveur |
| Dimension | 1024 | 1024 pour bge-m3 (`OLLAMA_DIMENSION`, dépend du modèle) | 1024 pour bge-m3 (`SENTENCE_TRANSFORMER_DIMENSION`, vérifiée au chargement) |
| Librairie cachée | `MistralAIEmbeddings` (LangChain) | `OllamaEmbeddings` (package `langchain-ollama`) | `SentenceTransformer` (package `sentence-transformers`, sans LangChain) |
| Équivalent Spring AI | `MistralAiEmbeddingModel` | `OllamaEmbeddingModel` | `TransformersEmbeddingModel` (ONNX dans la JVM) |

Avec `sentence-transformers`, le modèle est téléchargé une fois dans
`~/.cache/huggingface` (≈ `~/.m2`), puis chargé **au premier embed seulement**
(≈ `@Lazy`) : PyTorch et le modèle pèsent plusieurs Go en mémoire.

**Ollama fait l'embedding, pas le découpage.** Ollama n'a aucun endpoint de
découpage : couper un texte est un simple traitement de chaînes, fait par notre
couche `chunking/`, quel que soit le modèle. Le modèle impose seulement une
taille maximale : mesuré sur ce poste, `bge-m3` via Ollama **tronque sans
erreur** au-delà de 2048 tokens (la fin du texte est ignorée). Nos chunks font
au plus ~400 tokens, donc aucun n'est tronqué.

Seuls les modèles de type *embedding* conviennent (colonne capacités de
`ollama list` / `/api/tags`). Un modèle de chat comme `qwen2.5` est refusé par
le serveur.

> **Attention : changer de modèle oblige à réindexer.** Les vecteurs de deux
> modèles ne sont pas comparables, même avec la même dimension (1024 pour
> mistral-embed comme pour bge-m3). La question doit être vectorisée avec le
> même modèle que les chunks : après un changement d'`EMBEDDER`, relancer
> `uv run 4-puls-events index`.

> **Approche Python — création paresseuse.** Le constructeur de
> `MistralAIEmbeddings` télécharge un tokenizer depuis HuggingFace. On ne le
> crée donc qu'au premier appel (≈ `@Lazy`), pour que démarrer l'application
> ou lancer les tests ne dépende pas du réseau. `OllamaEmbeddings`, lui, ne
> contacte pas le serveur à la construction : il est créé directement.

### Essai réel avec Ollama (bge-m3, FAISS)

Indexation des 2 797 événements (4 126 chunks) en **76 s** sur ce poste, avec
FAISS comme avec PostgreSQL : le temps est passé dans Ollama, pas dans la base.
Exemples de recherche :

| Question | Premiers résultats |
|---|---|
| « un concert de jazz » | Concert de jazz (Bièvres), Orchestre National de Jazz (Massy), duo orgue et saxophone (Longjumeau) |
| « une sortie nature avec des enfants » | visite d'un jardin pour scolaires (Étampes), cueillette de plantes sauvages (Brétigny-sur-Orge) |
| « visite d'un château » | châteaux de Dourdan, Saint-Jean-de-Beauregard, Villeconin |

La recherche est **sémantique** : « sortie nature avec des enfants » trouve des
jardins et une cueillette sans avoir de mot en commun avec eux.

**FAISS et PostgreSQL donnent les mêmes résultats.** Sur 6 questions, les deux
bases renvoient les 5 mêmes chunks dans le même ordre, avec des scores
identiques à 10⁻⁷ près. C'est la preuve concrète que les deux implémentations
de `VectorStore` sont interchangeables.

| | FAISS | PostgreSQL + pgvector |
|---|---|---|
| Recherche seule (4 126 chunks) | ~1 ms | ~38 ms |
| Taille sur disque | 21 Mo (`data/faiss/`) | 27 Mo (table `event_chunks`) |
| À choisir pour | démo, poste local, sans serveur | données partagées, requêtes SQL, production |

Dans les deux cas, la vectorisation de la question par Ollama (~250 ms) coûte
bien plus cher que la recherche elle-même.

---

## 9. Couche STOCKAGE (`storage/`)

Interface `VectorStore` (≈ `VectorStore` de Spring AI) :

| Méthode | Rôle |
|---|---|
| `add(chunks, vectors)` | ajoute ; `ValueError` si tailles différentes, mauvaise dimension ou id déjà présent ; **tout ou rien** |
| `search(vector, k)` | les `k` plus proches, score = similarité cosinus, du plus proche au plus lointain |
| `count()` | nombre de chunks |
| `clear()` | vide la base |

### `FaissVectorStore`

FAISS calcule les plus proches voisins, mais ne stocke **que des vecteurs, en
mémoire**. On ajoute donc :
- une liste Python des chunks, dans le même ordre que les vecteurs ;
- deux fichiers dans `data/faiss/` : `index.faiss` (vecteurs) et `chunks.json`
  (textes, métadonnées), réécrits à chaque modification et relus au démarrage.

Cosinus = produit scalaire de vecteurs normalisés (`IndexFlatIP`). Recherche
exacte : largement assez rapide pour quelques milliers de chunks.

### `PostgresVectorStore`

Du SQL écrit à la main avec `psycopg` (≈ `JdbcTemplate`) et l'extension
**pgvector** :

```sql
CREATE TABLE IF NOT EXISTS event_chunks (
    id        TEXT PRIMARY KEY,
    event_uid TEXT NOT NULL,
    text      TEXT NOT NULL,
    metadata  JSONB NOT NULL,
    embedding vector(1024) NOT NULL
);

SELECT id, event_uid, text, metadata, 1 - (embedding <=> %(q)s::vector) AS score
FROM event_chunks ORDER BY embedding <=> %(q)s::vector LIMIT %(k)s;
```

- `<=>` = distance cosinus ; `1 - distance` = le même score que FAISS.
- `create_schema()` (≈ `schema.sql` / Flyway) est appelé par `config.py`.
- Le constructeur reçoit une **fonction qui ouvre une connexion**
  (≈ `DataSource::getConnection`) : les tests unitaires y passent une fausse
  connexion.
- `with connexion:` ≈ try-with-resources + transaction (COMMIT si tout va
  bien, ROLLBACK sinon) : c'est ce qui rend `add` « tout ou rien ».
- Une clé dupliquée (`UniqueViolation`) est traduite en `ValueError`
  (≈ `DuplicateKeyException` de Spring) pour respecter le contrat.

---

## 10. Chatbot (`service/chatbot_service.py`)

`ChatbotService` assemble le RAG complet, sans historique de conversation
(chaque question est indépendante, comme demandé pour le POC) :

```
question
   │
   ├─► SearchService.search(question, k × 10)    ← Retrieval (FAISS)
   │
   ├─► keep_upcoming_events(…, k)                ← filtre dans le code :
   │                                                événements terminés et doublons écartés
   ├─► build_context(…)                          ← « [1] Titre… Période… Lien… »
   │
   └─► chaîne LangChain : prompt | chat_model | StrOutputParser()   ← Augmented + Generation
                              │
                              ▼
                  ChatbotAnswer(answer=texte du LLM, sources=événements utilisés)
```

- **LangChain orchestre la génération** avec une chaîne LCEL :
  `ChatPromptTemplate` (message système + message humain) → modèle de chat →
  `StrOutputParser` (message → texte). L'opérateur `|` relie les étapes.
- **Le modèle de chat est interchangeable** (`LLM=ollama | mistral`) : `config.py`
  crée un `ChatOllama` ou un `ChatMistralAI`, tous deux des `BaseChatModel`
  LangChain, avec `temperature=0` pour des réponses stables.
- **Le prompt** impose de répondre en français, uniquement à partir des
  événements fournis (pas d'invention), en citant titre, dates, lieu et lien,
  et donne la date du jour (« Nous sommes le lundi 07/12/2026 ») pour les
  questions du type « ce week-end ».
- **Pourquoi filtrer les dates dans le code ?** Environ 3 % des événements
  indexés sont à venir. Essai réel avec qwen2.5:7b et la question « un concert
  ce week-end en Essonne » : sans filtre, le LLM recommandait un concert du
  21 juin déjà passé (le texte « Dimanche 21 juin » n'a pas d'année). Avec
  la « Période » complète dans le contexte, il proposait encore un événement
  de mars 2026. Une fois les événements passés écartés AVANT l'appel au LLM,
  il recommande le bon concert (dimanche 13/12/2026 à Évry). Une comparaison
  de dates est fiable en Python, pas avec un petit LLM.
- **Pas d'appel inutile au LLM** : base vide ou aucun événement à venir →
  message fixe.

---

## 11. Évaluation du chatbot

Une réponse est **correcte** si elle a le même sens et contient les mêmes
informations que la réponse annotée par un humain.

**Où se trouve le code** : l'évaluation sert à mesurer la qualité, elle ne
fait pas partie de l'application. Tout son code est donc sous
[tests/evaluation/](tests/evaluation/) (≈ `src/test/java` : jamais embarqué
dans le jar). `pyproject.toml` ne construit que le package `puls_events` :
rien de l'évaluation n'est livré. Elle réutilise les fabriques de `config.py`
pour assembler le vrai chatbot (≈ une `@TestConfiguration`).

**Lancement** : c'est un test pytest marqué `evaluation`, exclu par défaut
comme les tests d'intégration (≈ `@Tag("evaluation")` + profil Maven dédié).
Il faut une base indexée et les modèles du `.env` disponibles :

```bash
uv run pytest -m evaluation -s
```

`-s` affiche les `print` du test (pytest les masque sinon, ≈ la sortie
console capturée par Surefire). Ce test ne juge pas la qualité : il vérifie
seulement que chaque question a une réponse, et produit la mesure.

**Le jeu de test** : [tests/evaluation/dataset.json](tests/evaluation/dataset.json), avec
12 questions construites à partir de vrais événements à venir de l'index.
Chaque question a une réponse de référence rédigée à la main et la liste des
`uid` d'événements attendus. Il couvre plusieurs scénarios :
- dates (« ce week-end », « dimanche prochain ») ;
- genre musical, public (tout-petits, bébés), lieu précis ;
- question sur un événement précis (« Quand a lieu le concert de Ladaniva ? ») ;
- robustesse : question hors sujet et événement déjà passé, qui ne doivent
  donner aucune recommandation.

La `reference_date` (2026-12-07) fixe la date du jour pour le chatbot pendant
l'évaluation : « ce week-end » désigne toujours les 12 et 13 décembre 2026,
et les résultats restent reproductibles. Le jeu dépend des événements indexés
à cette date : après une nouvelle extraction, il faut le relire.

**Les métriques** (`tests/evaluation/metrics.py`) :

| Métrique | Calcul | Ce qu'elle mesure |
|---|---|---|
| Similarité | cosinus entre les embeddings (bge-m3) de la réponse et de la référence | le sens, même avec d'autres mots |
| Correspondance exacte | mêmes mots, sans tenir compte des majuscules, des accents et de la ponctuation | très stricte : une réponse rédigée librement par un LLM n'y arrive presque jamais |
| Événement attendu retrouvé | au moins un `uid` attendu parmi les sources données au LLM | la partie Retrieval seule (non applicable aux questions sans événement attendu) |
| Classement manuel | colonne `classement_manuel` du CSV, à remplir par un humain | correcte / partiellement correcte / incorrecte |

```
tests/evaluation/dataset.json ─► EvaluationService ─► ChatbotService.ask (date fixée)
                                          │
                                          ├─► metrics : similarité, exact match, événement retrouvé
                                          ▼
                          data/evaluation/results.csv + moyennes affichées
```

**Premiers résultats** (Ollama : bge-m3 + qwen2.5:7b, k = 5, le 07/12/2026) :

```
Similarité moyenne          : 0.802
Correspondance exacte       : 0%
Événement attendu retrouvé  : 100%
```

| Question | Similarité | Observation (relecture à confirmer) |
|---|---|---|
| concert-week-end | 0.787 | So Floyd (dimanche) recommandé ; Kalika + MDNS (samedi) absent des sources → partiel |
| jazz-massy | 0.804 | concerts de jazz du Paul B listés, avec dates et liens |
| tout-petits-massy | 0.917 | Bricolo, dès 3 ans, bonnes dates |
| probleme-lapin | 0.849 | les deux dates et les deux lieux |
| rap-ris-orangis | 0.725 | Piche, bonne date ; tarifs non repris |
| bob-marley | 0.881 | Groundation, date, lieu, prix |
| rando-celibataires | 0.858 | bonne randonnée du dimanche 13/12 |
| ladaniva-date | 0.893 | bonne date ; première partie (Melina) non citée |
| bebes-bievres | 0.896 | bon spectacle, bonne période |
| marionnettes | 0.850 | Juste Irena, bonne date |
| hors-sujet | 0.491 | dit que la question ne correspond à rien… puis recommande quand même So Floyd → incorrect |
| evenement-passe | 0.674 | message « aucun événement à venir » : correct, mais la similarité reste moyenne car la référence est formulée autrement |

Enseignements :
- **La recherche fonctionne** : un événement attendu est toujours parmi les
  sources. Le point faible est l'exhaustivité, quand plusieurs événements
  répondent à la question (le concert du samedi manque).
- **La correspondance exacte n'est pas adaptée** à des réponses rédigées
  librement : 0 % alors que la plupart des réponses sont justes. La
  similarité et le classement manuel sont plus parlants.
- **La similarité ne suffit pas seule** : « evenement-passe » est correct
  (0.674) alors que « hors-sujet » est incorrect (0.491). L'écart n'est pas
  assez net pour fixer un seuil automatique, d'où le classement manuel.
- **Robustesse** : le prompt doit interdire toute recommandation quand la
  question ne porte pas sur des événements.

---

## 12. Tests

| pytest | JUnit 5 / Spring |
|---|---|
| fonction `test_xxx()` dans `test_*.py` | méthode `@Test` |
| `assert a == b` | `assertEquals` / AssertJ (pytest affiche un diff détaillé) |
| `with pytest.raises(X, match="…"):` | `assertThrows(X.class, …)` + message |
| `@pytest.mark.parametrize` | `@ParameterizedTest` + `@CsvSource` |
| `@pytest.mark.integration` / `evaluation` + `addopts = "-m 'not integration and not evaluation'"` | `@Tag("integration")` + `<excludedGroups>` |
| `@pytest.fixture` (injectée par nom de paramètre) | `@BeforeEach` / champ `@Autowired` |
| fixture avec `params=[...]` | classe de test abstraite + une sous-classe par implémentation |
| `conftest.py` | `@TestConfiguration` / classe de base de test |
| `tmp_path` | `@TempDir` |
| `monkeypatch` | `Mockito.mockStatic` / `@MockBean` |
| `capsys` | rediriger `System.out` |
| `tests/fakes.py` (stubs écrits à la main) | stubs / Mockito |
| librairie `responses` | `MockRestServiceServer` / WireMock |
| `tests/fixtures/*.json` | `src/test/resources/*.json` |

Les tests reprennent l'arborescence du code (comme `src/test/java`) :

| Couche | Fichier de test | Ce qui est testé |
|---|---|---|
| modèle | `model/test_agenda_event.py` | mapping de chaque type de champ, valeurs vides, immutabilité |
| | `model/test_chunk.py` | champs, `metadata` vide par défaut et NON partagé entre deux chunks, égalité, immutabilité |
| | `model/test_search_result.py` | champs, égalité, immutabilité |
| extraction | `extraction/test_api_agenda_event_source_mock.py` | filtre ODSQL, pagination et ses cas limites, lecture paresseuse, erreurs, contre un faux endpoint HTTP (`responses`) qui renvoie les fichiers JSON de `tests/fixtures/openagenda/` |
| | `extraction/test_api_agenda_event_source_integration.py` | 1 test d'intégration sur la vraie API |
| | `extraction/test_file_agenda_event_source.py` | les deux formats de fichier, fichier absent |
| découpage | `chunking/test_html_cleaner.py` | 11 cas HTML → texte |
| | `chunking/test_recursive_text_chunker.py` | en-tête, statut annulé, métadonnées, découpage long, pas de doublon |
| vectorisation | `embedding/test_mistral_embedder_mock.py` | délégation à LangChain (faux client), pas d'appel réseau |
| | `embedding/test_mistral_embedder_integration.py` | 1 test d'intégration sur la vraie API Mistral (ignoré sans clé) |
| | `embedding/test_ollama_embedder_mock.py` | idem pour Ollama, dimension configurable |
| | `embedding/test_ollama_embedder_integration.py` | 1 test d'intégration avec bge-m3 (ignoré si Ollama est arrêté) |
| | `embedding/test_sentence_transformer_embedder_mock.py` | faux modèle : conversion numpy → listes, normalisation, chargement paresseux, dimension vérifiée |
| | `embedding/test_sentence_transformer_embedder_integration.py` | 1 test d'intégration avec un vrai petit modèle Hugging Face |
| stockage | `storage/test_vector_store_contract.py` | **les mêmes 12 tests sur FAISS et PostgreSQL** (variante postgres = intégration) |
| | `storage/test_faiss_vector_store.py` | sauvegarde / rechargement sur disque |
| | `storage/test_postgres_vector_store.py` | SQL et paramètres envoyés, avec une fausse connexion |
| service | `service/test_indexing_service.py` | orchestration, vidage, lots, source vide (tout en faux) |
| | `service/test_search_service.py` | délégation ; + un scénario complet index → recherche avec FAISS en mémoire |
| | `service/test_chatbot_service.py` | faux LLM (`RecordingChatModel`) : prompt envoyé (date, contexte, question), filtrage des événements passés et des doublons, pas d'appel au LLM si rien à proposer |
| | `service/test_chatbot_service_integration.py` | 1 test d'intégration avec Ollama (bge-m3 + qwen2.5:7b) : la question sur le jazz recommande le concert de jazz, avec son lien |
| évaluation | `evaluation/test_metrics.py` | cosinus, normalisation du texte, correspondance exacte, événement retrouvé |
| | `evaluation/test_dataset_loader.py` | lecture du JSON ; le vrai `tests/evaluation/dataset.json` est valide |
| | `evaluation/test_report.py` | moyennes (dont « non applicable »), contenu du CSV |
| | `evaluation/test_evaluation_service.py` | faux chatbot : chaque question est posée et notée |
| | `evaluation/test_chatbot_evaluation.py` | l'évaluation réelle (marqueur `evaluation`, lancée à la demande) |
| config | `test_config.py` | bon paramètre → bonne implémentation (embedder, base, LLM) ; config invalide → erreur |
| CLI | `test_main.py` | commandes `index`, `search`, `export`, `ask` |

### Tests de contrat du stockage

`test_vector_store_contract.py` exécute les mêmes tests sur les deux
implémentations grâce à une fixture paramétrée (le rapport affiche
`[faiss]` et `[postgres]`). S'ils passent tous, les deux bases sont réellement
interchangeables. La variante PostgreSQL utilise une table dédiée
`test_event_chunks` : elle ne touche pas aux données réelles.

### Faux endpoint + fichiers JSON

`test_api_agenda_event_source_mock.py` : le client utilise une vraie
`requests.Session`, et `responses` intercepte la requête juste avant le réseau
pour renvoyer `page_1.json` puis `page_2.json` (ou une page fabriquée par
`make_page` pour les cas limites). Une réponse n'est servie que
si la query string est exactement celle attendue (≈ `andExpect(queryParam(...))`).
Ces fichiers viennent d'un vrai appel, simplifiés et anonymisés : voir
[tests/fixtures/openagenda/README.md](tests/fixtures/openagenda/README.md).

### Résultats

```
uv run pytest -v                 → 179 passed, 18 deselected
```

Tests d'intégration (`uv run pytest -m integration -v`) :
- ✅ vraie API Open Agenda : 2 797 événements ;
- ✅ les 12 tests de contrat sur la vraie base PostgreSQL + pgvector (Docker) ;
- ✅ vrai serveur Ollama avec bge-m3 : la question « Où écouter de la
  musique ? » est plus proche de « Concert de jazz » que de « Exposition de
  peinture », sans mot commun ;
- ✅ chatbot avec Ollama (bge-m3 + qwen2.5:7b) : la question « Où écouter du
  jazz ? » recommande la soirée jazz, avec son lien ;
- ❌ vraie API Mistral : `402 Payment Required`, le compte n'a plus de crédit.
  Le test passera avec un compte approvisionné.

---

## 13. Antisèche Python pour dev Java

| Python | Java |
|---|---|
| `None` | `null` |
| `self` (explicite, 1er paramètre) | `this` (implicite) |
| `def __init__(self, ...)` | constructeur |
| `class B(A):` | `class B extends A` / `implements A` |
| `_nom` | `private` (simple **convention**) |
| `MAJUSCULES = ...` au niveau module | `static final` (convention) |
| `@classmethod` | méthode `static` qui reçoit la classe |
| `@property` | getter appelé comme un champ (`status.fr`) |
| type hints `x: int`, `-> str` | types, mais **non vérifiés à l'exécution** (PyCharm / mypy les vérifient) |
| `str \| None` | `@Nullable String` / `Optional<String>` |
| `dict[str, Any]` | `Map<String, Object>` |
| `list` / `tuple` | `ArrayList` / `List.of(...)` immuable |
| `[f(x) for x in xs if c(x)]` | `xs.stream().filter(c).map(f).toList()` |
| `yield` (générateur) | `Stream` paresseux / `Iterator` |
| `lambda: date(2026, 12, 2)` | `() -> LocalDate.of(2026, 12, 2)` |
| `a if cond else b` | `cond ? a : b` |
| `match x: case "a": …` | `switch (x) { case "a" -> … }` |
| `x or default` | `Optional.ofNullable(x).orElse(default)` (attention : `""` et `0` sont aussi « faux ») |
| `f"total={n}"` | `"total=%d".formatted(n)` |
| `def f(a, *, b=1)` | paramètres après `*` passés **par nom** : `f(1, b=2)` |
| `**kwargs` / `Chunk(**record)` | « varargs nommés » / déballer un `Map` en arguments |
| `with ressource:` | try-with-resources |
| `raise X(...) from e` | `throw new X(msg, e)` |
| `isinstance(x, str)` | `x instanceof String` |
| `"""docstring"""` | Javadoc, accessible à l'exécution |
| `if __name__ == "__main__":` | `public static void main` |

---

## 14. Prochaines étapes

1. **Relire le jeu de test** et remplir le classement manuel du CSV.
2. **Filtres extraits de la question** (ville, dates, âge) par le LLM avant la
   recherche, si l'évaluation montre des erreurs sur ces critères.
3. **API FastAPI** (≈ `@RestController`) pour poser des questions.
