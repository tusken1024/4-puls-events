# Puls-Events — RAG sur les événements culturels

Assistant qui répond à des questions sur les événements culturels (Essonne) en
s'appuyant sur les données **Open Agenda**.

> **État actuel** : l'indexation, la recherche sémantique, le chatbot RAG
> (`ask`), son API REST (`serve`, §11) et son évaluation avec Ragas (§12)
> sont en place. Le chatbot ne gère pas encore la date du jour ni
> l'historique de conversation (voir §10).

---

## 1. Démarrage rapide

```bash
uv sync
```

```bash
cp .env.example .env
```

Par défaut, tout tourne en local et sans clé (Ollama). Installer une fois les
deux modèles :

```bash
ollama pull bge-m3 && ollama pull qwen2.5:7b
```

Pour changer de modèle ou passer par une API (Mistral, Thaura), voir §3.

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
uv run puls export
```

```bash
uv run puls index
```

```bash
uv run puls search "une sortie plein air"
```

```bash
uv run puls ask "un cadre pour enfants en Essonne"
```

```bash
uv run puls serve
```

Puis ouvrir http://127.0.0.1:8000/docs pour tester l'API dans le navigateur.

| Commande | Rôle | Équivalent Maven / Spring |
|---|---|---|
| `uv sync` | crée `.venv/` et installe les dépendances du lockfile | `mvn dependency:resolve` |
| `uv add psycopg` / `uv add --dev responses` | ajoute une dépendance (prod / test) | `<dependency>` / `<scope>test</scope>` |
| `uv run pytest` | tests unitaires | `mvn test` |
| `uv run pytest -m integration` | tests d'intégration | `mvn verify -Dgroups=integration` |
| `uv run pytest -m evaluation -s` | évaluation du chatbot avec Ragas (§12) | — |
| `uv run puls export` | API → `data/events.json` | — |
| `uv run puls index` | source → chunks → vecteurs → base | un `CommandLineRunner` |
| `uv run puls search "…"` | recherche sémantique (chunks bruts) | — |
| `uv run puls ask "…"` | recherche les événements proches, puis le LLM rédige la réponse (RAG) ; affiche la réponse et ses sources | — |
| `uv run puls serve` | démarre l'API REST sur http://127.0.0.1:8000 (`--host`, `--port`) | `mvn spring-boot:run` |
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
| `.env` + `python-dotenv` | `application.properties` + variables d'environnement | `.env` contient les clés Mistral et Thaura : jamais commité |

---

## 3. Architecture en couches

Chaque couche = **une interface + une ou plusieurs implémentations**, comme
en Spring. Les couches du dessus ne connaissent que les interfaces des couches
du dessous.

```
                      main.py  (ligne de commande ≈ CommandLineRunner)
                         │   └─ serve ─► api.py → ChatbotController   ← couche CONTROLLER (≈ @RestController)
                         │
                      config.py  (choisit les implémentations ≈ @Configuration)
                         │
        ┌────────────────┴────────────────┬──────────────────────┐
        │                                 │                      │
   IndexingService                   SearchService ◄────── ChatbotService   ← couche SERVICE (≈ @Service)
        │                                 │                      │
        │                                 │                      └─► BaseChatModel (LangChain)
        │                                 │                            ├─ ChatOllama    (qwen2.5:7b)
        │                                 │                            ├─ ChatMistralAI (API Mistral)
        │                                 │                            └─ ChatOpenAI    (API Thaura)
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
        │     └─ OllamaEmbedder           │                      (serveur local)
        │                                 │
        └─► VectorStore ◄─────────────────┘                   ← STOCKAGE
              ├─ FaissVectorStore           (fichiers locaux)
              └─ PostgresVectorStore        (PostgreSQL + pgvector)

   model/ : AgendaEvent, Chunk, SearchResult, ChatbotAnswer — utilisés par toutes les couches
```

```
puls_events/                                    ≈ com.example.pulsevents
├── main.py                                     ≈ CommandLineRunner
├── config.py                                   ≈ @Configuration + @ConfigurationProperties
├── api.py                                      create_app : application FastAPI
├── controller/
│   └── chatbot_controller.py                   ChatbotController (POST /ask), AskRequest
├── model/
│   ├── agenda_event.py                         AgendaEvent (+ GeoPoint, Timing, CodedLabel, Registration)
│   ├── chatbot_answer.py                       ChatbotAnswer, AnswerSource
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
│   └── ollama_embedder.py                      impl : bge-m3 via Ollama (local)
├── storage/
│   ├── vector_store.py                         interface VectorStore
│   ├── faiss_vector_store.py                   impl : FAISS
│   └── postgres_vector_store.py                impl : PostgreSQL + pgvector
├── service/
│   ├── indexing_service.py                     IndexingService
│   ├── search_service.py                       SearchService
│   └── chatbot_service.py                      ChatbotService (RAG : recherche + LLM)
```

### Changer d'implémentation sans toucher au code

Dans `.env` (≈ `application.properties`) :

```
EVENTS_SOURCE=api       # ou file
EMBEDDER=mistral        # ou ollama
VECTOR_STORE=faiss      # ou postgres
LLM=ollama              # ou mistral, thaura
RAGAS_LLM=mistral       # juge de l'évaluation (§12) : ou ollama, thaura
```

| Valeur | Ce qu'il faut en plus dans `.env` |
|---|---|
| `EMBEDDER=ollama` | rien (modèle `OLLAMA_MODEL`, défaut `bge-m3`, installé avec `ollama pull`) |
| `EMBEDDER=mistral` | `MISTRAL_API_KEY` |
| `LLM=ollama` | rien (modèle `OLLAMA_CHAT_MODEL`, défaut `qwen2.5:7b`, installé avec `ollama pull`) |
| `LLM=mistral` | `MISTRAL_API_KEY` (modèle `MISTRAL_CHAT_MODEL`, défaut `mistral-small-latest`) |
| `LLM=thaura` | `THAURA_API_KEY`, créée dans l'application [Thaura](https://thaura.ai/api-platform) (menu du compte → API) |
| `VECTOR_STORE=postgres` | base démarrée avec `docker compose up -d` |

> Changer d'`EMBEDDER` (ou de `OLLAMA_MODEL`) impose de relancer
> `uv run puls index` : les vecteurs de deux modèles différents ne se
> mélangent pas.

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

### Logs (`logging`, ≈ SLF4J + Logback)

Le module standard `logging` fait à la fois le rôle de SLF4J et de Logback :
aucune dépendance à ajouter. Les trois services (`IndexingService`,
`SearchService`, `ChatbotService`) écrivent des logs ; les résultats des
commandes restent affichés par `print` (≈ `System.out`).

```
2026-12-09 10:42:01 INFO  [puls_events.service.chatbot_service] Question reçue : 'un concert ce week-end ?'
2026-12-09 10:42:01 INFO  [puls_events.service.chatbot_service] 5 chunks trouvés, envoi du prompt au LLM
2026-12-09 10:42:07 INFO  [puls_events.service.chatbot_service] Réponse du LLM reçue en 6.2 s
```

| Java | Python |
|---|---|
| `LoggerFactory.getLogger(Xxx.class)` | `logger = logging.getLogger(__name__)` en haut du module |
| `log.info("{} chunks", n)` | `logger.info("%s chunks", n)` |
| `logback.xml` | `config.configure_logging()`, appelée au démarrage dans `main.py` |
| `logging.level.root=DEBUG` | `LOG_LEVEL=DEBUG` dans `.env` (affiche aussi le score de chaque résultat de recherche) |
| `<logger name="org.hibernate" level="WARN"/>` | `NOISY_LOGGERS` dans `config.py` (`httpx`, `urllib3`…) |

Les logs partent sur la **sortie d'erreur** : `uv run puls ask "…" 2>/dev/null`
n'affiche que la réponse. Avec `serve`, uvicorn utilise le même format
(`log_config=None`).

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
- `ChatbotAnswer` : la réponse du chatbot, `answer` (texte du LLM) + `sources`
  (liste d'`AnswerSource` : `event_uid`, `title`, `city`, `daterange`, `url`,
  `score`). ≈ le DTO de réponse d'un `@RestController`, que Jackson
  sérialiserait en JSON.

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

Deux implémentations, choisies par `EMBEDDER` dans le `.env` :

| | `MistralEmbedder` | `OllamaEmbedder` |
|---|---|---|
| Modèle | `mistral-embed` | `bge-m3` (configurable : `OLLAMA_MODEL`) |
| Où ? | API Mistral (internet) | serveur Ollama local (`http://localhost:11434`) |
| Coût / clé | payant, `MISTRAL_API_KEY` | gratuit, sans clé |
| Dimension | 1024 | 1024 pour bge-m3 (`OLLAMA_DIMENSION`, dépend du modèle) |
| Librairie cachée | `MistralAIEmbeddings` (LangChain) | `OllamaEmbeddings` (package `langchain-ollama`) |
| Équivalent Spring AI | `MistralAiEmbeddingModel` | `OllamaEmbeddingModel` |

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
> `uv run puls index`.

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

## 10. Chatbot RAG (`service/chatbot_service.py`)

`ChatbotService.ask(question)` applique les trois étapes du RAG :

```
question
   │
   ├─1─► SearchService.search(question)        Retrieval  : les 5 chunks les plus proches
   │
   ├─2─► build_prompt(question, résultats)     Augmented  : consignes + événements + question
   │
   ├─3─► chat_model.invoke(prompt)             Generation : le LLM rédige la réponse
   │
   └───► ChatbotAnswer(answer, sources)        réponse structurée (texte + événements)
```

**Pourquoi un LLM, si la recherche trouve déjà les événements ?** La recherche
renvoie des passages *qui ressemblent* à la question, pas une réponse : une
question sur un « concert de jazz » peut ramener un atelier d'éveil musical
pour enfants parce qu'il contient le mot « jazz ». Le LLM lit les événements,
écarte ceux qui ne conviennent pas et rédige une réponse en français. La
recherche apporte les **faits**, le LLM apporte la **compréhension** et la
**formulation**. Analogie Java : la recherche est une requête Elasticsearch,
le LLM est le collègue qui lit les résultats et vous répond en une phrase.

- **Deux dépendances injectées** par le constructeur : le `SearchService`
  (≈ un `@Service` qui reçoit un autre `@Service`) et le modèle de chat
  (≈ un `ChatModel` Spring AI). `config.create_chatbot_service` assemble les deux.
- **Le prompt** (`PROMPT_TEMPLATE`) contient les consignes (« réponds
  UNIQUEMENT à partir des événements, n'invente rien, dis-le si rien ne
  correspond »), les événements trouvés, puis la question. Il est rempli par
  `PROMPT_TEMPLATE.format(context=..., question=...)` (≈ `String.format`, mais
  avec des noms au lieu de `%s`).
- **Les événements** sont numérotés (`Événement 1 :`, `Événement 2 :`…) et
  séparés par `---`. Le texte d'un chunk contient déjà titre, dates et lieu ;
  on ajoute le lien (`Lien : …`), qui n'est que dans les métadonnées.
- **Réponse structurée** : `ask` renvoie un `ChatbotAnswer`, pas une simple
  chaîne. `answer` est le texte du LLM ; `sources` liste les événements fournis
  au LLM, dans l'ordre de la recherche, **un seul par événement** (si plusieurs
  chunks d'un même événement sont trouvés, on garde le plus proche). Un client
  (ligne de commande aujourd'hui, API REST demain) affiche ainsi titre, dates
  et lien sans analyser le texte libre du LLM. Pour une API, la conversion en
  JSON est directe :

  ```python
  json.dumps(dataclasses.asdict(chatbot_service.ask(question)), ensure_ascii=False)
  ```

  ```json
  {
    "answer": "Je vous propose la Soirée jazz manouche, samedi 13 juin à Brunoy…",
    "sources": [
      {"event_uid": "jazz", "title": "Soirée jazz manouche", "city": "Brunoy",
       "daterange": "samedi 13 juin, 20h30", "url": "https://openagenda.com/jazz", "score": 0.83}
    ]
  }
  ```

  `dataclasses.asdict` (≈ `ObjectMapper.convertValue(obj, Map.class)`)
  convertit aussi les dataclasses imbriquées. Avec FastAPI, une dataclass
  renvoyée par un endpoint est sérialisée automatiquement (≈ Jackson dans
  Spring MVC).
- **Limite des sources** : ce sont les événements *fournis* au LLM, pas
  forcément ceux qu'il a retenus (il peut en écarter un hors sujet).
- **Aucun événement trouvé** (base vide) → `ChatbotAnswer(NO_EVENT_ANSWER, [])`,
  sans appeler le LLM.
- **Question vide** → `ValueError`, sans recherche ni appel au LLM.
- **Un seul message** est envoyé : `invoke(prompt)` accepte un simple texte
  (LangChain en fait un message « humain ») et renvoie un `AIMessage` ;
  `.content` est le texte du LLM.

Le modèle de chat est choisi par `LLM` ; tous sont des `BaseChatModel` LangChain :

| `LLM=` | Classe LangChain | Paquet | Modèle | Clé |
|---|---|---|---|---|
| `ollama` | `ChatOllama` | `langchain-ollama` | `OLLAMA_CHAT_MODEL` (`qwen2.5:7b`) | aucune (serveur local) |
| `mistral` | `ChatMistralAI` | `langchain-mistralai` | `MISTRAL_CHAT_MODEL` (`mistral-small-latest`) | `MISTRAL_API_KEY` |
| `thaura` | `ChatOpenAI` | `langchain-openai` | `THAURA_CHAT_MODEL` (`thaura`, seul modèle proposé) | `THAURA_API_KEY` |

- **Thaura passe par le client OpenAI.** Son API est compatible OpenAI : on
  réutilise `ChatOpenAI` en changeant seulement l'URL
  (`THAURA_BASE_URL`, défaut `https://backend.thaura.ai/v1`). C'est
  l'équivalent de Spring AI `OpenAiChatModel` avec `spring.ai.openai.base-url`.
- **`temperature=0`** pour Ollama et Mistral (réponses stables). Pas pour
  Thaura : son API accepte le paramètre mais ne l'applique pas.

**Limites actuelles (volontaires) :**
- **pas de date du jour** : pour « ce week-end », le LLM ne sait pas quel jour
  on est et peut proposer un événement passé ;
- **pas d'historique** : chaque question est traitée seule ; une relance comme
  « et le dimanche ? » perd le contexte de la question précédente.

---

## 11. Couche CONTROLLER — API REST (`controller/`, `api.py`)

Le chatbot est exposé en HTTP avec [FastAPI](https://fastapi.tiangolo.com/)
(≈ Spring MVC) et servi par **uvicorn** (≈ Tomcat embarqué).

```bash
uv run puls serve                          # http://127.0.0.1:8000
uv run puls serve --host 0.0.0.0 --port 9000
```

| Méthode | Chemin | Rôle |
|---|---|---|
| `POST` | `/ask` | pose une question, renvoie `ChatbotAnswer` en JSON |
| `GET` | `/health` | `{"status": "ok"}` : le serveur répond |
| `GET` | `/docs` | documentation interactive générée (≈ springdoc / Swagger UI) |

```bash
curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Un concert de jazz ce week-end ?"}'
```

```json
{
  "answer": "Je vous propose la Soirée jazz manouche, samedi 13 juin à Brunoy…",
  "sources": [
    {"event_uid": "jazz", "title": "Soirée jazz manouche", "city": "Brunoy",
     "daterange": "samedi 13 juin, 20h30", "url": "https://openagenda.com/jazz", "score": 0.83}
  ]
}
```

| Python (FastAPI) | Java (Spring MVC) |
|---|---|
| `ChatbotController` + `APIRouter` | `@RestController` |
| `router.add_api_route("/ask", self.ask, methods=["POST"])` | `@PostMapping("/ask")` |
| `AskRequest(BaseModel)` (Pydantic) | DTO de requête + `@Valid` |
| `Field(min_length=1)` | `@NotEmpty` / `@Size(min = 1)` |
| `response_model=ChatbotAnswer` | type de retour sérialisé par Jackson |
| `HTTPException(status_code=400)` | `ResponseStatusException(HttpStatus.BAD_REQUEST)` |
| `create_app(chatbot_service)` | contexte Spring : enregistre les contrôleurs |
| `TestClient(app)` | `MockMvc` / `@WebMvcTest` |

- **Le contrôleur ne fait que traduire** HTTP ↔ service : aucune logique
  métier, comme un `@RestController` bien conçu.
- **Codes d'erreur** : corps invalide (champ manquant, vide, mauvais type) →
  `422`, renvoyé par FastAPI **avant** d'appeler le contrôleur ; question faite
  uniquement d'espaces → `400` (refusée par le service). Une panne du LLM
  donne une `500`.
- **Injection** : `create_app` reçoit le `ChatbotService` déjà assemblé par
  `config.create_chatbot_service`. Les tests passent un chatbot construit avec
  des faux, sans LLM ni base réelle.

> **Approche Python — `def` plutôt que `async def`**
>
> FastAPI accepte des méthodes `async def` (asynchrones, ≈ Spring WebFlux) et
> des méthodes `def` classiques. `ChatbotService.ask` est **bloquant** (il
> attend la réponse du LLM pendant plusieurs secondes) : la méthode du
> contrôleur est donc un `def`. FastAPI l'exécute dans un **pool de threads**
> (≈ Spring MVC, un thread par requête), et le serveur continue de répondre aux
> autres requêtes. Un `async def` qui appellerait ce code bloquant figerait
> tout le serveur pendant l'attente.

---

## 12. Évaluation du chatbot avec Ragas (`tests/evaluation/`)

[Ragas](https://docs.ragas.io/) mesure la qualité d'un RAG : un LLM « juge »
lit la question, les passages trouvés par la recherche (les **contextes**), la
réponse du chatbot et la réponse attendue, puis attribue des notes entre 0 et 1.

```bash
uv run pytest -m evaluation -s                    # juge = RAGAS_LLM (mistral par défaut)
```

```bash
RAGAS_LLM=thaura uv run pytest -m evaluation -s   # changer de juge sans toucher au code
```

C'est une **mesure**, pas un test qui réussit ou échoue (≈ un test JUnit
`@Tag("evaluation")` lancé par un profil Maven dédié, jamais pendant le build).
Le code reste sous `tests/` : il n'est pas livré avec l'application.

| Fichier | Rôle |
|---|---|
| `dataset.json` | 12 questions annotées à la main : réponse attendue + uid des événements attendus (dont 2 questions dont la bonne réponse est « aucun événement ») |
| `evaluation_case.py` | modèle `EvaluationCase` et lecture du fichier |
| `evaluation_service.py` | `EvaluationService` : **collecte** (le vrai chatbot répond, la recherche fournit les contextes) puis **notation** par `ragas.evaluate` |
| `test_chatbot_evaluation.py` | lance la mesure, affiche le tableau et les moyennes, écrit `data/evaluation/ragas_results.csv` (réponses et contextes inclus) |

**Métriques :**

| Métrique | Question posée | Partie évaluée |
|---|---|---|
| `faithfulness` | la réponse n'affirme-t-elle que ce qui est dans les contextes ? | génération (le LLM invente-t-il ?) |
| `answer_relevancy` | la réponse traite-t-elle la question posée ? | génération |
| `llm_context_precision_with_reference` | les passages utiles sont-ils en tête des résultats ? | recherche |
| `context_recall` | les passages trouvés contiennent-ils les informations de la réponse attendue ? | recherche |
| `retrieval_recall` (maison, sans LLM) | part des événements attendus retrouvés par la recherche | recherche |

**Le LLM juge** est choisi par `RAGAS_LLM` (`mistral`, `ollama` ou `thaura`),
indépendamment du LLM du chatbot : `create_judge_llm` réutilise
`config.create_chat_model` sur une copie des réglages
(`dataclasses.replace(settings, llm=...)`, ≈ un *wither* sur un `record`).
`answer_relevancy` utilise aussi l'embedder du `.env`, présenté à Ragas par
l'adaptateur `EmbedderForRagas` (≈ un *Adapter* vers l'interface LangChain).

> **Pièges rencontrés**
>
> - **Erreurs silencieuses** : Ragas remplace toute erreur du juge par une note
>   vide (`NaN`) sans l'afficher. Avec Mistral (compte sans budget :
>   `402 billing_no_api_budget_configured`), toutes les notes étaient `NaN`.
>   `check_judge()` interroge donc le juge **avant** l'évaluation : une clé
>   invalide ou un compte sans crédit échoue tout de suite, avec l'erreur réelle.
> - **Plusieurs réponses par requête** : `answer_relevancy` demande 3 réponses
>   au juge en une requête (`n=3`), refusé par Thaura. Le juge est enveloppé
>   dans `LangchainLLMWrapper(..., bypass_n=True)` : une requête par réponse.
> - **Débit** : `RunConfig(max_workers=4)` limite les appels parallèles au juge
>   (erreurs `429` sinon).
> - **API dépréciée** : Ragas 0.4 annonce de nouvelles classes de métriques
>   pour la v1.0, qui n'acceptent pas les modèles LangChain. Le projet garde
>   l'API actuelle ; les avertissements correspondants sont filtrés dans
>   `pyproject.toml`.

### Résultats (8 décembre 2026)

Chatbot Ollama `qwen2.5:7b`, embedder `bge-m3`, base FAISS, juge Thaura,
environ 5 minutes :

| Métrique | Moyenne |
|---|---|
| faithfulness | 0,71 |
| answer_relevancy | 0,64 |
| context_precision | 0,81 |
| context_recall | 0,78 |
| retrieval_recall | 0,88 |

**Lecture :**
- **La recherche est le point fort** : sur les 10 questions qui attendent des
  événements, `context_precision` et `context_recall` sont proches de 1, et 88 %
  des événements attendus sont retrouvés. Les moyennes de `context_precision`
  et `context_recall` sont tirées vers le bas par les 2 questions « aucun
  événement » (`hors-sujet`, `evenement-passe`), notées 0 par construction :
  aucun passage ne peut « contenir » une réponse vide.
- **Le chatbot sort de son rôle** : à « Quelle est la capitale du Japon ? », il
  répond qu'il n'a rien trouvé… puis ajoute « La capitale du Japon est
  Tokyo » (`faithfulness` = 0), contrairement à la consigne « réponds
  UNIQUEMENT à partir des événements ».
- **Les dates manquent** : « un concert pour ce week-end » ne retrouve qu'un
  concert sur deux (`retrieval_recall` = 0,5) ; le chatbot ne connaît pas la
  date du jour (§10). C'est la prochaine amélioration (§15).
- **`answer_relevancy` modéré** : les réponses listent plusieurs événements
  avec dates, lieux et liens ; les questions que le juge en déduit
  s'éloignent de la question d'origine.
- **Variabilité** : le juge Thaura n'applique pas `temperature=0` ; deux
  exécutions donnent des moyennes qui varient de quelques centièmes. Comparer
  des versions du chatbot avec le **même** juge et regarder les tendances,
  pas la deuxième décimale.

---

## 13. Tests

| pytest | JUnit 5 / Spring |
|---|---|
| fonction `test_xxx()` dans `test_*.py` | méthode `@Test` |
| `assert a == b` | `assertEquals` / AssertJ (pytest affiche un diff détaillé) |
| `with pytest.raises(X, match="…"):` | `assertThrows(X.class, …)` + message |
| `@pytest.mark.parametrize` | `@ParameterizedTest` + `@CsvSource` |
| `@pytest.mark.integration` + `addopts = "-m 'not integration and not evaluation'"` | `@Tag("integration")` + `<excludedGroups>` |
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
| | `model/test_chatbot_answer.py` | source construite depuis les métadonnées du chunk, métadonnée absente → `None`, conversion JSON, immutabilité |
| extraction | `extraction/test_api_agenda_event_source_mock.py` | filtre ODSQL, pagination et ses cas limites, lecture paresseuse, erreurs, contre un faux endpoint HTTP (`responses`) qui renvoie les fichiers JSON de `tests/fixtures/openagenda/` |
| | `extraction/test_api_agenda_event_source_integration.py` | 1 test d'intégration sur la vraie API |
| | `extraction/test_file_agenda_event_source.py` | les deux formats de fichier, fichier absent |
| découpage | `chunking/test_html_cleaner.py` | 11 cas HTML → texte |
| | `chunking/test_recursive_text_chunker.py` | en-tête, statut annulé, métadonnées, découpage long, pas de doublon |
| vectorisation | `embedding/test_mistral_embedder_mock.py` | délégation à LangChain (faux client), pas d'appel réseau |
| | `embedding/test_mistral_embedder_integration.py` | 1 test d'intégration sur la vraie API Mistral (ignoré sans clé) |
| | `embedding/test_ollama_embedder_mock.py` | idem pour Ollama, dimension configurable |
| | `embedding/test_ollama_embedder_integration.py` | 1 test d'intégration avec bge-m3 (ignoré si Ollama est arrêté) |
| stockage | `storage/test_vector_store_contract.py` | **les mêmes 12 tests sur FAISS et PostgreSQL** (variante postgres = intégration) |
| | `storage/test_faiss_vector_store.py` | sauvegarde / rechargement sur disque |
| | `storage/test_postgres_vector_store.py` | SQL et paramètres envoyés, avec une fausse connexion |
| service | `service/test_indexing_service.py` | orchestration, vidage, lots, source vide (tout en faux) |
| | `service/test_search_service.py` | délégation ; + un scénario complet index → recherche avec FAISS en mémoire |
| | `service/test_chatbot_service.py` | faux LLM (`FakeRecordingChatModel`) + vrai `SearchService` sur fausse base : le prompt contient consignes, événements numérotés, liens et question ; `ChatbotAnswer` avec texte et sources (ordre de recherche, un seul par événement, convertible en JSON) ; aucun événement → réponse fixe sans LLM ; pas de mémoire entre deux questions ; question vide refusée ; scénario complet indexation FAISS → réponse |
| | `service/test_chatbot_service_integration.py` | 2 tests d'intégration, Ollama (qwen2.5:7b) et Thaura (ignoré sans `THAURA_API_KEY`) : recherche simulée renvoyant un événement inventé à Brunoy, le vrai LLM répond « Brunoy » en lisant le prompt |
| config | `test_config.py` | bon paramètre → bonne implémentation (embedder, base, LLM dont Thaura via `ChatOpenAI`) ; config invalide ou clé absente → erreur |
| controller | `controller/test_chatbot_controller.py` | API REST avec `TestClient` et un chatbot assemblé avec des faux : `POST /ask` → JSON texte + sources ; aucun événement → réponse fixe ; corps invalide → `422` sans appel au LLM ; question vide d'espaces → `400` ; `GET /health` ; schéma OpenAPI |
| évaluation | `evaluation/test_evaluation_service.py` | jeu de questions lu, rappel de la recherche, collecte (réponse, contextes, événements) avec des faux, conversion au format Ragas, adaptateur d'embedder, choix du LLM juge, vérification du juge |
| | `evaluation/test_chatbot_evaluation.py` | **mesure** réelle avec Ragas (marqueur `evaluation`, voir §12) |
| CLI | `test_main.py` | commandes `index`, `search`, `export`, `ask` (réponse + liste des sources), `serve` (uvicorn démarré avec l'application, faux `uvicorn.run`) |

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
uv run pytest -v                 → 177 passed, 18 deselected
```

Tests d'intégration (`uv run pytest -m integration -v`) :
- ✅ vraie API Open Agenda : 2 797 événements ;
- ✅ les 12 tests de contrat sur la vraie base PostgreSQL + pgvector (Docker) ;
- ✅ vrai serveur Ollama avec bge-m3 : la question « Où écouter de la
  musique ? » est plus proche de « Concert de jazz » que de « Exposition de
  peinture », sans mot commun ;
- ✅ chatbot RAG avec Ollama (qwen2.5:7b) et avec Thaura : « Dans quelle ville
  a lieu la soirée jazz manouche ? » → la réponse cite « Brunoy », ville
  connue uniquement grâce à l'événement placé dans le prompt ;
- ❌ vraie API Mistral : `402 Payment Required`, le compte n'a plus de crédit.
  Le test passera avec un compte approvisionné.

---

## 14. Antisèche Python pour dev Java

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
| `@app.get("/health")` sur une fonction | décorateur : enregistre la fonction (≈ `@GetMapping`, mais exécuté à la définition) |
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

## 15. Prochaines étapes

1. **Gérer les dates dans le chatbot** : date du jour dans le prompt,
   événements passés écartés.
2. **Enrichir l'évaluation** : plus de questions annotées, et relancer
   l'évaluation après chaque changement (prompt, découpage, modèle) pour
   comparer les scores.
3. **Filtres extraits de la question** (ville, dates, âge) par le LLM avant la
   recherche, si l'évaluation montre des erreurs sur ces critères.
4. **Image Docker de l'application** : `Dockerfile` et service dans
   `docker-compose.yml`, pour lancer l'API « clé en main »
   (`serve --host 0.0.0.0`, supervision par `GET /health`).
