# Puls-Events — assistant RAG des événements culturels

Assistant qui répond en français à des questions sur les événements culturels
de l'Essonne, à partir des données publiques **Open Agenda**.

Il repose sur le principe du **RAG** (*Retrieval-Augmented Generation*) : on
retrouve d'abord les événements pertinents dans une base vectorielle, puis un
LLM rédige la réponse **uniquement** à partir de ces événements.

> **État actuel** : indexation, recherche sémantique, chatbot (`ask`), API REST
> (`serve`) et évaluation avec Ragas sont en place. Le chatbot ne gère pas
> encore la date du jour (voir §9).

Rapport technique détaillé (schémas UML, choix, résultats) :
[rapport_technique.md](rapport_technique.md).

---

## 1. Démarrage rapide

```bash
uv sync
```

```bash
cp .env.example .env
```

Par défaut, tout tourne en local avec ollama. Installer une fois les deux modèles :

```bash
ollama pull bge-m3 && ollama pull qwen2.5:7b
```

Puis construire l'index (télécharge les événements s'ils sont absents, puis
indexe ; `--refresh` pour les retélécharger) :

```bash
./scripts/build_index.sh
```

```bash
uv run puls ask "un concert de jazz ce week-end ?"
```

### Avec Docker

L'API tourne dans un conteneur ; Ollama reste sur la machine (modèles installés
comme ci-dessus).

```bash
docker compose up --build app
```

Au premier démarrage, le conteneur télécharge les événements et construit
l'index (environ 2 minutes), puis démarre l'API sur http://localhost:8000/docs.
L'export et l'index sont gardés dans le volume `puls-data` : les démarrages
suivants sont immédiats. Pour vérifier le conteneur :

```bash
uv run python scripts/api_test.py http://localhost:8000
```

| Fichier | Rôle |
|---|---|
| `Dockerfile` | image de l'API : Python 3.12, dépendances installées avec `uv` (sans les outils de test), utilisateur sans droits d'administration |
| `scripts/docker_entrypoint.sh` | au démarrage : export si absent, `puls index --if-empty`, puis `puls serve` |
| `docker-compose.yml` | service `app` (réseau de la machine pour joindre Ollama et PostgreSQL, `.env` lu au lancement, jamais copié dans l'image) et service `postgres` |

> `network_mode: host` fonctionne sous Linux. Sous Mac ou Windows, remplacer
> par `ports: ["8000:8000"]` et définir `OLLAMA_BASE_URL=http://host.docker.internal:11434`.

| Commande | Rôle |
|---|---|
| `./scripts/build_index.sh` | construit l'index : `export` si `data/events.json` est absent, puis `index` |
| `uv run python scripts/api_test.py` | test fonctionnel de l'API lancée (§6) |
| `uv run puls export` | télécharge les événements de l'API dans `data/events.json` |
| `uv run puls index` | découpe, vectorise et stocke tous les événements (réindexation complète) ; `--if-empty` : seulement si la base est vide |
| `uv run puls search "sortie famille"` | recherche sémantique seule : affiche les chunks les plus proches |
| `uv run puls ask "sortie famille"` | réponse du chatbot, avec la liste des événements sources |
| `uv run puls serve` | démarre l'API REST : http://127.0.0.1:8000/docs |
| `uv run pytest` | tests unitaires |
| `uv run pytest -m integration` | tests d'intégration (réseau, Ollama, PostgreSQL) |
| `uv run pytest -m evaluation -s` | évaluation de la qualité du chatbot avec Ragas |
| `docker compose up --build app` | API dans un conteneur Docker |
| `docker compose up -d postgres` | démarre PostgreSQL + pgvector (facultatif) |

---

## 2. Fonctionnement

Deux temps : on **indexe** une fois, puis on **interroge** autant qu'on veut.

```
INDEXATION (uv run puls index)
  Open Agenda ─► événements ─► découpage en chunks ─► vectorisation ─► stockage dans base vectorielle

QUESTION (uv run puls ask "…"  ou  POST /ask)
  question ─► vectorisations ─► 5 chunks les plus proches ─► prompt ─► LLM ─► réponse + sources
```

| Étape du RAG | Ce qui se passe |
|---|---|
| **Retrieval** (recherche) | la question est vectorisée ; la base renvoie les 5 chunks les plus pertinents|
| **Augmented** (prompt) | consignes + événements trouvés + question |
| **Generation** (réponse) | le LLM écarte les événements hors sujet et rédige la réponse |

---

## 3. Architecture en couches

Chaque couche a une responsabilité unique. Les couches techniques sont
définies par une **interface** avec une ou plusieurs **implémentations** ; les
couches du dessus ne connaissent que ces interfaces.

```
                      main.py   (ligne de commande)
                         │   └─ serve ─► api.py ─► web/ChatbotRoute, IndexRoute, MetadataRoute   ← WEB
                         │
                      config.py (lit le .env et fabrique les objets)
                         │
        ┌────────────────┴────────────────┬──────────────────────┐
        │                                 │                      │
   IndexingService                   SearchService ◄────── ChatbotService   ← SERVICE
   (MetadataService : configuration + nombre de chunks)
        │                                 │                      └─► LLM (Ollama, Mistral, Thaura)
        ├─► AgendaEventSource             │                   ← EXTRACTION
        ├─► Chunker                       │                   ← DÉCOUPAGE
        ├─► Embedder ◄────────────────────┤                   ← VECTORISATION
        └─► VectorStore ◄─────────────────┘                   ← STOCKAGE

   model/ : AgendaEvent, Chunk, SearchResult, ChatbotAnswer, SystemMetadata — couche transverse
```

| Couche | Dossier | Rôle | Implémentations |
|---|---|---|---|
| Modèle | `model/` | objets de données immuables | `AgendaEvent` (les champs de l'API), `Chunk`, `SearchResult`, `ChatbotAnswer`, `SystemMetadata` |
| Extraction | `extraction/` | lire les événements | API Open Agenda, ou fichier JSON local |
| Découpage | `chunking/` | transformer un événement en chunks | découpeur récursif LangChain + nettoyage HTML |
| Vectorisation | `embedding/` | transformer un texte en vecteur | Ollama `bge-m3` (local), Mistral `mistral-embed` (API) |
| Stockage | `storage/` | stocker et rechercher les vecteurs | FAISS (fichiers locaux), PostgreSQL + pgvector |
| Service | `service/` | orchestrer les couches basses | indexation, recherche, chatbot, métadonnées |
| Web | `web/`, `api.py` | exposer les services en HTTP | FastAPI |
| Configuration | `config.py` | choisir et assembler les implémentations | — |

**Principes :**
- **Injection par le constructeur** : chaque classe reçoit ses dépendances ;
  `config.py` est le **seul** fichier qui connaît les implémentations.
- **Interfaces explicites** (`abc.ABC`) : une implémentation incomplète ne peut pas être instanciée.
- **Testabilité** : chaque couche se teste avec des mocks

### Changer d'implémentation

Tout se règle dans `.env` :

| Variable | Défaut | Autres valeurs | En plus dans `.env` |
|---|---|---|---|
| `EVENTS_SOURCE` | `file` | `api` | — |
| `EMBEDDER` | `ollama` (`bge-m3`) | `mistral` | `MISTRAL_API_KEY` pour Mistral |
| `VECTOR_STORE` | `faiss` | `postgres` | base démarrée avec `docker compose up -d postgres` |
| `LLM` | `ollama` (`qwen2.5:7b`) | `mistral`, `thaura` | `MISTRAL_API_KEY` ou `THAURA_API_KEY` |
| `RAGAS_LLM` | `thaura` | `mistral`, `ollama` | juge de l'évaluation (§8) |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `WARNING` | — |

> Changer d'embedder impose de relancer `uv run puls index` : les vecteurs de
> deux modèles différents ne sont pas comparables.

---

## 4. Choix techniques

| Choix | Où | Pourquoi |
|---|---|---|
| **Streaming** des pages | extraction | Uitlisation mémoire limitée, quel que soit le nombre d'événements |
| **Lazy initialization** du client Mistral | embedding | Démarrage et tests sans appel réseau |
| **Batching** de 64 chunks | indexation | Moins de requêtes, indexation plus rapide |
| **Chunks de 800 caractères** (overlap de 100) | chunking | Recherche précise, sous la limite du modèle |
| **Header répété** dans chaque chunk (titre, dates, lieu, statut, public, prix) | chunking | Chaque chunk garde le contexte de son événement |
| **Ajout atomique** | stockage | Une erreur n'ajoute rien |
| **Prompt strict** + `temperature=0` | chatbot | Pas d'hallucination, réponses stables |
| **Réponse structurée** (texte + sources) | chatbot, API | Le client affiche titre, dates et lien |
| **Route sync** | API | Le serveur reste disponible pendant l'appel au LLM |
| **Logs** | services | Niveau réglable, séparés des résultats |

---

## 5. Données

- **Source** : OpenDataSoft `evenements-publics-openagenda`, Essonne, du
  1er juin 2026 au 30 juin 2027.
- **Répartition** : surtout du passé (pic en septembre 2026), peu de futur.
- **Pagination** : 100 événements par page, tri stable pour éviter doublons et
  oublis entre pages.
- **Travail hors ligne** : `export` sauvegarde les données brutes dans
  `data/events.json`, relues ensuite avec `EVENTS_SOURCE=file`.

Exemple de chunk indexé :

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

---

## 6. API REST

```bash
uv run puls serve
```

| Méthode | Chemin | Rôle |
|---|---|---|
| `POST` | `/ask` | pose une question, renvoie la réponse et ses sources en JSON |
| `POST` | `/rebuild` | vide la base et réindexe tous les événements de la source (environ 1 minute) |
| `GET` | `/metadata` | configuration du RAG (période, modèles, base) et nombre de chunks indexés |
| `GET` | `/health` | vérifie que le serveur répond |
| `GET` | `/docs` | documentation swagger |

L'API partage une seule base vectorielle entre ses services : après un
`/rebuild`, `/ask` interroge directement les nouveaux chunks.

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

```bash
curl -X POST http://127.0.0.1:8000/rebuild
# {"events": 2006, "chunks": 2857}

curl http://127.0.0.1:8000/metadata
# {"department": "Essonne", "period_start": "2026-06-01", "period_end": "2027-06-30",
#  "events_source": "file", "vector_store": "faiss", "embedder": "ollama/bge-m3",
#  "llm": "ollama/qwen2.5:7b", "top_k": 5, "chunks": 2857}
```

En Python :

```python
import requests

response = requests.post("http://127.0.0.1:8000/ask", json={"question": "Un concert de jazz ?"}, timeout=120)
for source in response.json()["sources"]:
    print(source["title"], source["daterange"], source["url"])
```

| Cas | Code HTTP |
|---|---|
| requête valide | `200` |
| corps invalide (champ manquant, mauvais type, question vide) | `422`, sans appeler le chatbot |
| `/rebuild` alors qu'une indexation est déjà en cours | `409` |
| problème interne (LLM ou source indisponible…) | `500` |

### Test fonctionnel de l'API lancée

`scripts/api_test.py` envoie de vraies requêtes à l'API en cours d'exécution
(`uv run puls serve`, ou le conteneur) et vérifie chaque endpoint. Code de
sortie 1 si une vérification échoue.

```bash
uv run python scripts/api_test.py                                  # http://127.0.0.1:8000
uv run python scripts/api_test.py http://localhost:8000 --rebuild  # réindexe d'abord
```

```
✅ GET  /health
✅ GET  /metadata  2857 chunks, ollama/bge-m3, ollama/qwen2.5:7b, faiss
✅ POST /ask  « Un concert de jazz à Bièvres ? » → 3 sources, 1re : Concert de jazz
✅ POST /ask (question vide → 422)
```

---

## 7. Tests

```bash
uv run pytest            # 196 tests unitaires, en 2 secondes, sans réseau
```

| Type | Nombre | Ce qui est vérifié |
|---|---|---|
| **Unitaires** | 196 | Chaque couche isolée, avec des Fake (LLM, embedder, connexion, endpoint HTTP) |
| **Intégration** (`-m integration`) | 17 | Vraie API Open Agenda, Vrai Ollama, Vraie base PostgreSQL, Vrais LLM |
| **Contrat** | 12 × 2 | les mêmes tests sur FAISS et sur PostgreSQL : les 2 bases sont réellement interchangeables |
| **Évaluation** (`-m evaluation`) | 1 | mesure de la qualité des réponses avec Ragas (§8) |

Les tests suivent l'arborescence du code (`tests/model/`, `tests/service/`…).

| Couche | Points clés testés |
|---|---|
| modèle | conversion des champs de l'API, valeurs vides, immutabilité |
| extraction | filtre et pagination contre un faux endpoint qui renvoie de vraies pages anonymisées ([tests/fixtures/openagenda/](tests/fixtures/openagenda/README.md)) |
| découpage | nettoyage HTML, en-tête, statut annulé, découpage des textes longs |
| vectorisation | délégation au modèle, aucun appel réseau à la création |
| stockage | contrat commun, sauvegarde sur disque (FAISS), SQL envoyé (PostgreSQL) |
| service | orchestration de l'indexation ; contenu du prompt ; sources sans doublon ; aucun appel au LLM si rien n'est trouvé |
| web | codes HTTP, format JSON, documentation OpenAPI |
| configuration | bon paramètre → bonne implémentation ; clé manquante → erreur claire |

**Résultats des tests d'intégration :**
- ✅ vraie API Open Agenda : 2 006 événements sur la période (10 décembre 2026)
- ✅ contrat de stockage sur la vraie base PostgreSQL + pgvector
- ✅ Ollama `bge-m3` : « Où écouter de la musique ? » est plus proche de
  « Concert de jazz » que de « Exposition de peinture », sans mot commun ;
- ✅ chatbot avec Ollama et avec Thaura : la réponse cite une ville connue
  uniquement grâce à l'événement placé dans le prompt ;
- ❌ API Mistral : `402 Payment Required` (compte sans crédit).

---

## 8. Évaluation du chatbot (Ragas)

[Ragas](https://docs.ragas.io/) mesure la qualité d'un RAG : un LLM « juge »
lit la question, les chunks trouvés, la réponse du chatbot et la réponse
attendue, puis attribue des notes entre 0 et 1. C'est une **mesure**, pas un
test qui réussit ou échoue.

```bash
uv run pytest -m evaluation -s
```

- **Jeu de test** (`tests/evaluation/dataset.json`) : 12 questions annotées à
  la main (réponse et événements attendus), dont 2 sans bonne réponse (hors
  sujet, hors période).
- **Juge** : choisi par `RAGAS_LLM`, indépendamment du LLM du chatbot.
- **Historique** : chaque essai est conservé dans `data/evaluation/`, avec ses
  paramètres, pour comparer les essais.

| Métrique | Question posée | Partie évaluée |
|---|---|---|
| `faithfulness` | la réponse n'affirme-t-elle que ce qui est dans les chunks ? | génération |
| `answer_relevancy` | la réponse traite-t-elle la question ? | génération |
| `context_precision` | les chunks utiles sont-ils en tête ? | recherche |
| `context_recall` | les chunks contiennent-ils l'information attendue ? | recherche |
| `retrieval_recall` (maison, sans LLM) | part des événements attendus retrouvés | recherche |

### Résultats (10 décembre 2026)

2 006 événements, chatbot Ollama `qwen2.5:7b`, embedder `bge-m3`, base FAISS,
juge Thaura :

| Métrique | Moyenne |
|---|---|
| faithfulness | 0,77 |
| answer_relevancy | 0,80 |
| context_precision | 0,91 |
| context_recall | 0,88 |
| retrieval_recall | 1,00 |

- **La recherche est le point fort** : tous les événements attendus sont
  retrouvés, dans le passé comme dans le futur.
- **Le chatbot n'invente pas** : hors sujet ou hors période, il répond qu'il
  n'a rien trouvé.
- **La génération est à améliorer** : réponses parfois incomplètes ou sous
  forme de liste, moins bien notées.

---

## 9. Limites et prochaines étapes

| Limite actuelle | Prochaine étape |
|---|---|
| critères (ville, dates, âge) traités uniquement par la recherche sémantique | extraire ces filtres de la question avant la recherche |
| le chatbot ne connaît pas la date du jour | ajouter la date dans le prompt et écarter les événements passés |
| `/rebuild` accessible sans authentification | protéger les routes d'administration (clé d'API) |
| 12 questions d'évaluation | enrichir le jeu de test et le relancer après chaque changement |
| `faithfulness` moyen (0,68) | ajuster le prompt et comparer les essais dans `ragas_history.csv` |
