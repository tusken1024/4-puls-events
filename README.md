# Puls-Events — chatbot RAG des événements culturels

Chatbot qui répond aux questions sur les événements culturels de
l'Essonne, à partir des données publiques **Open Agenda**.

Rapport technique (schémas UML, choix, résultats) :
[rapport_technique.md](rapport_technique.md).

---

## 1. Démarrage rapide

Prérequis : [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/)
et, pour le conteneur, Docker.

```bash
uv sync
```

```bash
cp .env.example .env
```

Par défaut, tout tourne en local avec Ollama. Installer une fois les deux modèles :

```bash
ollama pull bge-m3 && ollama pull qwen2.5:7b
```

Construire l'index (télécharge les événements s'ils sont absents, puis
indexe ; `--refresh` pour les retélécharger) :

```bash
./scripts/build_index.sh
```

```bash
uv run puls ask "un ciné-concert pour les tout-petits ?"
```

### Avec Docker

L'API tourne dans un conteneur ; Ollama reste sur la machine.

```bash
docker compose up --build app
```

Au premier démarrage, le conteneur télécharge les événements et construit
l'index (~2 minutes), puis démarre l'API sur http://localhost:8000/docs.
L'index est gardé dans le volume `puls-data` : les démarrages suivants sont
immédiats. Le `.env` est lu au lancement, jamais copié dans l'image.

> `network_mode: host` fonctionne sous Linux. Sous Mac ou Windows, remplacer
> par `ports: ["8000:8000"]` et définir `OLLAMA_BASE_URL=http://host.docker.internal:11434`.

### Commandes

| Commande | Rôle |
|---|---|
| `uv run puls export` | télécharge les événements dans `data/events.json` |
| `uv run puls index` | découpe, vectorise et stocke tous les événements ; `--if-empty` : seulement si la base est vide |
| `uv run puls search "sortie famille"` | recherche sémantique seule |
| `uv run puls ask "sortie famille"` | réponse du chatbot, avec ses sources |
| `uv run puls serve` | API REST : http://127.0.0.1:8000/docs |
| `uv run python scripts/api_test.py` | test fonctionnel de l'API lancée (§6) |
| `uv run pytest` | tests unitaires ; `-m integration` : intégration ; `-m evaluation -s` : Ragas |
| `docker compose up -d postgres` | PostgreSQL + pgvector (facultatif) |

---

## 2. Fonctionnement

On **indexe** une fois, ensuite on **interroge**.

```
INDEXATION (puls index ou POST /rebuild)
  Open Agenda ─► événements ─► chunks ─► vecteurs ─► base vectorielle

QUESTION (puls ask ou POST /ask)
  question ─► période éventuelle ─► vecteur ─► 5 chunks les plus proches (filtrés sur la période)
           ─► prompt ─► LLM ─► réponse + sources + période comprise
```

Pour une question datée (« ce week-end », « le mois dernier »), la période est
interprétée par des règles en Python (défaut) ou par le LLM (`PERIOD_EXTRACTOR`),
puis sert à filtrer les chunks. Détails : rapport technique, §2.1 et §7.4.

| Étape du RAG | Ce qui se passe |
|---|---|
| **Retrieval** | la question est vectorisée ; la base renvoie les 5 chunks les plus proches (similarité cosinus) |
| **Augmented** | consignes + événements trouvés + date du jour + question |
| **Generation** | le LLM écarte les événements hors sujet et rédige la réponse |

---

## 3. Architecture en couches

Chaque couche n'appelle que celle du dessous, à travers son **interface**.
Deux entrées (API REST et console), la couche service, puis les couches
techniques dans le sens où circulent les données. Le modèle est transverse.

![Architecture en couches](docs/architecture_couches.svg)

| Couche | Dossier | Implémentations |
|---|---|---|
| Modèle | `model/` | `AgendaEvent`, `Chunk`, `SearchResult`, `ChatbotAnswer`, `Period`, `SystemMetadata` (immuables) |
| Extraction | `extraction/` | API Open Agenda, fichier JSON local |
| Chunking | `chunking/` | `RecursiveCharacterTextSplitter` (LangChain) + nettoyage HTML |
| Embedding | `embedding/` | Ollama `bge-m3`, Mistral `mistral-embed` |
| Storage | `storage/` | FAISS, PostgreSQL + pgvector |
| Service | `service/` | indexation, recherche, chatbot, métadonnées |
| ↳ détail du chatbot | `period/` | règles en Python, LLM |
| Configuration | `config.py` | settings, factory functions, logging |
| Entrées | `web/`, `api.py`, `main.py` | FastAPI, console |

- **Injection par le constructeur** : `config.py` est le **seul** fichier qui
  connaît les implémentations.
- **Interfaces** `abc.ABC` : une implémentation incomplète ne peut pas être créée.
- **Tests** : chaque dépendance est remplacée par un faux écrit à la main (`tests/fakes.py`).

### Changer d'implémentation

| Variable du `.env` | Défaut | Autres valeurs | Prérequis |
|---|---|---|---|
| `EVENTS_SOURCE` | `file` | `api` | — |
| `EMBEDDER` | `ollama` (`bge-m3`) | `mistral` | `MISTRAL_API_KEY` |
| `VECTOR_STORE` | `faiss` | `postgres` | `docker compose up -d postgres` |
| `LLM` | `ollama` (`qwen2.5:7b`) | `mistral`, `thaura` | `MISTRAL_API_KEY` ou `THAURA_API_KEY` |
| `PERIOD_EXTRACTOR` | `rules` | `llm` | — |
| `RAGAS_LLM` | `thaura` | `mistral`, `ollama` | juge de l'évaluation (§7) ; `THAURA_API_KEY` |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `WARNING` | — |

> Changer d'embedder impose de relancer `uv run puls index` : les vecteurs de
> deux modèles ne sont pas comparables.

---

## 4. Choix techniques

| Choix | Pourquoi |
|---|---|
| **Streaming** des pages de l'API | mémoire limitée à une page, quel que soit le volume |
| **Chunks de 800 caractères**, overlap de 100, **en-tête répété** (titre, dates, lieu, public, prix) | recherche précise ; chaque chunk garde le contexte de son événement |
| **Batching** de 64 chunks | moins d'appels à l'embedder |
| **Ajout atomique** dans la base | une erreur n'ajoute rien |
| **Prompt strict**, `temperature=0` | pas d'invention, réponses stables |
| **Réponse structurée** (texte, sources, période) | le client affiche titre, dates et lien |
| **Route synchrone** (`def`) | FastAPI l'exécute dans un thread : le serveur reste disponible pendant l'appel au LLM |
| **Date du jour injectable** | tests et évaluation reproductibles |

Données : jeu OpenDataSoft `evenements-publics-openagenda`, Essonne, du
1er juin 2026 au 30 juin 2027 : 2 006 événements, 2 857 chunks.

---

## 5. API REST

| Méthode | Chemin | Rôle |
|---|---|---|
| `POST` | `/ask` | question → réponse, sources et période en JSON |
| `POST` | `/rebuild` | vide la base et réindexe (~1 minute) ; `409` si déjà en cours |
| `GET` | `/metadata` | configuration du RAG et nombre de chunks |
| `GET` | `/health` | le serveur répond |
| `GET` | `/docs` | documentation Swagger |

```bash
curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Un concert ce week-end ?"}'
```

```json
{
  "answer": "Un concert est prévu ce week-end :\n\n- **So Floyd, From Pompeii To Pulse**\n  - **Dates :** Dimanche 13 décembre 2026, 18h30\n  - **Lieu :** Arènes de Grand Paris Sud, 2, rue Eugène Thomas, 91000 Évry…",
  "sources": [
    {"event_uid": "55246291", "title": "So Floyd, From Pompeii To Pulse", "city": "Évry",
     "daterange": "Dimanche 13 décembre, 18h30",
     "url": "https://openagenda.com/unidivers-oui-sortir/events/so-floyd-from-pompeii-to-pulse-1287684", "score": 0.605}
  ],
  "period": {"start": "2026-12-12", "end": "2026-12-13"}
}
```

Codes : `200` ; `422` si le corps est invalide ou la question vide (le chatbot
n'est pas appelé) ; `409` pour un second `/rebuild` ; `500` si le LLM ou la
source est indisponible.

---

## 6. Tests

| Type | Nombre | Ce qui est vérifié |
|---|---|---|
| **Unitaires** | 315 | chaque classe seule, ses dépendances remplacées par des faux ; en 3 s, sans réseau |
| **Intégration** (`-m integration`) | 28 | Open Agenda, Ollama, Thaura et une base PostgreSQL de test (`puls_events_test`) |
| **Contrat** | 12 × 2 | les mêmes tests sur FAISS et sur PostgreSQL |
| **API lancée** (`scripts/api_test.py`) | 16 | vraies requêtes HTTP : `/health`, `/metadata`, 13 questions, question vide → `422` |

```bash
uv run python scripts/api_test.py                                  # http://127.0.0.1:8000
uv run python scripts/api_test.py http://localhost:8000 --rebuild  # réindexe d'abord
```

---

## 7. Évaluation (Ragas)

[Ragas](https://docs.ragas.io/) fait noter chaque réponse entre 0 et 1 par un
LLM « juge » (choisi par `RAGAS_LLM`, différent du chatbot).

```bash
uv run pytest -m evaluation -s
```

- **Jeu de test** (`tests/evaluation/dataset.json`) : 18 questions annotées à
  la main, 12 thématiques et 6 datées, dont 3 sans bonne réponse. Date de
  référence fixe (10 décembre 2026).
- **Historique** : chaque essai est gardé dans `data/evaluation/`, avec ses paramètres.

Résultats du 11 décembre 2026 (`qwen2.5:7b`, `bge-m3`, FAISS, juge Thaura) :

| Métrique | Partie évaluée | 12 thématiques | 6 datées |
|---|---|---|---|
| `faithfulness` | génération : rien d'inventé | 0,73 | 0,47 |
| `answer_relevancy` | génération : répond à la question | 0,66 | 0,68 |
| `context_precision` | recherche : chunks utiles en tête | 0,92 | 0,83 |
| `context_recall` | recherche : information attendue présente | 0,84 | 0,67 |
| `retrieval_recall` (sans LLM) | recherche : événements attendus retrouvés | **1,00** | 0,80 |

- **La recherche est le point fort** : tous les événements thématiques attendus sont retrouvés.
- **Le chatbot n'invente pas** : hors sujet ou hors période, il dit qu'il n'a rien trouvé.
- **Limite de `qwen2.5:7b` sur le passé** : pour « le week-end dernier », le bon
  événement est dans les sources, mais le LLM répond qu'il n'a rien trouvé.