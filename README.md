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
| `uv run python scripts/compare_period_extractors.py` | compare les extracteurs de période, règles et LLM (§2) |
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
  question ─► période (LLM) ─► vectorisation ─► chunks les plus proches ─► filtre sur la période
           ─► prompt (avec la date du jour) ─► LLM ─► réponse + sources + période comprise
```

| Étape du RAG | Ce qui se passe |
|---|---|
| **Retrieval** (recherche) | la question est vectorisée ; la base renvoie les 5 chunks les plus pertinents|
| **Augmented** (prompt) | consignes + événements trouvés + question |
| **Generation** (réponse) | le LLM écarte les événements hors sujet et rédige la réponse |

### Questions avec une date

« Un concert **ce week-end** ? », « une sortie en famille **demain** ? »,
« un festival **le mois dernier** ? » : la recherche sémantique seule ne sait
pas comparer des dates. Trois étapes :

1. **Comprendre la période**, au choix (`PERIOD_EXTRACTOR` dans `.env`) :
   - `rules` (défaut) : des règles écrites en Python reconnaissent les
     expressions courantes (« demain », « hier », « ce week-end », « la semaine
     prochaine », « dans 5 jours », « il y a 3 semaines », « samedi dernier »,
     « le 20 décembre », « du 12 au 14 décembre », « en janvier », « à Noël »…),
     sans appel au LLM ;
   - `llm` : le LLM reçoit la question, la date du jour et les périodes
     usuelles déjà calculées par le code (« ce week-end » = samedi 12 →
     dimanche 13 décembre…) ; il répond par un JSON `{"start", "end"}`.

   Sans date dans la question : pas de période. Une borne peut manquer :
   « avant Noël » commence aujourd'hui, « à partir du 20 décembre » n'a pas
   de fin (`9999-12-31`, la plus grande date de Python).
2. **Filtrer** : parmi les 10 chunks les plus proches, la recherche garde ceux
   dont l'événement a lieu pendant la période (dates `firstdate_begin` et
   `lastdate_end` des métadonnées), puis les 5 premiers.
3. **Répondre** : le prompt du chatbot contient la date du jour et la période
   demandée ; si aucun événement ne correspond, la réponse le dit (« … pendant
   la période demandée (du samedi 12 décembre 2026 au dimanche 13 décembre
   2026) ») sans appeler le LLM.

La période comprise est renvoyée par l'API (`period`) et affichée par
`puls ask` : on voit ce que le chatbot a compris.

**Règles ou LLM ?** `scripts/compare_period_extractors.py` pose 41 questions
aux deux extracteurs, avec une date du jour fixe (vendredi 11 décembre 2026) :

```bash
uv run python scripts/compare_period_extractors.py
```

| | Règles (`rules`, défaut) | LLM (`llm`, `qwen2.5:7b`) |
|---|---|---|
| Périodes justes, sur 41 questions | **37** | 33 |
| Temps par question | **0,2 ms** | ~4 s |
| Résultat | toujours le même | change selon la tournure et le prompt |
| Erreurs | 4 formulations libres hors des règles (« le week-end du 19 décembre », « la semaine du 14 », « le réveillon », « d'ici la fin du mois ») | calculs : « il y a 3 semaines » → 28 novembre, « le week-end prochain » → 14-15 décembre, « samedi dernier » → 2 jours ; une période inventée pour « avant le dîner » |

Les règles sont plus justes, instantanées et prévisibles : elles sont
l'implémentation par défaut. Le LLM garde l'avantage sur les formulations
libres.

---

## 3. Architecture en couches

Chaque couche n'appelle que celle du dessous, à travers son **interface**.
De haut en bas : deux entrées séparées (API REST et console), la couche
service, puis les couches techniques dans le sens où circulent les données
(extraction en bas, puis chunking, embedding, storage). Le modèle est
transverse.

![Architecture en couches](docs/architecture_couches.svg)

| Couche | Dossier | Rôle | Implémentations |
|---|---|---|---|
| Modèle | `model/` | objets de données immuables | `AgendaEvent` (les champs de l'API), `Chunk`, `SearchResult`, `ChatbotAnswer`, `Period`, `SystemMetadata` |
| Extraction | `extraction/` | lire les événements | API Open Agenda, ou fichier JSON local |
| Chunking (découpage) | `chunking/` | transformer un événement en chunks | découpeur récursif LangChain + nettoyage HTML |
| Embedding (vectorisation) | `embedding/` | transformer un texte en vecteur | Ollama `bge-m3` (local), Mistral `mistral-embed` (API) |
| Storage (stockage) | `storage/` | stocker et rechercher les vecteurs | FAISS (fichiers locaux), PostgreSQL + pgvector |
| Service | `service/` | orchestrer les couches basses | indexation, recherche, chatbot, métadonnées |
| ↳ détail du chatbot | `period/` | trouver la période mentionnée dans la question | règles en Python (défaut), LLM (le même que le chatbot) |
| Entrées | `web/`, `api.py`, `main.py` | exposer les services en HTTP et en ligne de commande | FastAPI, argparse |
| Configuration | `config.py` | choisir et assembler les implémentations | — |

**Principes :**
- **Injection par le constructeur** : chaque classe reçoit ses dépendances ;
  `config.py` est le **seul** fichier qui connaît les implémentations.
- **Interfaces explicites** (`abc.ABC`) : une implémentation incomplète ne peut pas être instanciée.
- **Testabilité** : chaque couche se teste avec des faux écrits à la main (`tests/fakes.py`)

### Changer d'implémentation

Tout se règle dans `.env` :

| Variable | Défaut | Autres valeurs | En plus dans `.env` |
|---|---|---|---|
| `EVENTS_SOURCE` | `file` | `api` | — |
| `EMBEDDER` | `ollama` (`bge-m3`) | `mistral` | `MISTRAL_API_KEY` pour Mistral |
| `VECTOR_STORE` | `faiss` | `postgres` | base démarrée avec `docker compose up -d postgres` |
| `LLM` | `ollama` (`qwen2.5:7b`) | `mistral`, `thaura` | `MISTRAL_API_KEY` ou `THAURA_API_KEY` |
| `PERIOD_EXTRACTOR` | `rules` | `llm` | — |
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
| **Période comprise par des règles** (défaut), ou par le LLM | période | Les règles sont plus justes (37/41 contre 33/41) et instantanées ; avec le LLM, les calculs de dates restent faits par le code, où un modèle 7B se trompe |
| **Filtre de dates sur 10 candidats** | recherche | Simple et rapide ; seuls les événements de la période arrivent au LLM, qui ne rejuge pas leurs dates |
| **Date du jour injectable** (`today`) | chatbot | Tests et évaluation reproductibles, à une date fixe |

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
  "answer": "Je vous propose la Soirée jazz manouche, samedi 12 décembre à Brunoy…",
  "sources": [
    {"event_uid": "jazz", "title": "Soirée jazz manouche", "city": "Brunoy",
     "daterange": "samedi 12 décembre, 20h30", "url": "https://openagenda.com/jazz", "score": 0.83}
  ],
  "period": {"start": "2026-12-12", "end": "2026-12-13"}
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
(`uv run puls serve`, ou le conteneur) : endpoints techniques, puis 13
questions (musique, famille, patrimoine, exposition, atelier, dates passées et
futures, questions sans réponse). Pour chacune, il vérifie la source attendue,
la période comprise ou le refus. Code de sortie 1 si une vérification échoue.

```bash
uv run python scripts/api_test.py                                  # http://127.0.0.1:8000
uv run python scripts/api_test.py http://localhost:8000 --rebuild  # réindexe d'abord
```

```
✅ GET  /health
✅ GET  /metadata  2857 chunks, ollama/bge-m3, ollama/qwen2.5:7b, faiss
✅ POST /ask [musique] « Un concert de jazz à Bièvres ? »  3 sources, 1re : Concert de jazz (3.3 s)
✅ POST /ask [musique] « Un concert en hommage à Bob Marley ? »  3 sources, 1re : GROUNDATION - A TRIBUTE TO BOB MARLEY (3.7 s)
✅ POST /ask [famille] « Un ciné-concert pour les tout-petits ? »  2 sources, 1re : Bricolo, ciné-concert pour les tout-petits au Théâtre Paul B (Massy) (5.0 s)
✅ POST /ask [famille] « Une soirée en famille pour observer les étoiles ? »  5 sources, 1re : Nuit des étoiles : conférence et observation du ciel (3.3 s)
✅ POST /ask [patrimoine] « Peut-on visiter le château de Courances ? »  4 sources, 1re : Visite guidée du château de Courances (5.7 s)
✅ POST /ask [exposition] « Une exposition sur Pieter Coecke van Aelst ? »  5 sources, 1re : Exposition "(Re)découvrir l'art de Pieter Coecke van Aelst : vierge au perroquet" (3.8 s)
✅ POST /ask [atelier] « Un atelier pour comprendre comment fonctionne un appareil photo ? »  5 sources, 1re : Fête de la Science - Anatomie d’un appareil photo (3.4 s)
✅ POST /ask [date] « Quels concerts au Paul B à Massy en janvier 2027 ? »  3 sources, 1re : Pelouse Extended, période 2027-01-01 → 2027-01-31 (6.0 s)
✅ POST /ask [date] « Un concert ce week-end ? »  1 sources, 1re : So Floyd, From Pompeii To Pulse, période 2026-12-12 → 2026-12-13 (3.8 s)
✅ POST /ask [date] « Une randonnée la semaine prochaine ? »  3 sources, 1re : Rando-resto — Paris, période 2026-12-14 → 2026-12-20 (6.1 s)
✅ POST /ask [date] « Un festival de musique à Bièvres le mois dernier ? »  1 sources, 1re : 13e festival « Les musicales d’automne », période 2026-11-01 → 2026-11-30 (5.9 s)
✅ POST /ask [sans réponse] « Quelle est la capitale du Japon ? »  4 sources, 1re : Capitales du "Musical" - Concert photographique (3.3 s)
✅ POST /ask [sans réponse] « Où voir Dumbo au cinéma avec des enfants ? »  4 sources, 1re : Visite du théâtre en famille (2.5 s)
✅ POST /ask (question vide → 422)

16/16 vérifications réussies

Tout est OK.
```

---

## 7. Tests

```bash
uv run pytest            # 315 tests unitaires, en 3 secondes, sans réseau
```

| Type | Nombre | Ce qui est vérifié |
|---|---|---|
| **Unitaires** | 315 | Chaque couche isolée, avec des Fake (LLM, embedder, connexion, endpoint HTTP) |
| **Intégration** (`-m integration`) | 28 | Vraie API Open Agenda, Vrai Ollama, Vraie base PostgreSQL, Vrais LLM |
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
| période | chaque règle (jours, week-ends, semaines, mois, durées, jours de la semaine, dates, périodes ouvertes, questions sans date) ; lecture du JSON du LLM (réponse illisible → pas de filtre) ; calculs partagés (changement d'année, février) |
| service | orchestration de l'indexation ; contenu du prompt (date du jour, période) ; filtre de dates ; sources sans doublon ; aucun appel au LLM si rien n'est trouvé |
| web | codes HTTP, format JSON, documentation OpenAPI |
| configuration | bon paramètre → bonne implémentation ; clé manquante → erreur claire |

**Résultats des tests d'intégration :**
- ✅ vraie API Open Agenda : 2 006 événements sur la période (10 décembre 2026)
- ✅ contrat de stockage sur la vraie base PostgreSQL + pgvector
- ✅ Ollama `bge-m3` : « Où écouter de la musique ? » est plus proche de
  « Concert de jazz » que de « Exposition de peinture », sans mot commun ;
- ✅ chatbot avec Ollama et avec Thaura : la réponse cite une ville connue
  uniquement grâce à l'événement placé dans le prompt ;
- ✅ période comprise par `qwen2.5:7b` (un vendredi) : « ce week-end », « demain »,
  « ce soir », « la semaine prochaine », « le week-end dernier », « le mois
  dernier », « il y a un mois », « en janvier », et aucune période quand la question n'en parle pas ;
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

- **Jeu de test** (`tests/evaluation/dataset.json`) : 18 questions annotées à
  la main (réponse et événements attendus) : 12 thématiques et 6 datées
  (« ce week-end », « en janvier », « le mois dernier »…), dont 3 sans bonne
  réponse (hors sujet, hors période, pas de jazz ce week-end). Les questions
  datées se lisent par rapport à une date de référence fixe (10 décembre 2026).
- **Juge** : choisi par `RAGAS_LLM`, indépendamment du LLM du chatbot.
- **Période** : les 6 questions datées reçoivent la même période avec les
  règles et avec le LLM ; les résultats ci-dessous valent pour les deux.
- **Historique** : chaque essai est conservé dans `data/evaluation/`, avec ses
  paramètres, pour comparer les essais.

| Métrique | Question posée | Partie évaluée |
|---|---|---|
| `faithfulness` | la réponse n'affirme-t-elle que ce qui est dans les chunks ? | génération |
| `answer_relevancy` | la réponse traite-t-elle la question ? | génération |
| `context_precision` | les chunks utiles sont-ils en tête ? | recherche |
| `context_recall` | les chunks contiennent-ils l'information attendue ? | recherche |
| `retrieval_recall` (maison, sans LLM) | part des événements attendus retrouvés | recherche |

### Résultats (11 décembre 2026)

2 006 événements, chatbot Ollama `qwen2.5:7b`, embedder `bge-m3`, base FAISS,
juge Thaura, 18 questions :

| Métrique | 12 thématiques | 6 datées | Ensemble |
|---|---|---|---|
| faithfulness | 0,73 | 0,47 | 0,64 |
| answer_relevancy | 0,66 | 0,68 | 0,67 |
| context_precision | 0,92 | 0,83 | 0,89 |
| context_recall | 0,84 | 0,67 | 0,78 |
| retrieval_recall | 1,00 | 0,80 | 0,93 |

- **La recherche est le point fort** : tous les événements thématiques
  attendus sont retrouvés, dans le passé comme dans le futur.
- **Les périodes sont bien comprises** : « en janvier » (janvier 2027),
  « ce week-end », « le mois dernier »…
- **Ragas a servi à corriger deux défauts** : « en janvier » compris comme
  janvier 2026 (les mois sont maintenant calculés par le code), et le LLM qui
  écartait des événements pourtant dans la période (consigne ajoutée).
- **Le chatbot n'invente pas** : hors sujet ou hors période, il répond qu'il
  n'a rien trouvé.
- **Limite de `qwen2.5:7b` sur le passé** : à « une randonnée à Massy le
  week-end dernier ? », le bon événement est dans les sources, mais le LLM
  répond qu'il n'a rien trouvé.
- **Filtre sur 10 candidats** : « un concert ce week-end ? » trouve So Floyd,
  pas Kalika (`retrieval_recall` 0,5).

---

## 9. Limites et prochaines étapes

| Limite actuelle | Prochaine étape |
|---|---|
| critères ville et âge traités uniquement par la recherche sémantique | les extraire de la question, comme la période |
| filtre de dates sur 10 candidats : « une sortie en famille demain ? » ne trouve rien, alors que des événements ont lieu ce jour-là (plus loin dans le classement) | filtrer dans la base avant la recherche (`WHERE` pgvector) |
| règles : une formulation libre non reconnue (« le week-end du 19 décembre », « le réveillon ») est traitée comme une question sans date | ajouter la règle, ou appeler le LLM seulement quand aucune règle ne reconnaît la question |
| événements récurrents filtrés sur leur première et dernière date (« Contes en couleurs », de septembre 2026 à septembre 2027, correspond à toutes les périodes) | filtrer sur les séances (`timings`) |
| `/rebuild` accessible sans authentification | protéger les routes d'administration (clé d'API) |
| 18 questions d'évaluation | enrichir le jeu de test et le relancer après chaque changement |
| `qwen2.5:7b` raisonne mal sur les dates passées (« le dimanche 6 décembre n'est pas le week-end dernier ») | modèle plus gros, ou présenter directement les événements filtrés |
| `answer_relevancy` des questions thématiques en baisse (0,80 → 0,66) depuis la date du jour dans le prompt | ajuster le prompt et comparer les essais dans `ragas_history.csv` |
