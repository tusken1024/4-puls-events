# Puls-Events — assistant RAG des événements culturels

Assistant qui répond en français à des questions sur les événements culturels
de l'Essonne, à partir des données publiques **Open Agenda**.

Il repose sur le principe du **RAG** (*Retrieval-Augmented Generation*) : on
retrouve d'abord les événements pertinents dans une base vectorielle, puis un
LLM rédige la réponse **uniquement** à partir de ces événements.

> **État actuel** : indexation, recherche sémantique, chatbot (`ask`), API REST
> (`serve`) et évaluation avec Ragas sont en place. Le chatbot ne gère pas
> encore la date du jour ni l'historique de conversation (voir §9).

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

Puis :

```bash
uv run puls export
```

```bash
uv run puls index
```

```bash
uv run puls ask "un concert de jazz ce week-end ?"
```

| Commande | Rôle |
|---|---|
| `uv run puls export` | télécharge les événements de l'API dans `data/events.json` |
| `uv run puls index` | découpe, vectorise et stocke tous les événements (réindexation complète) |
| `uv run puls search "…"` | recherche sémantique seule : affiche les passages les plus proches |
| `uv run puls ask "…"` | réponse du chatbot, avec la liste des événements sources |
| `uv run puls serve` | démarre l'API REST : http://127.0.0.1:8000/docs |
| `uv run pytest` | tests unitaires |
| `uv run pytest -m integration` | tests d'intégration (réseau, Ollama, PostgreSQL) |
| `uv run pytest -m evaluation -s` | évaluation de la qualité du chatbot avec Ragas |
| `docker compose up -d` | démarre PostgreSQL + pgvector (facultatif) |

---

## 2. Fonctionnement

Deux temps : on **indexe** une fois, puis on **interroge** autant qu'on veut.

```
INDEXATION (uv run puls index)
  Open Agenda ─► événements ─► découpage en chunks ─► vectorisation ─► stockage dans base vectorielle

QUESTION (uv run puls ask "…"  ou  POST /ask)
  question ─► vecteur ─► 5 passages les plus proches ─► prompt ─► LLM ─► réponse + sources
```

| Étape du RAG | Ce qui se passe |
|---|---|
| **Retrieval** (recherche) | la question est vectorisée ; la base renvoie les 5 plus proches (similarité cosinus) |
| **Augmented** (prompt) | consignes + événements trouvés + question |
| **Generation** (réponse) | le LLM écarte les événements hors sujet et rédige la réponse, sans rien inventer |

**Pourquoi un LLM, si la recherche trouve déjà les événements ?** La recherche
renvoie des passages *qui ressemblent* à la question, pas une réponse : une
question sur un « concert de jazz » peut ramener un atelier d'éveil musical qui
contient le mot « jazz ». La recherche apporte les **faits**, le LLM apporte la
**compréhension** et la **formulation**.

---

## 3. Architecture en couches

Chaque couche a une responsabilité unique. Les couches techniques sont
définies par une **interface** avec une ou plusieurs **implémentations** ; les
couches du dessus ne connaissent que ces interfaces.

```
                      main.py   (ligne de commande)
                         │   └─ serve ─► api.py ─► web/ChatbotRoute        ← WEB
                         │
                      config.py (lit le .env et assemble les objets)
                         │
        ┌────────────────┴────────────────┬──────────────────────┐
        │                                 │                      │
   IndexingService                   SearchService ◄────── ChatbotService   ← SERVICE
        │                                 │                      └─► LLM (Ollama, Mistral, Thaura)
        ├─► AgendaEventSource             │                   ← EXTRACTION
        ├─► Chunker                       │                   ← DÉCOUPAGE
        ├─► Embedder ◄────────────────────┤                   ← VECTORISATION
        └─► VectorStore ◄─────────────────┘                   ← STOCKAGE

   model/ : AgendaEvent, Chunk, SearchResult, ChatbotAnswer — couche transverse
```

| Couche | Dossier | Rôle | Implémentations |
|---|---|---|---|
| Modèle | `model/` | objets de données immuables | `AgendaEvent` (les champs de l'API), `Chunk`, `SearchResult`, `ChatbotAnswer` |
| Extraction | `extraction/` | lire les événements | API Open Agenda, ou fichier JSON local |
| Découpage | `chunking/` | transformer un événement en passages | découpeur récursif LangChain + nettoyage HTML |
| Vectorisation | `embedding/` | transformer un texte en vecteur | Ollama `bge-m3` (local), Mistral `mistral-embed` (API) |
| Stockage | `storage/` | stocker et rechercher les vecteurs | FAISS (fichiers locaux), PostgreSQL + pgvector |
| Service | `service/` | orchestrer les couches | indexation, recherche, chatbot |
| Web | `web/`, `api.py` | exposer le chatbot en HTTP | FastAPI |
| Configuration | `config.py` | choisir et assembler les implémentations | — |

**Principes :**
- **Injection par le constructeur** : chaque classe reçoit ses dépendances ;
  `config.py` est le **seul** fichier qui connaît les implémentations.
- **Interfaces explicites** (`abc.ABC`) : une implémentation incomplète ne peut pas être instanciée.
- **Testabilité** : chaque couche se teste avec des mocks

### Changer d'implémentation

Tout se règle dans `.env` :

| Variable | Valeurs | En plus dans `.env` |
|---|---|---|
| `EVENTS_SOURCE` | `file` (défaut), `api` | — |
| `EMBEDDER` | `ollama` (défaut), `mistral` | `MISTRAL_API_KEY` pour Mistral |
| `VECTOR_STORE` | `faiss` (défaut), `postgres` | base démarrée avec `docker compose up -d` |
| `LLM` | `ollama` (défaut, `qwen2.5:7b`), `mistral`, `thaura` | `MISTRAL_API_KEY` ou `THAURA_API_KEY` |
| `RAGAS_LLM` | `mistral` (défaut), `ollama`, `thaura` | juge de l'évaluation (§8) |
| `LOG_LEVEL` | `INFO` (défaut), `DEBUG`, `WARNING` | — |

> Changer d'embedder impose de relancer `uv run puls index` : les vecteurs de
> deux modèles différents ne sont pas comparables.

---

## 4. Choix techniques

| Choix | Où | Pourquoi |
|---|---|---|
| **Lecture paresseuse** (générateur `yield`) | extraction | Les pages de l'API ne sont demandées qu'au fur et à mesure : l'utilisation de la mémoire reste limitée, quel que soit le nombre d'événements |
| **Création paresseuse** (*lazy loading*) du client Mistral | embedding | Son constructeur télécharge un tokenizer : il n'est créé qu'au premier appel, pour que le démarrage et les tests ne dépendent pas du réseau |
| **Traitement par lots** de 64 passages | indexation | Un appel au modèle d'embedding par lot limite le nombre de requete et diminue le temps de traitement |
| **Passages de 800 caractères** (chevauchement 100) | découpage | Assez courts pour une recherche précise, sous la limite du modèle (bge-m3 tronque sans erreur au-delà de 2 048 tokens) |
| **En-tête répété** dans chaque passage (titre, dates, lieu, statut, public, prix) | découpage | Un chunck inclut le contexte ou son événement; le statut « Annulé » évite de recommander un événement annulé |
| **Ajout tout ou rien** | stockage | Une erreur (doublon, mauvaise dimension) n'ajoute rien ; en PostgreSQL, grâce à une transaction |
| **Prompt strict** + `temperature=0` | chatbot | Répondre uniquement à partir des événements fournis, avec des réponses stables |
| **Réponse structurée** (texte + sources) | chatbot, API | Le client affiche titre, dates et lien |
| **Route `def` et non `async def`** | API | l'appel au LLM est bloquant : FastAPI l'exécute dans un thread séparé, le serveur reste disponible |
| **Logs** (module standard `logging`) | services | niveau réglé par `LOG_LEVEL` ; les logs vont sur la sortie d'erreur, séparés des résultats |

### FAISS ou PostgreSQL ?

Les deux bases sont interchangeables : sur 6 questions, elles renvoient les
5 mêmes passages dans le même ordre, avec des scores identiques à 10⁻⁷ près.

| | FAISS | PostgreSQL + pgvector |
|---|---|---|
| Recherche (4 126 passages, données précédentes) | ~1 ms | ~38 ms |
| Taille | 21 Mo (`data/faiss/`) | 27 Mo (table `event_chunks`) |
| À choisir pour | démo, dev, sans serveur | données partagées, requêtes SQL, production |

Indexation complète avec Ollama : 2 006 événements, 2 857 chunk, **53 s**.
Le temps est passé dans le modèle d'embedding, pas dans la base.

---

## 5. Données

- **Source** : jeu de données OpenDataSoft `evenements-publics-openagenda`,
  filtré sur l'Essonne et sur une **période fixe**, du 1er juin 2026 au
  30 juin 2027 (événements qui ont lieu, au moins en partie, pendant cette
  période) : environ 6 mois de passé et 6 mois de futur autour de
  mi-décembre 2026. Une période fixe, et non relative à la date du jour,
  garantit que deux réindexations donnent les mêmes données.
- **Répartition** : la majorité des événements sont dans le passé (pic en
  septembre 2026, rentrée culturelle). Le futur est peu rempli, car les
  organisateurs publient leurs événements sur Open Agenda quelques semaines
  avant leur date : réindexer régulièrement pour l'enrichir.
- **Pagination** : 100 événements par page, tri stable pour éviter doublons et
  oublis entre pages.
- **Travail hors ligne** : `export` sauvegarde les données brutes dans
  `data/events.json`, relues ensuite avec `EVENTS_SOURCE=file`.

Exemple de passage indexé :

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
| `GET` | `/health` | vérifie que le serveur répond |
| `GET` | `/docs` | documentation interactive, générée automatiquement par FastAPI |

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

| Cas | Code HTTP |
|---|---|
| question valide | `200` |
| corps invalide (champ manquant, mauvais type, question vide) | `422`, sans appeler le chatbot |
| problème interne | `500` |

---

## 7. Tests

```bash
uv run pytest            # 183 tests unitaires, en 2 secondes, sans réseau
```

| Type | Nombre | Ce qui est vérifié |
|---|---|---|
| **Unitaires** | 183 | Chaque couche isolée, avec des Fake (LLM, embedder, connexion, endpoint HTTP) |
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
- ✅ vraie API Open Agenda : 2 006 événements sur la période (10 décembre 2026) ;
- ✅ contrat de stockage sur la vraie base PostgreSQL + pgvector ;
- ✅ Ollama `bge-m3` : « Où écouter de la musique ? » est plus proche de
  « Concert de jazz » que de « Exposition de peinture », sans mot commun ;
- ✅ chatbot avec Ollama et avec Thaura : la réponse cite une ville connue
  uniquement grâce à l'événement placé dans le prompt ;
- ❌ API Mistral : `402 Payment Required` (compte sans crédit).

---

## 8. Évaluation du chatbot (Ragas)

[Ragas](https://docs.ragas.io/) mesure la qualité d'un RAG : un LLM « juge »
lit la question, les passages trouvés, la réponse du chatbot et la réponse
attendue, puis attribue des notes entre 0 et 1. C'est une **mesure**, pas un
test qui réussit ou échoue.

```bash
RAGAS_LLM=thaura uv run pytest -m evaluation -s
```

- **Jeu de test** (`tests/evaluation/dataset.json`) : 12 questions annotées à
  la main (réponse attendue + événements attendus), dont 2 dont la bonne
  réponse est « aucun événement » (hors sujet, événement hors période).
  Les questions couvrent toute la période, passé et futur (juin 2026 → mai
  2027). À reconstruire à chaque changement de période : un événement sorti
  de la période ne peut plus être retrouvé.
- **Juge** : choisi par `RAGAS_LLM`, indépendamment du LLM du chatbot.
- **Chaque essai est conservé** dans `data/evaluation/`, sans écraser les
  précédents :

| Fichier | Contenu |
|---|---|
| `ragas_results_2026-12-09_14h05.csv` | détail de l'essai : une ligne par question (réponse, passages, notes) |
| `ragas_history.csv` | une ligne par essai : date, paramètres et moyennes, pour comparer les essais |

Paramètres enregistrés : modèle du chatbot, modèle juge, embedder, base,
nombre de passages (`top_k`), taille des passages, empreinte du prompt (elle
change dès que le texte du prompt change) et nombre de questions.

| Métrique | Question posée | Partie évaluée |
|---|---|---|
| `faithfulness` | la réponse n'affirme-t-elle que ce qui est dans les passages ? | génération |
| `answer_relevancy` | la réponse traite-t-elle la question ? | génération |
| `context_precision` | les passages utiles sont-ils en tête ? | recherche |
| `context_recall` | les passages contiennent-ils l'information attendue ? | recherche |
| `retrieval_recall` (maison, sans LLM) | part des événements attendus retrouvés | recherche |

### Résultats (10 décembre 2026)

Données du 1er juin 2026 au 30 juin 2027 (2 006 événements), chatbot Ollama
`qwen2.5:7b`, embedder `bge-m3`, base FAISS, juge Thaura (essai
`2026-12-10_12h28`) :

| Métrique | Moyenne |
|---|---|
| faithfulness | 0,77 |
| answer_relevancy | 0,80 |
| context_precision | 0,91 |
| context_recall | 0,88 |
| retrieval_recall | 1,00 |

| Constat | Explication |
|---|---|
| **La recherche est le point fort** | les 10 questions qui attendent des événements les retrouvent tous (`retrieval_recall` = 1), dans le passé comme dans le futur ; les moyennes de précision et de rappel sont tirées vers le bas par la question hors sujet, notée 0 par construction |
| **Le chatbot reste dans son rôle** | hors sujet (« capitale du Japon ? ») ou événement hors période (Dumbo, février 2026) : il répond qu'il n'a rien trouvé, sans inventer |
| **Réponse incomplète sur plusieurs événements** | pour le concert du Val Fleury (4 groupes, 4 événements), la réponse n'en cite que 3 (`context_recall` = 0,6) |
| **`answer_relevancy` plus faible sur les listes** | quand le chatbot répond par une liste (« Voici les événements… ») plutôt que par une phrase, la note baisse (0,54 pour le ciné-concert) |
| **Variabilité du juge** | deux exécutions varient de quelques centièmes : comparer les tendances avec le même juge |

L'essai précédent (`2026-12-09_13h03` : 0,68 / 0,72 / 0,83 / 0,86 / 1,00)
portait sur l'ancienne période et un autre jeu de questions : les chiffres ne
se comparent pas directement.

**Difficultés rencontrées :** Ragas remplace silencieusement les erreurs du
juge par des notes vides ; le juge est donc vérifié avant l'évaluation, pour
qu'une clé invalide ou un compte sans crédit échoue tout de suite avec un
message clair. Les appels parallèles au juge sont limités pour éviter les
erreurs de débit (`429`).

---

## 9. Limites et prochaines étapes

| Limite actuelle | Prochaine étape |
|---|---|
| le chatbot ne connaît pas la date du jour | ajouter la date dans le prompt et écarter les événements passés |
| pas d'historique : « et le dimanche ? » perd le contexte | mémoriser la conversation |
| `faithfulness` moyen (0,68) | ajuster le prompt et comparer les essais dans `ragas_history.csv` |
| critères (ville, dates, âge) traités uniquement par la recherche sémantique | extraire ces filtres de la question avant la recherche |
| 12 questions d'évaluation | enrichir le jeu de test et le relancer après chaque changement |
| lancement manuel de l'API | image Docker « clé en main » |
