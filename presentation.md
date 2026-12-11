# Puls Events — préparation de la soutenance

## Plan de la présentation (15 minutes)

Consigne : 10 à 15 slides ; objectif et contexte, architecture (conteneur et
API compris), données et modèles, résultats et évaluation, perspectives, et
une explication du RAG pour un public non technique.

Présentation : [Puls Events](https://claude.ai/artifact/HvMZCv3QN9LstGEWJB1p8Q).
La durée de chaque slide est aussi dans ses notes de l'orateur.

Le cœur de la présentation : l'architecture en couches (5), les
implémentations interchangeables (6) et `config.py`, qui crée et relie les
objets (7), puis le chemin de l'indexation (8) et d'une question (9), couche par couche. Chaque slide privilégie un schéma au texte ; le détail est dans
les notes de l'orateur.

| # | Slide | Schéma | Durée |
|--:|-------|--------|------:|
| 1 | Titre | « Un Chatbot pour les sorties en Essonne » ; recherche vectorielle, LLM, couches, REST API et dockerisation | 15 s |
| 2 | Plan | frise de 8 étapes (le RAG d'abord, la démo à la fin) ; étapes 3 à 5 (couches, config.py, indexation et question) en orange | 20 s |
| 3 | Le RAG expliqué simplement | le besoin (dans les notes), puis question → chercher (similarité cosinus) → augmenter (limiter les hallucinations) → rédiger → réponse sourcée | 1 min |
| 4 | Données | Open Agenda → extraction paginée → nettoyage → chunking → embedding → storage ; Essonne, 13 mois (6 de passé, 6 à venir), 2 006 événements, 2 857 chunks | 1 min 15 |
| 5 | Architecture en couches | API et console séparées ; service ; storage, embedding, chunking, extraction empilés (extraction en bas) ; modèle transverse écrit à la verticale, sur toute la hauteur | 1 min 30 |
| 6 | Une interface, plusieurs implémentations | variable du `.env` → interface → implémentations, défaut en couleur (6 lignes) ; les interfaces rendent les tests simples à écrire | 1 min |
| 7 | config.py crée et relie les objets | `.env` → `config.py` (settings, factory functions, logging) → ordre de priorité des settings, injection par le constructeur | 1 min 15 |
| 8 | Indexation, couche par couche | console (`uv run puls index`) → IndexingService (lock, clear store) → source → chunker → embedder → base (ajout atomique) | 1 min |
| 9 | Une question, couche par couche | question sans date : ChatbotRoute → ChatbotService → SearchService → embedder → base → LLM → ChatbotAnswer | 1 min |
| 10 | Questions avec une date | interpréter → filtrer → répondre ; règles 37/41 (très rapide) contre LLM 33/41 (lent) | 1 min |
| 11 | Évaluation Ragas | 18 questions → chatbot → LLM juge (Thaura) → 5 notes ; barres thématiques / datées | 1 min 30 |
| 12 | Pyramide des tests | 315 unitaires, 28 intégration, 12 × 2 contrat, 16/16 api_test | 30 s |
| 13 | Démo | 4 questions : sens, randonnée ce week-end, passé, hors sujet | 1 min 45 |
|   | **Total** | | **13 min 20** |

**Annexes** (non chronométrées) : choix des modèles (trois duels mesurés et
l'arbitre Thaura), API REST et conteneur Docker, perspectives (index à jour,
dates par approche hybride règles puis appel d'outils, conversation), sortie
complète de `scripts/api_test.py`.

**Démo** : « Une randonnée ce week-end ? » plutôt qu'un concert. La semaine du
14 décembre, « ce week-end » devient les 19-20 décembre : aucun concert ces
jours-là dans les données, mais six randonnées. Pour la question 3, Qwen
ajoute parfois une remarque inutile sur la période ; pour la question 4, il
peut citer Tokyo, sans recommander d'événement inventé.

**Avant la soutenance** : lancer l'API (`uv run puls serve` ou
`docker compose up app`), vérifier avec `uv run python scripts/api_test.py`,
ouvrir Swagger sur `http://127.0.0.1:8000/docs`.

## Choix techniques en détail

Le README résume chaque choix en une ligne ; voici ce qu'il faut savoir
expliquer à l'oral.

**Streaming des pages** (extraction) — `fetch_records()` est un générateur
(`yield`) : une page de l'API n'est demandée que lorsque la précédente a été
consommée. La mémoire reste limitée à une page (100 événements), quel que soit
le nombre total d'événements.

**Lazy initialization du client Mistral** (embedding) — le constructeur du client
Mistral télécharge un tokenizer. Il n'est donc créé qu'au premier appel : le
démarrage de l'application et les tests ne dépendent pas du réseau.

**Batching de 64 chunks** (indexation) — les chunks sont envoyés au modèle
d'embedding par paquets de 64 : un appel par batch au lieu d'un appel par
chunk, donc moins de requêtes et une indexation plus rapide.

**Chunks de 800 caractères, overlap de 100** (chunking) — assez courts pour
que la recherche soit précise, et bien sous la limite du modèle : `bge-m3`
tronque **sans erreur** au-delà de 2 048 tokens, la fin du texte serait donc
perdue sans qu'on le sache. L'overlap évite de couper une information en deux
entre deux chunks.

**Header répété dans chaque chunk** (chunking) — titre, dates, lieu, statut,
public et prix sont recopiés en tête de chaque chunk. Un chunk retrouvé seul
garde ainsi le contexte de son événement. Le statut « Annulé » permet au
chatbot de ne pas recommander un événement annulé.

**Ajout atomique** (stockage) — un ajout est *all-or-nothing* : en cas
d'erreur (doublon, mauvaise dimension de vecteur), rien n'est ajouté. Avec
FAISS, tout est vérifié avant l'ajout ; avec PostgreSQL, grâce à une
transaction.

**Prompt strict + `temperature=0`** (chatbot) — le prompt impose de répondre
uniquement à partir des événements fournis, sinon de dire qu'on n'a rien
trouvé. `temperature=0` rend les réponses stables d'une exécution à l'autre.

**Réponse structurée** (chatbot, API) — l'API renvoie le texte de la réponse
et, à part, la liste des sources (titre, dates, lien) : le client peut les
afficher sans analyser le texte.

**Route sync** (API) — la route est déclarée avec `def` et non `async def`.
L'appel au LLM est *blocking* : avec `def`, FastAPI exécute la route dans un
threadpool, et le serveur reste disponible pour les autres requêtes pendant
l'attente. Avec `async def`, cet appel bloquerait toute la boucle
d'événements du serveur.

**Logs** (services) — module standard `logging`, niveau réglé par
`LOG_LEVEL` (`INFO` par défaut). Les logs vont sur `stderr`, les résultats
sur `stdout` : on peut rediriger l'un sans l'autre.

## Gestion des dates en détail

**Le problème** — « un concert ce week-end ? » : un vecteur ne sait pas ce
qu'est « ce week-end ». Sans filtre, le 1er résultat est un concert du
6 octobre, déjà passé.

**Les choix** :

| Choix | Pourquoi |
|---|---|
| deux extracteurs interchangeables : règles (défaut) ou LLM (`PERIOD_EXTRACTOR`) | mesurés sur les mêmes 41 questions (tableau ci-dessous) |
| les règles reconnaissent les expressions courantes par des expressions régulières, sur la question sans accents ni majuscules | justes, instantanées, testables une par une ; une règle de plus = une ligne |
| avec le LLM, les périodes usuelles sont calculées par le code et données au LLM | `qwen2.5:7b` se trompait dans les calculs : « ce week-end » du 12 au 17 décembre, « la semaine prochaine » du 18 au 24 au lieu du 14 au 20, « en janvier » en janvier 2026 au lieu de 2027 |
| un mois cité seul = l'année la plus proche | le 10 décembre, « en janvier » = janvier 2027, « en novembre » = novembre 2026 |
| filtre sur 10 candidats, puis les 5 premiers | simple, rapide, sans changer les bases ; limite assumée (voir ci-dessous) |
| chevauchement des dates (`début ≤ fin demandée` et `fin ≥ début demandé`) | une exposition d'octobre à janvier a lieu « ce week-end » |
| le prompt dit au LLM de ne pas rejuger les dates | sinon il écartait des événements pourtant dans la période (« le samedi 5 décembre est après la semaine dernière ») |
| borne manquante : début = aujourd'hui, fin = `date.max` (31/12/9999) | « à partir du 20 décembre » ou « avant Noël » gardent leur filtre ; `Period` a toujours deux bornes, donc `overlaps` ne teste jamais `None` |
| réponse illisible du LLM → pas de filtre | mieux vaut une réponse sans filtre qu'aucune réponse |
| date du jour injectable (`today`) | tests et évaluation reproductibles, à une date fixe |
| période renvoyée par l'API et affichée par `puls ask` | l'utilisateur voit ce qui a été compris |

**Limites** :

- 10 candidats seulement : « une sortie en famille demain ? » ne trouve rien,
  alors que 7 événements ont lieu ce jour-là (le premier est au 142e rang du
  classement sémantique) ; « un concert ce week-end ? » trouve So Floyd mais
  pas Kalika ;
- événements récurrents filtrés sur leur première et dernière date : « Contes
  en couleurs » (septembre 2026 → septembre 2027) correspond à toutes les
  périodes ;
- règles : une formulation libre non reconnue (« le week-end du 19 décembre »,
  « le réveillon ») est traitée comme une question sans date ; avec le LLM,
  un appel de plus par question (~4 s mesurées).

**Règles ou LLM, mesures** (`tests/period/compare_period_extractors.py`, 41
questions, vendredi 11 décembre 2026) :

| | Règles (`rules`, défaut) | LLM (`llm`, `qwen2.5:7b`) |
|---|---|---|
| Périodes justes, sur 41 questions | **37** | 33 |
| Temps par question | **0,2 ms** | ~4 s |
| Résultat | toujours le même | change selon la tournure et le prompt |
| Erreurs | 4 formulations libres hors des règles (« le week-end du 19 décembre », « la semaine du 14 », « le réveillon », « d'ici la fin du mois ») | calculs : « il y a 3 semaines » → 28 novembre, « le week-end prochain » → 14-15 décembre, « samedi dernier » → 2 jours ; une période inventée pour « avant le dîner » |

`api_test.py` passe aussi avec les règles (16/16).

**Prochaine étape** : filtrer dans la base avant la recherche (`WHERE` sur les
dates avec pgvector, ou un filtre FAISS sur les identifiants), sur les séances
(`timings`).

## FAISS ou PostgreSQL ?

Les deux bases sont interchangeables : sur 6 questions, elles renvoient les
5 mêmes chunks dans le même ordre, avec des scores identiques à 10⁻⁷ près.

Mesures du 10 décembre 2026 : 2 006 événements, 2 857 chunks, embedder Ollama
`bge-m3`.

| | FAISS | PostgreSQL + pgvector |
|---|---|---|
| Indexation complète | ~55 s | ~57 s |
| Recherche (top 5) | ~0,6 ms | ~31 ms |
| Taille | 15 Mo (`data/faiss/`) | 19 Mo (table `event_chunks`) |
| À choisir pour | démo, dev, sans serveur | données partagées, requêtes SQL, production |

Le temps d'indexation est passé dans le modèle d'embedding, pas dans la base.
De même, vectoriser la question (~350 ms) coûte bien plus que la recherche
elle-même, quelle que soit la base.

La qualité des réponses est la même avec les deux bases : voir la comparaison
Ragas ci-dessous.

## Évaluation Ragas en détail

**Jeu de test** — les questions couvrent toute la période, passé et futur
(juin 2026 → mai 2027). Il faut le reconstruire à chaque changement de
période : un événement sorti de la période ne peut plus être retrouvé.

**Fichiers conservés** dans `data/evaluation/`, sans écraser les précédents :

| Fichier | Contenu |
|---|---|
| `ragas_results_2026-12-09_14h05.csv` | détail de l'essai : une ligne par question (réponse, chunks, notes) |
| `ragas_history.csv` | une ligne par essai : date, paramètres et moyennes |

Paramètres enregistrés : modèle du chatbot, modèle juge, embedder, base,
nombre de chunks (`top_k`), taille des chunks, empreinte du prompt (elle
change dès que le texte du prompt change) et nombre de questions.

**Questions datées** (essais du 11 décembre 2026, 18 questions, date de
référence jeudi 10 décembre) :

| Essai | faithfulness | answer_relevancy | context_precision | context_recall | retrieval_recall |
|---|---|---|---|---|---|
| `11h54` : première version | 0,58 | 0,63 | 0,82 | 0,71 | 0,87 |
| `12h00` : mois calculés par le code, consigne « ne rejuge pas les dates » | 0,64 | 0,67 | 0,89 | 0,78 | 0,93 |
| `12h00`, 12 questions thématiques seules | 0,73 | 0,66 | 0,92 | 0,84 | 1,00 |
| `12h00`, 6 questions datées seules | 0,47 | 0,68 | 0,83 | 0,67 | 0,80 |

- **« en janvier »** était compris comme janvier 2026 (`retrieval_recall` 0) :
  les 12 mois sont maintenant calculés par le code (l'année la plus proche),
  la question trouve les 3 concerts de janvier 2027 ;
- **le LLM rejugeait les dates** : « Anatomie d'un appareil photo… bien que
  ses dates ne correspondent pas à votre demande », pour une question sans
  date. Consigne ajoutée : ne pas écarter un événement à cause de ses dates ;
- **limite restante, questions au passé** : « une randonnée à Massy le
  week-end dernier ? » → la bonne randonnée (dimanche 6 décembre) est dans
  les sources, mais Qwen répond « elle a eu lieu le dimanche 6 décembre, ce
  qui est après la période » (5-6 décembre). Une formulation plus insistante
  du prompt n'y change rien : c'est le raisonnement du modèle 7B sur les
  dates ;
- **filtre sur 10 candidats** : « un concert ce week-end ? » trouve So Floyd,
  pas Kalika ; « la semaine dernière » trouve Folie's, pas Gildaa
  (`retrieval_recall` 0,5) ;
- **à surveiller** : `answer_relevancy` des 12 questions thématiques passe de
  0,80 (10 décembre) à 0,66 depuis l'ajout de la date du jour dans le prompt,
  au-delà du bruit habituel du juge (~0,1).

**Constats détaillés** (essai `2026-12-10_12h28`, 12 questions, avant la
gestion des dates) :

| Constat | Explication |
|---|---|
| **La recherche est le point fort** | les 10 questions qui attendent des événements les retrouvent tous (`retrieval_recall` = 1) ; les moyennes de précision et de rappel sont tirées vers le bas par la question hors sujet, notée 0 par construction |
| **Le chatbot reste dans son rôle** | hors sujet (« capitale du Japon ? ») ou événement hors période (Dumbo, février 2026) : il répond qu'il n'a rien trouvé, sans inventer |
| **Réponse incomplète sur plusieurs événements** | pour le concert du Val Fleury (4 groupes, 4 événements), la réponse n'en cite que 3 (`context_recall` = 0,6) |
| **`answer_relevancy` plus faible sur les listes** | quand le chatbot répond par une liste (« Voici les événements… ») plutôt que par une phrase, la note baisse (0,54 pour le ciné-concert) |
| **Variabilité du juge** | une même réponse peut recevoir des notes différentes d'un essai à l'autre (voir la comparaison FAISS / PostgreSQL) : comparer des tendances, avec le même juge |

L'essai précédent (`2026-12-09_13h03` : 0,68 / 0,72 / 0,83 / 0,86 / 1,00)
portait sur l'ancienne période et un autre jeu de questions : les chiffres ne
se comparent pas directement.

**FAISS ou PostgreSQL : même qualité** — même évaluation lancée sur les deux
bases (chatbot `qwen2.5:7b`, embedder `bge-m3`, juge Thaura) :

| Métrique | FAISS (`2026-12-10_12h28`) | PostgreSQL (`2026-12-10_18h55`) |
|---|---|---|
| faithfulness | 0,77 | 0,86 |
| answer_relevancy | 0,80 | 0,81 |
| context_precision | 0,91 | 0,92 |
| context_recall | 0,88 | 0,86 |
| retrieval_recall | 1,00 | 1,00 |

- **Chunks retrouvés identiques** sur les 12 questions : les deux bases sont
  bien interchangeables.
- **Réponses du chatbot identiques**, mot pour mot : mêmes chunks et
  `temperature=0`, donc même réponse.
- **Les écarts viennent uniquement du juge** : pour une réponse identique, la
  question hors sujet obtient 0,33 puis 1,00 en `faithfulness`, le concert du
  Val Fleury 0,71 puis 1,00, le ciné-concert 0,86 puis 0,75. Le juge Thaura
  est créé sans `temperature=0` : ses verdicts gardent une part d'aléatoire.

Conclusion : la base vectorielle change la vitesse, pas la qualité ; un écart
d'environ 0,1 sur une moyenne entre deux essais relève du bruit du juge.

**Qwen 7B ou LFM 1,2B : la taille du modèle compte** — même évaluation (base
FAISS, embedder `bge-m3`, juge Thaura), seul le chatbot change ; les chunks
retrouvés sont identiques sur les 12 questions :

| Métrique | Qwen 2.5 7B (`2026-12-10_12h28`) | LFM 2.5 1.2B (`2026-12-10_19h17`) |
|---|---|---|
| faithfulness | 0,77 | 0,86 |
| answer_relevancy | 0,80 | 0,63 |
| context_precision | 0,91 | 0,89 |
| context_recall | 0,88 | 0,87 |
| retrieval_recall | 1,00 | 1,00 |

- **Il invente hors période** : à « Où voir Dumbo au cinéma avec des
  enfants ? », LFM cite un cinéma présent dans les chunks alors qu'aucune
  séance de Dumbo n'existe ; Qwen répond qu'il n'a rien trouvé.
- **Il suit mal le prompt** : pour le Val Fleury, seulement « programmé le
  dimanche 21 juin », sans lieu, groupes ni lien (`context_recall` 0,4).
- **Il répète** : le même concert Bob Marley présenté comme « plusieurs
  événements ».
- **Hors sujet, il bavarde** au lieu de dire qu'il n'a rien trouvé
  (`answer_relevancy` 0).

Pourquoi `faithfulness` monte malgré tout ? Elle vérifie que chaque
affirmation est justifiée par les chunks, pas que la réponse est complète :
une réponse très courte et vraie obtient 1. Une métrique seule ne suffit pas,
il faut la lire avec `answer_relevancy` et `context_recall`.

Conclusion : la recherche fait sa part quel que soit le modèle ; un modèle de
1,2 milliard de paramètres est trop faible pour la génération, d'où le choix
de `qwen2.5:7b`.

**bge-m3 ou nomic-embed-text : un embedder multilingue compte** — même
évaluation (base PostgreSQL, chatbot `qwen2.5:7b`, juge Thaura), seul
l'embedder change ; l'index `nomic` est dans une base séparée
(`puls_events_nomic`) pour ne pas toucher à celui de `bge-m3` :

| | bge-m3 (`2026-12-10_18h55`) | nomic-embed-text (`2026-12-10_19h28`) |
|---|---|---|
| faithfulness | 0,86 | 0,79 |
| answer_relevancy | 0,81 | 0,74 |
| context_precision | 0,92 | 0,81 |
| context_recall | 0,86 | 0,92 |
| **retrieval_recall** | **1,00** | **0,90** |
| Indexation | ~57 s | ~25 s |
| Dimension | 1 024 | 768 |

- **La recherche rate un événement** : pour « Un atelier pour comprendre
  comment fonctionne un appareil photo ? », `bge-m3` met « Anatomie d'un
  appareil photo » en 1re position ; `nomic` ne le met pas dans le top 5. Le
  chatbot répond alors qu'il n'a rien trouvé, sans inventer.
- **Pourquoi** : `nomic-embed-text` est entraîné surtout sur de l'anglais,
  `bge-m3` est multilingue. Nomic recommande aussi des préfixes
  (`search_query:`, `search_document:`) que le code n'ajoute pas.
- **Ce qui est mieux** : indexation deux fois plus rapide, vecteurs plus
  courts ; pas décisif à ce volume.
- **Prudence** : les chunks retrouvés diffèrent sur les 12 questions, les
  autres écarts mêlent effet de l'embedder et bruit du juge ;
  `answer_relevancy` utilise elle-même l'embedder.

Conclusion : `retrieval_recall`, la seule métrique déterministe, tranche en
faveur de `bge-m3` pour des événements en français. Changer d'embedder impose
de tout réindexer : vecteurs incompatibles et dimension différente.

**Difficultés rencontrées** — Ragas remplace silencieusement les erreurs du
juge par des notes vides ; le juge est donc vérifié avant l'évaluation, pour
qu'une clé invalide ou un compte sans crédit échoue tout de suite avec un
message clair. Les appels parallèles au juge sont limités pour éviter les
erreurs de débit (`429`).

## Questions probables du jury

**Pourquoi la compréhension des dates n'est-elle pas une couche ?** Elle ne
sert qu'au `ChatbotService` : c'est un détail de son implémentation, branché
par une interface (`PeriodExtractor`) pour pouvoir changer de méthode (règles
ou LLM) et la tester avec un faux. Une couche, elle, est utilisée par plusieurs
services et suit le chemin des données (extraction, chunking, embedding,
storage).

**`config.py` crée-t-il des singletons ?** Non : chaque fonction `create_xxx`
crée un nouvel objet à chaque appel. Les objets partagés sont créés une seule
fois, par un seul appel : `create_api_services` crée un embedder et une base,
et les passe à la recherche et à l'indexation. C'est indispensable avec FAISS,
dont l'index vit en mémoire : `/rebuild` doit remplir l'index que `/ask`
interroge.

**Comment ajouter une nouvelle base vectorielle ?** Une classe qui hérite de
`VectorStore` (`add`, `search`, `clear`, `count`), un `case` dans
`create_vector_store`, une valeur dans le `.env`, et les tests de contrat
lancés sur la nouvelle classe. Aucun service ne change.

**Pourquoi un LLM, si la recherche trouve déjà les événements ?** La recherche
renvoie des chunks *qui ressemblent* à la question, pas une réponse : une
question sur un « concert de jazz » peut ramener un atelier d'éveil musical qui
contient le mot « jazz ». La recherche apporte les **faits**, le LLM apporte la
**compréhension** et la **formulation**.

**Pourquoi PostgreSQL est-il 50 fois plus lent que FAISS (~31 ms contre
~0,6 ms) ?** Les deux bases font la même recherche **exacte** : elles
comparent la question aux 2 857 vecteurs, un par un. C'est pour ça qu'elles
renvoient exactement les mêmes résultats.

*Comment c'est mesuré* :
6 questions, vectorisées une seule fois, puis envoyées aux deux bases ; chaque
question est rejouée 50 fois (300 recherches par base, temps médian, sans la
vectorisation). Les questions :

1. « Un concert de jazz »
2. « Une sortie en famille ce week-end »
3. « Une exposition de peinture »
4. « Un atelier pour enfants »
5. « Une randonnée en forêt »
6. « Un spectacle de théâtre »

Pour chacune, les deux bases renvoient le même top 5, dans le même ordre, avec
des scores identiques à 10⁻⁷ près.

La différence de vitesse vient d'ailleurs :

- FAISS tourne **dans le processus Python**, en mémoire : aucun aller-retour
  réseau ;
- PostgreSQL est un **serveur à part** : chaque recherche ouvre une nouvelle
  connexion, envoie la requête SQL, puis reçoit et convertit les lignes ;
- la table n'a **pas d'index vectoriel** (HNSW) : pgvector parcourt toute la
  table à chaque recherche.

**Est-ce un problème ?** Non, à ce volume. Vectoriser la question prend
~350 ms : la recherche, même à 31 ms, reste une petite part du temps de
réponse, et le LLM prend encore bien plus.

**Comment accélérer PostgreSQL si le volume grandit ?**

- un **pool de connexions** (`psycopg_pool`), pour ne plus ouvrir une
  connexion à chaque recherche ;
- un **index HNSW** (`CREATE INDEX … USING hnsw (embedding vector_cosine_ops)`) :
  recherche approximative, beaucoup plus rapide sur des centaines de milliers
  de vecteurs, au prix de résultats parfois légèrement différents de la
  recherche exacte.

**Pourquoi des règles plutôt que le LLM pour les dates ?** Mesuré sur 41
questions : 37 justes pour les règles, 33 pour `qwen2.5:7b`. Un LLM comprend
le sens (« il y a 3 semaines » est dans le passé) mais ne calcule pas : il
prédit une date plausible (le 28 novembre au lieu de la semaine du 20). Les
règles sont aussi instantanées (0,2 ms contre ~4 s) et donnent toujours le
même résultat. Le LLM reste disponible (`PERIOD_EXTRACTOR=llm`) : il gagne sur
les formulations libres (« le réveillon », « la semaine du 14 »).

**Pourquoi des outils pour les dates ?** Les règles calculent juste mais
ratent les formulations libres (« le réveillon », « la semaine du 14 ») ; le
LLM comprend ces formulations mais se trompe dans les calculs. Avec l'appel
d'outils (`bind_tools` de LangChain), le LLM ne renvoie pas une date : il
choisit une fonction et ses paramètres (week-end, dans N jours, mois…), et le
code l'exécute. Ce serait une troisième implémentation de `PeriodExtractor`
(`PERIOD_EXTRACTOR=tools`), mesurée avec le même script sur les 41 questions.

**Et si la période n'a pas de fin (« à partir du 20 décembre ») ?** Le code
met `date.max` (31 décembre 9999) ; le LLM renvoie `"end": null`, complété de
la même façon. Sans début
(« avant Noël »), on part d'aujourd'hui : on cherche une sortie à venir, pas
tous les événements depuis 2023. `Period` a donc toujours deux bornes, et le
test de chevauchement reste le même.

**Pourquoi le chatbot dit-il « rien trouvé » pour le week-end dernier, alors
que la source est affichée ?** La recherche et le filtre ont trouvé le bon
événement ; c'est `qwen2.5:7b` qui raisonne mal sur les dates passées. Pistes :
un modèle plus gros (Mistral, Thaura), ou une réponse construite directement à
partir des événements filtrés, sans demander au LLM de juger les dates.

**Pourquoi filtrer seulement 10 candidats ?** C'est le plus simple, sans
toucher aux bases. Limite mesurée : « une sortie en famille demain ? » ne
trouve rien, alors que 7 événements ont lieu ce jour-là (le premier au 142e
rang). En production : filtre `WHERE` dans PostgreSQL avant la recherche
vectorielle.
