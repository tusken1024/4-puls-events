# Puls Events — préparation de la soutenance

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

**Constats détaillés** (essai `2026-12-10_12h28`) :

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
