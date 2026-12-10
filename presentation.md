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
