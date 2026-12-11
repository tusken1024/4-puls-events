# Reste à faire

Mis à jour le 11 décembre 2026, d'après la mission, la fiche d'auto-évaluation
et les points validés avec le mentor.

## À faire

- [ ] **Commit** de la gestion des dates (code, tests, jeu Ragas, `api_test.py`, README, rapport, notes)
- [ ] **Docker** : reconstruire l'image avec la gestion des dates (`docker compose up --build app`)
  puis relancer `uv run python scripts/api_test.py` sur le conteneur
- [ ] **Présentation** : relire les diapos ([Puls Events](https://claude.ai/artifact/HvMZCv3QN9LstGEWJB1p8Q),
  15 diapos + 4 annexes, plan et durées dans `presentation.md`) et répéter en 15 min chrono
- [ ] **Démo en direct** : choisir 2 ou 3 scénarios réalistes, sans dépendre d'internet
  (par exemple « un concert ce week-end ? », « un festival de musique à Bièvres le mois dernier ? ») ;
  la sortie de `api_test.py` est en annexe en cas de panne

## Optionnel

- [ ] Ragas : comprendre la baisse d'`answer_relevancy` sur les 12 questions thématiques
  (0,80 → 0,66) depuis l'ajout de la date du jour dans le prompt
- [ ] Évaluation manuelle « correcte / partiellement correcte / incorrecte » des 18 réponses
- [ ] Questions au passé : `qwen2.5:7b` répond « rien trouvé » alors que le bon événement est dans les sources
  (« le week-end dernier ») ; essayer un modèle plus gros ou présenter directement les événements filtrés
- [ ] Filtre par âge (« sortie pour enfants »)
- [ ] Dates : filtrer dans la base plutôt que sur 10 candidats, et sur les séances (`timings`)
  des événements récurrents plutôt que sur la première et la dernière date
- [ ] Préparer la réponse orale sur « LangChain pour interagir avec Faiss » (rapport §2.5)

## Abandonné (validé avec le mentor)

- Essai réel avec Mistral : remplacé par Thaura et Ollama ; les implémentations
  Mistral (embedder et LLM) restent dans le code
- `requirements.txt` : `uv` (`pyproject.toml`, `uv.lock`) suffit
- Pipeline CI : `uv run pytest`, documenté dans le README, suffit
- Authentification de `/rebuild` : citée seulement en perspective

## Fait

- [x] Données Open Agenda (Essonne, moins d'un an) : extraction, nettoyage, découpage
- [x] Index FAISS avec métadonnées ; PostgreSQL + pgvector en alternative
- [x] Chatbot RAG avec LangChain (Ollama, Thaura, Mistral)
- [x] API FastAPI : `/ask`, `/rebuild`, `/metadata`, `/health`, Swagger, erreurs `422` et `409`
- [x] Scripts : `scripts/build_index.sh` (index) et `scripts/api_test.py` (test de l'API lancée)
- [x] Jeu de test annoté (18 questions, dont 6 datées) et évaluation Ragas automatisée, avec historique
- [x] Gestion des dates : période comprise par des règles (défaut) ou par le LLM (`PERIOD_EXTRACTOR`),
  comparées sur 41 questions (`scripts/compare_period_extractors.py`) ; filtre de la recherche,
  date du jour et période dans le prompt, période renvoyée par l'API
- [x] `scripts/api_test.py` : 13 questions (musique, famille, dates passées et futures, sans réponse)
- [x] Docker : `Dockerfile`, service `app` dans `docker-compose.yml`, index construit au premier démarrage, vérifié avec `scripts/api_test.py`
- [x] Tests unitaires (315), d'intégration (28) et de contrat
- [x] Rapport technique avec schémas UML (`rapport_technique.md`)
- [x] README et notes de soutenance (`presentation.md`)
- [x] Première version des diapos (objectif, RAG expliqué simplement, données, architecture, dates,
  modèles, API et Docker, évaluation, résultats, tests, démo, perspectives), avec notes orales
