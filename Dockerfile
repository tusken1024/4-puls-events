# Image de l'API Puls Events.
#   docker compose up --build app     (voir docker-compose.yml)
FROM python:3.12-slim

# uv : un seul binaire, copié depuis son image officielle.
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv

WORKDIR /app

# UV_COMPILE_BYTECODE : précompile les .py (démarrage plus rapide) ;
# UV_NO_CACHE : pas de cache de téléchargement dans l'image ;
# PYTHONUNBUFFERED : logs affichés immédiatement par « docker logs ».
ENV UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1

# 1. Dépendances seules (sans le code, sans les outils de test) : cette couche
#    reste en cache tant que pyproject.toml et uv.lock ne changent pas.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Le code, puis installation du projet (commande « puls »).
COPY README.md ./
COPY puls_events ./puls_events
RUN uv sync --frozen --no-dev

COPY scripts/docker_entrypoint.sh ./scripts/

# Les commandes de l'environnement virtuel (puls, python) sont dans le PATH.
ENV PATH="/app/.venv/bin:$PATH"

# Utilisateur sans droits d'administration ; data/ reçoit l'export et l'index.
RUN useradd --create-home --uid 1000 app && mkdir -p data && chown app:app data
USER app

EXPOSE 8000
CMD ["./scripts/docker_entrypoint.sh"]
