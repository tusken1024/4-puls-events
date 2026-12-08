# =============================================================================
# Image Docker de l'API REST Puls-Events (FastAPI + uvicorn).
#
# Construction en deux étapes (« multi-stage build ») :
#   1. builder : uv installe les dépendances et le projet dans /app/.venv ;
#   2. runtime : image finale, qui ne reçoit QUE ce .venv (ni uv, ni sources,
#      ni tests) : plus petite et sans outil de construction.
#
# Construire : docker build -t puls-events-api .
# Lancer     : docker compose up api        (voir docker-compose.yml)
# =============================================================================

# ---------- 1. builder ----------
FROM python:3.12-slim AS builder

# uv est copié depuis son image officielle (version identique à celle du poste).
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv

# UV_COMPILE_BYTECODE : précompile les .py en .pyc (démarrage plus rapide).
# UV_LINK_MODE=copy   : copie les fichiers dans le .venv au lieu de liens.
# UV_PYTHON_DOWNLOADS : utilise le Python de l'image, sans en télécharger un autre.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dépendances d'abord, SANS le code du projet : tant que pyproject.toml et
# uv.lock ne changent pas, Docker réutilise cette couche en cache et une
# modification du code ne réinstalle pas toutes les dépendances.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# Puis le code du projet (README.md est requis par pyproject.toml).
# --no-editable : le projet est copié dans le .venv, les sources ne sont plus
# nécessaires à l'exécution.
COPY README.md ./
COPY puls_events ./puls_events
RUN uv sync --locked --no-dev --no-editable

# ---------- 2. runtime ----------
FROM python:3.12-slim

# Utilisateur sans droits d'administration : le serveur ne tourne pas en root.
RUN useradd --create-home app

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv

# Le .venv passe en tête du PATH : la commande « 4-puls-events » est trouvée.
# PYTHONUNBUFFERED : les logs s'affichent immédiatement dans « docker logs ».
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER app

# Les données (data/events.json, data/faiss/) ne sont pas dans l'image :
# elles sont montées dans /app/data au lancement (voir docker-compose.yml).
EXPOSE 8000

# Docker interroge GET /health toutes les 30 s ; le conteneur est marqué
# « unhealthy » si l'API ne répond plus. Python sert de client HTTP (pas de curl
# dans l'image slim).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"]

# 0.0.0.0 : écoute sur toutes les interfaces, sinon l'API serait injoignable
# depuis l'extérieur du conteneur.
CMD ["4-puls-events", "serve", "--host", "0.0.0.0", "--port", "8000"]
