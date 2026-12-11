#!/usr/bin/env bash
# Construit l'index vectoriel à partir des événements Open Agenda.
#
#   ./scripts/build_index.sh             télécharge les événements s'ils sont absents, puis indexe
#   ./scripts/build_index.sh --refresh   télécharge à nouveau les événements, puis indexe
#
# La base (FAISS ou PostgreSQL), l'embedder et la source sont lus dans le .env.

# -e : arrêt à la première erreur ; -u : erreur si une variable n'existe pas ;
# -o pipefail : une commande en échec dans un « | » fait échouer la ligne.
set -euo pipefail

# Se place à la racine du dépôt, quel que soit le dossier d'où le script est lancé.
cd "$(dirname "$0")/.."

EVENTS_FILE="data/events.json"

if [ "${1:-}" = "--refresh" ] || [ ! -f "$EVENTS_FILE" ]; then
    echo "==> Téléchargement des événements depuis l'API Open Agenda"
    uv run puls export "$EVENTS_FILE"
else
    echo "==> Événements déjà présents : $EVENTS_FILE (--refresh pour les retélécharger)"
fi

echo "==> Indexation (la base est vidée puis reconstruite)"
uv run puls index
