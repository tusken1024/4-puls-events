#!/bin/sh
# Démarrage du conteneur : prépare les données si besoin, puis lance l'API.
#   1. télécharge les événements si la source est un fichier absent ;
#   2. indexe si la base est vide (sinon, garde l'index existant) ;
#   3. démarre l'API sur le port 8000.
set -eu

if [ "${EVENTS_SOURCE:-file}" = "file" ] && [ ! -f "${EVENTS_FILE_PATH:-data/events.json}" ]; then
    echo "==> Téléchargement des événements depuis l'API Open Agenda"
    puls export
fi

echo "==> Index : construit seulement si la base est vide"
puls index --if-empty

echo "==> Démarrage de l'API : http://localhost:8000/docs"
# exec : uvicorn remplace ce script et reçoit directement l'arrêt du conteneur.
exec puls serve --host 0.0.0.0 --port 8000
