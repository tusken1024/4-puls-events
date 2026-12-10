"""Route web de l'indexation : reconstruit la base vectorielle.

    POST /rebuild    →   {"events": 2006, "chunks": 2857}

Comme pour ``/ask``, la route ne contient aucune logique métier.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from puls_events.service import IndexingInProgressError, IndexingReport, IndexingService


class IndexRoute:
    """Route HTTP de l'indexation, dans un ``APIRouter``."""

    def __init__(self, indexing_service: IndexingService) -> None:
        self._indexing_service = indexing_service

        self.router = APIRouter(tags=["indexation"])
        self.router.add_api_route(
            "/rebuild",
            self.rebuild,
            methods=["POST"],
            response_model=IndexingReport,
            # Documente la réponse d'erreur dans Swagger (/docs).
            responses={409: {"description": "Une indexation est déjà en cours"}},
        )

    def rebuild(self) -> IndexingReport:
        """Vide la base et réindexe tous les événements de la source (environ une minute)."""
        try:
            return self._indexing_service.index_all()
        except IndexingInProgressError as error:
            # HTTPException : FastAPI renvoie ce statut avec le corps {"detail": "..."}.
            raise HTTPException(status_code=409, detail=str(error)) from error
