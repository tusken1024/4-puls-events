"""Route web des métadonnées : décrit le système.

    GET /metadata   →   configuration du RAG et nombre de chunks indexés

Comme pour ``/ask``, la route ne contient aucune logique métier.
"""

from __future__ import annotations

from fastapi import APIRouter

from puls_events.model import SystemMetadata
from puls_events.service import MetadataService


class MetadataRoute:
    """Route HTTP des métadonnées, dans un ``APIRouter``."""

    def __init__(self, metadata_service: MetadataService) -> None:
        self._metadata_service = metadata_service

        self.router = APIRouter(tags=["supervision"])
        self.router.add_api_route("/metadata", self.metadata, methods=["GET"], response_model=SystemMetadata)

    def metadata(self) -> SystemMetadata:
        """Configuration du RAG (modèles, base, période) et nombre de chunks indexés."""
        return self._metadata_service.get_metadata()
