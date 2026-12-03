"""Couche DÉCOUPAGE : transformer chaque événement en chunks de texte.

  - ``Chunker``               : l'interface
  - ``RecursiveTextChunker``  : implémentation (découpeur récursif LangChain)
  - ``HtmlCleaner``           : composant utilitaire (HTML → texte), sans interface
"""

from puls_events.chunking.chunker import Chunker
from puls_events.chunking.html_cleaner import HtmlCleaner
from puls_events.chunking.recursive_text_chunker import RecursiveTextChunker

__all__ = ["Chunker", "HtmlCleaner", "RecursiveTextChunker"]
