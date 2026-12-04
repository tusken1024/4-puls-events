"""Package racine de Puls-Events (RAG sur les événements culturels).

Architecture en couches, chaque couche = une interface + ses implémentations :

  model/       objets de données (AgendaEvent, Chunk, SearchResult)
  extraction/  AgendaEventSource  → ApiAgendaEventSource | FileAgendaEventSource
  chunking/    Chunker            → RecursiveTextChunker  (+ HtmlCleaner)
  embedding/   Embedder           → MistralEmbedder | OllamaEmbedder | SentenceTransformerEmbedder
  storage/     VectorStore        → FaissVectorStore | PostgresVectorStore
  service/     IndexingService, SearchService (orchestration des couches)
  config.py    choix et assemblage des implémentations
  main.py      ligne de commande
"""
