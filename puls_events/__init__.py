"""Package racine de Puls-Events (RAG sur les événements culturels).

>>> Équivalent Spring : le package racine ``com.example.pulsevents``.

Architecture en couches, chaque couche = une interface + ses implémentations :

  model/       objets de données (AgendaEvent, Chunk, SearchResult)
  extraction/  AgendaEventSource  → ApiAgendaEventSource | FileAgendaEventSource
  chunking/    Chunker            → RecursiveTextChunker  (+ HtmlCleaner)
  embedding/   Embedder           → MistralEmbedder | OllamaEmbedder | SentenceTransformerEmbedder
  storage/     VectorStore        → FaissVectorStore | PostgresVectorStore
  service/     IndexingService, SearchService (orchestration ≈ @Service)
  config.py    choix des implémentations (≈ @Configuration)
  main.py      ligne de commande (≈ CommandLineRunner)
"""
