"""Point d'entrée en ligne de commande, avec cinq commandes.

    uv run puls export [fichier]   API → fichier JSON (pour EVENTS_SOURCE=file)
    uv run puls index [--if-empty] source → chunks → vecteurs → base
    uv run puls search "question"  recherche dans la base (chunks bruts)
    uv run puls ask "question"     réponse du chatbot à une question
    uv run puls serve              démarre l'API REST (http://127.0.0.1:8000/docs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from puls_events import api, config


def main(argv: list[str] | None = None) -> None:
    """``argv=None`` → arguments réels du programme ; les tests passent leur propre liste."""
    parser = argparse.ArgumentParser(prog="puls", description="RAG sur les événements culturels")
    commands = parser.add_subparsers(dest="command", required=True)

    # export
    export = commands.add_parser("export", help="sauvegarde les événements de l'API dans un fichier JSON")
    export.add_argument("file", nargs="?", help="fichier de sortie (défaut : EVENTS_FILE_PATH)")

    # index
    index = commands.add_parser("index", help="(ré)indexe tous les événements dans la base vectorielle")
    index.add_argument("--if-empty", action="store_true", help="n'indexe que si la base est vide (démarrage Docker)")

    # search
    search = commands.add_parser("search", help="recherche les chunks les plus proches d'une question")
    search.add_argument("question")
    search.add_argument("-k", type=int, default=5, help="nombre de résultats")

    # ask
    ask = commands.add_parser("ask", help="pose une question au chatbot")
    ask.add_argument("question")

    # serve
    serve = commands.add_parser("serve", help="démarre l'API REST du chatbot")
    serve.add_argument("--host", default="127.0.0.1", help="adresse d'écoute (0.0.0.0 pour un conteneur)")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    settings = config.Settings.from_env()
    config.configure_logging(settings.log_level)

    match args.command:
        case "export":
            _export(settings, Path(args.file) if args.file else settings.events_file_path)
        case "index":
            indexing_service = config.create_indexing_service(settings)
            # argparse transforme « --if-empty » en attribut ``if_empty``.
            if args.if_empty and indexing_service.chunk_count() > 0:
                print(f"Index déjà présent ({indexing_service.chunk_count()} chunks) : rien à faire")
                return
            report = indexing_service.index_all()
            print(f"{report.events} événements indexés en {report.chunks} chunks ({settings.vector_store})")
        case "search":
            search_service = config.create_search_service(settings)
            search_results = search_service.search(args.question, k=args.k)
            for result in search_results:
                meta = result.chunk.metadata
                print(f"{result.score:.3f}  {meta.get('title')} — {meta.get('city')} — {meta.get('daterange')}")
                print(f"       {meta.get('url')}")
        case "ask":
            chatbot_service = config.create_chatbot_service(settings)
            chatbot_answer = chatbot_service.ask(args.question)
            if chatbot_answer.period is not None:
                print(f"\nPériode comprise : {chatbot_answer.period.describe()}")
            print(f"\nPuls Events : {chatbot_answer.answer}")
            if chatbot_answer.sources:
                print("\nSources :")
                for source in chatbot_answer.sources:
                    print(f"  - {source.title} — {source.daterange} — {source.url}")
        case "serve":
            services = config.create_api_services(settings)
            app = api.create_app(services.chatbot, services.indexing, services.metadata)
            # log_config=None : uvicorn garde notre configuration de logs
            # (même format pour ses lignes et les nôtres) au lieu d'imposer la sienne.
            uvicorn.run(app, host=args.host, port=args.port, log_config=None)


def _export(settings: config.Settings, path: Path) -> None:
    # Les enregistrements BRUTS de l'API sont sauvegardés, pour être relus
    # tels quels par FileAgendaEventSource.
    source = config.create_api_agenda_event_source(settings)
    records = list(source.fetch_records())

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(records)} événements sauvegardés dans {path}")


if __name__ == "__main__":
    main()
