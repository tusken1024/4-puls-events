"""Point d'entrée en ligne de commande, avec quatre commandes.

    uv run 4-puls-events export [fichier]   API → fichier JSON (pour EVENTS_SOURCE=file)
    uv run 4-puls-events index              source → chunks → vecteurs → base
    uv run 4-puls-events search "question"  recherche dans la base (chunks bruts)
    uv run 4-puls-events ask "question"     réponse du chatbot à une question

``argparse`` (bibliothèque standard) analyse les arguments de la ligne de
commande et génère l'aide (``--help``) automatiquement.

L'évaluation du chatbot n'est pas une commande : c'est du code de test
(``tests/evaluation/``), lancé par ``uv run pytest -m evaluation -s``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from puls_events import config


def main(argv: list[str] | None = None) -> None:
    """``argv=None`` → arguments réels du programme ; les tests passent leur propre liste."""
    parser = argparse.ArgumentParser(prog="4-puls-events", description="RAG sur les événements culturels")
    commands = parser.add_subparsers(dest="command", required=True)

    # export
    export = commands.add_parser("export", help="sauvegarde les événements de l'API dans un fichier JSON")
    export.add_argument("file", nargs="?", help="fichier de sortie (défaut : EVENTS_FILE_PATH)")

    # index
    commands.add_parser("index", help="(ré)indexe tous les événements dans la base vectorielle")

    # search
    search = commands.add_parser("search", help="recherche les chunks les plus proches d'une question")
    search.add_argument("question")
    search.add_argument("-k", type=int, default=5, help="nombre de résultats")

    # ask
    ask = commands.add_parser("ask", help="pose une question au chatbot")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5, help="nombre d'événements donnés au LLM")

    args = parser.parse_args(argv)
    settings = config.Settings.from_env()

    match args.command:
        case "export":
            _export(settings, Path(args.file) if args.file else settings.events_file_path)
        case "index":
            indexing_service = config.create_indexing_service(settings)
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
            chatbot_answer = chatbot_service.ask(args.question, k=args.k)
            print(f"\nPuls Events : {chatbot_answer.answer}")
            if chatbot_answer.sources:
                print("\nSources :")
                for result1 in chatbot_answer.sources:
                    meta1 = result1.chunk.metadata
                    print(f"  {result1.score:.3f}  {meta1.get('title')} — {meta1.get('url')}")


def _export(settings: config.Settings, path: Path) -> None:
    # Les enregistrements BRUTS de l'API sont sauvegardés, pour être relus
    # tels quels par FileAgendaEventSource.
    source = config.create_api_agenda_event_source(settings)
    # fetch_records() renvoie un générateur (lecture page par page) ; list(...)
    # lit toutes les pages pour avoir tous les enregistrements en mémoire.
    records = list(source.fetch_records())

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(records)} événements sauvegardés dans {path}")


if __name__ == "__main__":
    main()
