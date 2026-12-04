"""Point d'entrée en ligne de commande.

>>> Équivalent Spring : la classe ``@SpringBootApplication`` + un
>>> ``CommandLineRunner`` (ou Spring Shell / picocli) avec trois commandes.

    uv run 4-puls-events export [fichier]   API → fichier JSON (pour EVENTS_SOURCE=file)
    uv run 4-puls-events index              source → chunks → vecteurs → base
    uv run 4-puls-events search "question"  recherche dans la base

``argparse`` (bibliothèque standard) analyse les arguments de la ligne de
commande et génère l'aide (``--help``) automatiquement.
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

    export = commands.add_parser("export", help="sauvegarde les événements de l'API dans un fichier JSON")
    export.add_argument("file", nargs="?", help="fichier de sortie (défaut : EVENTS_FILE_PATH)")
    commands.add_parser("index", help="(ré)indexe tous les événements dans la base vectorielle")
    search = commands.add_parser("search", help="recherche les chunks les plus proches d'une question")
    search.add_argument("question")
    search.add_argument("-k", type=int, default=5, help="nombre de résultats")

    args = parser.parse_args(argv)
    settings = config.Settings.from_env()

    match args.command:
        case "export":
            _export(settings, Path(args.file) if args.file else settings.events_file_path)
        case "index":
            report = config.create_indexing_service(settings).index_all()
            print(f"{report.events} événements indexés en {report.chunks} chunks ({settings.vector_store})")
        case "search":
            for result in config.create_search_service(settings).search(args.question, k=args.k):
                meta = result.chunk.metadata
                print(f"{result.score:.3f}  {meta.get('title')} — {meta.get('city')} — {meta.get('daterange')}")
                print(f"       {meta.get('url')}")


def _export(settings: config.Settings, path: Path) -> None:
    # Les enregistrements BRUTS de l'API sont sauvegardés, pour être relus
    # tels quels par FileAgendaEventSource. D'où fetch_records() (propre au
    # client API) et non fetch_events() de l'interface, qui renvoie des
    # AgendaEvent déjà convertis (et donc incomplets).
    records = list(config.create_api_agenda_event_source(settings).fetch_records())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(records)} événements sauvegardés dans {path}")


# Exécuté seulement si on lance ``python -m puls_events.main`` (pas lors d'un
# import) ≈ la méthode ``public static void main``.
if __name__ == "__main__":
    main()
