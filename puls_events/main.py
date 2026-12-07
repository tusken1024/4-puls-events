"""Point d'entrée en ligne de commande, avec cinq commandes.

    uv run 4-puls-events export [fichier]   API → fichier JSON (pour EVENTS_SOURCE=file)
    uv run 4-puls-events index              source → chunks → vecteurs → base
    uv run 4-puls-events search "question"  recherche dans la base (chunks bruts)
    uv run 4-puls-events ask "question"     réponse du chatbot à une question
    uv run 4-puls-events evaluate           évalue le chatbot sur les questions de test

``argparse`` (bibliothèque standard) analyse les arguments de la ligne de
commande et génère l'aide (``--help``) automatiquement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from puls_events import config
from puls_events.evaluation import load_dataset, summarize, write_csv
from puls_events.service import ChatbotAnswer

DEFAULT_DATASET = Path("evaluation/dataset.json")
DEFAULT_RESULTS = Path("data/evaluation/results.csv")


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

    # evaluate
    evaluate = commands.add_parser("evaluate", help="évalue le chatbot sur des questions aux réponses annotées")
    evaluate.add_argument("dataset", nargs="?", default=DEFAULT_DATASET, type=Path, help="jeu de questions (JSON)")
    evaluate.add_argument("-o", "--output", default=DEFAULT_RESULTS, type=Path, help="fichier CSV des résultats")
    evaluate.add_argument("-k", type=int, default=5, help="nombre d'événements donnés au LLM")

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
        case "evaluate":
            _evaluate(settings, args.dataset, args.output, args.k)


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


def _evaluate(settings: config.Settings, dataset_path: Path, output_path: Path, k: int) -> None:
    dataset = load_dataset(dataset_path)
    evaluation_service = config.create_evaluation_service(settings, dataset.reference_date)

    print(f"Évaluation de {len(dataset.cases)} questions (date de référence : {dataset.reference_date})…")
    results = evaluation_service.evaluate(dataset.cases, k=k)
    write_csv(results, output_path)

    for result in results:
        print(f"  {result.similarity:.3f}  {result.case.id}")

    summary = summarize(results)
    print(f"\nSimilarité moyenne          : {summary.mean_similarity:.3f}")
    print(f"Correspondance exacte       : {summary.exact_match_rate:.0%}")  # :.0% → 0.5 affiché « 50% »
    if summary.retrieval_hit_rate is not None:
        print(f"Événement attendu retrouvé  : {summary.retrieval_hit_rate:.0%}")
    print(f"\nDétail dans {output_path} : remplir la colonne « classement_manuel »")
    print("(correcte / partiellement correcte / incorrecte).")


if __name__ == "__main__":
    main()
