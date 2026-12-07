"""Tests de ``RecursiveTextChunker`` (événement → chunks)."""

from puls_events.chunking import Chunker, RecursiveTextChunker
from puls_events.extraction import FileAgendaEventSource
from puls_events.model import AgendaEvent
from tests.conftest import FIXTURES_DIR


def load_fixture_events() -> dict[str, AgendaEvent]:
    """Les 3 événements réels des fichiers de test, rangés par uid."""
    events_by_uid = {}
    for name in ("page_1.json", "page_2.json"):
        source = FileAgendaEventSource(FIXTURES_DIR / "openagenda" / name)
        for event in source.fetch_events():
            events_by_uid[event.uid] = event
    return events_by_uid


def test_is_a_chunker():
    assert issubclass(RecursiveTextChunker, Chunker)


def test_short_event_gives_one_chunk_with_header_and_clean_text():
    atelier = load_fixture_events()["95422411"]

    chunks = RecursiveTextChunker().chunk(atelier)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.id == "95422411-0"
    assert chunk.event_uid == "95422411"
    # En-tête : infos clés, une par ligne
    assert chunk.text.startswith("Titre : Atelier pour adultes : papiers à la colle\n")
    assert "Dates : 2 juillet et 22 août" in chunk.text
    # Code postal + ville déjà dans l'adresse : pas de doublon
    assert "Lieu : Musée Robert Dubois-Corneau, 16 rue du Réveillon 91800 Brunoy\n" in chunk.text
    assert "Public : à partir de 18 ans" in chunk.text
    assert "Conditions : 5 € par personne" in chunk.text
    assert "Mots-clés : atelier, papier, couleur" in chunk.text
    # Corps : HTML nettoyé
    assert "technique à la colle" in chunk.text
    assert "<" not in chunk.text


def test_city_added_when_missing_from_address():
    fouilles = load_fixture_events()["79620918"]  # adresse : "Rue de la tour montlhery"
    text = RecursiveTextChunker().chunk(fouilles)[0].text
    assert "Lieu : Château de montlhery, Rue de la tour montlhery, 91310 Linas\n" in text


def test_cancelled_status_is_in_text():
    # Important pour le RAG : ne pas recommander un événement annulé
    rando = load_fixture_events()["62161834"]
    assert "Statut : Annulé" in RecursiveTextChunker().chunk(rando)[0].text


def test_metadata_for_rag_answers():
    fouilles = load_fixture_events()["79620918"]

    metadata = RecursiveTextChunker().chunk(fouilles)[0].metadata

    assert metadata == {
        "event_uid": "79620918",
        "title": "Les fouilles archéologiques au château de Montlhéry (91)",
        "city": "Linas",
        "url": "https://openagenda.com/jea-2026/events/les-fouilles-archeologiques-au-chateau-de-montlhery-91",
        "daterange": "Samedi 13 juin, 09h00",
        "firstdate_begin": "2026-06-13T07:00:00+00:00",
        "lastdate_end": "2026-06-13T10:00:00+00:00",
        "chunk_index": 0,
    }


def test_long_description_is_split_and_header_repeated():
    # 10 paragraphes HTML d'environ 200 caractères chacun.
    # ``"texte " * 30`` répète la chaîne 30 fois.
    paragraphs = ""
    for i in range(10):
        paragraphs += f"<p>Paragraphe {i} : " + "texte " * 30 + "</p>"
    event = AgendaEvent.from_record({"uid": "42", "title_fr": "Festival", "longdescription_fr": paragraphs})

    # Petite taille de chunk pour forcer le découpage
    chunks = RecursiveTextChunker(chunk_size=300, chunk_overlap=0).chunk(event)

    assert len(chunks) > 1
    for index, chunk in enumerate(chunks):
        assert chunk.id == f"42-{index}"
        assert chunk.metadata["chunk_index"] == index
        # L'en-tête est répété dans CHAQUE chunk
        assert chunk.text.startswith("Titre : Festival\n\n")

    # Rien n'est perdu : chaque paragraphe se retrouve dans un chunk
    full_text = ""
    for chunk in chunks:
        full_text += chunk.text + " "
    for i in range(10):
        assert f"Paragraphe {i} :" in full_text


def test_short_description_not_duplicated_when_prefix_of_long():
    event = AgendaEvent.from_record(
        {
            "uid": "1",
            "title_fr": "Expo",
            "description_fr": "Une exposition de peinture…",
            "longdescription_fr": "<p>Une exposition de peinture contemporaine.</p>",
        }
    )
    text = RecursiveTextChunker().chunk(event)[0].text
    # ``count`` : nombre d'occurrences de la phrase dans le texte
    assert text.count("Une exposition de peinture") == 1


def test_short_description_kept_when_different_from_long():
    event = AgendaEvent.from_record(
        {"uid": "1", "description_fr": "Résumé court", "longdescription_fr": "<p>Texte détaillé.</p>"}
    )
    assert RecursiveTextChunker().chunk(event)[0].text == "Résumé court\n\nTexte détaillé."


def test_event_without_description_still_gives_one_chunk():
    event = AgendaEvent.from_record({"uid": "7", "title_fr": "Concert"})

    chunks = RecursiveTextChunker().chunk(event)

    assert len(chunks) == 1
    assert chunks[0].text == "Titre : Concert"
