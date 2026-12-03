"""Tests de ``HtmlCleaner`` (HTML → texte brut)."""

import pytest

from puls_events.chunking import HtmlCleaner


# ``@pytest.mark.parametrize`` avec plusieurs colonnes ≈ ``@ParameterizedTest``
# + ``@CsvSource`` : chaque tuple (entrée, attendu) est un cas de test.
@pytest.mark.parametrize(
    ("html", "expected"),
    [
        (None, ""),
        ("", ""),
        ("Texte sans balise", "Texte sans balise"),
        ("<p>Bonjour <b>Essonne</b></p>", "Bonjour Essonne"),
        ("<p>Paragraphe 1</p><p>Paragraphe 2</p>", "Paragraphe 1\nParagraphe 2"),
        ("Ligne 1<br>Ligne 2", "Ligne 1\nLigne 2"),
        ("<ul><li>Un</li><li>Deux</li></ul>", "Un\nDeux"),
        ("Caf&eacute; &amp; th&eacute;", "Café & thé"),  # entités HTML décodées
        ("Prix&nbsp;:   5   €", "Prix : 5 €"),  # espaces insécables et multiples
        ("<p>Texte</p><script>alert('x')</script>", "Texte"),  # script ignoré
        ('<a href="https://x.fr">lien</a>', "lien"),  # on garde le texte, pas l'URL
    ],
)
def test_clean(html, expected):
    assert HtmlCleaner().clean(html) == expected


def test_clean_real_openagenda_description():
    html = (
        "<p>Le consortium est ravi de vous inviter.<br>Programmes à venir.</p>\n"
        "<p>Entrée <strong>gratuite</strong>.</p>"
    )
    assert HtmlCleaner().clean(html) == (
        "Le consortium est ravi de vous inviter.\nProgrammes à venir.\nEntrée gratuite."
    )
