"""Nettoyage du HTML des descriptions (``longdescription_fr``).

>>> Équivalent Spring : un simple ``@Component HtmlCleaner`` (Jsoup en Java :
>>> ``Jsoup.parse(html).text()``).

Pourquoi pas d'interface ici ? Une seule implémentation est envisagée. Comme en
Spring, on ne crée une interface que lorsqu'on veut pouvoir changer
d'implémentation (source web/fichier, base FAISS/PostgreSQL…).

Approche Python : on utilise ``html.parser`` de la bibliothèque standard
(aucune dépendance à ajouter). On hérite de ``HTMLParser`` et on redéfinit ses
méthodes « callback », un peu comme un handler SAX en Java (``DefaultHandler``
avec ``startElement`` / ``characters``).
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

# Balises qui provoquent un retour à la ligne (blocs de texte).
# Un ``set`` ≈ ``Set.of(...)`` : test d'appartenance rapide avec ``in``.
_BLOCK_TAGS = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "blockquote"}
# Balises dont le contenu n'est pas du texte lisible.
_SKIPPED_TAGS = {"script", "style"}


class HtmlCleaner:
    """Transforme du HTML en texte brut lisible, en gardant les paragraphes."""

    def clean(self, html: str | None) -> str:
        """``"<p>Bonjour&nbsp;<b>Essonne</b></p><p>Suite</p>"`` → ``"Bonjour Essonne\\nSuite"``."""
        if not html:
            return ""
        parser = _TextExtractor()
        parser.feed(html)  # parcourt le HTML et appelle les callbacks ci-dessous
        parser.close()
        return _normalize_whitespace("".join(parser.parts))


# Classe privée au module (préfixe _) : détail d'implémentation de HtmlCleaner.
class _TextExtractor(HTMLParser):
    """Parseur événementiel : reçoit les balises et le texte au fil de la lecture."""

    def __init__(self) -> None:
        # ``super().__init__()`` ≈ ``super()`` dans un constructeur Java.
        # convert_charrefs=True : les entités (&amp; &eacute; &nbsp;…) sont
        # décodées automatiquement.
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []  # morceaux de texte accumulés (≈ StringBuilder)
        self._skip_depth = 0  # > 0 quand on est à l'intérieur d'un <script>/<style>

    # Appelée pour chaque balise ouvrante : <p>, <br>, <a href="…">…
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIPPED_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    # Appelée pour chaque balise fermante : </p>, </li>…
    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    # Appelée pour le texte entre les balises.
    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.parts.append(data)


def _normalize_whitespace(text: str) -> str:
    """Espaces multiples → un espace ; lignes vides multiples → une ligne vide.

    ``re`` = expressions régulières (≈ java.util.regex). ``r"..."`` est une
    chaîne *raw* : les ``\\`` ne sont pas interprétés (pratique pour les regex).
    """
    text = text.replace("\xa0", " ")  # espace insécable (&nbsp;) → espace normal
    # Nettoie chaque ligne, puis supprime les lignes vides.
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)
