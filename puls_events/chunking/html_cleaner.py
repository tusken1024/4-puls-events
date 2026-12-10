"""Nettoyage du HTML des descriptions (``longdescription_fr``).

On hérite de ``HTMLParser`` (bibliothèque standard) et on redéfinit ses
méthodes « callback », appelées à chaque balise ou morceau de texte.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

# Balises qui provoquent un retour à la ligne (blocs de texte).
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
        parser.feed(html)
        parser.close()
        return _normalize_whitespace("".join(parser.parts))


class _TextExtractor(HTMLParser):
    """Parseur événementiel : reçoit les balises et le texte au fil de la lecture."""

    def __init__(self) -> None:
        # convert_charrefs=True : décode les entités (&amp; &eacute; &nbsp;…).
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []  # morceaux de texte accumulés, assemblés à la fin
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
    """Espaces multiples → un espace ; lignes vides supprimées."""
    text = text.replace("\xa0", " ")  # espace insécable (&nbsp;) → espace normal

    clean_lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            clean_lines.append(line)
    return "\n".join(clean_lines)
