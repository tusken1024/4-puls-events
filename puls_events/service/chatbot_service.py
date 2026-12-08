"""Service CHATBOT : transmet la question au LLM et renvoie sa réponse.

Simple « passe-plat » : aucune recherche dans la base vectorielle, aucun
prompt ajouté, aucune gestion de date. La question part telle quelle vers le
LLM (Mistral ou Ollama, choisi par ``LLM`` dans la configuration).

Pas d'historique de conversation : chaque question est traitée seule.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel


class ChatbotService:
    """Pose une question au LLM et renvoie sa réponse texte."""

    def __init__(self, chat_model: BaseChatModel) -> None:
        # ``BaseChatModel`` : interface commune des modèles de chat LangChain,
        # implémentée par ``ChatMistralAI``, ``ChatOllama`` et ``ChatOpenAI``.
        self._chat_model = chat_model

    def ask(self, question: str) -> str:
        """Envoie la question au LLM et renvoie le texte de sa réponse."""
        if not question.strip():
            raise ValueError("La question ne doit pas être vide")

        # ``invoke`` accepte un simple texte : LangChain le transforme en
        # message « humain ». Il renvoie un message de réponse (``AIMessage``),
        # dont ``content`` est le texte rédigé par le LLM.
        response = self._chat_model.invoke(question)
        return response.content
