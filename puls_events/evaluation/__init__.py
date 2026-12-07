"""Couche ÉVALUATION : mesurer la qualité des réponses du chatbot.

  - ``load_dataset``  : lit les questions de test et leurs réponses annotées
  - ``metrics``       : similarité, correspondance exacte, événement retrouvé
  - ``report``        : bilan chiffré et fichier CSV à relire par un humain

Le service qui enchaîne le tout est ``service.EvaluationService``.
"""

from puls_events.evaluation.dataset_loader import load_dataset
from puls_events.evaluation.report import summarize, write_csv

__all__ = ["load_dataset", "summarize", "write_csv"]
