"""Couche PÉRIODE : trouver la période de dates mentionnée dans une question.

  - ``PeriodExtractor``          : l'interface
  - ``RuleBasedPeriodExtractor`` : implémentation par règles, sans LLM (par défaut)
  - ``LlmPeriodExtractor``       : implémentation avec le LLM du chatbot
"""

from puls_events.period.llm_period_extractor import LlmPeriodExtractor
from puls_events.period.period_extractor import PeriodExtractor
from puls_events.period.rule_based_period_extractor import RuleBasedPeriodExtractor

__all__ = ["LlmPeriodExtractor", "PeriodExtractor", "RuleBasedPeriodExtractor"]
