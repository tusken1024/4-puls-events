"""ÉVALUATION du chatbot avec Ragas : code de test uniquement, absent du paquet livré.

  - ``dataset.json``          : questions annotées (réponse et événements attendus)
  - ``evaluation_case.py``    : modèle ``EvaluationCase`` et lecture du fichier
  - ``evaluation_service.py`` : collecte des réponses du chatbot, notation par Ragas

Lancement de l'évaluation réelle (vrais modèles, vraie base) :
``uv run pytest -m evaluation -s`` (voir ``test_chatbot_evaluation.py``).
"""
