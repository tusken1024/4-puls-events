"""ÉVALUATION du chatbot : code de TEST uniquement, absent du paquet livré.

≈ du code sous ``src/test/java`` : il n'est jamais embarqué dans le jar.
Ici, ``pyproject.toml`` ne construit que le package ``puls_events`` ; tout ce
qui est sous ``tests/`` reste en dehors de l'application.

Même découpage en couches que l'application :
  - ``model/``                : EvaluationCase, EvaluationDataset, EvaluationResult, EvaluationSummary
  - ``dataset_loader.py``     : lecture de ``dataset.json`` (questions annotées)
  - ``metrics.py``            : similarité, correspondance exacte, événement retrouvé
  - ``report.py``             : moyennes et CSV pour le classement manuel
  - ``evaluation_service.py`` : pose chaque question au chatbot et la note

Lancement de l'évaluation réelle (vrais modèles) :
``uv run pytest -m evaluation -s`` (voir ``test_chatbot_evaluation.py``).
"""
