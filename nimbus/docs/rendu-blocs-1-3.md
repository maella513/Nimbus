# Rendu Nimbus — TP des blocs 1 à 3

Maëlla Makoulo

Depuis le dossier contenant pyproject.toml :

```bash
uv sync --group dev
uv run pytest tests/test_s01_purity.py tests/test_s02_higher_order.py tests/test_s03_algebraic_types.py tests/test_s03_pipeline.py tests/test_s04_recursion.py tests/test_s05_errors.py
uv run mypy
```

Les six fichiers du rendu et les tests du cours sont présents. Le fichier tests/test_submission_additional.py contient des tests complémentaires. Les fichiers des autres séances sont conservés dans le dépôt, mais ne font pas partie du périmètre de ce rendu. Les défis facultatifs non réalisés ne sont pas annoncés comme terminés.

Aucun dossier data, .venv, .git ou cache n'est inclus. Les tests génèrent les données nécessaires. uv.lock conserve les versions des dépendances.
