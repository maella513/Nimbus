# Nimbus — Programmation fonctionnelle appliquée aux données météo

[Ouvrir la démo interactive Nimbus](https://maella513.github.io/Nimbus-portfolio/)

Projet académique réalisé par Maëlla Makoulo dans le cadre du cycle ingénieur,
spécialité IA & Data, à l’ESEO.

Nimbus traite des relevés météo synthétiques et produit un rapport de qualité
des données et de statistiques par station. Le projet sépare la logique
d’analyse des opérations de lecture, d’écriture et d’affichage.

## Aperçu des résultats

Sur les données synthétiques générées par défaut, Nimbus accepte **1 085 relevés**,
rejette **10 lignes** et signale les mesures manquantes ou aberrantes. Le rapport
donne aussi les températures moyennes, minimales et maximales par station.

| Station | Relevés valides pour la température | Température moyenne |
| --- | ---: | ---: |
| Brest | 353 | 12,0 °C |
| Lyon | 357 | 12,7 °C |
| Vélizy | 352 | 11,5 °C |

La démo de streaming montre deux fenêtres de deux jours. Dans la première,
deux relevés donnent une moyenne de **12 °C** et le doublon est ignoré.

```bash
uv run --locked python -m nimbus.demo_streaming
```

| Partie | Contenu |
| --- | --- |
| Préparation des données | Fonctions pures, types immuables, nettoyage et validation des relevés |
| Composition | Fonctions d’ordre supérieur, types algébriques, récursion et folds |
| Gestion des erreurs | Types `Result` et `Validation` pour représenter et agréger les erreurs |
| Exécution | Application Python avec effets explicites et exercices en Scala 3 |
| Big Data | Exemples de monoïdes, de MapReduce et de traitements Polars et Spark |

## Lancer la démonstration

Prérequis : Python 3.12 et [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run --locked nimbus
```

La commande génère `data/meteo.csv` si nécessaire et écrit `rapport.txt`.
Ces deux sorties sont ignorées par Git.

## Lancer le parcours Big Data

Le parcours comprend l’analyse Polars et Spark, le traitement de flux par
fenêtres avec watermark et déduplication, ainsi qu’une régression logistique
JAX et un arbre de décision pour prédire la pluie du lendemain.

```bash
uv sync --locked --group bigdata
uv run --locked --group bigdata nimbus-bd
uv run --locked --group bigdata pytest
uv run --locked --group bigdata mypy
```

Les jours les plus récents servent au test. Les exemples qui chevauchent la
coupure sont écartés. La normalisation et la classe majoritaire de référence
sont déterminées sur la période d’apprentissage.

| Modèle | Exactitude sur les 205 exemples de test |
| --- | ---: |
| Classe majoritaire apprise | 60,5 % |
| Régression logistique JAX | 69,3 % |
| Arbre de décision | 68,8 % |

Ces chiffres décrivent le scénario synthétique de démonstration.

Java 17 ou 21 est nécessaire pour les tests Spark. Depuis `scala/`,
`scala-cli test .` lance les tests Scala 3.

- `src/nimbus/` contient le code Python et le générateur de relevés.
- `tests/` contient les tests du cours et ceux ajoutés au rendu.
- `scala/` contient les exercices Scala 3.
- [Support pédagogique](docs/support-de-cours.md) et [notes du rendu initial](docs/rendu-blocs-1-3.md).

## Ma contribution

Le support ESEO fournit les énoncés, le squelette du projet, le générateur et
des tests. Mon [rendu initial](docs/rendu-blocs-1-3.md) porte sur les fonctions
pures, les types algébriques, la récursion et la gestion des erreurs.
La version portfolio a été complétée avec l’aide de ChatGPT, notamment pour le
streaming, les défis, l’évaluation des modèles et les démos. Le workflow
[Tests](.github/workflows/tests.yml) configure les vérifications Python et Scala.
