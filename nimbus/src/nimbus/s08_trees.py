"""Séance 8 — Un arbre de décision est un type algébrique récursif.

    Tree = Leaf(proba, n) | Node(variable, threshold, left, right)

Tout ce qu'on fait sur un arbre (prédire, compter, afficher, élaguer) est soit un
parcours récursif guidé par `match`, soit un `fold_tree` (catamorphisme) : on
remplace chaque constructeur par une fonction. C'est la généralisation du
fold_right de la séance 4 à n'importe quel type récursif.

Contrairement à scikit-learn, notre modèle est une VALEUR immuable et
inspectable : on peut l'afficher, le comparer avec ==, le sérialiser, le
transformer par une fonction pure.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import assert_never

VARIABLE_NAMES = ("temperature_c", "humidity_pct", "pressure_hpa", "wind_kmh", "rain_mm")


@dataclass(frozen=True)
class Leaf:
    rain_probability: float
    n: int


@dataclass(frozen=True)
class Node:
    variable: int
    threshold: float
    left: Tree   # x[variable] <= seuil
    right: Tree   # x[variable] >  seuil


type Tree = Leaf | Node


def predict(tree: Tree, x: Sequence[float]) -> float:
    """Exercice 8.1 — descend dans l'arbre jusqu'à une feuille ; renvoie sa proba."""
    match tree:
        case Leaf(probability, _):
            return probability
        case Node(variable, threshold, left, right):
            return predict(left if x[variable] <= threshold else right, x)


def fold_tree[R](
    tree: Tree,
    f_leaf: Callable[[float, int], R],
    f_node: Callable[[int, float, R, R], R],
) -> R:
    """Exercice 8.2 — catamorphisme : remplace Leaf par f_leaf et Node par f_node."""
    match tree:
        case Leaf(probability, size):
            return f_leaf(probability, size)
        case Node(variable, threshold, left, right):
            return f_node(variable, threshold, fold_tree(left, f_leaf, f_node), fold_tree(right, f_leaf, f_node))


def depth(tree: Tree) -> int:
    """Exercice 8.3 — via fold_tree (une feuille seule a une profondeur 0)."""
    def next_level(variable: int, threshold: float, left: int, right: int) -> int:
        return 1 + max(left, right)

    return fold_tree(tree, lambda p, n: 0, next_level)


def n_leaves(tree: Tree) -> int:
    """Exercice 8.4 — via fold_tree."""
    def add_leaves(variable: int, threshold: float, left: int, right: int) -> int:
        return left + right

    return fold_tree(tree, lambda p, n: 1, add_leaves)


def display(tree: Tree) -> str:
    """Fourni (récursion explicite, pour comparer avec fold_tree)."""

    def aux(a: Tree, indent: str) -> list[str]:
        match a:
            case Leaf(p, n):
                return [f"{indent}→ P(pluie)={p:.2f}  (n={n})"]
            case Node(var, threshold, g, d):
                name = VARIABLE_NAMES[var] if var < len(VARIABLE_NAMES) else f"x{var}"
                return (
                    [f"{indent}si {name} <= {threshold:.1f} :"] + aux(g, indent + "  ")
                    + [f"{indent}sinon :"] + aux(d, indent + "  ")
                )
            case _:
                assert_never(a)

    return "\n".join(aux(tree, ""))


# ---------------------------------------------------------------------------
# Apprentissage (algorithme glouton CART simplifié, 100 % pur)
# ---------------------------------------------------------------------------


def gini(ys: Sequence[float]) -> float:
    """Exercice 8.5 — impureté de Gini d'un ensemble d'étiquettes 0/1 : 2·p·(1-p). Empty -> 0."""
    p = sum(ys) / len(ys) if len(ys) else 0.0
    return 2 * p * (1 - p)


def candidate_thresholds(vals: Sequence[float], n: int = 12) -> list[float]:
    """Fourni : quelques quantiles distincts (rapide sur laptop, pas besoin de tous les seuils)."""
    vs = sorted(set(vals))
    if len(vs) <= 1:
        return []
    stride = max(1, len(vs) // (n + 1))
    return sorted(set(vs[i] for i in range(stride, len(vs) - 1, stride)))


def best_split(X: Sequence[Sequence[float]], y: Sequence[float]) -> tuple[int, float, float] | None:
    """Exercice 8.6 — (variable, threshold, weighted_gini) minimisant l'impureté pondérée des deux côtés.

    gini_pondéré = (|G|·gini(G) + |D|·gini(D)) / |total|. Ignorer les coupes laissant un côté vide.
    None si aucune coupe possible.
    """
    if len(y) < 2:
        return None
    best = None
    for variable, values in enumerate(zip(*X)):
        for threshold in candidate_thresholds(values):
            left: list[float] = []
            right: list[float] = []
            for value, label in zip(values, y, strict=True):
                (left if value <= threshold else right).append(label)
            if left and right:
                weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
                if best is None or weighted < best[2]:
                    best = (variable, threshold, weighted)
    return best


def build(
    X: Sequence[Sequence[float]], y: Sequence[float], max_depth: int = 3, min_samples: int = 20
) -> Tree:
    """Exercice 8.7 — construction récursive.

    Leaf(moyenne de y, len(y)) si : max_depth == 0, ou len(y) < min_samples,
    ou y pur (gini == 0), ou pas de coupe, ou la coupe n'améliore pas gini(y).
    Sinon Node(var, threshold, build(left, ...), build(right, ...)).
    """
    impurity = gini(y)
    leaf = Leaf(sum(y) / len(y) if len(y) else 0.0, len(y))
    if max_depth <= 0 or len(y) < min_samples or impurity == 0:
        return leaf
    split = best_split(X, y)
    if split is None or split[2] >= impurity:
        return leaf
    variable, threshold, _ = split
    left_x, left_y, right_x, right_y = [], [], [], []
    for row, label in zip(X, y, strict=True):
        if row[variable] <= threshold:
            left_x.append(row)
            left_y.append(label)
        else:
            right_x.append(row)
            right_y.append(label)
    return Node(variable, threshold,
                build(left_x, left_y, max_depth - 1, min_samples),
                build(right_x, right_y, max_depth - 1, min_samples))


def prune(tree: Tree) -> Tree:
    """Exercice 8.8 — fusionne tout Node dont les deux enfants sont des feuilles
    prédisant la MÊME classe (proba > 0.5 des deux côtés, ou <= 0.5 des deux côtés).
    La feuille fusionnée a pour proba la moyenne pondérée par n. Via fold_tree."""
    def merge(variable: int, threshold: float, left: Tree, right: Tree) -> Tree:
        if isinstance(left, Leaf) and isinstance(right, Leaf):
            if (left.rain_probability > 0.5) == (right.rain_probability > 0.5):
                n = left.n + right.n
                probability = (left.rain_probability * left.n + right.rain_probability * right.n) / n if n else 0.0
                return Leaf(probability, n)
        return Node(variable, threshold, left, right)

    return fold_tree(tree, Leaf, merge)
