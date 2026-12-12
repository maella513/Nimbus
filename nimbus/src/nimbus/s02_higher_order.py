"""Séance 2 — Fonctions d'ordre supérieur, composition, curryfication, paresse.

Une fonction est une valeur : on peut la passer, la renvoyer, la combiner.
`map`, `filter` et `reduce` remplacent la plupart des boucles ; les générateurs
apportent l'évaluation paresseuse (on ne calcule que ce qu'on consomme).
"""

from __future__ import annotations
from itertools import islice
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from nimbus.datagen import HEADER

type Fn = Callable[[Any], Any]


def compose(*fns: Fn) -> Fn:
    def composed(x: Any) -> Any:
        return my_reduce(lambda acc, f: f(acc), reversed(fns), x)
    return composed


def pipe(value: Any, *fns: Fn) -> Any:
    return my_reduce(lambda acc, f: f(acc), fns, value)


def curry2[A, B, C](f: Callable[[A, B], C]) -> Callable[[A], Callable[[B], C]]:
    return lambda a: lambda b: f(a, b)


def my_map[A, B](f: Callable[[A], B], it: Iterable[A]) -> Iterator[B]:
    for x in it:
        yield f(x)


def my_filter[A](predicate: Callable[[A], bool], it: Iterable[A]) -> Iterator[A]:
    for x in it:
        if predicate(x):
            yield x


def my_reduce[A, B](f: Callable[[B, A], B], it: Iterable[A], initial: B) -> B:
    acc = initial
    for x in it:
        acc = f(acc, x)
    return acc


def take[A](n: int, it: Iterable[A]) -> list[A]:
    return list(islice(it, n))


def sliding_windows[A](it: Iterable[A], size: int) -> Iterator[tuple[A, ...]]:
    window: deque[A] = deque(maxlen=size)
    for x in it:
        window.append(x)
        if len(window) == size:
            yield tuple(window)


def moving_average(vals: Iterable[float], size: int) -> Iterator[float]:
    return my_map(lambda w: sum(w) / len(w), sliding_windows(vals, size))


def memoize[A, B](f: Callable[[A], B]) -> Callable[[A], B]:
    cache: dict[A, B] = {}

    def wrapper(x: A) -> B:
        if x not in cache:
            cache[x] = f(x)
        return cache[x]

    return wrapper


# ---------------------------------------------------------------------------
# Application au fil rouge : découper le CSV brut en dictionnaires, paresseusement
# ---------------------------------------------------------------------------

COLUMNS: tuple[str, ...] = tuple(HEADER.split(","))


def non_empty_lines(text: str) -> Iterator[str]:
    """Fourni."""
    return (l for l in text.splitlines() if l.strip())


def split_csv(text: str) -> Iterator[list[str]]:
    """Exercice 2.11 — ignore l'en-tête et renvoie chaque ligne découpée sur ','.

    À écrire comme un pipeline : non_empty_lines -> sauter la 1re -> split.
    Indice : `itertools.islice`.
    """
    return (line.split(",") for line in islice(non_empty_lines(text), 1, None))
