"""Séance 6 — Structures algébriques : semigroupes, monoïdes et leurs lois.

Un monoïde = (ensemble, élément neutre `empty`, opération `combine` associative).
Lois :   combine(empty, a) == a == combine(a, empty)
         combine(a, combine(b, c)) == combine(combine(a, b), c)

Pourquoi c'est central en Data : l'ASSOCIATIVITÉ permet de découper les données
en morceaux, de les agréger en parallèle (ou sur plusieurs machines) puis de
recombiner — c'est le cœur de MapReduce, de Spark (`reduce`, `aggregate`) et
des agrégations streaming. Les lois se vérifient par tests de propriétés (Hypothesis).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import reduce

from nimbus.s03_algebraic_types import TypedReading, Valid


@dataclass(frozen=True)
class Monoid[A]:
    empty: A
    combine: Callable[[A, A], A]


# ---------------------------------------------------------------------------
# Instances simples
# ---------------------------------------------------------------------------

SUM: Monoid[float] = Monoid(0.0, lambda a, b: a + b)
PRODUCT: Monoid[float] = Monoid(1.0, lambda a, b: a * b)

# Exercice 6.1 — complétez les deux instances ci-dessous (élément neutre !)
MAXIMUM: Monoid[float] = Monoid(float("-inf"), lambda a, b: max(a, b))
MINIMUM: Monoid[float] = Monoid(float("inf"), lambda a, b: min(a, b))


def concat_tuples[A]() -> Monoid[tuple[A, ...]]:
    """Exercice 6.2 — monoïde de la concaténation de tuples."""
    return Monoid((), lambda a, b: a + b)


# ---------------------------------------------------------------------------
# Statistiques descriptives comme monoïde
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stats:
    n: int
    total: float
    sum_squares: float
    minimum: float
    maximum: float

    @property
    def average(self) -> float | None:
        return self.total / self.n if self.n else None

    @property
    def variance(self) -> float | None:
        """Variance de population. (Numériquement naïve : voir l'algorithme de Welford/Chan en bonus.)"""
        if not self.n:
            return None
        m = self.total / self.n
        return max(0.0, self.sum_squares / self.n - m * m)


def stats_of(x: float) -> Stats:
    """Exercice 6.3 — les statistiques d'un seul point."""
    return Stats(1, x, x * x, x, x)

def _combine_stats(a: Stats, b: Stats) -> Stats:
    return Stats(
        a.n + b.n,
        a.total + b.total,
        a.sum_squares + b.sum_squares,
        min(a.minimum, b.minimum),
        max(a.maximum, b.maximum),
    )

# Exercice 6.4 — le monoïde STATS (neutre + combinaison)
STATS: Monoid[Stats] = Monoid(Stats(0, 0.0, 0.0, float("inf"), float("-inf")), _combine_stats)


def fold_map[A, B](xs: Iterable[A], f: Callable[[A], B], m: Monoid[B]) -> B:
    """Exercice 6.5 — transforme chaque élément puis réduit avec le monoïde."""
    return reduce(m.combine, map(f, xs), m.empty)



def chunks[A](xs: Sequence[A], n: int) -> list[Sequence[A]]:
    """Fourni : découpe xs en n morceaux contigus (certains peuvent être vides)."""
    size = math.ceil(len(xs) / n) if xs else 0
    return [xs[i * size:(i + 1) * size] for i in range(n)] if size else [xs]


def fold_map_parallel[A, B](xs: Sequence[A], f: Callable[[A], B], m: Monoid[B], n: int = 4) -> B:
    parts = chunks(xs, n)
    with ThreadPoolExecutor(max_workers=n) as pool:
        partials = list(pool.map(lambda part: fold_map(part, f, m), parts))
    return reduce(m.combine, partials, m.empty)


def dict_monoid[K, V](m: Monoid[V]) -> Monoid[Mapping[K, V]]:
    def combine(a: Mapping[K, V], b: Mapping[K, V]) -> Mapping[K, V]:
        merged = dict(a)                      # copie : a et b ne sont jamais modifiés
        for k, v in b.items():
            merged[k] = m.combine(merged[k], v) if k in merged else v
        return merged

    return Monoid({}, combine)


def temperature_stats_by_station(readings: Sequence[TypedReading]) -> Mapping[str, Stats]:
    """Exercice 6.8 — fil rouge : statistiques de température (mesures valides uniquement)
    par station, en UNE passe `fold_map_parallel` avec `dict_monoid(STATS)`."""
    def station_stats(r: TypedReading) -> Mapping[str, Stats]:
        match r.temperature_c:
            case Valid(t):
                return {r.station: stats_of(t)}
            case _:
                return {}

    return fold_map_parallel(readings, station_stats, dict_monoid(STATS))