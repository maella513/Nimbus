"""Bloc 2, partie C — Un pipeline lazy à grande échelle, en mémoire constante.

On assemble les briques de la partie A (higher-order functions, generators) et de
la partie B (ADT) pour traiter des centaines de milliers de lignes sans les charger en mémoire.
Chaque étape est un generator : une ligne entre, une valeur sort, rien n'est stocké.
C'est le principe des transformations lazy de Spark et Polars (parcours Big Data).

Les tests mesurent le pic mémoire avec `tracemalloc` : une solution qui construit
une liste de toutes les lignes échoue, même si le résultat est juste.
"""


from __future__ import annotations
from collections import Counter
from typing import assert_never
import itertools
from collections.abc import Callable, Iterable, Iterator
from nimbus.s03_algebraic_types import (
    BOUNDS, Alert, Heatwave, Frost, Flood, TypedReading, NoAlert, Storm, Valid, detect,
    parse_reading,
)


def readings(lines: Iterable[str]) -> Iterator[TypedReading]:
    rows = (line.split(",") for line in itertools.islice(lines, 1, None))
    return (
        parse_reading(c[0], c[1], dict(zip(BOUNDS, c[2:])))
        for c in rows
        if len(c) == 7
    )


def _alert_name(a: Alert) -> str | None:
    match a:
        case Storm():
            return "storm"
        case Flood():
            return "flood"
        case Heatwave():
            return "heatwave"
        case Frost():
            return "frost"
        case NoAlert():
            return None
        case _:
            assert_never(a)


def count_alerts(rs: Iterable[TypedReading]) -> dict[str, int]:
    names = (n for n in map(_alert_name, map(detect, rs)) if n is not None)
    counts = Counter(names)
    return {k: counts[k] for k in ("storm", "flood", "heatwave", "frost")}


def first_n[A](predicate: Callable[[A], bool], n: int, xs: Iterable[A]) -> list[A]:
    return list(itertools.islice(filter(predicate, xs), n))

def is_alert(a: Alert) -> bool:
    """Fourni."""
    return not isinstance(a, NoAlert)

def max_temperature_by_station(rs: Iterable[TypedReading]) -> dict[str, float]:
    best: dict[str, float] = {}
    for r in rs:
        match r.temperature_c:
            case Valid(t):
                best[r.station] = max(t, best.get(r.station, t))
            case _:
                pass
    return best