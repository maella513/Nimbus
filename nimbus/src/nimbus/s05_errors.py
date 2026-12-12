"""Séance 5 — Gestion fonctionnelle des erreurs : Option, Result, Validation.

Une exception est un `goto` invisible dans la signature. Ici l'échec devient une
VALEUR : `Result[T, E] = Ok[T] | Err[E]` (Either en Scala/Haskell).

- `map`      : transformer la valeur si succès       -> foncteur
- `flat_map` : enchaîner une opération qui peut échouer -> monade (s'arrête au 1er échec)
- `Validation` : combiner des vérifications INDÉPENDANTES en accumulant TOUTES les
  erreurs -> foncteur applicatif. Indispensable pour un rapport de qualité de données.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from typing import Any

from nimbus.datagen import STATIONS
from nimbus.s02_higher_order import COLUMNS, split_csv
from nimbus.s03_algebraic_types import BOUNDS, TypedReading, parse_reading

# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ok[T]:
    value: T

    def map[U](self, f: Callable[[T], U]) -> Ok[U]:
        """Exercice 5.1a"""
        return Ok(f(self.value))

    def flat_map[U, E](self, f: Callable[[T], Result[U, E]]) -> Result[U, E]:
        """Exercice 5.1b"""
        return f(self.value)

    def get_or(self, default: Any) -> T:
        return self.value

    def is_ok(self) -> bool:
        return True


@dataclass(frozen=True)
class Err[E]:
    error: E

    def map(self, f: Callable[[Any], Any]) -> Err[E]:
        """Exercice 5.1c — un échec reste un échec."""
        return self

    def flat_map(self, f: Callable[[Any], Any]) -> Err[E]:
        """Exercice 5.1d"""
        return self

    def get_or[T](self, default: T) -> T:
        return default

    def is_ok(self) -> bool:
        return False


type Result[T, E] = Ok[T] | Err[E]


def attempt[T](f: Callable[[], T]) -> Result[T, str]:
    """Exercice 5.2 — pont avec le monde à exceptions : exécute f, capture l'exception en Err(message)."""
    try:
        return Ok(f())
    except Exception as exc:
        return Err(f"{type(exc).__name__}: {exc}")


def traverse[A, B, E](xs: Iterable[A], f: Callable[[A], Result[B, E]]) -> Result[list[B], E]:
    """Exercice 5.3 — applique f à chaque élément ; Ok(liste) si tout réussit, sinon le PREMIER Err."""
    result: list[B] = []
    for x in xs:
        item = f(x)
        match item:
            case Err(): return item
            case Ok(value): result.append(value)
    return Ok(result)


# ---------------------------------------------------------------------------
# Validation (accumule les erreurs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Success[T]:
    value: T


@dataclass(frozen=True)
class Failures:
    errors: tuple[str, ...]


type Validation[T] = Success[T] | Failures


def validate[T](condition: bool, value: T, message: str) -> Validation[T]:
    """Fourni."""
    return Success(value) if condition else Failures((message,))


def combine(*validations: Validation[Any]) -> Validation[tuple[Any, ...]]:
    """Exercice 5.4 — combine N validations INDÉPENDANTES.

    Tous Success -> Success(tuple des valeurs) ; sinon Failures(concaténation de TOUTES les erreurs).
    """
    values: list[Any] = []
    errors: list[str] = []
    for item in validations:
        match item:
            case Success(value): values.append(value)
            case Failures(errs): errors.extend(errs)
    return Failures(tuple(errors)) if errors else Success(tuple(values))


def _date_iso(s: str) -> Validation[str]:
    """Fourni (utilise `attempt`)."""
    match attempt(lambda: date.fromisoformat(s)):
        case Ok(_):
            return Success(s)
        case Err(_):
            return Failures((f"date invalide {s!r}",))
    raise AssertionError  # inatteignable


def validate_line(fields: list[str]) -> Validation[TypedReading]:
    """Exercice 5.5 — valide la STRUCTURE d'une ligne et construit le TypedReading.

    Vérifications (toutes, sans s'arrêter à la première) :
      - nombre de colonnes == len(COLUMNS)         sinon "attendu 7 colonnes, reçu N"
        (si ce test échoue, inutile d'aller plus loin : renvoyer directement l'échec)
      - date au format ISO (utiliser `_date_iso`)
      - station dans STATIONS                         sinon "station inconnue 'X'"
    Les mesures elles-mêmes ne font PAS échouer la ligne : elles deviennent des
    `Measurement` via `parse_reading` (séance 3).
    """
    if len(fields) != len(COLUMNS):
        return Failures((f"attendu {len(COLUMNS)} colonnes, reçu {len(fields)}",))
    date_str, station = fields[0], fields[1]
    checks = combine(
        _date_iso(date_str),
        validate(station in STATIONS, station, f"station inconnue {station!r}"),
    )
    match checks:
        case Failures(): return checks
        case Success():
            return Success(parse_reading(date_str, station, dict(zip(COLUMNS[2:], fields[2:]))))


@dataclass(frozen=True)
class Loaded:
    readings: tuple[TypedReading, ...]
    rejected: tuple[tuple[int, tuple[str, ...]], ...]  # (numéro de ligne dans le fichier, errors)


def load(csv_text: str) -> Loaded:
    """Exercice 5.6 — découpe (séance 2) puis valide chaque ligne et partitionne.

    Numéro de ligne : 2 pour la première ligne de données (l'en-tête est la ligne 1).
    """
    readings: list[TypedReading] = []
    rejected: list[tuple[int, tuple[str, ...]]] = []
    for number, fields in enumerate(split_csv(csv_text), start=2):
        match validate_line(fields):
            case Success(reading): readings.append(reading)
            case Failures(errors): rejected.append((number, errors))
    return Loaded(tuple(readings), tuple(rejected))


# Bloc 3 — compte rendu des rejets et validation lazy.
def rejection_report(loaded: Loaded) -> str:
    """Compte rendu déterministe : numéro de ligne et toutes les erreurs."""
    return "\n".join(f"ligne {number} : {'; '.join(errors)}"
                     for number, errors in loaded.rejected)


def rejection_counts(loaded: Loaded) -> dict[str, int]:
    """Compter les rejets par nature, indépendamment de leur valeur brute."""
    return _count_errors(Failures(errors) for _, errors in loaded.rejected)


def validate_stream(lines: Iterable[str]) -> Iterator[Validation[TypedReading]]:
    """Valider les données une ligne à la fois, en ignorant l'en-tête CSV."""
    rows = iter(lines)
    next(rows, None)
    for line in rows:
        yield validate_line(line.rstrip("\r\n").split(","))


def _error_kind(message: str) -> str:
    if message.startswith("attendu "):
        return "colonnes"
    if message.startswith("date invalide"):
        return "date"
    if message.startswith("station inconnue"):
        return "station"
    return "autre"


def _count_errors(validations: Iterable[Validation[TypedReading]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in validations:
        if isinstance(item, Failures):
            for message in item.errors:
                kind = _error_kind(message)
                counts[kind] = counts.get(kind, 0) + 1
    return counts


def error_profile(lines: Iterable[str]) -> dict[str, int]:
    """Profil des erreurs en mémoire bornée, sans conserver les relevés."""
    return _count_errors(validate_stream(lines))
