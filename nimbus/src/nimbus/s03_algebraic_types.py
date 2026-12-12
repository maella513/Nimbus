"""Séance 3 — Types algébriques de données (ADT) et filtrage par motif.

Type produit  : « A ET B »  -> dataclass (un relevé a une date ET une station ET ...)
Type somme    : « A OU B »  -> union de dataclasses (une mesure est valide OU manquante OU aberrante)

Principe : « make illegal states unrepresentable » (Yaron Minsky).
Le `match` + `assert_never` laisse le vérificateur de types (mypy --strict)
signaler tout cas oublié.
"""

from __future__ import annotations
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import assert_never

# ---------------------------------------------------------------------------
# Le type somme `Measurement` (fourni)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Valid:
    value: float


@dataclass(frozen=True)
class Missing:
    pass


@dataclass(frozen=True)
class Outlier:
    raw: str
    reason: str


type Measurement = Valid | Missing | Outlier

MISSING_VALUES = frozenset({"", "NA", "-", "null"})

# Bornes physiquement plausibles par variable (fourni)
BOUNDS: dict[str, tuple[float, float]] = {
    "temperature_c": (-40.0, 50.0),
    "humidity_pct": (0.0, 100.0),
    "pressure_hpa": (900.0, 1080.0),
    "wind_kmh": (0.0, 250.0),
    "rain_mm": (0.0, 300.0),
}


@dataclass(frozen=True)
class TypedReading:
    """Type produit dont les champs sont des types sommes."""

    date: str
    station: str
    temperature_c: Measurement
    humidity_pct: Measurement
    pressure_hpa: Measurement
    wind_kmh: Measurement
    rain_mm: Measurement


# ---------------------------------------------------------------------------
# Exercices
# ---------------------------------------------------------------------------


def parse_measurement(raw: str, lower: float, upper: float) -> Measurement:
    s = raw.strip()
    if s in MISSING_VALUES:
        return Missing()
    try:
        v = float(s)
    except ValueError:
        return Outlier(raw, "non numérique")
    if not (lower <= v <= upper):
        return Outlier(raw, "hors bornes")
    return Valid(v)


def value_or(m: Measurement, default: float) -> float:
    match m:
        case Valid(value):
            return value
        case Missing() | Outlier():
            return default


def describe(m: Measurement) -> str:
    match m:
        case Valid(value):
            return f"{value}"
        case Missing():
            return "manquante"
        case Outlier(raw, reason):
            return f"aberrante ({reason}) : '{raw}'"
        case _:
            assert_never(m)


def parse_reading(date: str, station: str, fields: dict[str, str]) -> TypedReading:
    def parse(name: str) -> Measurement:
        lower, upper = BOUNDS[name]
        return parse_measurement(fields[name], lower, upper)

    return TypedReading(
        date=date,
        station=station,
        temperature_c=parse("temperature_c"),
        humidity_pct=parse("humidity_pct"),
        pressure_hpa=parse("pressure_hpa"),
        wind_kmh=parse("wind_kmh"),
        rain_mm=parse("rain_mm"),
    )

def measurements(r: TypedReading) -> tuple[Measurement, ...]:
    """Fourni : les 5 mesures d'un relevé, dans l'ordre de BOUNDS."""
    return (r.temperature_c, r.humidity_pct, r.pressure_hpa, r.wind_kmh, r.rain_mm)


def is_complete(r: TypedReading) -> bool:
    return all(isinstance(m, Valid) for m in measurements(r))


def kind(m: Measurement) -> str:
    match m:
        case Valid():
            return "valid"
        case Missing():
            return "missing"
        case Outlier():
            return "outlier"
        case _:
            assert_never(m)


def count_by_kind(ms: Iterable[Measurement]) -> dict[str, int]:
    counts = Counter(kind(m) for m in ms)
    return {k: counts[k] for k in ("valid", "missing", "outlier")}


# ===========================================================================
# PARTIE B — Remplacer des valeurs magiques par un ADT (bloc 2)
# ===========================================================================
# Lisez `nimbus/s03_legacy_alerts.py` : -999 pour « pas de valeur », des
# chaînes pour le type d'alerte, None pour « rien ». Ci-dessous, le même domaine
# modélisé par un sum type. Les seuils sont ceux du legacy.

HEATWAVE_THRESHOLD = 25.0
FROST_THRESHOLD = 0.0
STORM_THRESHOLD = 28.0
FLOOD_THRESHOLD = 15.0


@dataclass(frozen=True)
class Storm:
    wind_kmh: float


@dataclass(frozen=True)
class Flood:
    rain_mm: float


@dataclass(frozen=True)
class Heatwave:
    temperature_c: float


@dataclass(frozen=True)
class Frost:
    temperature_c: float


@dataclass(frozen=True)
class NoAlert:
    pass


type Alert = Storm | Flood | Heatwave | Frost | NoAlert


def detect(r: TypedReading) -> Alert:
    match (r.wind_kmh, r.rain_mm, r.temperature_c):
        case (Valid(w), _, _) if w >= STORM_THRESHOLD:
            return Storm(w)
        case (_, Valid(rain), _) if rain >= FLOOD_THRESHOLD:
            return Flood(rain)
        case (_, _, Valid(t)) if t >= HEATWAVE_THRESHOLD:
            return Heatwave(t)
        case (_, _, Valid(t)) if t <= FROST_THRESHOLD:
            return Frost(t)
        case _:
            return NoAlert()


def message(date: str, station: str, a: Alert) -> str | None:
    match a:
        case Storm(wind_kmh):
            return f"{date} {station} : tempête, vent {wind_kmh:.1f} km/h"
        case Flood(rain_mm):
            return f"{date} {station} : risque d'inondation, {rain_mm:.1f} mm"
        case Heatwave(temperature_c):
            return f"{date} {station} : canicule, {temperature_c:.1f} °C"
        case Frost(temperature_c):
            return f"{date} {station} : gel, {temperature_c:.1f} °C"
        case NoAlert():
            return None
        case _:
            assert_never(a)


def alert_report(lines: Iterable[list[str]]) -> list[str]:
    messages = (
        message(c[0], c[1], detect(parse_reading(c[0], c[1], dict(zip(BOUNDS, c[2:])))))
        for c in lines
        if len(c) == 7
    )
    return [m for m in messages if m is not None]