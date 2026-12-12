r"""Bloc 2 — DÉFI ★★★ (facultatif) : un langage de règles d'alerte, avec des parser combinators.

Objectif : que l'ingénieur météo écrive ses règles en texte, par exemple

    temperature_c >= 30 and (wind_kmh > 60 or not rain_mm < 10)

et que le programme les transforme en un algebraic data type (l'AST), puis les évalue
sur des relevés.

Un parser est une FONCTION : (text, position) -> Parsed(value, new_position) | Failed(position, expected).
Les parser combinators sont des higher-order functions qui prennent des parsers et
renvoient un nouveau parser (séquence, alternative, répétition...). C'est la technique
de Parsec (Haskell), de FastParse (Scala) ou de nom (Rust).

Grammaire (du moins prioritaire au plus prioritaire) :

    expr        := term ("or" term)*              -- associatif à gauche
    term        := factor ("and" factor)*         -- associatif à gauche
    factor      := "not" factor | "(" expr ")" | comparison
    comparison  := variable comparator number
    variable    := une clé de BOUNDS (temperature_c, humidity_pct, pressure_hpa, wind_kmh, rain_mm)
    comparator  := ">=" | "<=" | "==" | "!=" | ">" | "<"
    number      := -?[0-9]+(\.[0-9]+)?

Les espaces sont ignorés avant chaque élément. Difficulté : D1-D3 ★★, D4-D5 ★★★, D7 ★★★★
(le test de round-trip est une propriété Hypothesis sur des AST aléatoires).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, assert_never

from nimbus.s03_algebraic_types import BOUNDS, TypedReading, Valid

# ---------------------------------------------------------------------------
# Résultat d'un parser et AST (fournis)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Parsed[T]:
    value: T
    position: int


@dataclass(frozen=True)
class Failed:
    position: int
    expected: str


type ParseResult[T] = Parsed[T] | Failed
type Parser[T] = Callable[[str, int], ParseResult[T]]


@dataclass(frozen=True)
class Comparison:
    variable: str
    comparator: str
    value: float


@dataclass(frozen=True)
class And:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Or:
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Not:
    expr: Expr


type Expr = Comparison | And | Or | Not

OPERATORS = (">=", "<=", "==", "!=", ">", "<")      # l'ordre compte : ">=" avant ">"


def skip_spaces(text: str, pos: int) -> int:
    """Fourni."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


# ---------------------------------------------------------------------------
# D1 à D4 — les combinators
# ---------------------------------------------------------------------------


def literal(s: str) -> Parser[str]:
    """D1 ★★ — reconnaît exactement `s` (après les espaces). Échec : Failed(pos après espaces, repr(s))."""
    def read(text: str, pos: int) -> ParseResult[str]:
        pos = skip_spaces(text, pos)
        return Parsed(s, pos + len(s)) if text.startswith(s, pos) else Failed(pos, repr(s))
    return read


def pattern(regex: str, name: str) -> Parser[str]:
    """D1 ★★ — reconnaît l'expression régulière `regex` (après les espaces), échec nommé `name`.
    Indice : `re.compile(regex).match(text, pos)`."""
    compiled = re.compile(regex)

    def read(text: str, pos: int) -> ParseResult[str]:
        pos = skip_spaces(text, pos)
        match = compiled.match(text, pos)
        return Parsed(match.group(), match.end()) if match else Failed(pos, name)
    return read


def fmap[A, B](p: Parser[A], f: Callable[[A], B]) -> Parser[B]:
    """D2 ★★ — applique f à la valeur lue (le « map » des parsers)."""
    def read(text: str, pos: int) -> ParseResult[B]:
        result = p(text, pos)
        return result if isinstance(result, Failed) else Parsed(f(result.value), result.position)
    return read


def sequence(*ps: Parser[Any]) -> Parser[tuple[Any, ...]]:
    """D2 ★★ — applique les parsers l'un après l'autre ; renvoie le tuple des valeurs,
    ou le premier échec."""
    def read(text: str, pos: int) -> ParseResult[tuple[Any, ...]]:
        values = []
        for parser in ps:
            result = parser(text, pos)
            if isinstance(result, Failed):
                return result
            values.append(result.value)
            pos = result.position
        return Parsed(tuple(values), pos)
    return read


def alternative[A](*ps: Parser[A]) -> Parser[A]:
    """D3 ★★ — le premier parser qui réussit. Si tous échouent, renvoyer l'échec qui est
    allé le plus loin (position maximale) : c'est lui qui donne le meilleur message d'erreur."""
    def read(text: str, pos: int) -> ParseResult[A]:
        best = None
        for parser in ps:
            result = parser(text, pos)
            if isinstance(result, Parsed):
                return result
            if best is None or result.position > best.position:
                best = result
        return best if best is not None else Failed(pos, "alternative")
    return read


def chain_left(element: Parser[Expr], separator: Parser[str],
                  build: Callable[[Expr, Expr], Expr]) -> Parser[Expr]:
    """D4 ★★★ — element (separateur element)*, combiné de façon associative à gauche :
    a or b or c  ->  build(build(a, b), c). C'est un fold (bloc 3) !"""
    def read(text: str, pos: int) -> ParseResult[Expr]:
        result = element(text, pos)
        if isinstance(result, Failed):
            return result
        value, pos = result.value, result.position
        while True:
            sep = separator(text, pos)
            if isinstance(sep, Failed):
                return Parsed(value, pos)
            right = element(text, sep.position)
            if isinstance(right, Failed):
                return Parsed(value, pos)
            value, pos = build(value, right.value), right.position
    return read


# ---------------------------------------------------------------------------
# D5 — la grammaire complète
# ---------------------------------------------------------------------------


def parse(text: str) -> Expr | Failed:
    """D5 ★★★ — texte -> AST, ou Failed si le texte n'est pas une règle valide.

    Tout le texte doit être consommé (espaces finaux compris) ; sinon Failed(position, "end of rule").
    Les mots-clés "and", "or", "not" ne doivent pas être confondus avec le début d'une variable.
    La récursion (factor -> "(" expr ")") se règle avec une fonction qui appelle `expr` au moment
    du parsing, pas au moment de la construction.
    """
    variable = pattern(r"(?:" + "|".join(map(re.escape, BOUNDS)) + r")\b", "variable")
    comparator = alternative(*(literal(op) for op in OPERATORS))
    number = pattern(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", "number")
    comparison = fmap(sequence(variable, comparator, number),
                      lambda parts: Comparison(parts[0], parts[1], float(parts[2])))
    negation = pattern(r"not\b", "not")

    def factor(source: str, pos: int) -> ParseResult[Expr]:
        return alternative(
            fmap(sequence(negation, factor), lambda parts: Not(parts[1])),
            fmap(sequence(literal("("), expression, literal(")")), lambda parts: parts[1]),
            comparison,
        )(source, pos)

    term = chain_left(factor, pattern(r"and\b", "and"), And)
    expression = chain_left(term, pattern(r"or\b", "or"), Or)
    result = expression(text, 0)
    if isinstance(result, Failed):
        return result
    end = skip_spaces(text, result.position)
    return result.value if end == len(text) else Failed(end, "end of rule")


# ---------------------------------------------------------------------------
# D6, D7 — interpréter et afficher l'AST
# ---------------------------------------------------------------------------


def evaluate(e: Expr, r: TypedReading) -> bool:
    """D6 ★★ — vrai si le relevé vérifie la règle. Une comparaison sur une mesure qui
    n'est pas Valid est fausse (et donc `negation` de cette comparaison est vraie)."""
    from operator import eq, ge, gt, le, lt, ne

    match e:
        case Comparison(variable, comparator, threshold):
            measurement = getattr(r, variable)
            operators = {">=": ge, "<=": le, "==": eq, "!=": ne, ">": gt, "<": lt}
            return isinstance(measurement, Valid) and operators[comparator](measurement.value, threshold)
        case And(left, right):
            return evaluate(left, r) and evaluate(right, r)
        case Or(left, right):
            return evaluate(left, r) or evaluate(right, r)
        case Not(expr):
            return not evaluate(expr, r)


def render(e: Expr) -> str:
    """D7 ★★★★ — AST -> texte, tel que `parse(render(e)) == e` pour TOUT AST.

    Les nombres doivent se relire à l'identique (`repr(float)` convient). Le plus simple :
    parenthéser chaque And et chaque Or. Bonus : n'écrire que les parenthèses nécessaires.
    """
    match e:
        case Comparison(variable, comparator, value):
            return f"{variable} {comparator} {value!r}"
        case And(left, right):
            return f"({render(left)} and {render(right)})"
        case Or(left, right):
            return f"({render(left)} or {render(right)})"
        case Not(expr):
            return f"not {render(expr)}"
