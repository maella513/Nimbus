"""Séance 9 — Effets fonctionnels : « un programme est une valeur » (à la ZIO).

Idée popularisée par John A. De Goes (ZIO, Scala) : au lieu d'EXÉCUTER des effets
de bord, on construit une DESCRIPTION du programme (une structure de données
immuable), puis un INTERPRÉTEUR l'exécute « au bout du monde » (dans `main`).

Conséquences :
- `retry`, `or_else`, `timeout`... deviennent de simples fonctions sur des valeurs ;
- le cœur métier reste pur, testable sans fichier ni réseau (on injecte de faux services) ;
- l'interpréteur peut être sûr vis-à-vis de la pile (pas de récursion Python).

Notre `Effect[A]` est une version minuscule de `ZIO[R, E, A]` : l'erreur est une
`Exception` et l'environnement R est passé explicitement (`Services`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from nimbus.s05_errors import Err, Ok, Result

# ---------------------------------------------------------------------------
# Les primitives (fournies) : un petit langage dont les programmes sont des valeurs
# ---------------------------------------------------------------------------


class Effect[A]:
    """Classe de base. Les combinateurs ci-dessous sont à compléter."""

    def flat_map[B](self, f: Callable[[A], Effect[B]]) -> Effect[B]:
        return FlatMap(self, f)

    def fold[B](self, on_failure: Callable[[Exception], Effect[B]], on_success: Callable[[A], Effect[B]]) -> Effect[B]:
        return Fold(self, on_failure, on_success)

    # -- Exercices 9.1 à 9.6 : n'utiliser QUE flat_map, fold, success, failure -----

    def map[B](self, f: Callable[[A], B]) -> Effect[B]:
        """Exercice 9.1"""
        return self.flat_map(lambda a: success(f(a)))

    def zip[B](self, other: Effect[B]) -> Effect[tuple[A, B]]:
        """Exercice 9.2 — exécute self puis autre, renvoie le couple des résultats."""
        return self.flat_map(lambda a: other.flat_map(lambda b: success((a, b))))

    def tap(self, f: Callable[[A], Effect[Any]]) -> Effect[A]:
        """Exercice 9.3 — exécute l'effet f(a) pour son effet de bord, mais renvoie a."""
        return self.flat_map(lambda a: f(a).flat_map(lambda _: success(a)))

    def catch_all(self, handler: Callable[[Exception], Effect[A]]) -> Effect[A]:
        """Exercice 9.4 — en cas d'échec, continue avec handler(error)."""
        return self.fold(handler, success)

    def or_else(self, alternative: Effect[A]) -> Effect[A]:
        """Exercice 9.5"""
        return self.catch_all(lambda _: alternative)

    def retry(self, n: int) -> Effect[A]:
        """Exercice 9.6 — réessaie jusqu'à n fois supplémentaires.

        Question clé : pourquoi ceci est-il IMPOSSIBLE avec une fonction Python
        ordinaire qui a déjà été appelée, mais trivial avec une description d'effet ?
        """
        remaining = max(0, n)
        def recover(error: Exception) -> Effect[A]:
            return self.retry(remaining - 1) if remaining else failure(error)
        return self.catch_all(recover)


@dataclass(frozen=True)
class Succeed[A](Effect[A]):
    value: A


@dataclass(frozen=True)
class Fail(Effect[Any]):
    error: Exception


@dataclass(frozen=True)
class Suspend[A](Effect[A]):
    """Encapsule un effet de bord SANS l'exécuter. Une exception levée devient un Fail (échec)."""

    thunk: Callable[[], A]


@dataclass(frozen=True)
class FlatMap[A, B](Effect[B]):
    effect: Effect[A]
    then: Callable[[A], Effect[B]]


@dataclass(frozen=True)
class Fold[A, B](Effect[B]):
    effect: Effect[A]
    on_failure: Callable[[Exception], Effect[B]]
    on_success: Callable[[A], Effect[B]]


def success[A](a: A) -> Effect[A]:
    return Succeed(a)


def failure(e: Exception) -> Effect[Any]:
    return Fail(e)


def suspend[A](thunk: Callable[[], A]) -> Effect[A]:
    return Suspend(thunk)


def for_each[A, B](xs: Iterable[A], f: Callable[[A], Effect[B]]) -> Effect[list[B]]:
    """Exercice 9.7 — `traverse` pour les effets : exécute f sur chaque élément, en séquence,
    et rassemble les résultats. Indice : partir de success([]) et enchaîner des flat_map."""
    result: Effect[list[B]] = success([])
    for x in xs:
        def append(values: list[B], item: A = x) -> Effect[list[B]]:
            return f(item).map(lambda value: [*values, value])
        result = result.flat_map(append)
    return result


# ---------------------------------------------------------------------------
# L'interpréteur : le SEUL endroit où les effets se produisent réellement
# ---------------------------------------------------------------------------


def execute[A](program: Effect[A]) -> Result[A, Exception]:
    """Exercice 9.8 — interpréteur itératif, sûr pour la pile.

    On maintient `current` (l'effet à évaluer) et une pile de continuations
    (des FlatMap et des Fold en attente).
      Succeed(v)    : dépiler jusqu'à trouver une continuation de succès
                      (FlatMap.then ou Fold.on_success) ; pile vide -> Ok(v)
      Fail(e)    : dépiler en IGNORANT les FlatMap jusqu'à un Fold -> on_failure(e) ;
                      pile vide -> Err(e)
      Suspend(t)  : exécuter t() ; résultat -> Succeed, exception -> Fail
      FlatMap/Fold  : empiler le nœud, continuer avec son `effect`
    """
    current: Effect[Any] = program
    stack: list[FlatMap[Any, Any] | Fold[Any, Any]] = []
    while True:
        if isinstance(current, (FlatMap, Fold)):
            stack.append(current)
            current = current.effect
        elif isinstance(current, Suspend):
            try:
                current = Succeed(current.thunk())
            except Exception as error:
                current = Fail(error)
        elif isinstance(current, Succeed):
            if not stack:
                return Ok(current.value)
            continuation = stack.pop()
            try:
                current = (continuation.then(current.value) if isinstance(continuation, FlatMap)
                           else continuation.on_success(current.value))
            except Exception as error:
                current = Fail(error)
        elif isinstance(current, Fail):
            while stack and isinstance(stack[-1], FlatMap):
                stack.pop()
            if not stack:
                return Err(current.error)
            handler = stack.pop()
            assert isinstance(handler, Fold)
            try:
                current = handler.on_failure(current.error)
            except Exception as error:
                current = Fail(error)
        else:
            raise TypeError(f"Unknown effect: {type(current).__name__}")


# ---------------------------------------------------------------------------
# Services (« environnement » R de ZIO) : injection de dépendances fonctionnelle
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Services:
    read: Callable[[str], str]
    save: Callable[[str, str], None]
    display: Callable[[str], None]


def read_file(s: Services, path: str) -> Effect[str]:
    """Exercice 9.9 — décrire (sans exécuter !) la lecture d'un fichier."""
    return suspend(lambda: s.read(path))


def write_file(s: Services, path: str, content: str) -> Effect[None]:
    """Exercice 9.10"""
    return suspend(lambda: s.save(path, content))


def display(s: Services, message: str) -> Effect[None]:
    """Exercice 9.11"""
    return suspend(lambda: s.display(message))
