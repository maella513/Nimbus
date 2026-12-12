"""Séance 7 — La programmation fonctionnelle au cœur du ML moderne : JAX.

JAX exige des fonctions PURES. En échange, il offre des TRANSFORMATIONS DE FONCTIONS
(des fonctions d'ordre supérieur !) :
    jax.grad(f)  -> la fonction gradient de f        (différentiation automatique)
    jax.vmap(f)  -> f vectorisée sur un lot           (plus de boucles sur les exemples)
    jax.jit(f)   -> f compilée par XLA                (vitesse, y compris sur CPU de laptop)
    jax.lax.scan -> une boucle exprimée comme un fold (séance 4 !)

Les paramètres sont immuables : un pas d'optimisation est une fonction
    (paramètres, données) -> nouveaux paramètres
exactement comme l'état dans `optax` ou `flax`.

Avant JAX, on construit une mini différentiation automatique avec les nombres duaux
pour démystifier `grad`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp

from nimbus.s03_algebraic_types import TypedReading, Valid, is_complete, measurements

# ---------------------------------------------------------------------------
# Partie A — différentiation automatique « à la main » : nombres duaux
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dual:
    """a + b·ε avec ε² = 0.  Si on évalue f(x + 1·ε), on obtient f(x) + f'(x)·ε."""

    val: float
    eps: float = 0.0

    @staticmethod
    def _lift(x: Dual | float) -> Dual:
        return x if isinstance(x, Dual) else Dual(float(x), 0.0)

    def __add__(self, other: Dual | float) -> Dual:
        """Exercice 7.1a"""
        other = self._lift(other)
        return Dual(self.val + other.val, self.eps + other.eps)

    def __mul__(self, other: Dual | float) -> Dual:
        """Exercice 7.1b — (a + bε)(c + dε) = ac + (ad + bc)ε"""
        other = self._lift(other)
        return Dual(self.val * other.val, self.val * other.eps + self.eps * other.val)

    def __sub__(self, other: Dual | float) -> Dual:
        return self + Dual._lift(other) * -1.0

    def __pow__(self, n: int) -> Dual:
        result = Dual(1.0)
        for _ in range(n):
            result = result * self
        return result

    __radd__ = __add__
    __rmul__ = __mul__


def exp_dual(x: Dual) -> Dual:
    """Exercice 7.1c — exp(a + bε) = exp(a) + b·exp(a)·ε"""
    value = math.exp(x.val)
    return Dual(value, x.eps * value)


def derivative(f: Callable[[Dual], Dual]) -> Callable[[float], float]:
    """Exercice 7.1d — fonction d'ordre supérieur : renvoie la fonction dérivée de f."""
    return lambda x: f(Dual(x, 1.0)).eps


# ---------------------------------------------------------------------------
# Partie B — jeu de données « va-t-il pleuvoir demain ? »
# ---------------------------------------------------------------------------

RAIN_THRESHOLD_MM = 0.2


def _neighbours(r1: TypedReading, r2: TypedReading) -> bool:
    return (date.fromisoformat(r2.date) - date.fromisoformat(r1.date)).days == 1


def build_dataset(readings: Sequence[TypedReading]) -> tuple[list[tuple[float, ...]], list[float]]:
    """Exercice 7.2 — exemples (x_t, y_{t+1}), station par station.

    - trier par (station, date) puis grouper par station (itertools.groupby)
    - pour chaque couple de relevés CONSÉCUTIFS (zip(rs, rs[1:])) dont les dates
      se suivent (`_neighbours`), que r_t est complet (`is_complete`)
      et que la pluie de r_{t+1} est Valid :
        x = valeurs des 5 mesures de r_t, y = 1.0 si rain(t+1) > RAIN_THRESHOLD_MM sinon 0.0
    """
    examples = forecast_examples(readings)
    return [example.features for example in examples], [example.label for example in examples]


class ForecastExample(NamedTuple):
    observed_on: str
    target_on: str
    features: tuple[float, ...]
    label: float


def forecast_examples(readings: Sequence[TypedReading]) -> list[ForecastExample]:
    """Construit les exemples valides avec leurs dates d’observation et de cible."""
    examples: list[ForecastExample] = []
    ordered = sorted(readings, key=lambda row: (row.station, row.date))
    for _, group in groupby(ordered, key=lambda row: row.station):
        rows = list(group)
        for today, tomorrow in zip(rows, rows[1:]):
            if _neighbours(today, tomorrow) and is_complete(today) and isinstance(tomorrow.rain_mm, Valid):
                features = tuple(m.value for m in measurements(today) if isinstance(m, Valid))
                label = float(tomorrow.rain_mm.value > RAIN_THRESHOLD_MM)
                examples.append(ForecastExample(today.date, tomorrow.date, features, label))
    return examples


def chronological_split(
    examples: Sequence[ForecastExample],
) -> tuple[str, list[ForecastExample], list[ForecastExample]]:
    """Réserve les derniers jours d’observation et écarte les exemples à cheval sur la coupure."""
    dates = sorted({example.observed_on for example in examples})
    if len(dates) < 3:
        raise ValueError("Au moins trois dates d’observation sont nécessaires")
    cutoff = dates[len(dates) * 4 // 5]
    train = [example for example in examples if example.target_on < cutoff]
    test = [example for example in examples if example.observed_on >= cutoff]
    return cutoff, train, test


class Normalization(NamedTuple):
    average: jax.Array
    std_dev: jax.Array


def standardize(X: jax.Array) -> tuple[jax.Array, Normalization]:
    """Exercice 7.3 — centre-réduit chaque colonne ; renvoie aussi les paramètres utilisés.

    (Remplacer un écart-type nul par 1.0 pour éviter la division par zéro : `jnp.where`.)
    """
    average = jnp.mean(X, axis=0)
    std_dev = jnp.std(X, axis=0)
    scale = jnp.where(std_dev == 0, 1.0, std_dev)
    return (X - average) / scale, Normalization(average, scale)


# ---------------------------------------------------------------------------
# Partie C — régression logistique purement fonctionnelle
# ---------------------------------------------------------------------------


class Params(NamedTuple):
    """Un NamedTuple est un « pytree » : JAX sait le parcourir (grad, tree_map...)."""

    w: jax.Array
    b: jax.Array


def init_params(n_variables: int) -> Params:
    return Params(jnp.zeros(n_variables), jnp.array(0.0))


def predict_one(params: Params, x: jax.Array) -> jax.Array:
    """Exercice 7.4 — probabilité de pluie pour UN exemple x (vecteur) : sigmoïde(w·x + b)."""
    return jax.nn.sigmoid(jnp.dot(params.w, x) + params.b)


def predict_batch(params: Params, X: jax.Array) -> jax.Array:
    """Exercice 7.5 — vectoriser `predict_one` sur toutes les lignes de X avec `jax.vmap`.

    Indice : in_axes=(None, 0) — on ne vectorise pas sur les paramètres.
    """
    return jax.vmap(predict_one, in_axes=(None, 0))(params, X)


def loss(params: Params, X: jax.Array, y: jax.Array) -> jax.Array:
    """Exercice 7.6 — entropie croisée binaire moyenne (clipper p dans [1e-7, 1 - 1e-7])."""
    p = jnp.clip(predict_batch(params, X), 1e-7, 1 - 1e-7)
    return -jnp.mean(y * jnp.log(p) + (1 - y) * jnp.log1p(-p))


def gradient_step(params: Params, X: jax.Array, y: jax.Array, lr: float) -> Params:
    """Exercice 7.7 — un pas de descente de gradient, SANS muter params.

    g = jax.grad(loss)(params, X, y) a la même structure que params (un Params !).
    `jax.tree_util.tree_map(lambda p, g: ..., params, g)` applique la mise à jour feuille à feuille.
    """
    gradient = jax.grad(loss)(params, X, y)
    return cast(Params, jax.tree_util.tree_map(lambda value, slope: value - lr * slope, params, gradient))


def train(params: Params, X: jax.Array, y: jax.Array, lr: float = 0.5, n_iter: int = 300) -> tuple[Params, jax.Array]:
    """Exercice 7.8 — boucle d'entraînement exprimée comme un FOLD avec `jax.lax.scan`.

    scan(step, initial_state, xs=None, length=n_iter) où
        step(params, _) -> (new_params, current_loss)
    Renvoie (params finaux, historique des pertes).
    Bonus : décorer une fonction interne avec @jax.jit et mesurer le gain.
    """
    def step(current: Params, _: None) -> tuple[Params, jax.Array]:
        value, gradient = jax.value_and_grad(loss)(current, X, y)
        updated = jax.tree_util.tree_map(lambda p, g: p - lr * g, current, gradient)
        return updated, value

    return jax.lax.scan(step, params, xs=None, length=n_iter)


def accuracy(params: Params, X: jax.Array, y: jax.Array) -> float:
    """Exercice 7.9 — proportion de prédictions correctes au seuil 0.5."""
    return float(jnp.mean((predict_batch(params, X) > 0.5) == y))
