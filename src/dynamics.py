"""Dynamical systems tools for discrete-time maps h(t+1) = F(h(t)).

Nothing here knows about the task. Every function takes any object with
    f(H)   -> F(H)              H has shape (..., N)
    jac(H) -> Jacobian of F     shape (..., N, N)
so the same code can be tested on maps with known answers (one neuron, the
logistic map, a rotation) before it is used on trained networks.

Time is discrete, so "stable" always means |lambda| < 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

Array = np.ndarray


class DiscreteMap(Protocol):
    dim: int
    def f(self, h: Array) -> Array: ...
    def jac(self, h: Array) -> Array: ...


@dataclass(frozen=True)
class TanhMap:
    """The RNN during the delay: zero input, no noise. F(h) = tanh(W h + b).

    With a 1x1 matrix W = [[w]] and b = 0 this is the one-neuron example.
    """
    W: Array
    b: Array

    @classmethod
    def from_weights(cls, weights: dict[str, Array]) -> "TanhMap":
        return cls(weights["W"].astype(np.float64), weights["b"].astype(np.float64))

    @classmethod
    def one_neuron(cls, w: float) -> "TanhMap":
        return cls(np.array([[w]], float), np.zeros(1))

    @property
    def dim(self) -> int:
        return len(self.b)

    def f(self, h: Array) -> Array:
        return np.tanh(h @ self.W.T + self.b)

    def jac(self, h: Array) -> Array:
        # d tanh(u)/du = 1 - tanh(u)^2, so each row i of W is scaled by unit i's slope.
        slope = 1.0 - self.f(h) ** 2
        return slope[..., :, None] * self.W


def iterate(system: DiscreteMap, h0: Array, n_steps: int) -> Array:
    """States h(0), h(1), ..., h(n_steps). Shape (n_steps + 1, ...)."""
    states = np.empty((n_steps + 1, *np.shape(h0)))
    states[0] = h0
    for t in range(n_steps):
        states[t + 1] = system.f(states[t])
    return states


def step_speeds(states: Array) -> Array:
    """||h(t+1) - h(t)|| for each step."""
    return np.linalg.norm(np.diff(states, axis=0), axis=-1)


# ---------------------------------------------------------------- long run ---

def largest_lyapunov(system: DiscreteMap, h0: Array, n_steps: int, n_align: int = 200,
                     seed: int = 0) -> float:
    """Largest Lyapunov exponent: mean log stretching of a tiny difference, per step.

    Push a small arrow v through the Jacobian at every step, record how much it
    grows, and reset its length. < 0: differences die. 0: they persist. > 0: chaos.
    The first `n_align` steps only let v turn into the direction that grows fastest.
    """
    h = np.array(h0, float)
    v = np.random.default_rng(seed).normal(size=system.dim)
    v /= np.linalg.norm(v)
    total = 0.0
    for t in range(n_align + n_steps):
        v = system.jac(h) @ v
        growth = np.linalg.norm(v)
        if growth < 1e-300:                 # the arrow vanished: infinitely stable
            return -np.inf
        v /= growth
        h = system.f(h)
        if t >= n_align:
            total += np.log(growth)
    return total / n_steps


def find_period(states: Array, max_period: int, tol: float) -> int | None:
    """Smallest p >= 1 with ||h(t+p) - h(t)|| < tol for every available t."""
    max_period = min(max_period, len(states) // 2)
    for p in range(1, max_period + 1):
        # Cheap check on one state first; most p fail it.
        if np.linalg.norm(states[p] - states[0]) >= tol:
            continue
        if np.linalg.norm(states[p:] - states[:-p], axis=1).max() < tol:
            return p
    return None


def recurrence(states: Array) -> float:
    """How close the orbit comes back to its first state, relative to its size."""
    distance = np.linalg.norm(states - states[0], axis=1)
    left = np.argmax(distance > 0.5 * distance.max())   # first time it is far away
    return float(distance[left:].min() / distance.max())


@dataclass(frozen=True)
class LongRun:
    label: str           # fixed point / periodic / quasi-periodic / irregular / unclear
    lyapunov: float
    period: int | None   # exact period in steps, only for periodic orbits
    final_speed: float   # largest step over the last 100 steps
    states: Array        # states after the transient


def classify_long_run(system: DiscreteMap, h0: Array, rules: dict) -> LongRun:
    """Run for a long time and name the behaviour. Rules: configs/analysis.yaml."""
    states = iterate(system, h0, rules["steps"])[rules["transient"]:]
    final_speed = float(step_speeds(states[-101:]).max())
    lyapunov = largest_lyapunov(system, states[-1], rules["lyapunov_steps"])
    period = None

    if final_speed < rules["fixed_speed_tol"]:
        label = "fixed point" if lyapunov < 0 else "unclear"
    else:
        period = find_period(states, rules["max_period"], rules["period_tol"])
        if period is not None and period >= 2:
            label = "periodic" if lyapunov <= rules["lyapunov_zero"] else "unclear"
        elif abs(lyapunov) <= rules["lyapunov_zero"] \
                and recurrence(states) <= rules["recurrence_fraction"]:
            label = "quasi-periodic"
        elif lyapunov > rules["lyapunov_positive"]:
            label = "irregular"
        else:
            label = "unclear"
    return LongRun(label, float(lyapunov), period if label == "periodic" else None,
                   final_speed, states)


# ------------------------------------------------------------------ basins ---

def basin_test(system: DiscreteMap, home: Array, other: Array, radius: float,
               n_directions: int, n_steps: int, tol: float,
               rng: np.random.Generator) -> dict[str, float]:
    """Push the state `radius` away from `home` in random directions, then let it run.

    Returns the fraction that comes back, that ends in the `other` memory, and
    that ends elsewhere.
    """
    directions = rng.normal(size=(n_directions, system.dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    h = home + radius * directions
    for _ in range(n_steps):
        h = system.f(h)
    back = np.linalg.norm(h - home, axis=1) < tol
    swapped = np.linalg.norm(h - other, axis=1) < tol
    return {"returned": float(back.mean()), "other_memory": float(swapped.mean()),
            "elsewhere": float((~back & ~swapped).mean())}


def flip_fraction(system: DiscreteMap, home: Array, other: Array, n_steps: int,
                  tol: float, n_grid: int = 200) -> float:
    """Walk from `home` straight towards `other`. Fraction of the way at which the
    state first stops coming back. 0.5 = the border lies exactly in the middle."""
    fractions = np.linspace(0, 1, n_grid + 1)
    h = home + fractions[:, None] * (other - home)
    for _ in range(n_steps):
        h = system.f(h)
    lost = np.linalg.norm(h - home, axis=1) >= tol
    return float(fractions[np.argmax(lost)]) if lost.any() else np.nan


# ---------------------------------------------------------------- geometry ---

def pca(states: Array) -> tuple[Array, Array, Array]:
    """Principal components of a (samples, N) array: mean, axes (rows), variances."""
    mean = states.mean(0)
    _, s, axes = np.linalg.svd(states - mean, full_matrices=False)
    return mean, axes, s ** 2 / (len(states) - 1)


def participation_ratio(states: Array) -> float:
    """Effective number of dimensions: (sum of variances)^2 / sum of squared variances.

    One dominant direction gives 1. k equally strong directions give k.
    """
    variances = pca(states)[2]
    return float(variances.sum() ** 2 / (variances ** 2).sum())
