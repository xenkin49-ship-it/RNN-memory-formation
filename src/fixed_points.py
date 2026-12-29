"""Finding fixed points and slow points, and their linear stability.

A fixed point is a state that the network does not leave: F(h) = h.
Following Sussillo & Barak (2013) we minimise the squared speed ||F(h) - h||^2
from many starting states. Where the minimum is zero we have a fixed point.
Where it is small but not zero, a slow point.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.dynamics import Array, DiscreteMap


def minimise_speed(system: DiscreteMap, starts: Array, max_iter: int, fixed_tol: float,
                   ) -> tuple[Array, Array, Array]:
    """Levenberg-Marquardt on r(h) = F(h) - h, for all starts at once.

    This is a damped Newton method. Each step solves
        (A^T A + damping I) step = -A^T r,   with A = Jacobian - I.
    A step is kept only if it lowers ||r||. Good step: less damping. Bad: more.
    Returns end points, their speeds ||r||, and the gradient norms ||A^T r||.
    """
    h = np.array(starts, float)
    identity = np.eye(system.dim)
    r = system.f(h) - h
    speed = np.linalg.norm(r, axis=1)
    grad_norm = np.full(len(h), np.inf)
    damping = np.full(len(h), 1e-2)
    active = np.arange(len(h))                      # starts that still have work to do

    for _ in range(max_iter):
        if len(active) == 0:
            break
        ha, ra = h[active], r[active]
        A = system.jac(ha) - identity
        At = np.swapaxes(A, 1, 2)
        grad = np.einsum("bij,bj->bi", At, ra)
        grad_norm[active] = np.linalg.norm(grad, axis=1)
        # Stop at a fixed point (speed ~ 0) or at a minimum with speed > 0 (gradient ~ 0).
        working = (speed[active] > fixed_tol) & (damping[active] < 1e12) \
            & (grad_norm[active] > 1e-9 * speed[active])
        active, ha, A, At, grad = active[working], ha[working], A[working], At[working], grad[working]
        if len(active) == 0:
            break
        step = np.linalg.solve(At @ A + damping[active][:, None, None] * identity,
                               -grad[..., None])[..., 0]
        h_new = ha + step
        r_new = system.f(h_new) - h_new
        speed_new = np.linalg.norm(r_new, axis=1)
        better = speed_new < speed[active]
        good = active[better]
        h[good], r[good], speed[good] = h_new[better], r_new[better], speed_new[better]
        damping[good] = np.maximum(damping[good] * 0.2, 1e-14)
        damping[active[~better]] *= 5.0
    return h, speed, grad_norm


def random_starts(system: DiscreteMap, n: int, rng: np.random.Generator,
                  settle_steps: int = 100) -> Array:
    """n uniform random states in [-1, 1]^N, plus the same n after `settle_steps` steps.

    Both halves are needed. In 64 dimensions random states are nearly always closest
    to a saddle in the middle, so the raw half finds unstable points. The settled half
    has run downhill already and finds stable points.
    """
    raw = rng.uniform(-1, 1, (n, system.dim))
    settled = raw.copy()
    for _ in range(settle_steps):
        settled = system.f(settled)
    return np.concatenate([raw, settled])


def remove_duplicates(points: Array, tol: float) -> Array:
    """Indices of points that are at least `tol` apart (keeps the first of each group)."""
    keep: list[int] = []
    for i, p in enumerate(points):
        if all(np.linalg.norm(p - points[j]) >= tol for j in keep):
            keep.append(i)
    return np.array(keep, int)


@dataclass(frozen=True)
class Point:
    """One fixed or slow point with its linear stability."""
    h: Array
    speed: float
    kind: str               # "fixed" or "slow"
    eigenvalues: Array      # of the Jacobian, sorted by |lambda|, largest first
    stability: str          # stable / saddle / fully unstable / marginal

    @property
    def n_unstable(self) -> int:
        return int((np.abs(self.eigenvalues) > 1).sum())

    @property
    def leading(self) -> complex:
        return complex(self.eigenvalues[0])


def classify_stability(eigenvalues: Array, tol: float) -> str:
    """Discrete time: a direction shrinks if |lambda| < 1 and grows if |lambda| > 1."""
    size = np.abs(eigenvalues)
    if (np.abs(size - 1) <= tol).any():
        return "marginal"
    if (size < 1).all():
        return "stable"
    return "fully unstable" if (size > 1).all() else "saddle"


def time_constant(eigenvalue: complex) -> float:
    """-1/ln|lambda|: steps for a deviation to shrink by a factor e (negative: it grows)."""
    size = abs(eigenvalue)
    if size == 0:
        return 0.0
    return np.inf if size == 1 else float(-1.0 / np.log(size))


def rotation_period(eigenvalue: complex) -> float:
    """2 pi / |angle|: steps for one full turn. NaN if the eigenvalue is real."""
    if abs(eigenvalue.imag) < 1e-9:
        return np.nan
    return float(2 * np.pi / abs(np.angle(eigenvalue)))


def make_point(system: DiscreteMap, h: Array, speed: float, kind: str, eig_tol: float) -> Point:
    eigenvalues = np.linalg.eigvals(system.jac(h))
    # Stable sort on rounded size, then on the real and imaginary part, so that the
    # order inside a complex pair does not depend on rounding noise.
    order = np.lexsort((-eigenvalues.imag, -eigenvalues.real, -np.round(np.abs(eigenvalues), 10)))
    eigenvalues = eigenvalues[order]
    return Point(h, float(speed), kind, eigenvalues, classify_stability(eigenvalues, eig_tol))


@dataclass(frozen=True)
class SearchResult:
    points: list[Point]     # fixed points first, then slow points
    n_starts: int
    n_to_fixed: int         # starts that ended in a fixed point
    n_to_slow: int
    n_rejected: int         # ended at a fast local minimum, or did not converge

    @property
    def fixed(self) -> list[Point]:
        return [p for p in self.points if p.kind == "fixed"]

    @property
    def slow(self) -> list[Point]:
        return [p for p in self.points if p.kind == "slow"]


def find_points(system: DiscreteMap, starts: Array, rules: dict) -> SearchResult:
    """Search from all starts, separate fixed from slow points, drop duplicates."""
    h, speed, grad = minimise_speed(system, starts, rules["max_iter"], rules["fixed_tol"])
    is_fixed = speed <= rules["fixed_tol"]
    # A slow point must be a real local minimum inside the reachable cube |h_i| <= 1.
    is_slow = ~is_fixed & (speed < rules["slow_tol"]) & (grad < rules["grad_tol"]) \
        & (np.abs(h).max(1) <= 1)
    points = []
    for mask, kind in ((is_fixed, "fixed"), (is_slow, "slow")):
        group_h, group_speed = h[mask], speed[mask]
        for i in remove_duplicates(group_h, rules["duplicate_tol"]):
            points.append(make_point(system, group_h[i], group_speed[i], kind, rules["eig_tol"]))
    n_fixed, n_slow = int(is_fixed.sum()), int(is_slow.sum())
    return SearchResult(points, len(starts), n_fixed, n_slow, len(starts) - n_fixed - n_slow)


def follow_fixed_point(system: DiscreteMap, previous: Array, max_distance: float,
                       fixed_tol: float) -> Array | None:
    """Find where a known fixed point moved to after a small change of the map.

    Starts Newton's method at the old position. Returns None if it does not
    converge or lands too far away (then we cannot say it is the same point).
    """
    h = previous.copy()
    identity = np.eye(system.dim)
    for _ in range(50):
        r = system.f(h) - h
        if np.linalg.norm(r) <= fixed_tol:
            return h if np.linalg.norm(h - previous) <= max_distance else None
        h = h - np.linalg.solve(system.jac(h) - identity, r)
        if not np.isfinite(h).all():
            return None
    return None
