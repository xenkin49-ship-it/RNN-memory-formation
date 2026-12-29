"""The dynamics code against systems whose answers are known on paper.

Trained networks may be analysed only after these tests pass.
"""
from dataclasses import dataclass

import numpy as np
import pytest

from src import dynamics as dyn
from src.dynamics import TanhMap
from src.fixed_points import (classify_stability, find_points, follow_fixed_point,
                              random_starts, rotation_period, time_constant)


# ------------------------------------------------ test systems with known answers

@dataclass
class Logistic:
    """h -> r h (1 - h). r=3.2: period 2. r=3.5: period 4. r=4: chaos, Lyapunov = ln 2."""
    r: float
    dim: int = 1

    def f(self, h):
        return self.r * h * (1 - h)

    def jac(self, h):
        return (self.r * (1 - 2 * np.asarray(h)))[..., None]


@dataclass
class Cycle:
    """A plane where every orbit goes to the unit circle and turns by `angle` per step.
    angle/2pi rational: periodic. Irrational: quasi-periodic. Lyapunov = 0 in both."""
    angle: float
    dim: int = 2

    def f(self, h):
        x, y = h[..., 0], h[..., 1]
        s = 1 + 0.25 * (1 - x ** 2 - y ** 2)
        c, d = np.cos(self.angle), np.sin(self.angle)
        return np.stack([s * (c * x - d * y), s * (d * x + c * y)], -1)

    def jac(self, h):
        x, y = h[..., 0], h[..., 1]
        s = 1 + 0.25 * (1 - x ** 2 - y ** 2)
        c, d = np.cos(self.angle), np.sin(self.angle)
        rot = np.array([[c, -d], [d, c]])
        turned = np.stack([c * x - d * y, d * x + c * y], -1)
        return s[..., None, None] * rot - 0.5 * turned[..., :, None] * h[..., None, :]


def numerical_jacobian(system, h, eps=1e-6):
    columns = [(system.f(h + eps * e) - system.f(h - eps * e)) / (2 * eps)
               for e in np.eye(system.dim)]
    return np.stack(columns, -1)


def random_rnn(g: float, seed: int = 0, n: int = 64) -> TanhMap:
    rng = np.random.default_rng(seed)
    return TanhMap(rng.normal(0, g / np.sqrt(n), (n, n)), rng.normal(0, 0.1, n))


STARTS = np.linspace(-1, 1, 41)[:, None]


# ------------------------------------------------ one neuron: h -> tanh(w h)

@pytest.mark.parametrize("w", [0.2, 0.5, 0.9])
def test_one_neuron_below_one_has_a_single_stable_point(w, rules):
    found = find_points(TanhMap.one_neuron(w), STARTS, rules["fixed_points"])
    assert len(found.fixed) == 1
    assert abs(found.fixed[0].h[0]) < 1e-8
    assert found.fixed[0].stability == "stable"
    assert found.fixed[0].leading.real == pytest.approx(w)      # slope of tanh(w h) at 0 is w


@pytest.mark.parametrize("w", [1.1, 1.5, 3.0])
def test_one_neuron_above_one_has_two_stable_points_and_an_unstable_one(w, rules):
    found = find_points(TanhMap.one_neuron(w), STARTS, rules["fixed_points"])
    points = sorted(found.fixed, key=lambda p: p.h[0])
    assert [p.stability for p in points] == ["stable", "fully unstable", "stable"]
    low, middle, high = (p.h[0] for p in points)
    assert abs(middle) < 1e-8 and low == pytest.approx(-high)
    assert high == pytest.approx(np.tanh(w * high))             # it solves h = tanh(w h)
    assert points[2].leading.real == pytest.approx(w * (1 - high ** 2))


def test_pitchfork_happens_at_w_equal_one(rules):
    """Following the point at zero, its eigenvalue crosses +1 when w crosses 1,
    and that is exactly when the number of fixed points goes from 1 to 3."""
    for w in np.arange(0.90, 1.101, 0.02):
        system = TanhMap.one_neuron(w)
        zero = follow_fixed_point(system, np.array([1e-3]), 0.5, 1e-10)
        n = len(find_points(system, STARTS, rules["fixed_points"]).fixed)
        if abs(w - 1) > 1e-9:
            assert zero is not None and abs(zero[0]) < 1e-6
            assert n == (1 if w < 1 else 3)
            assert (system.jac(zero)[0, 0] > 1) == (w > 1)


def test_one_neuron_long_run_and_lyapunov(rules):
    w = 1.5
    system = TanhMap.one_neuron(w)
    plus = dyn.classify_long_run(system, np.array([0.1]), rules["long_run"])
    minus = dyn.classify_long_run(system, np.array([-0.1]), rules["long_run"])
    assert plus.label == minus.label == "fixed point"
    h = plus.states[-1, 0]
    assert minus.states[-1, 0] == pytest.approx(-h)             # two memories
    assert plus.lyapunov == pytest.approx(np.log(w * (1 - h ** 2)), abs=1e-6)


def test_one_neuron_basins():
    """The border between the two memories is at 0, half way between them."""
    system = TanhMap.one_neuron(1.5)
    high = dyn.iterate(system, np.array([0.5]), 500)[-1]
    distance = 2 * high[0]
    rng = np.random.default_rng(0)
    near = dyn.basin_test(system, high, -high, 0.4 * distance, 200, 500, 1e-2, rng)
    far = dyn.basin_test(system, high, -high, 0.6 * distance, 200, 500, 1e-2, rng)
    assert near["returned"] == 1.0
    assert far["other_memory"] == pytest.approx(0.5, abs=0.12)  # half the pushes go down
    assert far["elsewhere"] == 0.0
    assert dyn.flip_fraction(system, high, -high, 500, 1e-2) == pytest.approx(0.5, abs=0.011)


# ------------------------------------------------ cycles, chaos, Lyapunov exponent

@pytest.mark.parametrize("r, period", [(3.2, 2), (3.5, 4)])
def test_logistic_map_periods(r, period, rules):
    run = dyn.classify_long_run(Logistic(r), np.array([0.3]), rules["long_run"])
    assert (run.label, run.period) == ("periodic", period)
    assert run.lyapunov < 0


def test_logistic_period_two_lyapunov_is_exact():
    # On the 2-cycle the product of the slopes is 4 + 2r - r^2 (textbook result).
    r = 3.2
    assert dyn.largest_lyapunov(Logistic(r), np.array([0.3]), 5000) == pytest.approx(
        0.5 * np.log(abs(4 + 2 * r - r ** 2)), abs=1e-3)


def test_logistic_map_chaos(rules):
    run = dyn.classify_long_run(Logistic(3.99), np.array([0.3]), rules["long_run"])
    assert run.label == "irregular"
    assert dyn.largest_lyapunov(Logistic(4.0), np.array([0.3]), 20000) == pytest.approx(
        np.log(2), abs=0.01)


def test_circle_periodic_and_quasi_periodic(rules):
    start = np.array([0.3, 0.0])
    exact = dyn.classify_long_run(Cycle(2 * np.pi / 8), start, rules["long_run"])
    golden = dyn.classify_long_run(Cycle(2 * np.pi * (np.sqrt(5) - 1) / 16), start,
                                   rules["long_run"])
    assert (exact.label, exact.period) == ("periodic", 8)
    assert golden.label == "quasi-periodic"
    assert abs(exact.lyapunov) < 1e-3 and abs(golden.lyapunov) < 1e-3


def test_strongly_driven_random_rnn_is_irregular(rules):
    """Large random networks with g well above 1 are chaotic (Sompolinsky et al. 1988)."""
    run = dyn.classify_long_run(random_rnn(4.0), np.full(64, 0.1), rules["long_run"])
    assert run.label == "irregular" and run.lyapunov > 0


# ------------------------------------------------ Jacobian, eigenvalues, geometry

def test_analytic_jacobian_equals_numerical():
    rng = np.random.default_rng(1)
    system = random_rnn(1.5)
    for h in rng.uniform(-1, 1, (5, 64)):
        assert np.abs(system.jac(h) - numerical_jacobian(system, h)).max() < 1e-8
    batch = rng.uniform(-1, 1, (3, 64))                          # batched = one by one
    assert np.allclose(system.jac(batch), [system.jac(h) for h in batch])
    circle = Cycle(0.7)                                          # the test system too
    h = np.array([0.4, -0.8])
    assert np.abs(circle.jac(h) - numerical_jacobian(circle, h)).max() < 1e-8


def test_stability_uses_the_unit_circle_not_the_real_part():
    assert classify_stability(np.array([0.5, 0.9j]), 1e-6) == "stable"
    assert classify_stability(np.array([-1.2, -0.5]), 1e-6) == "saddle"   # Re < 0, yet unstable
    assert classify_stability(np.array([1.2, -1.5]), 1e-6) == "fully unstable"
    assert classify_stability(np.array([1.0, 0.5]), 1e-6) == "marginal"


def test_time_constant_and_rotation_period():
    z = 0.9 * np.exp(2j * np.pi / 12)               # shrinks by 0.9 and turns 1/12 per step
    assert time_constant(z) == pytest.approx(-1 / np.log(0.9))
    assert rotation_period(z) == pytest.approx(12)
    assert np.isnan(rotation_period(0.9 + 0j))


def test_fixed_point_search_on_a_bistable_rnn(rules):
    """A 64-unit network built to hold two memories: h = tanh(1.5 u u^T h), u_i = +-1/8.
    All units act as copies of the one-neuron system, so its answers must reappear."""
    rng = np.random.default_rng(2)
    signs = rng.choice([-1.0, 1.0], 64)
    system = TanhMap(1.5 * np.outer(signs, signs) / 64, np.zeros(64))
    found = find_points(system, random_starts(system, 100, rng), rules["fixed_points"])
    high = dyn.iterate(TanhMap.one_neuron(1.5), np.array([0.5]), 500)[-1, 0]
    stable = [p for p in found.fixed if p.stability == "stable"]
    saddles = [p for p in found.fixed if p.stability == "saddle"]
    assert len(stable) == 2 and len(saddles) == 1 and len(found.fixed) == 3
    assert all(np.allclose(np.abs(p.h), high) for p in stable)
    assert saddles[0].n_unstable == 1


def test_slow_point_is_not_called_a_fixed_point(rules):
    """h = tanh(1.1 h + b) with b just past the fold: the pair of points has merged and
    vanished, leaving a slow point where the speed is small but not zero."""
    system = TanhMap(np.array([[1.1]]), np.array([0.0205]))
    found = find_points(system, STARTS, rules["fixed_points"])
    assert len(found.fixed) == 1 and found.fixed[0].h[0] > 0
    assert len(found.slow) == 1 and found.slow[0].h[0] < 0
    assert 1e-10 < found.slow[0].speed < 0.05


def test_participation_ratio():
    rng = np.random.default_rng(3)
    line = np.outer(rng.normal(size=500), rng.normal(size=20))
    assert dyn.participation_ratio(line) == pytest.approx(1)
    circle = np.zeros((360, 20))
    circle[:, 0], circle[:, 1] = np.cos(np.arange(360) * np.pi / 180), np.sin(np.arange(360) * np.pi / 180)
    assert dyn.participation_ratio(circle) == pytest.approx(2)
