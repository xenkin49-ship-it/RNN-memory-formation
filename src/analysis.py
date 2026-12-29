"""Measurements on one trained network. Every function here is per network."""
from __future__ import annotations

import numpy as np
import torch

from src import dynamics as dyn
from src.dynamics import Array, TanhMap
from src.fixed_points import (Point, SearchResult, find_points, follow_fixed_point,
                              make_point, random_starts, rotation_period, time_constant)
from src.model import VanillaRNN
from src.task import TaskConfig, balanced_batch
from src.train import accuracy_at_delays, stream_seed, torch_rng

CUES = (1, -1)


@torch.no_grad()
def states_after_cue(weights: dict[str, Array], task: TaskConfig) -> Array:
    """Noise-free state at the end of the cue, for cue +1 and cue -1. Shape (2, N)."""
    net = VanillaRNN.from_weights(weights, noise_sd=0.0)
    batch = balanced_batch(1, 2, task)              # trial 0: cue +1, trial 1: cue -1
    _, states = net(batch.inputs)
    return states[:, task.quiet_steps + task.cue_steps - 1].double().numpy()


def delay_states(weights: dict[str, Array], task: TaskConfig, n_steps: int) -> Array:
    """Noise-free delay activity. Row d is the state after d delay steps; row 0 is
    the end of the cue. Shape (n_steps + 1, 2 cues, N)."""
    return dyn.iterate(TanhMap.from_weights(weights), states_after_cue(weights, task), n_steps)


def primary_speed(states: Array, first_step: int, last_step: int) -> tuple[float, float]:
    """PRIMARY MEASURE. Mean ||h(t+1) - h(t)|| over delay steps first..last, both cues.

    Delay step d is the update that takes the state from row d-1 to row d. So steps
    10 to 12 use rows 9 to 12, all inside the trained delay of every group.
    Also returns the same number divided by the mean size of the state.
    """
    speeds = np.linalg.norm(np.diff(states, axis=0), axis=-1)     # speeds[d-1] = delay step d
    speed = float(speeds[first_step - 1:last_step].mean())
    size = float(np.linalg.norm(states[first_step - 1:last_step + 1], axis=-1).mean())
    return speed, speed / size


@torch.no_grad()
def search_starts(weights: dict[str, Array], task: TaskConfig, noise_sd: float, n_visited: int,
                  n_random: int, seed: int, group_id: int) -> Array:
    """Starting states: visited during noisy 60-step delays, plus random ones (raw and settled)."""
    net = VanillaRNN.from_weights(weights, noise_sd)
    batch = balanced_batch(60, 20, task)
    _, states = net(batch.inputs, torch_rng(seed, group_id, "analysis"))
    first = task.quiet_steps + task.cue_steps
    visited = states[:, first:first + 60].reshape(-1, net.n_units).double().numpy()
    rng = np.random.default_rng(stream_seed(seed, group_id, "analysis"))
    chosen = visited[rng.choice(len(visited), n_visited, replace=False)]
    return np.concatenate([chosen, random_starts(TanhMap.from_weights(weights), n_random, rng)])


def nearest_fixed(h: Array, points: list[Point], tol: float) -> int | None:
    """Index of the fixed point at h, or None."""
    for i, p in enumerate(points):
        if p.kind == "fixed" and np.linalg.norm(p.h - h) < tol:
            return i
    return None


def point_row(point_id: int, p: Point) -> dict:
    lead = p.leading
    return {"point": point_id, "kind": p.kind, "stability": p.stability, "speed": p.speed,
            "n_unstable": p.n_unstable, "max_abs_eig": abs(lead), "lead_real": lead.real,
            "lead_imag": abs(lead.imag), "time_constant": time_constant(lead),
            "rotation_period": rotation_period(lead)}


def analyse_network(weights: dict[str, Array], cfg: dict, rules: dict, seed: int,
                    full: bool = True) -> dict:
    """All measurements for one network.

    full=False (robustness sweep) skips the fixed-point search and the basins.
    Returns a dict of tables (lists of rows); "network" holds the one summary row.
    """
    task = TaskConfig.from_dict(cfg["task"])
    group_id, noise_sd = cfg["group_id"], cfg["model"]["noise_sd"]
    system = TanhMap.from_weights(weights)
    row: dict = {}

    # 1. Primary measure (noise off, same test delay for all groups)
    p = rules["primary"]
    states = delay_states(weights, task, 60)
    row["primary_speed"], row["relative_speed"] = primary_speed(
        states[:p["test_delay"] + 1], p["first_step"], p["last_step"])
    speeds = np.linalg.norm(np.diff(states, axis=0), axis=-1).mean(1)

    # 2. Secondary measure (noise on, delays 21 to 60; the plot also needs 1 to 20)
    s = rules["secondary"]
    delays = list(range(1, s["last_delay"] + 1))
    net = VanillaRNN.from_weights(weights, noise_sd)
    acc = accuracy_at_delays(net, task, delays, s["trials_per_delay"],
                             torch_rng(seed, group_id, "test"))
    row["unseen_accuracy"] = float(np.mean(acc[s["first_delay"] - 1:]))

    # 3d. Long-run behaviour from each cue
    runs = [dyn.classify_long_run(system, h0, rules["long_run"]) for h0 in states[0]]
    for name, run in zip(("plus", "minus"), runs):
        row[f"class_{name}"] = run.label
        row[f"lyapunov_{name}"] = run.lyapunov
        row[f"period_{name}"] = run.period
    same = runs[0].label == runs[1].label
    row["long_run_class"] = runs[0].label if same else "unclear"
    row["lyapunov"] = max(r.lyapunov for r in runs)
    # Do both cues end on the same set of states? (then the memory is only in the phase, or lost)
    gap = np.linalg.norm(runs[0].states[-500:, None] - runs[1].states[None, -500:], axis=-1).min()
    row["gap_between_cues"] = float(gap)

    # 3e. Geometry of the delay activity
    geo = rules["geometry"]
    window = states[geo["first_step"]:geo["last_step"] + 1]
    row["participation_ratio"] = dyn.participation_ratio(window.reshape(-1, system.dim))
    row["participation_ratio_within_cue"] = float(np.mean(
        [dyn.participation_ratio(window[:, c]) for c in range(2)]))

    tables = {"network": row,
              "accuracy": [{"delay": d, "accuracy": a} for d, a in zip(delays, acc)],
              "speed": [{"step": d + 1, "speed": v} for d, v in enumerate(speeds)]}
    if not full:
        return tables

    # 3a, 3b. Fixed points, slow points, eigenvalues
    fp = rules["fixed_points"]
    starts = search_starts(weights, task, noise_sd, fp["n_visited_starts"],
                           fp["n_random_starts"], seed, group_id)
    ends = np.array([r.states[-1] for r in runs])
    found: SearchResult = find_points(system, np.concatenate([ends, starts]), fp)
    row["n_fixed"], row["n_slow"] = len(found.fixed), len(found.slow)
    for kind in ("stable", "saddle", "fully unstable", "marginal"):
        row["n_" + kind.replace(" ", "_")] = sum(q.stability == kind for q in found.fixed)
    row["starts_to_fixed"], row["starts_to_slow"] = found.n_to_fixed, found.n_to_slow
    row["starts_rejected"] = found.n_rejected
    rest = [nearest_fixed(e, found.points, fp["duplicate_tol"]) for e in ends]
    rest = [i if i is not None and found.points[i].stability == "stable" else None for i in rest]
    row["two_stable_memories"] = None not in rest and rest[0] != rest[1]
    tables["points"] = [point_row(i, q) for i, q in enumerate(found.points)]
    for i, r in enumerate(tables["points"]):
        r["rest_of_cue"] = {(True, False): "+1", (False, True): "-1",
                            (True, True): "both"}.get((rest[0] == i, rest[1] == i), "")
    tables["eigenvalues"] = [{"point": i, "real": z.real, "imag": z.imag}
                             for i, q in enumerate(found.points) for z in q.eigenvalues]

    # 3c. Basins: only defined when the cues rest in two different stable points
    tables["basins"] = []
    row["flip_fraction"] = np.nan
    if row["two_stable_memories"]:
        ba = rules["basins"]
        memories = [found.points[i].h for i in rest]
        distance = float(np.linalg.norm(memories[0] - memories[1]))
        row["memory_distance"] = distance
        rng = np.random.default_rng(stream_seed(seed, group_id, "analysis") + 1)
        for c, cue in enumerate(CUES):
            for radius in ba["radii"]:
                out = dyn.basin_test(system, memories[c], memories[1 - c], radius * distance,
                                     ba["n_directions"], ba["steps"], ba["arrive_tol"], rng)
                tables["basins"].append({"cue": cue, "radius": radius,
                                         "radius_abs": radius * distance, **out})
        row["flip_fraction"] = float(np.mean(
            [dyn.flip_fraction(system, memories[c], memories[1 - c], ba["steps"],
                               ba["arrive_tol"]) for c in range(2)]))
    return tables


def analyse_untrained(weights: dict[str, Array], cfg: dict, rules: dict) -> dict:
    """The primary measure and the long-run class of the same network BEFORE training.
    Added after the first main run (see CHANGES.md): is movement learned or inherited?"""
    p = rules["primary"]
    states = delay_states(weights, TaskConfig.from_dict(cfg["task"]), p["test_delay"])
    system = TanhMap.from_weights(weights)
    labels = [dyn.classify_long_run(system, h0, rules["long_run"]).label for h0 in states[0]]
    return {"untrained_speed": primary_speed(states, p["first_step"], p["last_step"])[0],
            "untrained_class": labels[0] if labels[0] == labels[1] else "unclear"}


# --------------------------------------------------- emergence in training ---

def crossing_type(eigenvalue: complex) -> str:
    """Name the bifurcation by where the leading eigenvalue leaves the unit circle."""
    if abs(eigenvalue.imag) > 1e-9:
        return "Neimark-Sacker (complex pair crosses |lambda|=1)"
    return "real eigenvalue crosses +1" if eigenvalue.real > 0 else "period doubling (crosses -1)"


def analyse_emergence(checkpoints: dict[int, dict[str, Array]], cfg: dict, rules: dict,
                      seed: int) -> tuple[list[dict], list[dict]]:
    """Fixed points at every checkpoint, and which changes the eigenvalues support.

    Two kinds of evidence count as support:
      A. The fixed point that sits near zero at the start of training is followed
         from checkpoint to checkpoint, and its largest |lambda| crosses 1.
      B. New fixed points appear and one of them has a real eigenvalue close to +1,
         as a newborn pair must have (saddle-node or pitchfork).
    A change in the number of points without A or B is listed as "not supported".
    """
    task = TaskConfig.from_dict(cfg["task"])
    group_id, noise_sd = cfg["group_id"], cfg["model"]["noise_sd"]
    em, fp, p = rules["emergence"], rules["fixed_points"], rules["primary"]
    rows, events = [], []
    central: Array | None = np.zeros(cfg["model"]["n_units"])   # b = 0 at start, so h = 0 is fixed
    previous: SearchResult | None = None
    previous_lead: complex | None = None

    for update in sorted(checkpoints):
        weights = checkpoints[update]
        system = TanhMap.from_weights(weights)
        states = delay_states(weights, task, p["test_delay"])
        starts = search_starts(weights, task, noise_sd, em["n_visited_starts"],
                               em["n_random_starts"], seed, group_id)
        extra = [q.h for q in previous.fixed] if previous else []
        ends = dyn.iterate(system, states[0], 1000)[-1]
        found = find_points(system, np.vstack([ends, *extra, starts]), fp)

        lead = None
        if central is not None:
            central = follow_fixed_point(system, central, em["track_distance"], fp["fixed_tol"])
        if central is not None:
            lead = make_point(system, central, 0.0, "fixed", fp["eig_tol"]).leading

        stable = [q for q in found.fixed if q.stability == "stable"]
        rows.append({
            "update": update, "n_fixed": len(found.fixed), "n_stable": len(stable),
            "n_saddle": sum(q.stability == "saddle" for q in found.fixed),
            "n_slow": len(found.slow),
            "primary_speed": primary_speed(states, p["first_step"], p["last_step"])[0],
            "central_max_abs_eig": abs(lead) if lead is not None else np.nan,
            "central_lead_real": lead.real if lead is not None else np.nan,
            "central_lead_imag": abs(lead.imag) if lead is not None else np.nan})

        if previous is not None:
            n_before, n_after = len(previous.fixed), len(found.fixed)
            crossed = (lead is not None and previous_lead is not None
                       and (abs(lead) > 1) != (abs(previous_lead) > 1))
            if crossed:
                direction = "loses" if abs(lead) > 1 else "gains"
                events.append({"update": update, "n_before": n_before, "n_after": n_after,
                               "supported": True,
                               "evidence": f"A: central point {direction} stability, "
                                           f"{crossing_type(lead)}"})
            elif n_after != n_before:
                bigger, smaller = (found, previous) if n_after > n_before else (previous, found)
                changed = [q for q in bigger.fixed
                           if min((np.linalg.norm(q.h - o.h) for o in smaller.fixed),
                                  default=np.inf) > 0.5 * em["track_distance"]] or bigger.fixed
                gap = min(np.abs(q.eigenvalues - 1).min() for q in changed)
                ok = bool(gap < em["birth_eig_tol"])
                verb = "appear" if n_after > n_before else "vanish"
                events.append({"update": update, "n_before": n_before, "n_after": n_after,
                               "supported": ok,
                               "evidence": (f"B: points {verb}, eigenvalue within {gap:.3f} of +1"
                                            if ok else f"not supported: closest eigenvalue "
                                                       f"is {gap:.3f} from +1")})
        previous, previous_lead = found, lead
    return rows, events
