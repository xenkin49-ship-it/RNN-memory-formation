"""Turns the per-network tables into the numbers quoted in the README and report."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.stats import bootstrap_delta, cliffs_delta, holm, mann_whitney

GROUPS = ("random", "fixed20", "fixed12")
CLASSES = ("fixed point", "periodic", "quasi-periodic", "irregular", "unclear")


def spread(values: pd.Series) -> dict[str, float]:
    v = values.dropna()
    if len(v) == 0:
        return {"n": 0, **dict.fromkeys(("median", "q1", "q3", "min", "max"))}
    return {"n": len(v), "median": v.median(), "q1": v.quantile(0.25), "q3": v.quantile(0.75),
            "min": v.min(), "max": v.max()}


def compare(nets: pd.DataFrame, column: str, rules: dict) -> dict:
    """fixed group vs random group. Positive delta: the fixed group is higher."""
    s = rules["statistics"]
    random = nets.loc[nets.group == "random", column].to_numpy()
    out = {}
    for g in GROUPS[1:]:
        fixed = nets.loc[nets.group == g, column].to_numpy()
        u, p = mann_whitney(fixed, random)
        low, high = bootstrap_delta(fixed, random, s["bootstrap_samples"], s["bootstrap_seed"])
        out[g] = {"n_fixed": len(fixed), "n_random": len(random), "U": u, "p": p,
                  "delta": cliffs_delta(fixed, random), "ci_low": low, "ci_high": high}
    for g, p in zip(GROUPS[1:], holm([out[g]["p"] for g in GROUPS[1:]])):
        out[g]["p_holm"] = p
    return out


def summarise_main(nets: pd.DataFrame, points: pd.DataFrame, eigenvalues: pd.DataFrame,
                   accuracy: pd.DataFrame, basins: pd.DataFrame,
                   emergence: pd.DataFrame, events: pd.DataFrame, rules: dict) -> dict:
    learned = nets[nets.learned]
    summary: dict = {"groups": {}}
    for g in GROUPS:
        d = learned[learned.group == g]
        pts = points[(points.group == g) & (points.kind == "fixed")]
        rest = pts[pts.rest_of_cue != ""]
        info = {"n_trained": int((nets.group == g).sum()), "n_learned": len(d),
                "classes": {c: int((d.long_run_class == c).sum()) for c in CLASSES},
                "n_two_stable_memories": int(d.two_stable_memories.sum()),
                "n_with_slow_points": int((d.n_slow > 0).sum()),
                "n_with_saddle": int((d.n_saddle > 0).sum()),
                "n_with_stable": int((d.n_stable > 0).sum())}
        for c in ("primary_speed", "relative_speed", "unseen_accuracy", "criterion_update",
                  "total_updates", "final_accuracy", "lyapunov", "participation_ratio",
                  "participation_ratio_within_cue", "n_fixed", "flip_fraction",
                  "untrained_speed"):
            info[c] = spread(d[c])
        info["untrained_classes"] = {c: int((d.untrained_class == c).sum()) for c in CLASSES}
        info["rest_time_constant"] = spread(rest.time_constant)
        info["rest_max_abs_eig"] = spread(rest.max_abs_eig)
        info["trained_over_untrained"] = spread(d.primary_speed / d.untrained_speed)
        saddles = pts[pts.stability == "saddle"]
        info["saddles"] = {"n": len(saddles), "n_leading_real": int(saddles.rotation_period.isna().sum()),
                           "n_leading_complex": int(saddles.rotation_period.notna().sum()),
                           "n_one_unstable_direction": int((saddles.n_unstable == 1).sum()),
                           "n_unstable": spread(saddles.n_unstable),
                           "rotation_period": spread(saddles.rotation_period)}
        b = basins[basins.group == g]
        info["basins"] = {str(r): x[["returned", "other_memory", "elsewhere"]].mean().to_dict()
                          for r, x in b.groupby("radius")} if len(b) else "not applicable"
        em = emergence[emergence.group == g]
        first = em[em.n_stable >= 2].groupby("seed").update.min()
        ev = events[events.group == g] if len(events) else events
        info["emergence"] = {
            "n_networks": int(em.seed.nunique()), "n_reaching_two_stable": len(first),
            "first_update_two_stable": spread(first),
            "n_events_supported": int(ev.supported.sum()) if len(ev) else 0,
            "n_events_not_supported": int((~ev.supported.astype(bool)).sum()) if len(ev) else 0}
        summary["groups"][g] = info
    summary["primary_test"] = compare(learned, "primary_speed", rules)
    summary["primary_test_all_networks"] = compare(nets, "primary_speed", rules)
    summary["secondary_accuracy"] = compare(learned, "unseen_accuracy", rules)
    by_class = learned.assign(memory=np.where(
        learned.two_stable_memories, "two stable states", learned.long_run_class))
    summary["accuracy_by_class"] = {
        f"{g} / {c}": spread(d.unseen_accuracy) for (g, c), d in by_class.groupby(["group", "memory"])}
    # Fixed-delay networks that end in stable points can still move during the delay.
    late = learned[(learned.group != "random") & (learned.long_run_class == "fixed point")]
    summary["fixed_groups_ending_stable"] = {"n": len(late), "primary_speed": spread(late.primary_speed)}
    # Exploratory (not planned): in quasi-periodic networks, do the two cues share one orbit?
    q = learned[learned.long_run_class == "quasi-periodic"]
    good = q.unseen_accuracy >= 0.9
    summary["exploratory_two_orbits"] = {
        "n_quasi": len(q), "n_good": int(good.sum()), "good_gap": spread(q[good].gap_between_cues),
        "n_other": int((~good).sum()), "other_gap": spread(q[~good].gap_between_cues),
        "n_other_shared": int((q[~good].gap_between_cues < 0.5).sum()),
        "other_accuracy": spread(q[~good].unseen_accuracy)}
    # How often is a fixed-delay network almost always right or almost always wrong?
    a = accuracy[(accuracy.group != "random") & (accuracy.delay >= rules["secondary"]["first_delay"])]
    summary["fixed_groups_decisive_share"] = float(
        ((a.accuracy <= 0.05) | (a.accuracy >= 0.95)).mean())
    # Base rate for the bifurcation evidence: how many ordinary saddles have an eigenvalue near +1?
    near = np.hypot(eigenvalues.real - 1, eigenvalues.imag) < rules["emergence"]["birth_eig_tol"]
    near = near.groupby([eigenvalues.group, eigenvalues.seed, eigenvalues.point]).any().rename("near")
    saddles = points[(points.kind == "fixed") & (points.stability == "saddle")]
    summary["saddles_with_eigenvalue_near_one"] = float(
        saddles.merge(near.reset_index(), on=["group", "seed", "point"]).near.mean())
    summary["n_networks"] = len(nets)
    summary["n_failed"] = int((~nets.learned).sum())
    return summary


def robustness_totals(nets: pd.DataFrame, cells: pd.DataFrame) -> dict:
    lost = nets.learned & (nets.final_accuracy < 0.99)
    return {"n_networks": len(nets), "n_failed": int((~nets.learned).sum()),
            "n_lost": int(lost.sum()), "n_cells": len(cells),
            "n_cells_hold": int((cells.effect == "holds").sum()),
            "n_random_stable": int(((nets.group == "random")
                                    & (nets.long_run_class == "fixed point")).sum()),
            "n_random": int((nets.group == "random").sum()),
            "max_speed_random": nets.loc[nets.group == "random", "primary_speed"].max()}


def summarise_robustness(nets: pd.DataFrame, hold_delta: float) -> pd.DataFrame:
    """One row per cell. The hold/weaker rule is in configs/robustness.yaml."""
    rows = []
    for (extra, lr, g), cell in nets.groupby(["extra_updates", "learning_rate", "g"]):
        row = {"extra_updates": extra, "learning_rate": lr, "g": g}
        ok = cell[cell.learned]
        speeds = {name: ok.loc[ok.group == name, "primary_speed"].to_numpy() for name in GROUPS}
        for name in GROUPS:
            d = ok[ok.group == name]
            row[f"failed_{name}"] = int((cell.group == name).sum() - len(d))
            # Reached the criterion, then lost the task during the extra updates:
            row[f"lost_{name}"] = int((d.final_accuracy < 0.99).sum())
            row[f"speed_{name}"] = d.primary_speed.median()
            row[f"unseen_accuracy_{name}"] = d.unseen_accuracy.median()
            row[f"n_fixed_point_class_{name}"] = int((d.long_run_class == "fixed point").sum())
        for name in GROUPS[1:]:
            both = len(speeds[name]) and len(speeds["random"])
            row[f"delta_{name}"] = cliffs_delta(speeds[name], speeds["random"]) if both else np.nan
        row["effect"] = "holds" if min(row["delta_fixed20"], row["delta_fixed12"]) >= hold_delta \
            else "weaker"
        rows.append(row)
    return pd.DataFrame(rows)
