"""One command for the whole project.

    python scripts/run_all.py            full run -> results/ and report/report.md
    python scripts/run_all.py --quick    about a minute -> results_quick/ (numbers mean nothing)
    python scripts/run_all.py --out DIR  full run into another folder (for a clean rerun)

Order: tests -> training -> analysis -> emergence -> robustness -> statistics
-> figures -> report. If a test fails, nothing else runs.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"             # one thread per worker: faster here, and repeatable

import argparse
import copy
import json
import multiprocessing as mp
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml

from src import plots, report
from src.analysis import analyse_emergence, analyse_network, analyse_untrained
from src.summary import GROUPS, robustness_totals, summarise_main, summarise_robustness
from src.train import train_network

torch.set_num_threads(1)


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())


def load_settings(quick: bool) -> tuple[dict, dict, dict]:
    """Group configs, analysis rules, robustness settings (reduced in quick mode)."""
    groups = {g: load(g) for g in GROUPS}
    rules, robust = load("analysis"), load("robustness")
    if quick:
        q = load("quick")
        rules["seeds_main"] = q["seeds"]
        for cfg in groups.values():
            cfg["training"].update(q["training"])
        for part in ("fixed_points", "long_run", "basins", "secondary", "statistics", "emergence"):
            rules[part].update(q[part])
        robust.update(q["robustness"])
        robust["long_training_extra_updates"] = 100
    return groups, rules, robust


# ------------------------------------------------------------ jobs (one network)

def main_job(job: tuple) -> dict:
    """Train and analyse one main-run network."""
    cfg, rules, seed, keep_checkpoints = job
    result = train_network(cfg, seed, save_checkpoints=keep_checkpoints)
    weights = result.net.weights()
    tables = analyse_network(weights, cfg, rules, seed)
    tables["network"] = {"learned": result.learned, "criterion_update": result.criterion_update,
                         "total_updates": result.total_updates,
                         "final_accuracy": result.final_accuracy, **tables["network"],
                         **analyse_untrained(result.initial_weights, cfg, rules)}
    tables["curves"] = result.curve
    tables["emergence"], tables["events"] = (
        analyse_emergence(result.checkpoints, cfg, rules, seed) if keep_checkpoints else ([], []))
    return {"id": {"group": cfg["group"], "seed": seed}, "weights": weights,
            "checkpoints": result.checkpoints, "tables": tables}


def robustness_job(job: tuple) -> dict:
    """Train one sweep network and take the measures that do not need fixed points."""
    cfg, rules, seed = job
    result = train_network(cfg, seed)
    row = analyse_network(result.net.weights(), cfg, rules, seed, full=False)["network"]
    t = cfg["training"]
    return {"extra_updates": t["extra_updates"], "learning_rate": t["learning_rate"],
            "g": cfg["model"]["g"], "group": cfg["group"], "seed": seed,
            "learned": result.learned, "criterion_update": result.criterion_update,
            "total_updates": result.total_updates, "final_accuracy": result.final_accuracy, **row}


def run_jobs(function, jobs: list, workers: int, name: str) -> list:
    """Run jobs in parallel. Results keep the order of `jobs`, whatever finishes first."""
    start, results = time.time(), []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, r in enumerate(pool.imap(function, jobs), 1):
            results.append(r)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {name}: {i}/{len(jobs)} networks, {time.time() - start:.0f} s", flush=True)
    return results


# ------------------------------------------------------------------ stages

def run_main(groups: dict, rules: dict, out: Path, workers: int) -> dict[str, pd.DataFrame]:
    s = rules["seeds_main"]
    seeds = range(s["first"], s["first"] + s["count"])
    n_followed = rules["emergence"]["n_networks"]
    jobs = [(cfg, rules, seed, i < n_followed) for cfg in groups.values()
            for i, seed in enumerate(seeds)]
    results = run_jobs(main_job, jobs, workers, "main run")

    names = {"network": "networks", "accuracy": "accuracy_by_delay", "speed": "speed_by_step",
             "points": "fixed_points", "eigenvalues": "eigenvalues", "basins": "basins",
             "curves": "training_curves", "emergence": "emergence", "events": "emergence_events"}
    tables = {}
    for key, name in names.items():
        rows = []
        for r in results:
            part = r["tables"][key]
            rows += [{**r["id"], **row} for row in (part if isinstance(part, list) else [part])]
        columns = None if rows else ["group", "seed", "radius", "supported"]
        tables[name] = pd.DataFrame(rows, columns=columns)
        tables[name].to_csv(out / f"{name}.csv", index=False)

    (out / "weights").mkdir(exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    for r in results:
        tag = f"{r['id']['group']}_{r['id']['seed']}"
        np.savez(out / "weights" / f"{tag}.npz", **r["weights"])
        if r["checkpoints"]:
            flat = {f"{u}/{k}": v for u, w in r["checkpoints"].items() for k, v in w.items()}
            np.savez(out / "checkpoints" / f"{tag}.npz", **flat)
    return tables


def run_robustness(groups: dict, rules: dict, robust: dict, out: Path,
                   workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = robust["seeds"]
    seeds = range(s["first"], s["first"] + s["count"])
    default = groups["random"]
    cells = [(lr, g, default["training"]["extra_updates"])
             for lr in robust["learning_rates"] for g in robust["g_values"]]
    cells.append((default["training"]["learning_rate"], default["model"]["g"],
                  robust["long_training_extra_updates"]))
    jobs = []
    for lr, g, extra in cells:
        for cfg in groups.values():
            cfg = copy.deepcopy(cfg)
            cfg["training"].update(learning_rate=lr, extra_updates=extra)
            cfg["model"]["g"] = g
            jobs += [(cfg, rules, seed) for seed in seeds]
    nets = pd.DataFrame(run_jobs(robustness_job, jobs, workers, "robustness"))
    nets.to_csv(out / "robustness_networks.csv", index=False)
    cell_table = summarise_robustness(nets, robust["hold_delta"])
    cell_table.to_csv(out / "robustness_cells.csv", index=False)
    return nets, cell_table


def as_json(value):
    """numpy numbers -> python numbers, NaN -> null."""
    if isinstance(value, dict):
        return {k: as_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="small check run, about a minute")
    parser.add_argument("--out", type=Path, help="output folder (default: results/)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--only-figures", action="store_true",
                        help="redo figures and report from saved results")
    args = parser.parse_args()
    out = args.out or ROOT / ("results_quick" if args.quick else "results")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    groups, rules, robust = load_settings(args.quick)
    start = time.time()

    if not args.only_figures:
        print("1. Tests (nothing runs unless they pass)", flush=True)
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        str(ROOT / "tests")], check=True, cwd=ROOT)
        print("2. Main run: training, analysis, emergence", flush=True)
        t = run_main(groups, rules, out, args.workers)
        print("3. Robustness sweep", flush=True)
        sweep, cells = run_robustness(groups, rules, robust, out, args.workers)
        print("4. Statistics", flush=True)
        summary = summarise_main(t["networks"], t["fixed_points"], t["eigenvalues"],
                                 t["accuracy_by_delay"], t["basins"], t["emergence"],
                                 t["emergence_events"], rules)
        summary["robustness"] = robustness_totals(sweep, cells)
        (out / "summary.json").write_text(json.dumps(as_json(summary), indent=2))
        info = {"python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "machine": platform.machine(),
                "system": platform.system(), "minutes": round((time.time() - start) / 60, 1)}
        (out / "run_info.json").write_text(json.dumps(info, indent=2))

    print("5. Figures and report", flush=True)
    plots.make_all(out, groups, rules)
    report.build(ROOT, out, write_to_project=(out == ROOT / "results"))
    print(f"Done in {(time.time() - start) / 60:.1f} min. Results: {out}", flush=True)


if __name__ == "__main__":
    main()
