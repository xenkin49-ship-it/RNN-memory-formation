# Bowl or clock? How delay predictability shapes working memory in RNNs

When a recurrent neural network (RNN) learns a working-memory task, does an unpredictable
waiting time (random delay) versus a constant one (fixed delay) change **how it stores the
memory**: as a stable state (a "bowl", fixed-point attractor) or as constantly moving
activity (a "clock")?

This is a replication, with a small extension, of
[Orhan & Ma (2019), Nature Neuroscience](https://doi.org/10.1038/s41593-018-0314-y).
It does not claim novelty.

## Hypothesis (written before the main experiment)

> Random delay gives stable states. Fixed delay gives moving activity.

Prediction for the primary measure: the state moves less per step in the random group than
in **both** fixed groups (20 steps and 12 steps).

The measurement and classification rules were also fixed before the main run. They are in
[`configs/analysis.yaml`](configs/analysis.yaml) and
[`configs/robustness.yaml`](configs/robustness.yaml). Every choice and change is logged in
[`CHANGES.md`](CHANGES.md).

## Result

![Bowl and clock](results/figures/fig3_state_space.png)

*Delay activity of the most typical network of each group. Left: each cue settles in its own
stable point. Right: both cues circle on the same orbit and never settle.*

| Group (20 networks each) | Movement per step, median [IQR] (primary) | Accuracy at delays 21 to 60, median [IQR] | Two stable memories |
|---|---|---|---|
| Random, 5 to 20 | 0.016 [0.011, 0.021] | 1.00 [1.00, 1.00] | 20 / 20 |
| Fixed, 20 | 3.72 [3.15, 3.94] | 0.51 [0.47, 0.58] | 1 / 20 |
| Fixed, 12 | 3.38 [3.26, 3.65] | 0.53 [0.47, 0.99] | 3 / 20 |

- **The hypothesis held at the default settings.** Every random-delay network moved less than
  every fixed-delay network (Cliff's delta 1.00 and
  1.00, Holm-corrected p = 2.9e-11 and
  2.9e-11).
- **The clock is partly inherited.** Untrained networks already move
  (1.49, 1.55 and
  1.47 per step). Random-delay training removes the
  movement. Fixed-delay training keeps it and strengthens it.
- **It is weaker with weak initial coupling (g = 0.5).** There, some fixed-delay networks fail
  to learn and a few find stable states.

Details, limits and all figures: [`report/report.md`](report/report.md).

## Run it

Python 3.10. About 6 minutes on 4 CPU cores. No GPU.

```bash
pip install -r requirements.txt
python scripts/run_all.py            # tests, training, analysis, figures, report
python scripts/run_all.py --quick    # under a minute, checks that everything works
```

The first command reproduces every number and figure in this README and in the report. The
numbers are filled in from `results/summary.json`; none is typed by hand. With the pinned
versions, two runs on the same machine give identical results. Another processor can round
differently, so single networks may differ slightly there.

## Structure

| Path | What it holds |
|---|---|
| `configs/` | One YAML per group, plus the analysis rules, the robustness sweep and quick mode |
| `src/task.py`, `model.py`, `train.py` | Task, network, training with the stop rule |
| `src/dynamics.py` | Map, Jacobian, Lyapunov exponent, cycles, basins, PCA |
| `src/fixed_points.py` | Fixed and slow points, eigenvalues, stability |
| `src/analysis.py` | All measurements on one network, and fixed points during training |
| `src/stats.py`, `summary.py` | Tests, effect sizes, summary numbers |
| `src/plots.py`, `report.py` | Figures; fills numbers into the report and this README |
| `tests/` | Task, dynamics (against known answers), statistics, seeds |
| `results/` | Per-network tables, trained weights, figures |
| `report/` | The report. Edit the `.template.md` files, not the generated ones |

## Notes

- The code was written with AI assistance.
- Seeds: main run 1000 to 1019, robustness 2000 to 2005. Pilot networks are not included.
