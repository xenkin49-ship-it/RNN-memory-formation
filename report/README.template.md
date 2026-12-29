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

| Group ({{groups.random.n_trained|d}} networks each) | Movement per step, median [IQR] (primary) | Accuracy at delays 21 to 60, median [IQR] | Two stable memories |
|---|---|---|---|
| Random, 5 to 20 | {{groups.random.primary_speed.median|.3f}} [{{groups.random.primary_speed.q1|.3f}}, {{groups.random.primary_speed.q3|.3f}}] | {{groups.random.unseen_accuracy.median|.2f}} [{{groups.random.unseen_accuracy.q1|.2f}}, {{groups.random.unseen_accuracy.q3|.2f}}] | {{groups.random.n_two_stable_memories|d}} / {{groups.random.n_learned|d}} |
| Fixed, 20 | {{groups.fixed20.primary_speed.median|.2f}} [{{groups.fixed20.primary_speed.q1|.2f}}, {{groups.fixed20.primary_speed.q3|.2f}}] | {{groups.fixed20.unseen_accuracy.median|.2f}} [{{groups.fixed20.unseen_accuracy.q1|.2f}}, {{groups.fixed20.unseen_accuracy.q3|.2f}}] | {{groups.fixed20.n_two_stable_memories|d}} / {{groups.fixed20.n_learned|d}} |
| Fixed, 12 | {{groups.fixed12.primary_speed.median|.2f}} [{{groups.fixed12.primary_speed.q1|.2f}}, {{groups.fixed12.primary_speed.q3|.2f}}] | {{groups.fixed12.unseen_accuracy.median|.2f}} [{{groups.fixed12.unseen_accuracy.q1|.2f}}, {{groups.fixed12.unseen_accuracy.q3|.2f}}] | {{groups.fixed12.n_two_stable_memories|d}} / {{groups.fixed12.n_learned|d}} |

- **The hypothesis held at the default settings.** Every random-delay network moved less than
  every fixed-delay network (Cliff's delta {{primary_test.fixed20.delta|.2f}} and
  {{primary_test.fixed12.delta|.2f}}, Holm-corrected p = {{primary_test.fixed20.p_holm|p}} and
  {{primary_test.fixed12.p_holm|p}}).
- **The clock is partly inherited.** Untrained networks already move
  ({{groups.random.untrained_speed.median|.2f}}, {{groups.fixed20.untrained_speed.median|.2f}} and
  {{groups.fixed12.untrained_speed.median|.2f}} per step). Random-delay training removes the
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
