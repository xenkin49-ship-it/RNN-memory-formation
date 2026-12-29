"""All figures. Each function draws one figure from the saved results files.

Colours and marker shapes are fixed per group everywhere. Every network is drawn as a point.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import delay_states
from src.dynamics import TanhMap, pca
from src.fixed_points import find_points
from src.summary import CLASSES, GROUPS
from src.task import TaskConfig, make_batch

COLOR = {"random": "#0072B2", "fixed20": "#D55E00", "fixed12": "#7B4FA3"}
MARKER = {"random": "o", "fixed20": "s", "fixed12": "^"}
LABEL = {"random": "Random\n5 to 20", "fixed20": "Fixed\n20", "fixed12": "Fixed\n12"}
FLAT = {g: text.replace("\n", " ") for g, text in LABEL.items()}
GREY, DARK = "#8C8C8C", "#333333"
CUE_COLOR = {1: "#1B7F79", -1: "#B8860B"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "figure.constrained_layout.use": True})


# ------------------------------------------------------------------ helpers

def letter(ax: plt.Axes, text: str, x: float = -0.02) -> None:
    ax.annotate(text, (x, 1.0), xycoords="axes fraction", xytext=(-24, 6),
                textcoords="offset points", fontsize=10, fontweight="bold")


def strip(ax: plt.Axes, data: pd.DataFrame, column: str, by: str = "group",
          order=GROUPS, seed: int = 0) -> None:
    """One point per network, with the group median as a bar beside the points."""
    rng = np.random.default_rng(seed)
    for i, g in enumerate(order):
        values = np.sort(data.loc[data[by] == g, column].dropna().to_numpy())
        if len(values) == 0:
            continue
        x = i + rng.permutation(np.linspace(-0.2, 0.2, len(values)))
        ax.scatter(x, values, s=16, color=COLOR[g], marker=MARKER[g], alpha=0.75, lw=0)
        ax.plot([i + 0.27, i + 0.45], [np.median(values)] * 2, color=DARK, lw=2)
    ax.set_xticks(range(len(order)), [LABEL[g] for g in order])
    ax.set_xlim(-0.5, len(order) - 0.4)


def median_network(nets: pd.DataFrame, group: str) -> int:
    """Seed of the network closest to its group's median primary measure (not hand-picked)."""
    d = nets[nets.group == group]
    return int(d.loc[(d.primary_speed - d.primary_speed.median()).abs().idxmin(), "seed"])


def load_weights(out: Path, group: str, seed: int) -> dict[str, np.ndarray]:
    with np.load(out / "weights" / f"{group}_{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    # Fixed metadata, so the same data gives the same file.
    fig.savefig(out / "figures" / f"{name}.png", metadata={"Software": None})
    plt.close(fig)


# ------------------------------------------------------------- main figures

def fig1_task(out: Path, groups: dict) -> None:
    """The task, and which delays each group sees."""
    task = TaskConfig.from_dict(groups["random"]["task"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.7), width_ratios=[1.25, 1])
    import torch
    b = make_batch(torch.tensor([8]), torch.tensor([1.0]), task)
    steps = np.arange(b.inputs.shape[1] + 1)
    traces = [("Cue input", b.inputs[0, :, 0]), ("Go input", b.inputs[0, :, 1]),
              ("Target output", b.targets[0])]
    for i, (name, y) in enumerate(traces):
        y = y.numpy()
        ax.stairs(0.75 * y + (2 - i) * 1.25, steps, baseline=None, color=DARK, lw=1.5)
        ax.text(-0.4, (2 - i) * 1.25 + 0.1, name, ha="right", va="center")
    for start, end, name in ((0, 2, "quiet"), (2, 4, "cue"), (4, 12, "delay (here 8 steps)"),
                             (12, 15, "response")):
        ax.axvspan(start, end, color="#EDEDED" if name.startswith("delay") else "white", zorder=0)
        ax.text((start + end) / 2, 3.65, name, ha="center", fontsize=8)
    ax.set(xlim=(0, 15), ylim=(-0.2, 3.95), yticks=[], xlabel="Time step",
           title="One trial with a +1 cue\n")
    ax.spines["left"].set_visible(False)
    letter(ax, "a", -0.24)

    for i, g in enumerate(GROUPS):
        delays = groups[g]["task"]["delays"]
        bx.scatter(delays, [2 - i] * len(delays), s=9 if len(delays) > 1 else 24, color=COLOR[g], marker=MARKER[g])
    bx.axvspan(21, 60, color="#EDEDED", zorder=0)
    bx.text(40.5, 1, "delays 21 to 60:\nnever trained,\nused only for testing", ha="center",
            va="center", fontsize=8)
    bx.set(yticks=[2, 1, 0], ylim=(-0.5, 2.5), xlim=(0, 62), xlabel="Delay (steps)",
           title="Delays seen in training\n")
    bx.set_yticklabels([LABEL[g] for g in GROUPS])
    letter(bx, "b", -0.14)
    save(fig, out, "fig1_task")


def fig2_results(out: Path, nets: pd.DataFrame, acc: pd.DataFrame) -> None:
    """Primary measure, and accuracy on delays nobody trained on."""
    fig = plt.figure(figsize=(7.2, 5.2))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.05, 1])
    ax, bx = top.subplots(1, 2)
    strip(ax, nets, "primary_speed")
    ax.set_yscale("log")
    ax.set(ylabel="Movement per step,\ndelay steps 10 to 12 (log scale)",
           title="Primary: how fast the state moves")
    letter(ax, "a", -0.1)
    strip(bx, nets, "unseen_accuracy")
    bx.axhline(0.5, color=GREY, lw=1, ls="--", zorder=0)
    bx.text(-0.45, 0.51, "chance", color="#6B6B6B", fontsize=8, va="bottom")
    bx.set(ylim=(0.3, 1.04), ylabel="Mean accuracy, delays 21 to 60",
           title="Secondary: delays never trained")
    letter(bx, "b", -0.1)
    axes = bottom.subplots(1, 3, sharey=True)
    for cx, g in zip(axes, GROUPS):
        table = acc[acc.group == g].pivot(index="seed", columns="delay", values="accuracy")
        ranked = nets[nets.group == g].set_index("seed").unseen_accuracy.sort_values(ascending=False)
        image = cx.imshow(table.loc[ranked.index], aspect="auto", cmap="RdBu", vmin=0, vmax=1,
                          interpolation="nearest", extent=(0.5, table.shape[1] + 0.5, len(table), 0))
        # Black bar on top: the delays this group was trained on.
        low, high = {"random": (4.5, 20.5), "fixed20": (19.5, 20.5), "fixed12": (11.5, 12.5)}[g]
        cx.plot([low, high], [-0.7, -0.7], color="black", lw=3, solid_capstyle="butt", clip_on=False)
        cx.set(xlabel="Test delay (steps)", yticks=[], xticks=[1, 20, 40, 60], ylim=(len(table), -1))
        cx.set_title(FLAT[g] + "\n")
        cx.spines[["left", "bottom"]].set_visible(False)
    axes[0].set_ylabel("Networks, best on top")
    bar = bottom.colorbar(image, ax=axes, shrink=0.8, pad=0.01, ticks=[0, 0.5, 1])
    bar.set_label("Accuracy")
    letter(axes[0], "c", -0.12)
    save(fig, out, "fig2_results")


def fig3_state_space(out: Path, nets: pd.DataFrame, groups: dict, rules: dict) -> None:
    """Bowl next to clock: the most typical random and fixed-20 networks."""
    from src.analysis import search_starts
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
    for ax, g, name in zip(axes, ("random", "fixed20"), ("Bowl", "Clock")):
        seed = median_network(nets, g)
        cfg, weights = groups[g], load_weights(out, g, seed)
        task, system = TaskConfig.from_dict(cfg["task"]), TanhMap.from_weights(weights)
        states = delay_states(weights, task, 60)
        mean, pcs, variances = pca(states.reshape(-1, system.dim))
        share = 100 * variances / variances.sum()

        def flat(h: np.ndarray) -> np.ndarray:
            return (h - mean) @ pcs[:2].T

        for c, cue in enumerate((1, -1)):
            xy = flat(states[:, c])
            ax.plot(*xy.T, "-", color=CUE_COLOR[cue], lw=0.8, alpha=0.6)
            ax.scatter(*xy.T, s=7, color=CUE_COLOR[cue], lw=0, label=f"cue {cue:+d}")
            ax.scatter(*xy[0], s=42, facecolor="white", edgecolor=CUE_COLOR[cue], lw=1.5, zorder=4,
                       label="end of cue" if c == 0 else None)
        fp = rules["fixed_points"]
        starts = search_starts(weights, task, cfg["model"]["noise_sd"], fp["n_visited_starts"],
                               fp["n_random_starts"], seed, cfg["group_id"])
        found = find_points(system, np.vstack([states[-1], starts]), fp).fixed
        span = np.ptp(flat(states.reshape(-1, system.dim)), axis=0).max()
        seen = set()
        for p in found:
            xy = flat(p.h)
            style = dict(marker="*", s=170, color="black") if p.stability == "stable" \
                else dict(marker="X", s=70, color="#C1121F")
            label = "stable point" if p.stability == "stable" else "saddle"
            ax.scatter(*xy, zorder=5, edgecolor="white", lw=0.7, **style,
                       label=None if label in seen else label)
            seen.add(label)
            if p.stability == "saddle" and p.n_unstable == 1:
                values, vectors = np.linalg.eig(system.jac(p.h))
                v = np.real(vectors[:, np.argmax(np.abs(values))]) @ pcs[:2].T
                v *= 0.16 * span / np.linalg.norm(v)
                ax.annotate("", xy + v, xy, arrowprops=dict(arrowstyle="->", color="#C1121F", lw=1.5))
                ax.annotate("", xy - v, xy, arrowprops=dict(arrowstyle="->", color="#C1121F", lw=1.5))
        ax.set(title=f"{name}: {FLAT[g].lower()} network {seed}", aspect="equal",
               xlabel=f"PC1 ({share[0]:.0f}% of variance)", ylabel=f"PC2 ({share[1]:.0f}%)")
        ax.set_adjustable("datalim")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, handletextpad=0.3)
    letter(axes[0], "a", -0.08)
    letter(axes[1], "b", -0.08)
    save(fig, out, "fig3_state_space")


def fig4_eigenvalues(out: Path, nets: pd.DataFrame, points: pd.DataFrame,
                     eigs: pd.DataFrame) -> None:
    """Eigenvalues at the points that organise the delay activity."""
    clocks = nets.loc[nets.long_run_class == "quasi-periodic", ["group", "seed"]]
    pts = points[points.kind == "fixed"]
    stable = pts[(pts.group == "random") & (pts.stability == "stable")]
    bowl_saddle = pts[(pts.group == "random") & (pts.stability == "saddle")]
    clock_saddle = pts[(pts.group != "random") & (pts.stability == "saddle")].merge(clocks)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharex=True, sharey=True)
    angle = np.linspace(0, 2 * np.pi, 400)
    panels = ((stable, "Random: stable points"), (bowl_saddle, "Random: saddles"),
              (clock_saddle, "Fixed, moving: saddles"))
    for ax, (which, title), tag in zip(axes, panels, "abc"):
        e = eigs.merge(which[["group", "seed", "point"]])
        inside = np.hypot(e.real, e.imag) <= 1
        ax.scatter(e.real[inside], e.imag[inside], s=3, color=GREY, alpha=0.35, lw=0)
        for g in GROUPS:
            o = e[~inside & (e.group == g)]
            ax.scatter(o.real, o.imag, s=13, color=COLOR[g], marker=MARKER[g], alpha=0.8, lw=0,
                       label=FLAT[g] if len(o) else None)
        ax.plot(np.cos(angle), np.sin(angle), color="black", lw=1)
        ax.axhline(0, color="#CCCCCC", lw=0.6, zorder=0)
        ax.axvline(0, color="#CCCCCC", lw=0.6, zorder=0)
        ax.set(aspect="equal", xlabel="Real part", title=f"{title}\n({len(which)} points)")
        letter(ax, tag, -0.05)
    axes[0].set_ylabel("Imaginary part")
    if len(clock_saddle):
        axes[2].legend(loc="upper left", bbox_to_anchor=(-0.02, -0.28), ncols=2,
                       handletextpad=0.1, columnspacing=0.8)
    save(fig, out, "fig4_eigenvalues")


def fig5_emergence(out: Path, em: pd.DataFrame) -> None:
    """What happens to the fixed points while the networks learn."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    panels = (("primary_speed", "Movement per step (log scale)"),
              ("n_stable", "Networks with two stable points"),
              ("central_max_abs_eig", "Largest |eigenvalue|"))
    line = {"random": "-", "fixed20": "--", "fixed12": ":"}
    for ax, (column, label), tag in zip(axes, panels, "abc"):
        for i, g in enumerate(GROUPS):
            d = em[em.group == g]
            if column == "n_stable":
                # Checkpoints shared by all networks of the group (the last one can differ).
                count = d.assign(two=d.n_stable >= 2).groupby("update").two.agg(["sum", "size"])
                count = count[count["size"] == d.seed.nunique()]["sum"]
                ax.step(count.index, count + (i - 1) * 0.05, where="post", color=COLOR[g], lw=1.6,
                        ls=line[g])
                continue
            for j, (_, one) in enumerate(d.groupby("seed")):
                ax.plot(one["update"], one[column], color=COLOR[g], lw=0.9, alpha=0.75, ls=line[g],
                        label=FLAT[g] if j == 0 else None)
        ax.set_xscale("symlog", linthresh=10, linscale=0.8)
        ax.set_xticks([0, 5, 10, 25, 100, 500], ["0", "5", "10", "25", "100", "500"])
        ax.minorticks_off()
        ax.axvline(25, color=GREY, lw=0.8, ls="-", zorder=0)
        ax.set(xlabel="Training update", ylabel=label)
        letter(ax, tag, -0.12)
    axes[0].set_yscale("log")
    axes[1].set_yticks(range(em.groupby("group").seed.nunique().max() + 1))
    axes[2].axhline(1, color="black", lw=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, out, "fig5_emergence")


# --------------------------------------------------------------- supplement

def figS1_one_neuron(out: Path, rules: dict) -> None:
    """h -> tanh(w h): the pitchfork, from the same code that analyses the networks."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    h = np.linspace(-1.3, 1.3, 300)
    ax.plot(h, h, color=GREY, lw=1, label="no change: h(t+1) = h(t)")
    for w, ls in ((0.7, "--"), (1.8, "-")):
        ax.plot(h, np.tanh(w * h), color=DARK, ls=ls, lw=1.4, label=f"w = {w}")
    starts = np.linspace(-1, 1, 41)[:, None]
    for w in np.arange(0.3, 2.501, 0.05):
        if abs(w - 1) < 1e-6:
            continue                        # exactly at the bifurcation the point is marginal
        for p in find_points(TanhMap.one_neuron(w), starts, rules["fixed_points"]).fixed:
            good = p.stability == "stable"
            bx.plot(w, p.h[0], "o", ms=4, color="black" if good else "white",
                    mec="black" if good else "#C1121F", mew=1)
    ax.set(xlabel="h(t)", ylabel="h(t+1)", title="One neuron: h(t+1) = tanh(w h(t))")
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_ylim(-1.35, 1.9)
    bx.plot([], [], "o", color="black", ms=4, label="stable")
    bx.plot([], [], "o", mfc="white", mec="#C1121F", ms=4, label="unstable")
    bx.axvline(1, color=GREY, lw=1, zorder=0)
    bx.set(xlabel="Self-connection w", ylabel="Fixed points", title="Pitchfork bifurcation at w = 1")
    bx.legend(loc="upper left")
    letter(ax, "a", -0.08)
    letter(bx, "b", -0.08)
    save(fig, out, "figS1_one_neuron")


def figS2_before_after(out: Path, nets: pd.DataFrame, curves: pd.DataFrame,
                       speed: pd.DataFrame) -> None:
    """Loss, movement before and after training, and movement at every delay step."""
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for g in GROUPS:
        for j, (_, d) in enumerate(curves[curves.group == g].groupby("seed")):
            ax.plot(d["update"], d.loss, color=COLOR[g], lw=0.6, alpha=0.5)
        m = speed[speed.group == g].groupby("step").speed
        cx.plot(m.median().index, m.median(), color=COLOR[g], lw=1.5, label=FLAT[g])
        cx.fill_between(m.median().index, m.quantile(0.25), m.quantile(0.75), color=COLOR[g],
                        alpha=0.2, lw=0)
    ax.set(yscale="log", xlabel="Training update", ylabel="Training loss (log scale)")
    cx.axvspan(9.5, 12.5, color="#E3E3E3", zorder=0)
    cx.set(yscale="log", xlabel="Delay step", ylabel="Movement per step (log scale)",
           xlim=(1, 30), ylim=(1e-6, 20))
    for i, g in enumerate(GROUPS):
        d = nets[nets.group == g]
        for before, after in zip(d.untrained_speed, d.primary_speed):
            bx.plot([i - 0.2, i + 0.2], [before, after], color=COLOR[g], lw=0.6, alpha=0.6,
                    marker=MARKER[g], ms=2.5)
    bx.set_xticks(range(3), [LABEL[g] for g in GROUPS])
    bx.set(yscale="log", ylabel="Movement per step (log scale)", title="untrained to trained")
    fig.legend(*cx.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    for a, tag in zip((ax, bx, cx), "abc"):
        letter(a, tag, -0.16)
    save(fig, out, "figS2_before_after")


def figS3_basins(out: Path, basins: pd.DataFrame) -> None:
    """How far a stable memory can be pushed in random directions before it is lost."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, g in zip(axes, GROUPS):
        b = basins[basins.group == g] if len(basins) else basins
        n = b.seed.nunique() if len(b) else 0
        if n == 0:
            ax.text(0.5, 0.5, "not applicable:\nno network with\ntwo stable memories",
                    ha="center", va="center", transform=ax.transAxes, fontsize=8)
        else:
            for _, d in b.groupby(["seed", "cue"]):
                ax.plot(d.radius, d.returned, color=COLOR[g], lw=0.7, alpha=0.45, marker=MARKER[g], ms=2.5)
        ax.set(title=f"{FLAT[g]} (n = {n})", xlabel="Push size / distance\nbetween the memories",
               ylim=(0, 1.04))
    axes[0].set_ylabel("Fraction that returns")
    save(fig, out, "figS3_basins")


def figS4_long_run(out: Path, nets: pd.DataFrame, rules: dict) -> None:
    """Long-run class, Lyapunov exponent and dimensionality."""
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(7.2, 2.9), width_ratios=[1.3, 1, 1])
    for i, g in enumerate(GROUPS):
        for k, c in enumerate(CLASSES):
            n = int(((nets.group == g) & (nets.long_run_class == c)).sum())
            ax.scatter(i, -k, s=18 * n, color=COLOR[g], alpha=0.35, lw=0)
            ax.text(i, -k, str(n), ha="center", va="center", fontsize=8,
                    color=DARK if n else "#6B6B6B")
    ax.set_xticks(range(3), [LABEL[g] for g in GROUPS])
    ax.set_yticks([-k for k in range(len(CLASSES))], CLASSES)
    ax.set(xlim=(-0.6, 2.6), ylim=(-4.6, 0.7), title="Networks per class")
    strip(bx, nets, "lyapunov")
    bx.axhline(0, color="black", lw=0.8, zorder=0)
    bx.set_ylabel("Largest Lyapunov exponent\n(per step)")
    strip(cx, nets, "participation_ratio")
    cx.set(ylabel="Participation ratio", ylim=(0, None))
    for a, tag, x in zip((ax, bx, cx), "abc", (-0.42, -0.2, -0.14)):
        letter(a, tag, x)
    save(fig, out, "figS4_long_run")


def figS5_behaviour(out: Path, nets: pd.DataFrame) -> None:
    """Link between dynamics and accuracy on unseen delays. Descriptive only."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    rng = np.random.default_rng(0)
    present = [c for c in CLASSES if (nets.long_run_class == c).any()]
    for g in GROUPS:
        d = nets[nets.group == g]
        x = np.array([present.index(c) for c in d.long_run_class]) + (GROUPS.index(g) - 1) * 0.24
        ax.scatter(x + rng.uniform(-0.08, 0.08, len(d)), d.unseen_accuracy, s=16, color=COLOR[g],
                   marker=MARKER[g], alpha=0.75, lw=0, label=FLAT[g])
        q = d[d.long_run_class == "quasi-periodic"]
        bx.scatter(q.gap_between_cues, q.unseen_accuracy, s=18, color=COLOR[g], marker=MARKER[g],
                   alpha=0.8, lw=0)
    ax.set_xticks(range(len(present)), present)
    ax.set(ylabel="Mean accuracy, delays 21 to 60", title="By long-run class", ylim=(0.3, 1.04))
    bx.set(xlabel="Smallest distance between the\nlong-run orbits of the two cues",
           ylabel="Mean accuracy, delays 21 to 60", title="Quasi-periodic networks only (exploratory)",
           ylim=(0.3, 1.04))
    for a in (ax, bx):
        a.axhline(0.5, color=GREY, lw=1, ls="--", zorder=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    letter(ax, "a", -0.1)
    letter(bx, "b", -0.1)
    save(fig, out, "figS5_behaviour")


def figS6_robustness(out: Path, nets: pd.DataFrame) -> None:
    """Every sweep network. Open grey crosses did not learn, or lost the task again."""
    cells = list(nets.groupby(["extra_updates", "learning_rate", "g"]).groups)
    cols = 4
    fig, axes = plt.subplots(-(-len(cells) // cols), cols, sharey=True, squeeze=False,
                             figsize=(7.2, 2.4 * -(-len(cells) // cols) + 0.4))
    for ax in axes.flat[len(cells):]:
        ax.set_visible(False)
    for ax, (extra, lr, g_value) in zip(axes.flat, cells):
        d = nets[(nets.extra_updates == extra) & (nets.learning_rate == lr) & (nets.g == g_value)]
        for i, g in enumerate(GROUPS):
            e = d[d.group == g]
            good = (e.learned & (e.final_accuracy >= 0.99)).to_numpy()
            x = i + np.linspace(-0.2, 0.2, len(e))
            ax.scatter(x[good], e.primary_speed[good], s=16, color=COLOR[g], marker=MARKER[g],
                       alpha=0.8, lw=0)
            ax.scatter(x[~good], e.primary_speed[~good], s=16, color="#6B6B6B", marker="x", lw=1)
        long = extra == max(nets.extra_updates) and len(set(nets.extra_updates)) > 1
        ax.set(yscale="log", title=f"lr {lr:g}, g {g_value:g}" + ("\nlong training" if long else "\n"))
        ax.set_xticks(range(3), ["rand", "20", "12"])
    for row in axes:
        row[0].set_ylabel("Movement per step")
    fig.supxlabel("Group (x: network without the task at the end)", fontsize=9)
    save(fig, out, "figS6_robustness")


def make_all(out: Path, groups: dict, rules: dict) -> None:
    """Draw every figure from the files in `out`."""
    t = {name: pd.read_csv(out / f"{name}.csv") for name in
         ("networks", "accuracy_by_delay", "speed_by_step", "fixed_points", "eigenvalues",
          "basins", "training_curves", "emergence", "robustness_networks")}
    nets = t["networks"]
    fig1_task(out, groups)
    fig2_results(out, nets, t["accuracy_by_delay"])
    fig3_state_space(out, nets, groups, rules)
    fig4_eigenvalues(out, nets, t["fixed_points"], t["eigenvalues"])
    fig5_emergence(out, t["emergence"])
    figS1_one_neuron(out, rules)
    figS2_before_after(out, nets, t["training_curves"], t["speed_by_step"])
    figS3_basins(out, t["basins"])
    figS4_long_run(out, nets, rules)
    figS5_behaviour(out, nets)
    figS6_robustness(out, t["robustness_networks"])
