"""Rebuild paired tables and figures from historical and Double DQN logs."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.compare_training_seeds import (
    ALPHAS, BLUE, EVALUATION_LENGTH, EVALUATION_SEEDS, ORANGE, TRAINING_SEEDS,
    save_figure,
)
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from scripts.evaluate import pooled_share, write_csv

ROOT = Path("results")
OUT = ROOT / "algorithm_comparison"
FIG = OUT / "figures"
MODES = {"Standard": ORANGE, "Double": "#157969"}
HONEST = "Honest Mining"
COUNTS = ("strategic_blocks", "honest_blocks", "discoveries")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pool(rows, policy, seeds, length):
    group = [r for r in rows if r["policy"] == policy]
    if sorted(int(r["seed"]) for r in group) != list(seeds) or any(
        int(r["steps"]) != length or float(r["gamma"]) != 0.5 for r in group
    ):
        raise ValueError(f"Incomplete or mismatched evaluation for {policy}")
    counts = {k: sum(int(r[k]) for r in group) for k in COUNTS}
    return dict(counts, accepted=counts["strategic_blocks"] + counts["honest_blocks"],
                share=pooled_share([counts]))


def collect():
    historical = read(ROOT / "multi_seed/evaluation.csv")
    base = json.loads((ROOT / "settings.json").read_text())
    curves, paired, honest = {}, [], {}
    for seed in TRAINING_SEEDS:
        old = ROOT if seed == 42 else ROOT / f"multi_seed/seed_{seed}"
        new = ROOT / f"double_dqn/seed_{seed}"
        for mode, folder in zip(MODES, (old, new)):
            settings = json.loads((folder / "settings.json").read_text())
            target = settings["agent"].pop("target_mode", "standard")
            if settings != dict(base, seed=seed) or target != mode.lower():
                raise ValueError(f"Unmatched training configuration in {folder}")
            training = read(folder / "training.csv")
            validation = read(folder / "validation.csv")
            for row in training:
                for key in ("episode_return", "mean_loss"):
                    curves.setdefault((key, mode, int(row["total_steps"])), []).append(float(row[key]))
            for step in range(20000, 120001, 20000):
                rows = [r for r in validation if int(r["total_steps"]) == step]
                share = pool(rows, "Dueling DQN", range(901, 904), 4000)["share"]
                curves.setdefault(("validation", mode, step), []).append(share)

        runs = ([r for r in historical if int(r["training_seed"]) == seed],
                read(new / "evaluation.csv"))
        for alpha in ALPHAS:
            pair = dict(alpha=alpha, training_seed=seed)
            for mode, run in zip(MODES, runs):
                rows = [r for r in run if float(r["alpha"]) == alpha]
                reference = pool(rows, HONEST, EVALUATION_SEEDS, EVALUATION_LENGTH)
                if honest.setdefault(alpha, reference) != reference:
                    raise ValueError(f"Honest counts differ at alpha {alpha}")
                stats = pool(rows, "Dueling DQN", EVALUATION_SEEDS, EVALUATION_LENGTH)
                stats["vs_honest_pp"] = 100 * (stats["share"] - reference["share"])
                pair.update({f"{mode}_{key}": value for key, value in stats.items()})
            pair["double_minus_standard_pp"] = 100 * (pair["Double_share"] - pair["Standard_share"])
            paired.append(pair)
    return curves, paired, honest


def summarize(paired, honest):
    summary = []
    for alpha in ALPHAS:
        group = [r for r in paired if r["alpha"] == alpha]
        ref = honest[alpha]
        delta = mean(r["double_minus_standard_pp"] for r in group)
        for mode in MODES:
            shares = [r[f"{mode}_share"] for r in group]
            totals = {k: sum(r[f"{mode}_{k}"] for r in group) for k in (*COUNTS, "accepted")}
            summary.append(dict(alpha=alpha, mode=mode, mean=mean(shares), sd=stdev(shares),
                                minimum=min(shares), maximum=max(shares),
                                wins=sum(v > ref["share"] for v in shares),
                                vs_honest_pp=100 * (mean(shares) - ref["share"]),
                                double_minus_standard_pp=delta, **totals,
                                **{f"reference_{k}": v for k, v in ref.items()}))
    return summary


def axes(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return fig, ax


def finish(fig, ax, name, percent=False):
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, ncols=3, fontsize=9)
    save_figure(fig, FIG, name)


def plot(curves, paired, honest, summary):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.2})
    for key, label in (("episode_return", "Training return per episode"),
                       ("mean_loss", "Mean Huber loss per episode"),
                       ("validation", "Greedy validation share"), ("transfer", "Fixed α transfer")):
        transfer = key == "transfer"
        percent = transfer or key == "validation"
        fig, ax = axes(label + " · mean ± 1 sample SD across five runs",
                       "Evaluation α" if transfer else "Environment decisions",
                       "Strategic accepted share" if percent else label)
        for mode, color in MODES.items():
            rows = [r for r in (summary if transfer else curves)
                    if r["mode"] == mode and (transfer or r["metric"] == key)]
            x = [r["alpha" if transfer else "steps"] for r in rows]
            y, sd = (np.array([r[k] for r in rows]) for k in ("mean", "sd"))
            ax.plot(x, y, color=color, label=mode, marker="o" if percent else None)
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.16)
        if transfer:
            ax.plot(ALPHAS, [honest[a]["share"] for a in ALPHAS], "--", color=BLUE, label=HONEST)
        finish(fig, ax, key, percent)

    final = [r for r in paired if r["alpha"] == 0.4]
    fig, ax = axes("Final greedy policies at α = 0.40", "Training seed", "Strategic accepted share")
    for mode, marker in zip(MODES, ("o", "D")):
        ax.scatter(TRAINING_SEEDS, [r[f"{mode}_share"] for r in final],
                   color=MODES[mode], marker=marker, label=mode)
    ax.set_xticks(TRAINING_SEEDS)
    ax.axhline(honest[0.4]["share"], ls="--", color=BLUE, label=HONEST)
    finish(fig, ax, "final", True)

    fig, ax = axes("Accepted blocks at α = 0.40 · 240,000 decisions per policy",
                   "Policy and training seed", "Accepted blocks")
    labels = [HONEST] + [f"{m}\n{seed}" for seed in TRAINING_SEEDS for m in MODES]
    bottom = np.zeros(len(labels))
    for k, color in zip(COUNTS[:2], (ORANGE, BLUE)):
        values = [honest[0.4][k]] + [r[f"{m}_{k}"] for r in final for m in MODES]
        ax.bar(labels, values, bottom=bottom, color=color, label=k.split("_")[0].title())
        bottom += values
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0, bottom.max() * 1.2)
    finish(fig, ax, "blocks")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data, paired, honest = collect()
    summary = summarize(paired, honest)
    curves = []
    for (metric, mode, steps), values in sorted(data.items()):
        if len(values) != len(TRAINING_SEEDS):
            raise ValueError("Incomplete training curve")
        curves.append(dict(metric=metric, mode=mode, steps=steps, mean=mean(values), sd=stdev(values),
                           **{f"seed_{s}": v for s, v in zip(TRAINING_SEEDS, values)}))
    write_csv(OUT / "curves.csv", curves)
    write_csv(OUT / "paired.csv", paired)
    write_csv(OUT / "transfer.csv", summary)
    plot(curves, paired, honest, summary)
    for mode in MODES:
        scores = [r["mean"] for r in curves if r["metric"] == "validation" and r["mode"] == mode]
        print(mode, "mean validation share over six budgets", mean(scores))


if __name__ == "__main__":
    main()
