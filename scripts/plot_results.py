import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from scripts.evaluate import pooled_share

COLORS = {"Honest Mining": "#396075", "Dueling DQN": "#a84221"}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("strategic_blocks", "honest_blocks"):
            row[key] = int(row[key])
    return rows


def save(fig, directory: Path, name: str) -> None:
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{extension}", dpi=240)
    plt.close(fig)


def plot_training(rows: list[dict], validation: list[dict], directory: Path) -> None:
    steps = np.array([int(row["total_steps"]) for row in rows])
    for key, label in (
        ("episode_return", "Episode return (shaped reward)"),
        ("relative_reward", "Strategic share of accepted blocks"),
        ("mean_loss", "Mean Huber loss per episode"),
    ):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        values = np.array([float(row[key]) if row[key] else np.nan for row in rows])
        ax.plot(steps, values, color=COLORS["Honest Mining"], alpha=0.35, label="Training episode")
        width = min(10, len(rows))
        if width > 1:
            smoothed = np.convolve(values, np.ones(width) / width, mode="valid")
            ax.plot(steps[width - 1:], smoothed, color=COLORS["Honest Mining"], label=f"{width}-episode mean")
        if key == "relative_reward":
            checkpoints = sorted({int(row["total_steps"]) for row in validation})
            shares = [pooled_share(row for row in validation if (
                int(row["total_steps"]) == step and row["policy"] == "Dueling DQN"
            )) for step in checkpoints]
            ax.plot(checkpoints, shares, "o-", color=COLORS["Dueling DQN"], label="Greedy validation")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set(xlabel="Environment steps", ylabel=label)
        ax.legend(frameon=False)
        save(fig, directory, key)


def plot_evaluation(rows: list[dict], directory: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    series = {}
    for position, (policy, color) in enumerate(COLORS.items()):
        group = [row for row in rows if row["policy"] == policy]
        shares = [float(row["relative_reward"]) for row in group]
        series[policy] = shares
        ax.scatter(np.full(len(shares), position), shares, s=22, alpha=0.65, color=color, zorder=3)
        ax.scatter(position, pooled_share(group), s=105, marker="_", color="#17212b",
                   linewidths=2.2, zorder=4, label="Pooled accepted share" if position == 0 else None)
    ax.plot([0, 1], list(series.values()), color="#adb4bc", alpha=0.4, linewidth=0.7)
    ax.set(
        xticks=[0, 1], xticklabels=list(COLORS), xlim=(-0.4, 1.4),
        ylabel="Strategic share of accepted blocks",
        title=f"Greedy evaluation at α={float(rows[0]['alpha']):.2f}, γ={float(rows[0]['gamma']):.2f}",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    save(fig, directory, "evaluation")


def plot_alpha(rows: list[dict], directory: Path) -> None:
    alphas = sorted({float(row["alpha"]) for row in rows})
    if len(alphas) < 2:
        return
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for policy, color in COLORS.items():
        shares = [pooled_share(
            row for row in rows if row["policy"] == policy and float(row["alpha"]) == alpha
        ) for alpha in alphas]
        ax.plot(alphas, shares, "o-", label=policy, color=color)
    ax.set(xlabel="Strategic hash-power share (α)", ylabel="Strategic share of accepted blocks")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    save(fig, directory, "alpha_sweep")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures from saved experiment CSVs.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    plt.rcParams.update({
        "figure.constrained_layout.use": True, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.22,
    })
    directory = args.results / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    plot_training(read_csv(args.results / "training.csv"), read_csv(args.results / "validation.csv"), directory)
    plot_evaluation(read_csv(args.results / "evaluation.csv"), directory)
    alpha_path = args.results / "alpha_sweep.csv"
    if alpha_path.exists():
        plot_alpha(read_csv(alpha_path), directory)


if __name__ == "__main__":
    main()
