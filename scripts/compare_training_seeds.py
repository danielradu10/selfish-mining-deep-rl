import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter

from agents.dueling_dqn import DuelingDQN
from scripts.evaluate import evaluate_policies, pooled_share, write_csv

ALPHAS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
TRAINING_SEEDS = (42, 43, 44, 45, 46)
EVALUATION_SEEDS = range(10001, 10013)
EVALUATION_LENGTH = 20_000
BLUE = "#396075"
ORANGE = "#a84221"


def summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    for seed in TRAINING_SEEDS:
        for alpha in ALPHAS:
            summary = {"training_seed": seed, "alpha": alpha}
            for prefix, policy in (("honest", "Honest Mining"), ("dqn", "Dueling DQN")):
                group = [
                    row for row in rows
                    if row["training_seed"] == seed and row["alpha"] == alpha and row["policy"] == policy
                ]
                summary[f"{prefix}_share"] = pooled_share(group)
                for key in ("strategic_blocks", "honest_blocks"):
                    summary[f"{prefix}_{key}"] = sum(row[key] for row in group)
            summary["difference_pp"] = 100 * (summary["dqn_share"] - summary["honest_share"])
            summaries.append(summary)
    return summaries


def summarize_transfer(rows: list[dict]) -> list[dict]:
    summary = []
    for alpha in ALPHAS:
        group = [row for row in rows if row["alpha"] == alpha]
        shares = [row["dqn_share"] for row in group]
        summary.append({
            "alpha": alpha,
            "honest_share": group[0]["honest_share"],
            "dqn_mean_share": mean(shares),
            "dqn_min_share": min(shares),
            "dqn_max_share": max(shares),
            "dqn_sd_share": stdev(shares),
            "dqn_wins": sum(row["difference_pp"] > 0 for row in group),
            "training_runs": len(group),
        })
    return summary


def save_figure(fig, directory: Path, name: str) -> None:
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=240)
    plt.close(fig)


def plot_training_seeds(rows: list[dict], directory: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    shares = [row["dqn_share"] for row in rows]
    honest = rows[0]["honest_share"]
    positions = np.arange(len(rows))
    ax.hlines(positions, honest, shares, color="#b4bbc3", linewidth=1.6)
    ax.scatter(shares, positions, color=ORANGE, s=48, zorder=3, label="Greedy Dueling DQN")
    ax.axvline(honest, color=BLUE, linestyle="--", label=f"Honest Mining ({honest:.1%})")
    for position, share in zip(positions, shares):
        offset = 8 if share >= honest else -8
        ax.annotate(f"{share:.1%}", (share, position), xytext=(offset, 0),
                    textcoords="offset points", va="center", ha="left" if offset > 0 else "right")
    ax.set(
        title="Dueling DQN beats Honest Mining in all five training runs\n"
              "α = 0.40, γ = 0.50 · 12 evaluation seeds per point",
        xlabel="Strategic share of accepted blocks",
        ylabel="Training seed",
        yticks=positions,
        yticklabels=[str(row["training_seed"]) for row in rows],
        xlim=(min(honest, *shares) - 0.045, max(honest, *shares) + 0.045),
    )
    ax.set_ylim(len(rows) - 0.75, -0.75)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper center", ncols=2, frameon=False)
    save_figure(fig, directory, "training_seed_comparison")


def plot_transfer(rows: list[dict], summary: list[dict], directory: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    alphas = [row["alpha"] for row in summary]
    ax.fill_between(
        alphas, [row["dqn_min_share"] for row in summary], [row["dqn_max_share"] for row in summary],
        color=ORANGE, alpha=0.15, label="Range across five trained agents",
    )
    for seed in TRAINING_SEEDS:
        group = [row["dqn_share"] for row in rows if row["training_seed"] == seed]
        ax.plot(alphas, group, color=ORANGE, alpha=0.22, linewidth=0.8)
    ax.plot(alphas, [row["dqn_mean_share"] for row in summary], "o-", color=ORANGE,
            label="Mean Dueling DQN")
    ax.plot(alphas, [row["honest_share"] for row in summary], "s--", color=BLUE,
            label="Honest Mining")
    ax.axvline(0.4, linestyle=":", color="#515b66", label="Training α")
    ax.set(
        title="How does the strategy transfer to other hash-power shares?\n"
              "Five agents trained at α = 0.40 · γ = 0.50 throughout",
        xlabel="Strategic hash-power share at evaluation (α)",
        ylabel="Strategic share of accepted blocks",
        xticks=alphas,
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, directory, "alpha_transfer")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare five training runs on the same evaluation seeds.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/multi_seed"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for seed in TRAINING_SEEDS:
        checkpoint = (
            Path("checkpoints/dueling_dqn.pt") if seed == 42
            else Path(f"checkpoints/multi_seed/seed_{seed}.pt")
        )
        agent = DuelingDQN.load(checkpoint)
        for alpha in ALPHAS:
            config = replace(agent.env_config, alpha=alpha, episode_length=EVALUATION_LENGTH)
            rows.extend(
                {"training_seed": seed, **row}
                for row in evaluate_policies(agent, config, EVALUATION_SEEDS)
            )
        print(f"Evaluated training seed {seed} across {len(ALPHAS)} alpha settings", flush=True)

    per_seed = summarize(rows)
    transfer = summarize_transfer(per_seed)
    write_csv(args.output_dir / "evaluation.csv", rows)
    write_csv(args.output_dir / "per_training_seed.csv", per_seed)
    write_csv(args.output_dir / "alpha_summary.csv", transfer)
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.20,
    })
    directory = args.output_dir / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    plot_training_seeds([row for row in per_seed if row["alpha"] == 0.4], directory)
    plot_transfer(per_seed, transfer, directory)


if __name__ == "__main__":
    main()
