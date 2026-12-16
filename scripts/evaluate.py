import argparse
import csv
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from agents.dueling_dqn import DuelingDQN
from baselines.honest_mining import honest_action
from environments.bitcoin_env import BitcoinConfig, BitcoinEnv


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_episode(
    config: BitcoinConfig, seed: int, policy: Callable[[np.ndarray, np.ndarray], int]
) -> dict:
    env = BitcoinEnv(config)
    observation, info = env.reset(seed=seed)
    for _ in range(config.episode_length):
        action = policy(observation, info["action_mask"])
        observation, _, _, _, info = env.step(action)
    return {
        "seed": seed,
        "alpha": config.alpha,
        "gamma": config.gamma,
        **{key: info[key] for key in (
            "steps", "discoveries", "strategic_discoveries", "strategic_blocks",
            "honest_blocks", "relative_reward", "episode_return",
        )},
    }


def evaluate_policies(
    agent: DuelingDQN, config: BitcoinConfig, seeds: Iterable[int]
) -> list[dict]:
    decisions: dict[tuple[int, ...], int] = {}

    def greedy(observation: np.ndarray, mask: np.ndarray) -> int:
        key = tuple(observation.tolist())
        if key not in decisions:
            decisions[key] = agent.act(observation, mask, epsilon=0)
        return decisions[key]

    rows = []
    for seed in seeds:
        for name, policy in (
            ("Honest Mining", lambda obs, mask: honest_action(obs)),
            ("Dueling DQN", greedy),
        ):
            rows.append({"policy": name, **run_episode(config, seed, policy)})
    return rows


def pooled_share(rows: Iterable[dict]) -> float:
    strategic = honest = 0
    for row in rows:
        strategic += row["strategic_blocks"]
        honest += row["honest_blocks"]
    return strategic / (strategic + honest) if strategic + honest else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a greedy checkpoint against Honest Mining.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/dueling_dqn.pt"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=10001, help="First of the paired evaluation seeds")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--episode-length", type=int, default=20000)
    parser.add_argument("--alphas", type=float, nargs="+", help="Optional transfer evaluation settings")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    torch.set_num_threads(1)
    agent = DuelingDQN.load(args.checkpoint)
    if args.output is None:
        args.output = Path("results") / f"{agent.config.target_mode}_dqn" / args.checkpoint.stem / "greedy.csv"
    rows = []
    for alpha in args.alphas or [agent.env_config.alpha]:
        config = replace(agent.env_config, alpha=alpha, episode_length=args.episode_length)
        group = evaluate_policies(agent, config, range(args.seed, args.seed + args.episodes))
        rows.extend(group)
        for policy in ("Honest Mining", "Dueling DQN"):
            selected = [row for row in group if row["policy"] == policy]
            print(f"alpha={alpha:.2f} {policy}: {pooled_share(selected):.2%} pooled accepted share")
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
