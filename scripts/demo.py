import argparse
import csv
from dataclasses import replace
from pathlib import Path

import torch

from agents.dueling_dqn import DuelingDQN
from baselines.honest_mining import honest_action
from environments.bitcoin_env import Action, BitcoinConfig, BitcoinEnv
from scripts.evaluate import evaluate_policies, pooled_share, run_episode


def show_trace(env: BitcoinEnv, seed: int, actions) -> None:
    observation, info = env.reset(seed=seed)
    print(f"  Seed {seed} starts at {tuple(observation.tolist())} ({info['fork_status']})")
    for choose_action in actions:
        action = choose_action(observation, info["action_mask"])
        observation, reward, _, _, info = env.step(action)
        print(
            f"  {info['steps']:2d}  {info['action_name']:8} → "
            f"{tuple(observation.tolist())} {info['fork_status']:8} "
            f"reward {reward:+.3f}  "
            f"accepted +{info['strategic_blocks_delta']}/+{info['honest_blocks_delta']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstrate the simulator and trained policy.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/dueling_dqn.pt"))
    parser.add_argument("--evaluation", type=Path, default=Path("results/evaluation.csv"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    agent = DuelingDQN.load(args.checkpoint)

    print("Scripted fork at alpha=0.40, gamma=0.50")
    env = BitcoinEnv(BitcoinConfig())
    print(f"  {env.observation_space}, {env.action_space}, reward reference {env.reward_reference:.3f}")
    scripted = (Action.WAIT, Action.WAIT, Action.ADOPT_OR_MATCH, Action.WAIT)
    show_trace(env, 11, [lambda obs, mask, action=action: action for action in scripted])

    config = replace(agent.env_config, episode_length=20_000)
    honest = run_episode(config, 2026, lambda obs, mask: honest_action(obs))
    print(
        f"\nHonest Mining | alpha={config.alpha:.2f} | {honest['discoveries']:,} discoveries | "
        f"{honest['strategic_blocks']:,} strategic and {honest['honest_blocks']:,} honest accepted blocks | "
        f"share {honest['relative_reward']:.2%}"
    )

    print(f"\nGreedy checkpoint trace at alpha={config.alpha:.2f}, gamma={config.gamma:.2f}")
    show_trace(BitcoinEnv(config), 11, [agent.act] * 12)

    if args.evaluation.exists():
        print(f"\nSaved evaluation from {args.evaluation}")
        with args.evaluation.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        print("\nFresh evaluation on 12 held-out seeds")
        rows = evaluate_policies(agent, config, range(10001, 10013))
    for alpha, gamma in sorted({(row["alpha"], row["gamma"]) for row in rows}):
        print(f"  alpha={float(alpha):.2f}, gamma={float(gamma):.2f}")
        for policy in ("Honest Mining", "Dueling DQN"):
            group = [row for row in rows if (row["alpha"], row["gamma"], row["policy"]) == (alpha, gamma, policy)]
            if not group:
                continue
            counts = [
                {name: int(row[name]) for name in ("strategic_blocks", "honest_blocks")}
                for row in group
            ]
            print(f"  {policy:14} {pooled_share(counts):.2%} pooled accepted share across {len(group)} seeds")


if __name__ == "__main__":
    main()
