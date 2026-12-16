import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from agents.dueling_dqn import AgentConfig, DuelingDQN
from agents.replay_buffer import Transition, UniformReplayBuffer
from environments.bitcoin_env import BitcoinConfig, BitcoinEnv
from scripts.evaluate import evaluate_policies, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CPU Dueling DQN with configurable targets.")
    parser.add_argument("--target-mode", choices=("standard", "double"), default="standard")
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--gamma", type=float, default=0.5, help="Honest tie-following fraction")
    parser.add_argument("--max-hidden-blocks", type=int, default=20)
    parser.add_argument("--episode-length", type=int, default=1000)
    parser.add_argument("--reward-reference", type=float)
    parser.add_argument("--alpha-process", choices=("fixed", "iid", "brown"), default="fixed")
    parser.add_argument("--alpha-std", type=float, default=0.0)
    parser.add_argument("--alpha-bounds", type=float, nargs=2, default=(0.0, 0.5))
    parser.add_argument("--alpha-update-interval", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--epsilon-decay-steps", type=int, default=45000)
    parser.add_argument("--epsilon-final", type=float, default=0.05)
    parser.add_argument("--target-sync-steps", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=20, help="Validation interval in episodes")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    run = f"{args.target_mode}_dqn/seed_{args.seed}"
    args.output_dir = args.output_dir or Path("results") / run
    args.checkpoint = args.checkpoint or Path("checkpoints") / f"{run}.pt"
    if min(args.episodes, args.epsilon_decay_steps, args.target_sync_steps, args.eval_every) < 1:
        parser.error("Episodes, decay, synchronization and evaluation intervals must be positive")
    if args.warmup < 0 or not 0 <= args.epsilon_final <= 1:
        parser.error("Warmup must be nonnegative and final epsilon must be in [0, 1]")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env_config = BitcoinConfig(
        alpha=args.alpha, gamma=args.gamma, max_hidden_blocks=args.max_hidden_blocks,
        episode_length=args.episode_length, reward_reference=args.reward_reference,
        alpha_process=args.alpha_process, alpha_std=args.alpha_std,
        alpha_bounds=tuple(args.alpha_bounds), alpha_update_interval=args.alpha_update_interval,
    )
    agent_config = AgentConfig(learning_rate=args.learning_rate, discount=args.discount,
                               target_mode=args.target_mode)
    env = BitcoinEnv(env_config)
    agent = DuelingDQN(env_config, agent_config, args.seed)
    replay = UniformReplayBuffer(capacity=50_000, seed=args.seed)
    batch_size, learn_interval = 64, 4
    validation_seeds = (901, 902, 903)
    validation_config = replace(env_config, episode_length=4000)
    training_rows, validation_rows = [], []
    total_steps = 0
    for episode in range(1, args.episodes + 1):
        observation, info = env.reset(seed=args.seed if episode == 1 else None)
        losses = []
        for _ in range(env_config.episode_length):
            progress = min(1.0, max(0, total_steps - args.warmup) / args.epsilon_decay_steps)
            epsilon = 1 - (1 - args.epsilon_final) * progress
            action = agent.act(observation, info["action_mask"], epsilon)
            # Time limits bootstrap from the final observation before reset.
            next_observation, reward, terminated, _, info = env.step(action)
            replay.add(Transition(
                observation, info["executed_action"], reward, next_observation, terminated,
                info["action_mask"],
            ))
            total_steps += 1
            if len(replay) >= batch_size and total_steps >= args.warmup and total_steps % learn_interval == 0:
                losses.append(agent.learn(replay.sample(batch_size)))
            if total_steps % args.target_sync_steps == 0:
                agent.sync_target()
            observation = next_observation

        training_rows.append({
            "episode": episode, "total_steps": total_steps, "epsilon": epsilon,
            "mean_loss": float(np.mean(losses)) if losses else "",
            **{key: info[key] for key in (
                "episode_return", "relative_reward", "strategic_blocks", "honest_blocks",
                "discoveries", "strategic_discoveries",
            )},
        })
        if episode % args.eval_every == 0 or episode == args.episodes:
            for row in evaluate_policies(agent, validation_config, validation_seeds):
                validation_rows.append({"episode": episode, "total_steps": total_steps, **row})
            print(f"episode {episode:3d} | steps {total_steps:7d} | epsilon {epsilon:.3f}", flush=True)

    write_csv(args.output_dir / "training.csv", training_rows)
    write_csv(args.output_dir / "validation.csv", validation_rows)
    settings = {
        "environment": asdict(env_config), "agent": asdict(agent_config), "seed": args.seed,
        "episodes": args.episodes, "replay_capacity": replay.capacity, "batch_size": batch_size,
        "learn_interval": learn_interval, "warmup": args.warmup,
        "epsilon_final": args.epsilon_final, "epsilon_decay_steps": args.epsilon_decay_steps,
        "target_sync_steps": args.target_sync_steps, "validation_seeds": validation_seeds,
        "validation_episode_length": validation_config.episode_length, "eval_every": args.eval_every,
    }
    (args.output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    agent.save(args.checkpoint, training=settings)
    print(f"Saved {args.checkpoint}")


if __name__ == "__main__":
    main()
