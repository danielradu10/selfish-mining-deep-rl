# Deep RL for selfish-mining strategy discovery

This project studies whether a miner can increase its share of accepted blocks by learning when to disclose a private branch. In honest mining, a miner publishes each block immediately and follows the public chain. Selfish mining withholds blocks and publishes strategically when the relative branch lengths favor a release. The experiments use an offline, single-agent Bitcoin longest-chain simulation with one strategic miner and an aggregate honest population.

## Run the demo

From the project directory on macOS with Apple Silicon, use Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.train --seed 42 --output-dir results --checkpoint checkpoints/dueling_dqn.pt
python -m scripts.evaluate --checkpoint checkpoints/dueling_dqn.pt --output results/evaluation.csv
python -m scripts.demo
```

Checkpoints, raw data and plots are generated locally. The commands above train the standard seed 42 model and create the demo inputs. The demo prints a fork trace, accepted blocks, shaped rewards and the evaluation summary.

## Model and action mapping

The environment follows the published transition rules of SquirRL's `SM_env`. An observation is `(strategic_branch_length, honest_branch_length, fork_status)`. Both branch lengths are measured from their common ancestor. The fork codes are **0 normal**, **1 catch up** (the strategic miner mined from one block behind into a tie), and **2 forking** (the strategic miner published a competing branch). A forking state can retain a private lead over the matched prefix. Gymnasium's `MultiDiscrete([cap + 2, cap + 2, 3])` covers the reachable tuples. `Discrete(3)` preserves the original action IDs.

| ID | Action | Effect |
| --- | --- | --- |
| 0 | Adopt | When the strategic branch is shorter, accept the blocks on the honest branch and reset both branch lengths. |
| 0 | Match | In a normal state, if the honest branch is nonempty and the strategic branch is at least as long, publish enough blocks to match and open a public fork. No blocks are credited yet. |
| 1 | Override | When the strategic branch is longer, accept one more strategic block than the length of the honest branch, clear the honest branch and retain the unused strategic suffix. |
| 2 | Wait | Sample which miner finds the next block and advance the corresponding branch. |

If either branch reaches `cap + 1`, the simulator forces Override for a strategic lead or Adopt for an honest lead. At an active public fork the next block is strategic with probability **α**, mined by an honest follower with probability **(1 − α)γ**, or mined by an honest non-follower with probability **(1 − α)(1 − γ)**. A follower confirms the strategic prefix and leaves its own new block pending. A non-follower extends the honest branch and the state returns to normal. A catch-up tie only permits Wait. A move in the action space that is currently illegal maps to the lowest legal ID, as upstream does. Actions outside the space raise an error. Agents use `info["action_mask"]` to choose legal moves directly.

**α** is the strategic miner's share of hash power. **γ** is the fraction of honest hash power that follows the strategic branch during a public tie. The RL discount is configured independently with `--discount`. Only Wait discovers a block. All actions count toward the time limit. The limit sets `truncated=True` and leaves unresolved blocks uncredited. The simulator has no natural terminal state.

```python
from environments.bitcoin_env import BitcoinConfig, BitcoinEnv

env = BitcoinEnv(BitcoinConfig(alpha=0.4, gamma=0.5, max_hidden_blocks=20))
observation, info = env.reset(seed=42)
action = env.action_space.sample(mask=info["action_mask"].astype("int8"))
observation, reward, terminated, truncated, info = env.step(action)
```

The optional `iid` process draws and clips α around its nominal value. The `brown` process keeps strategic hash power fixed and perturbs the honest hash power with a clipped Gaussian random walk. The update interval counts decisions, matching the upstream update code. Current α appears in `info`. The DQN sees only the branch tuple, so stochastic α is partially observed by the policy. See `python -m scripts.train --help` for the process flags.

## Training reward and evaluation metric

For newly accepted strategic blocks `ΔS` and honest blocks `ΔH`, the training reward is `(1 − p)ΔS − pΔH`. The default `p` uses SquirRL's SM1 revenue formula at nominal α and γ. The demo setting gives `p ≈ 0.526`. An explicit `--reward-reference` sets `p` directly and is required above α = 0.5. Accepted-block counters track each transition directly, including cases with zero reward weights.

Evaluation reports `S / (S + H)` over accepted blocks. The pooled share sums accepted block counts across seeds before dividing. An empty total has share zero by convention. Episode return sums shaped rewards along a trajectory, and loss measures the network's Huber prediction error. Both are saved separately from accepted-block share.

## Dueling DQN and SquirRL

The PyTorch network one-hot encodes both branch lengths and the fork status, passes them through a shared two-layer MLP, and combines a scalar value head and a three-action advantage head as `Q(s,a) = V(s) + A(s,a) − mean(A(s,:))`. The agent uses masked epsilon-greedy actions, uniform replay, Adam, Huber loss and periodic hard target updates. The standard DQN target is `r + discount × max_valid Q_target(s', a)` for a continuing transition. External time-limit truncations bootstrap from the last observation.

Upstream `btc.py` already uses both dueling heads and Double DQN. Its online network chooses the next action and its target network evaluates that action. Its active Bitcoin script uses the broader `SM_env_with_stale` model with stale discovery disabled by default and optional α observation. This project is a controlled comparison of standard and Double DQN targets on the simpler three-field `SM_env` model. See the upstream analysis and licensing details in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Reproduce the experiments

```sh
python -m unittest discover -v
# The same suite also runs with python -m pytest -q.

python -m scripts.train --target-mode double --episodes 2 --episode-length 160 --warmup 64 \
  --output-dir results/double_dqn/smoke --checkpoint checkpoints/double_dqn/smoke.pt
python -m scripts.evaluate --checkpoint checkpoints/double_dqn/smoke.pt --episodes 2 \
  --episode-length 160 --output results/double_dqn/smoke/evaluation.csv
python -m scripts.demo
```

The CPU training run used seed 42, 120 episodes of 1,000 decisions, α = 0.40, γ = 0.50, and a branch cap of 20. Greedy validation uses seeds 901–903 during training. Final evaluation uses seeds 10001–10012 and 20,000 decisions per policy per seed. The policies share evaluation seeds and the final training checkpoint is used directly. The checkpoint stores the environment settings, architecture settings and inference weights. Full optimizer and replay state are outside its scope.

A second run with the same settings on the demo machine produced byte-identical training, validation and evaluation CSVs. The environment and agent suite passed 12 tests under both unittest and pytest.

## Observed results

| Policy | Strategic accepted | Honest accepted | Pooled strategic share |
| --- | ---: | ---: | ---: |
| Honest Mining | 48,012 | 71,988 | 40.01% |
| Dueling DQN | 49,433 | 44,468 | 52.64% |

The learned policy had a **12.63 percentage-point** higher pooled accepted share in this setting and outperformed Honest Mining on all 12 paired evaluation seeds. It accepted fewer total blocks in the same decision budget, which measures decisions including publication rather than elapsed physical time. The demo's separate honest run accepted 3,950 strategic blocks out of 10,000, close to the configured 40% hash power.

The following sweep evaluates the **same checkpoint**, trained at α = 0.40, with γ fixed at 0.50. It measures transfer across α settings.

| α | Honest Mining | Dueling DQN |
| ---: | ---: | ---: |
| 0.20 | 19.99% | 15.23% |
| 0.25 | 24.99% | 21.60% |
| 0.30 | 30.03% | 29.47% |
| 0.35 | 35.01% | 39.60% |
| 0.40 | 40.01% | 52.64% |
| 0.45 | 45.04% | 66.88% |

The tables above concern the demo checkpoint trained with seed 42. A follow-up study compares five training seeds and tests all five checkpoints across six α settings. Generalization under stochastic hash power and distance to an optimal policy remain open. [Standard-target study](documentation.md#results)

## Comparing standard and Double DQN targets

Dueling describes how each network constructs Q-values. Double describes how two networks construct a learning target. Let L be the legal actions at the next observation and d = 0.99. For a continuing transition the two rules are

- **Standard** uses `y = r + d max_{a in L} Q_target(s',a)`.
- **Double** chooses `a* = argmax_{a in L} Q_online(s',a)` and uses `y = r + d Q_target(s',a*)`.

Maximizing noisy estimates tends to favor positive errors. Evaluating the chosen action with a separate, lagged estimate can reduce that effect. The estimates are correlated because the target copies the online weights every 500 decisions. For example, online values [0.2, 0.9, 0.4] and target values [0.3, 0.5, 0.8] yield targets 0.495 and 0.792 respectively for Double and standard with zero reward and all actions legal. Both use y = r at true termination and bootstrap through artificial time limits. Only the current online prediction receives gradients.

### Reproduce the comparison

First run the [five standard training runs and evaluation](documentation.md#reproduce-the-follow-up-experiments) to generate the required baseline files. Skip the seed 42 training command if you already ran the demo setup. Training defaults to standard mode. New training outputs go under `checkpoints/<mode>_dqn/seed_<seed>.pt` and `results/<mode>_dqn/seed_<seed>/`. Evaluation reads the mode from the checkpoint and defaults to `results/<mode>_dqn/<checkpoint stem>/greedy.csv`. Legacy checkpoints default to standard. The demo retains its original inputs. New training checkpoints include the run settings and inference weights.

```sh
# Optional independent standard run, separate from the archived baseline
python -m scripts.train --target-mode standard --seed 42
python -m scripts.evaluate --checkpoint checkpoints/standard_dqn/seed_42.pt

# Regenerate the Double runs and their paired Honest Mining evaluations
for seed in 42 43 44 45 46; do
  python -m scripts.train --target-mode double --seed "$seed" || exit 1
  python -m scripts.evaluate --checkpoint "checkpoints/double_dqn/seed_$seed.pt" \
    --alphas .20 .25 .30 .35 .40 .45 --episodes 12 --episode-length 20000 --seed 10001 \
    --output "results/double_dqn/seed_$seed/evaluation.csv" || exit 1
done
python -m scripts.compare_targets
```

The last command alone rebuilds tables and PNG/PDF figures from the saved runs. It reads standard logs in `results/` (42) and `results/multi_seed/seed_*/` (43–46), plus `results/multi_seed/evaluation.csv`. To independently re-evaluate the five standard checkpoints, run `python -m scripts.compare_training_seeds --output-dir results/standard_dqn/recheck`. The Double loop replaces only the named Double runs.

At α = 0.40, Double averaged **53.12%** (sample SD 1.16 percentage points), standard **53.39%** (0.95), and Honest Mining **40.01%**. Double won two paired seeds. Both first exceeded 50% mean greedy validation share at 60,000 decisions. See the [experiment report](REPORT.md) for all six fixed α settings, counts and limitations. Five runs give limited evidence about seed sensitivity. Accepted share measures neither profit nor Q-value bias, and fixed-α transfer leaves stochastic robustness open.

### Next phase

Keep these uniform replay runs as controls. For the future PER experiment, add priority-based sampling, sampled indices, importance weights and per-transition TD errors for priority updates, then repeat the matched comparison with Double targets.
