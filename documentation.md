# Selfish-mining strategy discovery with Dueling DQN

## Research objective

Can a strategic miner earn a larger share of accepted blocks by learning when to publish blocks it has already found? We test this in an offline Bitcoin longest-chain simulator. The reference policy, Honest Mining, publishes immediately. The learned policy can withhold blocks, publish them later, or abandon its branch.

The main metric is **strategic blocks accepted divided by all blocks accepted**. We also report the number of strategic blocks accepted, since the share can rise when fewer honest blocks are accepted. The metric measures a share of rewards under equal per-block rewards in the model. The number of decisions is a simulation budget and does not measure elapsed mining time.

## State and parameters

The agent observes `(strategic_branch_length, honest_branch_length, fork_status)`. Both lengths count blocks since the last common block. The strategic branch can include private and published blocks. Fork status is `0` for normal, `1` for a tie reached by catching up, and `2` for a public fork.

**α** is the strategic miner's share of hash power and its probability of discovering the next block. **γ** is the fraction of honest hash power that mines on the strategic branch during a public fork. For example, with α = 0.40 and γ = 0.50, the next discovery in a fork is strategic with probability 0.40, an honest extension of the strategic branch with probability 0.30, or an honest extension of the honest branch with probability 0.30.

## Actions

The agent chooses among the actions allowed in its current state. The original SquirRL mapping assigns both Match and Adopt to action ID `0`. The current state determines the effect.

### Wait

`Wait` (ID `2`) samples the next discovery while keeping any unpublished blocks private. From `(1, 0, 0)`, a strategic discovery gives `(2, 0, 0)`, and an honest discovery gives `(1, 1, 0)`.

### Match

`Match` (ID `0`) publishes enough blocks to tie the honest branch and start a public fork. The transition `(1, 1, 0) → (1, 1, 2)` keeps both lengths the same. Neither branch is credited at this step.

### Override

`Override` (ID `1`) publishes enough blocks to exceed the honest branch. From `(2, 1, 0)`, the agent publishes both blocks, receives credit for two strategic blocks, and returns to `(0, 0, 0)`. Any remaining unpublished lead would carry over.

### Adopt

`Adopt` (ID `0`) abandons the shorter strategic branch and continues from the honest tip. From `(1, 2, 0)`, it credits the honest miners with two blocks and returns to `(0, 0, 0)`.

## Training reward

At the training configuration, each accepted strategic block contributes about **+0.474** and each accepted honest block contributes about **−0.526**. A step that credits no blocks has reward **0**. Rewards in Table 1 are rounded after calculation.

**Table 1. Example transitions and immediate rewards.**

| Action and outcome | Transition | Blocks accepted on this step | Reward |
| --- | --- | --- | ---: |
| `Adopt` · accept the honest branch | `(1, 2, 0) → (0, 0, 0)` | 2 honest | −1.051 |
| `Override` · exceed the honest branch | `(2, 1, 0) → (0, 0, 0)` | 2 strategic | +0.949 |
| `Match` · open a public fork | `(1, 1, 0) → (1, 1, 2)` | 0 | 0 |
| `Wait` outside a fork · strategic discovery | `(1, 0, 0) → (2, 0, 0)` | 0 | 0 |
| `Wait` outside a fork · honest discovery | `(1, 0, 0) → (1, 1, 0)` | 0 | 0 |
| `Wait` in a fork · strategic discovery | `(1, 1, 2) → (2, 1, 2)` | 0 | 0 |
| `Wait` in a fork · an honest miner extends the strategic branch | `(1, 1, 2) → (0, 1, 0)` | 1 strategic | +0.474 |
| `Wait` in a fork · an honest miner extends the honest branch | `(1, 1, 2) → (1, 2, 0)` | 0 | 0 |

When an honest miner extends the strategic branch, the strategic prefix is credited immediately. The new honest block remains pending. If the agent then chooses `Adopt` from `(0, 1, 0)`, it receives **−0.526** and the honest block is credited. This shows how an action such as `Match` can set up a future reward while yielding zero immediately.

## What the network learns

The network learns to estimate **Q(state, action)**, the discounted reward expected from taking an action and continuing afterward. In this project, DQN uses two local CPU networks:

- The **online network** receives the current state and predicts three Q scores, one per action ID. Adam updates its weights and biases.
- The **target network** receives the next state and estimates the value of its best legal action. It starts as a copy of the online network and refreshes its weights every 500 simulator decisions. Keeping this copy fixed between updates makes the learning target change less frequently for the same next state.

The simulator supplies the next state and actual reward after the action. DQN compares the online network's prediction for the executed action with **observed reward + 0.99 × the target network's best legal next-action score**. The future score is an estimate, so the resulting target is also an estimate. The discount of 0.99 is an RL setting independent of γ.

**Table 2. Illustrative learning targets using the simulator's rewards.** The next-state Q scores are examples, not measured policy values.

| Current state | Action and outcome | Next state | Observed reward | Best legal next Q | Learning target |
| --- | --- | --- | ---: | ---: | ---: |
| `(1, 0, 0)` | `Wait` · strategic discovery | `(2, 0, 0)` | 0 | 0.80 | `0 + 0.99 × 0.80 = 0.792` |
| `(1, 0, 0)` | `Wait` · honest discovery | `(1, 1, 0)` | 0 | 0.20 | `0 + 0.99 × 0.20 = 0.198` |
| `(1, 0, 0)` | `Override` · publish the block | `(0, 0, 0)` | +0.474 | 0.10 | `0.474 + 0.99 × 0.10 ≈ 0.573` |
| `(1, 1, 0)` | `Match` · open a public fork | `(1, 1, 2)` | 0 | 0.15 | `0 + 0.99 × 0.15 ≈ 0.149` |
| `(0, 1, 0)` | `Adopt` · accept the honest block | `(0, 0, 0)` | −0.526 | 0.10 | `−0.526 + 0.99 × 0.10 ≈ −0.427` |

If the online network predicted **0.30** for the first row in Table 2, that update would move its prediction toward **0.792**. The first two rows show why repeated attempts at the same action can produce different targets. The simulator samples who mines the next block.

### Why the network is called Dueling DQN

We implemented `DuelingNetwork` in [agents/dueling_dqn.py](agents/dueling_dqn.py) using PyTorch. The state becomes a 47-value one-hot vector with the default branch cap. Two shared fully connected layers of 64 neurons with ReLU process the vector. One output estimates the state value `V(s)`. A second output estimates three action advantages `A(s, a)`. The network combines them as `Q(s,a) = V(s) + A(s,a) − mean(A(s,:))`. The online network has **7,492 trainable parameters**, all weights and biases. Layer widths, learning rate, and discount are settings chosen before training.

Dueling DQN is an existing architecture. Upstream SquirRL already combined it with Double DQN. We implemented it in PyTorch and used standard DQN targets as the controlled baseline. [Upstream implementation notes](THIRD_PARTY_NOTICES.md)

### How the agent gathers experience

Early in training, the agent often samples a random legal action so it can observe outcomes beyond those preferred by its initial Q estimates. As exploration decays, it chooses its highest-scoring legal action more often. Each step adds the state, action, reward, next state and target metadata to uniform replay. The learner draws batches from replay to reuse past experiences.

## Evaluation protocol

We trained five agents for **120,000 decisions each** at α = 0.40, γ = 0.50 and branch cap 20, varying only the training seed (42–46). We froze the final checkpoints and disabled exploration. Each checkpoint and Honest Mining were evaluated on the same 12 held-out seeds (10001–10012), with 20,000 decisions per policy per seed. The accepted share for a policy is computed by summing accepted-block counts across evaluation seeds before taking the ratio.

We also evaluated the same five checkpoints at α values from 0.20 to 0.45, keeping γ = 0.50. This measures transfer of a policy trained at α = 0.40. Each reported range across training seeds describes the observed variation among these five agents.

## Results

### Repeatability at the training setting

**Table 3. Five independent training runs evaluated at α = 0.40 and γ = 0.50.** Honest Mining accepted 48,012 strategic blocks and 71,988 honest blocks, for a pooled strategic share of **40.01%**. The baseline uses the same evaluation seeds for every row.

| Training seed | DQN strategic blocks | DQN honest blocks | DQN strategic share | Gain over Honest Mining |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 49,433 | 44,468 | 52.64% | +12.63 pp |
| 43 | 53,626 | 47,578 | 52.99% | +12.98 pp |
| 44 | 50,979 | 46,112 | 52.51% | +12.50 pp |
| 45 | 53,143 | 44,508 | 54.42% | +14.41 pp |
| 46 | 52,005 | 43,587 | 54.40% | +14.39 pp |

Table 3 shows a consistent improvement in this simulator setting. All five agents beat the baseline, and their mean share was **53.39%**, a gain of **13.38 percentage points**. All five also accepted more strategic blocks than the baseline within the same decision budget. The share increased in part because fewer honest blocks were accepted.



### Transfer to different hash-power shares

**Table 4. The same five checkpoints evaluated at six α settings.** DQN mean and range summarize the five checkpoint shares, each pooled over the same 12 evaluation seeds. A win means a checkpoint exceeded the Honest Mining share at that α.

| Evaluation α | Honest Mining | Mean DQN | DQN range across training seeds | DQN wins |
| ---: | ---: | ---: | ---: | ---: |
| 0.20 | 19.99% | 15.23% | 14.77–15.52% | 0/5 |
| 0.25 | 24.99% | 21.75% | 21.26–22.14% | 0/5 |
| 0.30 | 30.03% | 29.98% | 29.47–30.40% | 3/5 |
| 0.35 | 35.01% | 40.43% | 39.60–41.12% | 5/5 |
| 0.40 | 40.01% | 53.39% | 52.51–54.42% | 5/5 |
| 0.45 | 45.04% | 67.73% | 65.26–70.49% | 5/5 |

Table 4 shows that the strategy transfers well to the three highest tested α settings by accepted share. At α = 0.20 and 0.25, every agent underperformed. At α = 0.20, DQN averaged about **16,525 strategic blocks** versus **23,986** for Honest Mining. It also reduced accepted honest blocks, but the strategic count fell proportionally more, lowering the strategic share. Lower α makes it harder for a withheld branch to grow. The evaluation does not isolate which decisions caused the loss. At α = 0.30, the mean was almost identical to the baseline and the result depended on the training seed.

At α = 0.35, DQN had a higher share in all five runs, yet accepted fewer strategic blocks on average (**40,389 versus 42,011**) under the same decision budget. The reduction in accepted honest blocks explains the gain in share at that setting. This illustrates why both measures are reported.



These findings apply to fixed γ = 0.50 in the simulator. The sweep evaluates transfer of fixed checkpoints, so it leaves open what an agent trained specifically at lower α could achieve. The results also leave open optimality, performance under fluctuating hash power, and returns per unit of mining time.


### Reproduce the follow-up experiments

From the repository root with project dependencies installed:

```sh
python -m scripts.train --seed 42 --output-dir results --checkpoint checkpoints/dueling_dqn.pt
for seed in 43 44 45 46; do
  python -m scripts.train --seed "$seed" \
    --output-dir "results/multi_seed/seed_$seed" \
    --checkpoint "checkpoints/multi_seed/seed_$seed.pt"
done
python -m scripts.compare_training_seeds
```

Once all five checkpoints exist locally, the last command regenerates the evaluation tables and figures.
