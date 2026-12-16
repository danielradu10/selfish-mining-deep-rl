# Does Double DQN improve a dueling agent?

At the training hash power, Double DQN averaged **0.28 percentage points below standard targets**. It improved two of five matched runs, including the best single checkpoint, but had greater between-run variability. Both methods beat Honest Mining in every run at α = 0.40.

## What changed

For legal next actions L, let θ denote online parameters, θ⁻ the frozen copy and d = 0.99. Both networks use Q = V + A − mean(A) across the three actions. The question is whether changing the bootstrap alone improves learning speed, final accepted share, stability or transfer.

```text
standard    y = r + d max[a ∈ L] Q(s′, a | θ⁻)
double      a* = argmax[a ∈ L] Q(s′, a | θ)
            y = r + d Q(s′, a* | θ⁻)
terminal    y = r
```

In agents/dueling_dqn.py, next_state_values masks illegal selection scores with negative infinity. Double gathers the target value at the online winner. The entire bootstrap runs without gradients. The learner zeros that term only for true termination. At the artificial horizon replay retains the final observation and its mask before reset. Standard retains the original masked maximum. The simulator and replay code are unchanged.

A maximum can pick an action partly because its estimate is too high. A second estimate may share less of this error, although hard copies keep the two networks correlated. This study measures behavior. Establishing reduced overestimation would require a separate value reference, for example independently estimated discounted returns for a specified continuation policy on matched state-action pairs. SquirRL already combined dueling and Double DQN. The contribution here is a modern implementation and a controlled comparison.

## Design and provenance

The original standard checkpoints, settings and raw logs were reused. Their environment and agent metadata matched the saved settings, and recomputing pooled shares and sample SDs reproduced the historical alpha summary. Seed 42 uses the original demo files and seeds 43–46 use multi_seed. Legacy weights lack embedded training seeds, so pairing relies on the archived paths and settings. The new Double runs followed a 320-decision smoke run. Each new checkpoint embeds training settings. See [commands](README.md#reproduce-the-comparison) and the generated settings in `results/double_dqn/seed_42/settings.json`.

- Python 3.12.4, PyTorch 2.15.0, NumPy 2.5.4, Gymnasium 0.29.1 and Matplotlib 3.11.2 for this run. Deterministic PyTorch CPU execution with one thread per run.
- Seeds 42–46, each 120 × 1,000 decisions, fixed α = 0.40, tie-following γ = 0.50, cap 20. Automatic reward reference ρ ≈ 0.52558 gives shaped reward (1−ρ) times strategic acceptances minus ρ times honest acceptances.
- 47 one-hot inputs, two shared 64-unit ReLU layers, scalar value and three advantages. Adam learning rate 0.001, smooth L1 loss, gradient norm limit 10. Uniform capacity 50,000, batch 64 every four decisions starting at 1,000. Masked ε-greedy exploration decays linearly from 1 to 0.05 over 45,000 decisions after warmup. Hard copies every 500 decisions. No mode-specific tuning.
- Final weights selected by budget. For each fixed α and checkpoint, greedy evaluation used seeds 10001–10012 for 20,000 decisions each. Pool strategic S and honest H accepted blocks over those seeds, then compute S/(S+H). Average the five resulting ratios equally. SD is sample SD across training seeds. Honest Mining has one common pooled result per α, with no training-seed SD. All differences use unrounded ratios.

## Final results at α = 0.40

| Seed | Standard % | Double % | Double − standard (pp) | Double − Honest (pp) |
|---|---:|---:|---:|---:|
|42|52.64|52.16|−0.48|12.15|
|43|52.99|53.49|+0.50|13.48|
|44|52.51|54.98|+2.47|14.97|
|45|54.42|52.40|−2.03|12.39|
|46|54.40|52.55|−1.85|12.54|
|Mean|53.39|53.12|−0.28|13.11|

Standard exceeded Honest Mining (40.01%) by 13.38 pp. The paired changes span −2.03 to +2.47 pp. With five runs, the small negative mean gives weak evidence about the direction of a population effect.

| Policy | S | H | Accepted | Discoveries |
|---|---:|---:|---:|---:|
|Honest Mining|48012|71988|120000|120000|
|Standard 42|49433|44468|93901|152544|
|Double 42|52938|48550|101488|163480|
|Standard 43|53626|47578|101204|163163|
|Double 43|53839|46808|100647|162295|
|Standard 44|50979|46112|97091|153645|
|Double 44|50806|41605|92411|148816|
|Standard 45|53143|44508|97651|159032|
|Double 45|52124|47358|99482|159041|
|Standard 46|52005|43587|95592|156944|
|Double 46|50817|45879|96696|155366|


## Learning efficiency

Every 20,000 decisions we pooled greedy validation counts over seeds 901–903 (4,000 decisions each) separately for each run. Our descriptive efficiency metric is the equally weighted mean validation share over the six observed budgets. It rewards earlier performance without extrapolating to step zero. Standard scored **45.50%** and Double **44.18%**. Both first cleared 50% on average at 60,000. The interval limits timing precision, and three validation seeds provide a noisier estimate than final evaluation.

| Decisions | 20k | 40k | 60k | 80k | 100k | 120k |
|---|---:|---:|---:|---:|---:|---:|
| Standard % |25.00|27.97|54.90|54.66|55.19|55.28|
| Double % |24.73|23.50|54.08|54.47|54.16|54.14|

The largest mean validation gap occurred at 40k, when standard had a large 8.46 pp SD. Mean exploratory episode return improved from −87.65 to −9.09 for standard and −87.56 to −10.24 for Double comparing the first and last 20 episodes. Double averaged lower late loss (0.186 versus 0.210) despite slightly lower greedy share. Loss measures fit to changing targets. It cannot establish faster policy learning.


## Transfer without retraining

Each RL cell gives mean % ± sample SD in pp, [minimum, maximum] in %, and number beating Honest Mining out of five. Δ is Double minus standard in pp.

| α | Honest % | Standard | Double | Δ |
|---|---:|---|---|---:|
|0.20|19.99|15.23 ± 0.31 [14.77, 15.52] · 0|15.21 ± 0.44 [14.66, 15.88] · 0|−0.02|
|0.25|24.99|21.75 ± 0.36 [21.26, 22.14] · 0|21.73 ± 0.64 [20.98, 22.74] · 0|−0.02|
|0.30|30.03|29.98 ± 0.46 [29.47, 30.40] · 3|30.11 ± 0.85 [29.20, 31.49] · 2|+0.12|
|0.35|35.01|40.43 ± 0.59 [39.60, 41.12] · 5|40.48 ± 1.03 [39.44, 42.17] · 5|+0.05|
|0.40|40.01|53.39 ± 0.95 [52.51, 54.42] · 5|53.12 ± 1.16 [52.16, 54.98] · 5|−0.28|
|0.45|45.04|67.73 ± 2.05 [65.26, 70.49] · 5|66.73 ± 1.20 [65.89, 68.56] · 5|−0.99|

Accepted counts below are S / H, summed across five checkpoints for each RL variant. The identical Honest Mining reference is counted once. Ratios of these totals would weight checkpoints by accepted volume.

| α | Honest Mining | Standard | Double |
|---|---:|---:|---:|
|0.20|23986 / 96014|82625 / 459976|82484 / 460049|
|0.25|29986 / 90014|114966 / 413601|114870 / 413795|
|0.30|36030 / 83970|154164 / 360035|154895 / 359794|
|0.35|42011 / 77989|201946 / 297536|203033 / 298733|
|0.40|48012 / 71988|259186 / 226253|260524 / 230200|
|0.45|54048 / 65952|321388 / 153273|323044 / 161262|


Double's mean was slightly higher at 0.30 and 0.35. Only at 0.45 did it reduce seed variability, alongside a lower mean. Both policies lost to honest publication at 0.20 and 0.25. These runs give no consistent advantage in transfer, final share, stability or sample efficiency.

The abstract offline simulator measures accepted share. Economic profit depends on costs and timing, and decisions do not measure elapsed mining time. Each evaluation holds α fixed, leaving dynamic robustness untested. The same checkpoints recur across α, so these rows do not add independent training runs. No optimal-policy benchmark was used. A future PER study can keep Double targets fixed while varying replay.
