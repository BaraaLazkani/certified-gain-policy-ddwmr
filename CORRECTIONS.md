# Correction campaign (WP7)

Moved unchanged from the README. These corrected results are the ones reported in the accepted paper.

## Start here: the WP7 correction campaign (newest material)

Results live in **two** campaigns. `passport/` is the original WP0–WP5 study; **`wp7/` is a
later correction campaign that re-ran several measurements and changed two conclusions.**
Where the two disagree, **WP7 supersedes WP0–WP5.**

| What it establishes | Script | Data |
|---|---|---|
| Head × label-source ablation; trains the certified BO policy | `scripts/wp7_ablation.py` | `wp7/results/wp7_ablation*.csv`, `wp7/models/` |
| Held-out re-evaluation with the correct policy | `scripts/wp7_reeval.py` | `wp7/results/wp7_reeval.csv` |
| Loop transport delay, separated by feedback path | `scripts/wp7_delay.py` | `wp7/results/wp7_delay_*.csv` |
| Latency: every controller, one harness, one statistic | `scripts/wp7_latency.py` | `wp7/results/wp7_latency.csv` |
| Training cost at matched parallelism and native batching | `scripts/wp7_cost_native.py` | `wp7/logs/wp7_cost_native.json` |
| Velocity-bias sweep across the (C3) threshold | `scripts/wp7_bias.py` | `wp7/results/wp7_bias.csv` |

### What WP7 found

**1. The evaluated controller was mislabelled.** Every downstream campaign loaded
`passport/models/policy_bptt_seed*.pt` while the results were reported as the
Bayesian-optimization policy (`scripts/wp5_eval.py`, controller key `ours`). The BO policy
was evaluated nowhere. The distilled BO networks were also trained with `head="linear"`, so
their output is unbounded and the gain-box certification assumption does not hold for them;
a certified BO policy had to be trained from scratch (`scripts/wp7_ablation.py`).

**2. Correcting it inverted the conclusion.** On the held-out ring the differentiable-rollout
policy reaches median task error **288** against **542** for Bayesian optimization and 633
for the brute-force-label network. BO reproduces grid quality better on the training
workspace (E/E_grid 1.004 against 1.125) and transfers worse.

**3. The transport-delay finding was withdrawn.** The earlier sweep delayed every feedback
signal together, including the wheel encoders, which on a real platform are wired to the
motor-controller board. Delaying each path separately (`scripts/wp7_delay.py`), there is
**no arrival loss on either path alone at any delay up to 200 ms**, for any controller. A
failure appears only with both paths delayed 200 ms at once — a configuration hardware does
not produce.

**4. The cost comparison was measured at mismatched parallelism** — the grid on 8 cores, the
learned methods on 5. Re-measured serially with each method in its own batching form
(`scripts/wp7_cost_native.py`), BO costs **337 s against the grid's 3,718 s**: 11× cheaper
at 100× fewer rollouts per target, not more expensive as the earlier numbers suggested.

Two earlier cost scripts were discarded rather than kept: they reimplemented the grid as one
gain pair across many targets, whereas `wp0_bruteforce.run_target` batches all 2,500 gain
pairs for a single target — about twelve times fewer calls — which inflated the grid's cost
in the opposite direction. `wp7_cost_native.py` times each method in its native form.

### Code changed by WP7

| Path | Change |
|---|---|
| `src/ddwmr/sim.py` | loop transport delay on the feedback path (`Disturbances.loop_delay_s`, `loop_delay_scope`) and an option to trigger arrival from the measured rather than the true pose. **Both default to off**; `tests/test_delay.py::test_zero_delay_is_bit_identical` asserts the WP0–WP5 numbers are unchanged. |
| `scripts/make_figures.py` | figures rendered at final print width; trade-off figure rebuilt on the re-measured latencies |
