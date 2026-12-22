# Certified Gain-Policy Learning for Waypoint-Halt DDWMR Control

Simulation code, experiment configurations, per-run results, and figure-regeneration
scripts for:

> B. Lazkani, "Certified Gain-Policy Learning with Switching-Stability Guarantees for
> Waypoint-Halt Control of Differential-Drive Mobile Robots," *International Journal of
> Control, Automation, and Systems* (IJCAS), accepted for publication, 23 October 2026.

Everything is pure Python: NumPy/SciPy plant, PyTorch differentiable rollout, contextual
Bayesian optimization, CasADi/IPOPT NMPC, Stable-Baselines3 SAC.

The plant model, task metric, and verification scenarios reimplement — from the published
specification alone — the system studied in:
A. Deeb, B. Alsaleh, and I. Hatem, "AI-Driven Control Strategy for DDWMR: Neural
Network-Based Parameter Optimization and Real-Time Stabilization for Multi-Waypoint
Navigation," *IJCAS*, in press. Equation and table numbers in code comments refer to it.

---

## Main results

All results are from simulation, as reported in the accepted paper.

| Finding | Result |
|---|---|
| Held-out median task error (lower is better) | **288** differentiable rollout, 445 fixed gains (0.8, 1.7), 542 Bayesian optimization, 633 brute-force network |
| Held-out median cross-track error | 0.147 m differentiable rollout, 0.112 m fixed gains (0.8, 1.7), 0.112 m Bayesian optimization, 0.085 m brute-force network |
| Search cost against the exhaustive grid | Bayesian optimization uses 100x fewer rollouts per target |
| Theoretical arrival bound | met by all 12,509 monitored halt-rule segments |
| Control computation | 10.5 microseconds per tick (median) |

In distribution the learned policy ranks third, and nonlinear MPC remains more accurate at a much
higher computation cost. The paper gives the assumptions and limitations.

## Which results to use

`passport/` holds the original WP0-WP5 study and `wp7/` a later correction campaign.
**Where the two disagree, WP7 supersedes WP0-WP5.** See [CORRECTIONS.md](CORRECTIONS.md) for what
changed and why.

---

## Original campaign (WP0–WP5)

| Result | Script | Data |
|---|---|---|
| Reproduction gate against the anchor system | `scripts/wp0_verify.py` | `passport/results/wp0_verification.csv` |
| Exhaustive gain grid (the yardstick) | `scripts/wp0_bruteforce.py` | `passport/results/wp0_bruteforce.npz` |
| Sample efficiency: grid vs BO vs differentiable rollout | `scripts/wp1_train.py` | `passport/results/wp1_*.csv`, `passport/logs/wp1_budgets.json` |
| Switching stability, dwell bound, 12,509 segments | `scripts/wp2_switching.py` | `passport/results/wp2_*.csv` |
| Robustness, 39,000 perturbed runs | `scripts/wp3_robustness.py` | `passport/results/wp3_robustness.csv` |
| Tuned PID and SAC baselines | `scripts/wp4_pid_tune.py`, `scripts/wp4_rl_train.py` | `passport/results/wp4_*.csv` |
| Held-out evaluation and paths | `scripts/wp5_eval.py` | `passport/results/wp5_*.csv` |
| All figures | `scripts/make_figures.py` | `passport/figures/` |

## Layout

```
src/ddwmr/    plant model (6th-order voltage-level DDWMR), NPC + LQR controllers,
              task metric, trainers (BO, differentiable rollout), baselines
scripts/      one entry point per work package
tests/        plant, metric and loop-delay unit tests
passport/     WP0-WP5 record
  environment/    lockfile, Python version, CPU model
  configs/        one YAML (with seed) per experiment
  results/*.csv   per-run rows behind every table and figure
  figures/        figures (PDF + PNG), regenerable from results/
  models/         trained policies and baselines
  logs/           training curves, solver stats, documented deviations
wp7/          correction campaign: results/, models/ (40 ablation checkpoints
              plus BO labels), logs/ (machine and parallelism for every timing run)
```

Every result row carries its configuration and seed; no result exists without them.
Failures and divergences appear as rows, never dropped. WP0-WP5 keep one YAML per
experiment in `passport/configs/`; WP7 records the same information — seed, checkpoints
loaded, sweep grid, machine, core count and load average — in a `*_meta.json` beside
each result in `wp7/logs/`.

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r passport/environment/requirements_lock.txt
.venv/bin/python tests/test_sim.py     # plant, metric, RK4-vs-RK45 cross-check
.venv/bin/python tests/test_diffsim.py # differentiable rollout and gradients
.venv/bin/python tests/test_delay.py   # loop-delay path; zero delay is bit-identical

# original campaign
.venv/bin/python scripts/wp0_verify.py       # reproduction gate; run this first

# correction campaign
.venv/bin/python scripts/wp7_ablation.py     # BO labels + 2x2 ablation
.venv/bin/python scripts/wp7_reeval.py       # held-out re-evaluation (needs the above)
.venv/bin/python scripts/wp7_delay.py        # delay by feedback path
.venv/bin/python scripts/wp7_bias.py         # velocity-bias sweep
.venv/bin/python scripts/wp7_latency.py      # run ALONE - see below
.venv/bin/python scripts/wp7_cost_native.py  # run ALONE - see below
.venv/bin/python scripts/make_figures.py     # regenerate every figure
```

**Timing experiments must run with nothing else active.** An earlier latency run was taken
while a training job saturated five cores and reported a maximum of 15,030 µs for an
operation whose median is 3.6 µs. `wp7/logs/` records the machine, core count and load
average for every timing measurement; treat any timing result without them as unusable.

## License

MIT — see [LICENSE](LICENSE).
