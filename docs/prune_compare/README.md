# BONSAI atom pruning: short comparison

`--prune_rho 0.2` vs no pruning, matern52, m = 8, 4 initial, budget 64, 4 seeds
(array job 2921042, 2026-12-09). From the worktree root:
`sbatch docs/prune_compare/compare.sbatch`, then `.venv/bin/python -I docs/prune_compare/summary.py`.

| target | best, no pruning | best, ρ = 0.2 | atoms / candidate |
|---|---|---|---|
| Pendulum-v1 | 4.31 ± 0.40 | 4.17 ± 0.55 | 122 → 32 |
| Swimmer-v5 | −0.105 ± 0.022 | −0.108 ± 0.021 | 126 → 20 |
| ackley_ridge | 10.3 ± 0.7 | 11.2 ± 1.3 | 122 → 68 |
| hartmann_ridge | 2.356 ± 0.031 | 2.405 ± 0.002 | 122 → 13 |
| michalewicz_ridge | 2.39 ± 0.14 | 2.68 ± 0.32 | 122 → 33 |

Mean ± se over seeds, lower is better. Pruning makes candidates 2–10× sparser at similar
best values, within seed noise; pruned Hartmann runs all stall near 2.40 (too local at
ρ = 0.2). Wall time +10–20%: the pool itself does not shrink.
