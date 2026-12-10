"""Best value reached and atoms per candidate, with and without BONSAI pruning."""

import glob
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "papers/tbd/results/prune_compare"
initial = 4

rows = {}
for path in sorted(glob.glob(f"{root}/*/*/*/matern52/seed_*_m_8.npz")):
    target, method = path.split(os.sep)[-4], path.split(os.sep)[-3]
    run = np.load(path)
    y, a = run["y"], run["a"]
    atoms_used = (np.abs(a[initial:]) > 0).any(axis=1).sum(-1)
    rows.setdefault((target, method), []).append(
        (len(y), np.minimum.accumulate(y)[-1], atoms_used.mean())
    )

print(
    f"{'target':20s} {'method':34s} runs  evals  best y (mean ± se)   atoms/candidate"
)
for (target, method), runs in sorted(rows.items()):
    n, best, atoms = map(np.array, zip(*runs))
    se = best.std(ddof=1) / np.sqrt(len(best)) if len(best) > 1 else np.nan
    print(
        f"{target:20s} {method:34s} {len(runs):4d} {n.min():3d}-{n.max():<3d}"
        f" {best.mean():9.4g} ± {se:<8.2g} {atoms.mean():8.1f}"
    )
