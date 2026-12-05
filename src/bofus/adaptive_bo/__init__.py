"""TENTATIVE: the adaptive BO modelling moved here from jcgs2027, to be integrated with the atom pool.

Copied verbatim from branch jcgs2027 (src/bofus/*.py and tests/bofus/test_{gp,acquisition,optimize}.py)
when jcgs2027 switched bofus to the BoTorch-replica loop. Not yet wired to this branch's pool model;
imports inside still refer to the sibling modules of this subpackage.

What lives here and is no longer on jcgs2027:
- gp.py: REML trend, covariance scale nu integrated out (Student-t predictive), MAP fit of the
  per-output input weights rho and the nugget with log-normal priors, multi-restart L-BFGS-B;
- acquisition.py: stable Student-t log EI, Monte Carlo batch qLogEI with stratified draws,
  probe screening (prior draws + perturbations of the incumbents), Boltzmann-selected starts;
- optimize.py: minimize with the doubling-m stage schedule, power-of-two observation buffers,
  resume and callback;
- kernels.py, rkhs.py, utils.py: the versions these modules were written against.
"""
