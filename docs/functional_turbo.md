# Functional TuRBO: trust regions in function space

Branch for a separate, small contribution: TuRBO (Eriksson et al. 2019) for functional
Bayesian optimization, with the trust region defined in the surrogate's own geometry.

## Problem
TuRBO's trust region is a box around the incumbent in input space, with side lengths shaped
by the GP's ARD lengthscales. This does not transfer to function inputs:
- with free atoms (x, l, a), a box in parameter space is not a neighbourhood of functions:
  permuting atoms gives a different parameter vector for the same function, and equal
  parameter steps give very different function displacements;
- the function-space kernel has one scale rho per output, not per-dimension lengthscales.

## Proposal
Trust region = ball in the kernel metric around the incumbent u*:
    TR(r) = { u : d(u, u*) <= r },  d = ambient-RKHS or L2 distance (rkhs.distance).
- r is measured in units of the GP's distance scale (1 / sqrt(rho)), the analogue of
  TuRBO's L * lambda_i / geomean(lambda).
- Success / failure counters, expansion, shrinkage and restarts as in TuRBO.
- d is closed form and differentiable in (log l, x, a), so the ball is a smooth constraint
  for the acquisition optimizer: penalty or log-barrier inside L-BFGS-B, with probes
  drawn inside the ball (perturbations of u* rejected or rescaled onto it).
- Same geometry in every cell of the paper's 2 x 2: on a fixed basis with the Gram metric
  the ball is an ellipsoid in coefficients; with the ARD kernel it reduces to TuRBO's box
  (up to box vs ellipsoid).

## Open questions
- Ball constraint: penalty vs barrier vs reparameterization; effect on L-BFGS-B.
- Local GP (data inside the TR only, as TuRBO) vs global GP.
- Restart policy with the function-space prior.
- Thompson sampling (TuRBO default) vs LogEI (paper loop) inside the TR.
- Theory: does the ball have a clean interpretation (e.g. RKHS-norm-bounded steps)?

## Literature check
No functional trust-region BO found in the Dec 2026 search (latex/jcgs2027/RELATED_WORK.md
on branch jcgs2027). Related local methods: LOL-BO (trust regions in VAE latent spaces),
GIBO (local BO with gradient information).
