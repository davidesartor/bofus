# Competitors and related work (literature search, Dec 2026)

Problem: minimize a black-box functional f(u) over input functions u, observing only
scalar f(u). "Baseline" = solves this same problem with the same information.
Venues and details below come from abstracts and search snippets; verify against the
papers before citing. Not yet read in full.

## A. Same problem, same information: baselines
| Method | Idea | Status |
|---|---|---|
| Our NeurIPS 2026 paper, arXiv 2610.07417 | sparse RKHS manifold, one fixed lengthscale | port (main competitor) |
| Vien, Zimmermann & Toussaint (AAAI 2018), "Bayesian Functional Optimization" | GP over functionals, functional gradient of EI/UCB in RKHS, KMP sparsification | port |
| Shilton et al. 2020, arXiv 2009.03543 | sequence of random affine subspaces | port |
| Vellanki et al. 2019 | Bernstein polynomial candidates | 1-D only: port or drop |
| Kundu & Wycoff, "Active Subspaces in Infinite Dimension", AISTATS 2026 (PMLR 300), arXiv 2510.11871 | Rand: span of random functions; ASM: leading eigenfunctions of an active-subspace operator, then standard BO on the cube | Rand: port. ASM: our NeurIPS paper says it needs functional gradients, so not black box; check whether a GP-gradient version is usable |
| Huang, Xu, Jiang & Zhang, "Function-on-Function BO", AAAI 2026, arXiv 2511.12783 (withdrawn Dec 2025) | function-on-function GP, operator-valued kernel, UCB, functional gradient ascent via Frechet derivatives | built for function OUTPUTS but takes function inputs; include if code is available, else related work |

## B. Fixed finite parameterization + standard BO (off-the-shelf BoTorch)
- Dimension-scaled vanilla BO (Hvarfner et al. 2024): BoTorch SingleTaskGP defaults
- Not run: SAASBO (Eriksson & Jankowiak 2021), TuRBO (Eriksson et al. 2019); cite only
  (TuRBO also motivates the functional_turbo branch)
- Basis: grid RBF atoms (same atoms as our fixed-basis cell), optionally B-splines

## C. Non-model-based black-box references
- CMA-ES (Hansen); Augmented Random Search / Gaussian-smoothing zeroth order
  (Mania et al. 2018; Nesterov & Spokoiny 2017); random search from our prior
- Policy-search comparisons use the same set: GIBO (local BO vs ARS, CMA-ES), CRBO
  (DMP basis, vs CMA-ES and TuRBO)

## D. Related work, NOT baselines (different information or problem)
- Grey-box / composite: observe the output FUNCTION of an operator and optimize a known
  functional of it. Thompson sampling via neural operators (Oliveira et al., NeurIPS 2025,
  arXiv 2506.21894); NEON (arXiv 2404.03099). Not applicable: we only see scalars.
- Function-valued outputs: Min-Max Functional BO (JMLR 2025, arXiv 2512.07868).
- Latent-space BO with generative models (Tripp et al. 2020 weighted retraining; LOL-BO,
  Maus et al.): needs a corpus of functions to train the encoder; could be trained on prior
  draws, but changes the problem. Mention, do not run.

## E. Positioning of our kernel
- Set kernels for BO (Kim et al. 2019, arXiv 1905.09780; Buathong, Ginsbourger &
  Krityakierne, arXiv 1910.04086): double-sum kernels over sets = mean embeddings. Our
  mixture inner product is a weighted double-sum kernel over atoms (a signed-measure mean
  embedding with per-atom bandwidths). Cite, and say what is new: per-atom lengthscales,
  ambient RKHS, bounded/periodic domains.
- MMD kernels on distributions in BO: AIRBO (NeurIPS 2023, arXiv 2310.20145) uses
  exp(-alpha MMD^2), the same form as our profile(rho * d^2) with L2/RKHS distance.
- Functional-input GPs in statistics (JCGS readers know these): Morris 2012;
  "Functional-Input Gaussian Processes" (arXiv 2201.01682); Betancourt et al. 2020
  (coastal flooding); dynamic relevance determination (arXiv 2209.00044);
  function-on-function GP for robust parameter design (INFORMS J. Computing 2024).
  These model f(u) but do not optimize over u.

## Search gaps
- No paper found doing zeroth-order / ES methods natively in Hilbert space (beyond
  random subspaces).
- No functional trust-region BO found: supports the functional_turbo contribution.
