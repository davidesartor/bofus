Dear Editor,

We submit "Bayesian Optimization over Function Spaces with Adaptive-Lengthscale RBF Mixtures" for
publication in the *Journal of Computational and Graphical Statistics*.

The paper is about minimizing an expensive black-box functional J(u) over functions u, as in open-loop
and closed-loop control or shape design. Candidates are mixtures of Gaussian radial basis functions
whose centers, amplitudes and lengthscales are all searched, and the method (ALGA) is released as an
open-source Python package.

**Relation to our earlier conference paper.** The submission builds on Sartor, Huber, Kim and Wycoff,
"Bayesian Optimization on Function Spaces via Sparse RKHS Manifolds" (NeurIPS 2026, arXiv:2610.07417),
which is cited in the manuscript. That paper searched over sparse kernel expansions with one fixed
lengthscale for all atoms and compared them in the RKHS of that kernel. The lengthscale was its main
tuning parameter and had to be set for every problem. The present paper is a new method, not an
extended version of it:

1. *Function class and geometry.* Each atom has its own lengthscale in each input dimension. Such
   mixtures do not share the RKHS of any one atom, so the earlier geometry does not apply. We compare
   them in L2 on the domain, in closed form, and prove that an ambient RKHS containing all atoms
   converges to this geometry at a linear rate, together with the surrogate built on it. None of
   these results is in the conference paper.
2. *A prior over the function class.* Random candidates are drawn so that their covariance is that of
   a Gaussian process with a prior on its lengthscales, with unit variance for every number of atoms
   and every input dimension. The conference paper has no such construction.
3. *Algorithm and software.* The surrogate and the acquisition are the standard ones of BoTorch, in
   place of the custom modeling of the conference paper, so that the experiments isolate the
   representation, the geometry and the sampler. The code is a new implementation.
4. *Experiments.* The conference method appears as one ablation (all lengthscales fixed). The
   benchmark problems, the baselines and the evaluation harness are new.

[Confirm before sending: no text, figure or table is reused from the conference paper.]

The manuscript is not under consideration elsewhere. [Suggested associate editors or reviewers, if
any.] [Conflicts of interest, if any.]

Sincerely,

[Corresponding author], on behalf of all authors
