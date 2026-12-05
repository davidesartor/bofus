# Quantum targets

Two families, both in units ħ = m = 1, both deterministic and finite for any candidate.

| name (`TARGETS`) | class | d | k | periodic | optimum | reference |
|---|---|---|---|---|---|---|
| `quantum_double_well` | `quantum.DoubleWell` | 1 | 1 | no | 1.770516034806 | Legendre-Galerkin (80 modes), FD check |
| `quantum_mathieu_ring` | `quantum.MathieuRing` | 1 | 1 | yes | -2.166508254369 | Mathieu `a_0(q)`, plane-wave check |
| `quantum_triple_well` | `quantum.TripleWell` | 2 | 1 | no | -2.284416585831 | Legendre-Galerkin (40² modes), FD check |
| `quantum_oscillator3d` | `quantum.CoupledOscillator` | 3 | 1 | no | 2.25 | exact, Σω/2 |
| `qubit_transfer` | `qubit.QubitTransfer` | 1 | 2 | no | 0 | exact circular π pulse |
| `qubit_x_gate` | `qubit.QubitGate` | 1 | 2 | no | 0 | exact circular π pulse |
| `transmon_x_gate` | `qubit.TransmonGate` | 1 | 2 | no | 0 | GRAPE reaches 1 - F < 1e-13 |

Evaluation takes 1-7 ms on one CPU thread (after compilation). Construction takes < 0.2 s except
`TripleWell` (about 2 s for its 1600 x 1600 Galerkin eigenproblem).

## Ground states (`quantum.py`)

Rayleigh-Ritz: for H = -½∇² + V the Rayleigh quotient

    E[ψ] = (½∫|∇ψ|² + ∫V ψ²) / ∫ψ²

is at least the ground energy E0 for every admissible ψ, with equality at the ground state. The
objective is E[ψ] / `energy_unit` (1 for all defaults), the optimum E0 / `energy_unit`, so the
regret is E - E0 ≥ 0, the excess energy. Random prior draws give regrets of roughly 0.6-10
(double well), 0.7-5 (ring), 0.6-2 (triple well), 6-12 (3D oscillator).

**Trial functions.** The candidate u(s), s ∈ [-1, 1]^d, gives ψ(x) at x = scale · s (+ shift).
Boxes have Dirichlet walls, imposed by the window ψ = Π_j (1 - s_j²) · u(s), so every candidate is
admissible. Rings use ψ = u with the candidate periodic (the target sets `periodic`).

**Quadrature.** The gradient ∇ψ is the exact autodiff gradient of the candidate (so the kinetic
energy has no differencing error), integrated with tensor Gauss-Legendre rules on boxes (256 nodes
in 1D, 100² in 2D, 40³ in 3D) and the trapezoidal rule on rings (256 nodes, spectrally accurate for
smooth periodic integrands). All three integrals use the same nodes.

**ψ ≈ 0.** The quotient is evaluated as (T + P + ε E_fb) / (N + ε) with ε = 1e-12 (integrals are box
means) and E_fb = E0 + 10 · energy_unit. It is smooth, returns E_fb at ψ = 0, and remains a
variational upper bound: (T + P + ε E_fb) - E0 (N + ε) = (T + P - E0 N) + ε (E_fb - E0) ≥ 0. Its
bias for normalized ψ is ~1e-11.

### Variants

- **Double well** (d = 1): V = a(x² - b²)², a = 1, b = 1.4, box [-3.5, 3.5]. Barrier
  a b⁴ = 3.84. The two lowest levels form a tunnelling doublet E0 = 1.770516, E1 = 1.878687
  (splitting 0.108), so a state localized in one well has regret ≈ 0.054; the next level is
  4.29. Both levels lie below the barrier.
- **Mathieu ring** (d = 1, periodic): circumference L = 2π, x = L s / 2, V = V0 cos(2πx/L),
  V0 = 3. The well (x = ±L/2) sits on the seam s = ±1, so good candidates must wrap. With
  z = πx/L the equation becomes Mathieu's y'' + (a - 2q cos 2z) y = 0 with q = V0 (L/π)²,
  a = 2E(L/π)²; the ground state is ce_0, so E0 = a_0(q) (π/L)² / 2 = -2.16650825437
  (`scipy.special.mathieu_a(0, 12)` / 8). An even plane-wave (cos πns, n < 64) diagonalization
  agrees to 1e-15.
- **Triple well** (d = 2, non-separable): three Gaussian wells, V = -Σ_j D_j exp(-|x - c_j|² /
  2σ_j²) + 0.1|x|², centres on a circle of radius 1.3 at 90°, 210°, 330°, D = (6, 5, 4.5),
  σ = (0.55, 0.5, 0.6), box [-3, 3]². Each well alone holds a local ground state (energies
  -2.205, -1.370, -1.478 for the wells in isolation), so the functional has several local minima.
  E0 = -2.284416586, E1 = -1.580360.
- **Coupled oscillator** (d = 3): V = ½ xᵀ K x, K = R diag(ω²) Rᵀ, ω = (1, 1.5, 2), R the z-y-z
  rotation with angles (0.3, 0.7, 1.1). Separable only in rotated coordinates, so an
  axis-aligned RBF atom cannot represent the ground state ψ0 ∝ exp(-½ xᵀ R diag(ω) Rᵀ x). E0 =
  Σω/2 = 2.25 exactly in free space; the box [-4.5, 4.5]³ raises it by O(e^{-ω_min L²}) ~ 1e-9, so
  values stay ≥ the optimum.

### Reference values

`legendre_galerkin` solves the Ritz problem in the tensor Shen basis φ_n = P_n - P_{n+2}
(Legendre polynomials, vanishing at ±1, so exactly the windowed function space), orthonormalized
per dimension, with Gauss-Legendre quadrature of the potential (200 nodes in 1D, 100² in 2D) and a
dense `scipy.linalg.eigh`. It is computed in `__init__`. Ritz values are upper bounds converging
spectrally: 1D with 40 vs 80 modes agrees to 1e-9, 2D with 40² vs 50² modes to 1e-9. Independent
check (`finite_difference_energies`, also in the tests): second-order finite differences on the
Dirichlet grid with `scipy.sparse.linalg.eigsh` (shift-invert), Richardson-extrapolated from
n = 511, 1023 (1D) and 127², 255² (2D) interior points, agree with the Galerkin values to 1e-9
(1D) and 3e-7 (2D), approaching from below as FD eigenvalues do. The Galerkin eigenvectors are
exposed as `target.ground_state(s)` (ψ, window included); `target(ψ / window)` returns the optimum
to 1e-10.

## Optimal control (`qubit.py`)

Candidate f: [-1, 1] → R² gives the pulses u_x, u_y = Ω_max tanh(f(s)) at t = T(s + 1)/2, T = 1.
The Schrödinger equation i U' = H(t) U is integrated with the exponential midpoint rule: 512
piecewise-constant steps, controls sampled at step midpoints (second order), step propagators
multiplied with an associative scan.

- **Qubit** (`QubitTransfer`, `QubitGate`): H = Δ/2 σz + u_x/2 σx + u_y/2 σy, Δ = 4π (two Larmor
  turns per T), Ω_max = 2π. Step propagators in closed form, exp(-iθ n·σ/2) = cos(θ/2) - i
  sin(θ/2) n·σ. Objectives: 1 - |⟨1|U(T)|0⟩|² (transfer) and 1 - F_avg for U_target = X, with
  F_avg = (|Tr(V†M)|² + Tr(M†M)) / (n(n+1)), n = 2 (Pedersen, Møller & Mølmer 2007).
  Known solution: the circularly polarized drive u = (π/T)(cos Δt, sin Δt). In the frame rotating
  about z at Δ it is a constant π/T σx/2 drive, so U(T) = R_z(ΔT) R_x(π). That is a perfect
  transfer for any Δ and an exact X gate (up to global phase) when ΔT ∈ 2πℤ, as here. It uses half
  of Ω_max, so T has a factor ≥ 2 of slack over this pulse. The discretized value is 1.7e-9 /
  1.1e-9 (midpoint error). Optimum 0.
- **Transmon** (`TransmonGate`): three levels, H = Σ_j (Δ j + α j(j-1)/2)|j⟩⟨j| + u_x/2 (a + a†) +
  u_y/2 i(a† - a), resonant (Δ = 0), α = -6π (|α|T/2π = 3, e.g. a 15 ns gate at -200 MHz),
  Ω_max = 4π. On {|0⟩, |1⟩} it is the qubit Hamiltonian. Step propagators by batched 3 x 3
  `eigh`. Objective 1 - F_avg for X on the computational block; the formula counts leakage to |2⟩
  as lost fidelity. The |1⟩-|2⟩ transition (√2 stronger, detuned by α) causes leakage and an AC
  Stark phase error:
  - Gaussian π pulse (σ = 0.2 T, shifted to vanish at the ends, area π): 1 - F = 1.49e-2;
  - DRAG, u_x + i u_y = Ω + iβ Ω'/α with β = -1/2 (the first-order Motzoi et al. 2009 value,
    confirmed by a scan of β and of a Stark phase ramp): 1 - F = 1.69e-4. `qubit.drag_pulse`.
  - GRAPE (`qubit.grape`): L-BFGS-B (scipy) on piecewise-constant pre-tanh controls, 32 or 64
    segments per channel, JAX gradients through the target's own propagator, log-infidelity
    loss. Started from DRAG it reaches 1 - F = 0 (to double precision) within 200-500 iterations
    (5-20 s). Started from a near-zero pulse it reaches 2.7e-14 / 2.3e-13. Peak amplitudes stay at
    53-84% of Ω_max. The infimum over the (dense) candidate class is therefore 0, the optimum.
    Random prior draws: 1 - F between 0.09 and 0.81, median 0.66.

## References

- Rayleigh-Ritz and Galerkin spectral methods: J. Shen, "Efficient spectral-Galerkin method I.
  Direct solvers for second- and fourth-order equations using Legendre polynomials", SIAM J. Sci.
  Comput. 15 (1994); L. N. Trefethen, *Spectral Methods in MATLAB*, SIAM (2000).
- Mathieu functions: NIST DLMF ch. 28; `scipy.special.mathieu_a`.
- Average gate fidelity with leakage: L. H. Pedersen, N. M. Møller, K. Mølmer, Phys. Lett. A 367,
  47 (2007).
- GRAPE: N. Khaneja et al., J. Magn. Reson. 172, 296 (2005).
- DRAG: F. Motzoi, J. M. Gambetta, P. Rebentrost, F. K. Wilhelm, Phys. Rev. Lett. 103, 110501
  (2009).
- Quantum speed limit for qubit control: G. C. Hegerfeldt, Phys. Rev. Lett. 111, 260501 (2013).
