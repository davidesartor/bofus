# Physics targets: one-page overview (for pruning)

Every target takes one candidate function u: [-1,1]^d → R^k (unconstrained values, roughly in
[-3, 3]), turns it into a physically valid design with a fixed transform, and returns a number
to **minimize**. "Random regret" is value − optimum (or − reference) for draws from our function
prior, i.e. how far a random guess typically is. Details, derivations and references are in
`README.md` (brachistochrone, Newton), `README_classical.md` (lens, drum, catenary, soap film),
`README_quantum.md`, `README_fields.md` (grating, Poisson, topology) and `README_mechanics.md`
(column, Goddard, orbit).

| Target | Physical problem | d | k | Domain | u → design | Optimum (source) | Random regret | Cost/eval |
|---|---|---|---|---|---|---|---|---|
| `brachistochrone` | fastest frictionless slide between two points | 1 | 1 | bounded | curve y(s) = s·exp((1−s)u), endpoints fixed, always below start | cycloid, closed form (10 = T/T*·10) | ~1–13 | 1 ms |
| `newton_radial` | least-drag body of revolution (Newton) | 1 | 1 | bounded | monotone profile, slope = normalized softplus(u) | 3.7482, Newton's body (parametric solution) | 0.4–4 | 1 ms |
| `newton_2d` | least-drag body, non-radial | 2 | 1 | disk in square | concave envelope of clip(u) | none; reference 3.6215 (arXiv:2511.09177) | 3.5–6 | 0.2 s |
| `quantum_double_well` | ground-state energy, double well in a box | 1 | 1 | bounded (walls) | ψ = (1−s²)·u, Rayleigh quotient | 1.7705 (spectral solve) | ~1 | ms |
| `quantum_mathieu_ring` | ground state on a ring, cosine potential | 1 | 1 | **periodic** | ψ = u | −2.1665 (Mathieu characteristic value) | ~1 | ms |
| `quantum_triple_well` | ground state, three unequal wells | 2 | 1 | bounded | ψ = wall factor · u | −2.2844 (spectral solve) | ~0.6 | ms |
| `quantum_oscillator3d` | coupled 3D harmonic oscillator | 3 | 1 | bounded | ψ = wall factor · u | 2.25 exact | 6–12 | ms |
| `qubit_transfer` | drive a qubit from \|0⟩ to \|1⟩ | 1 | 2 | bounded (time) | pulses Ω_max·tanh(u_x), Ω_max·tanh(u_y) | 0 (exact π-pulse) | ~0.1–1 | ms |
| `qubit_x_gate` | same, as an X gate | 1 | 2 | bounded | same | 0 (exact) | ~0.1–1 | ms |
| `transmon_x_gate` | X gate on a 3-level transmon (leakage) | 1 | 2 | bounded | same | 0 (reached by GRAPE; DRAG gives 1.7e-4) | ~0.3–1 | ms |
| `lens_luneburg` | graded-index lens focusing parallel rays | 1 | 1 | bounded (r²) | n = 1 + 2σ(u)(1−r²), n = 1 at rim | 0 (Luneburg n = √(2−r²)) | ~0.5–4 | 60 ms |
| `lens_fisheye` | graded-index lens imaging rim point to rim point | 1 | 1 | bounded | same | 0 (Maxwell fish-eye) | ~0.6–20 | 70 ms |
| `drum_lambda1` | lowest tone of a drum of fixed area (Faber–Krahn) | 1 | 1 | **periodic** (angle) | boundary radius exp(u/2), area normalized | j01² = 5.7832 (disk) | ~0.3+ | 0.15 s |
| `drum_lambda2` | second tone (Krahn–Szegő) | 1 | 1 | **periodic** | same | none (true optimum two disks, not star-shaped) | — | 0.13 s |
| `chain_catenary` | hanging chain of fixed length | 1 | 1 | bounded | y = c·(u − chord), c set by length | −1.8161 (catenary) | ~0.7+ | 30 ms |
| `soapfilm_catenoid` | soap film between two rings, close | 1 | 1 | bounded | radius R·max(0, 1 + v/2), endpoints fixed | 1.5546 (catenoid) | 0.5–19 | 15 ms |
| `soapfilm_goldschmidt` | same, rings further apart (deceptive) | 1 | 1 | bounded | same | 2.0 (two disks; catenoid 2.228 is only local) | 0.5–19 | 15 ms |
| `grating_triplicator` | phase grating splitting a beam into 3 equal orders | 1 | 1 | **periodic** | phase = u | 0.0774 (Gori, 92.56% efficiency) | 0.7–2.3 | 13 ms |
| `grating_spots3x3` | phase mask making a 3×3 spot array | 2 | 1 | **periodic** (torus) | phase = u | none; reference 0.1215 (88.56%, own optimization) | 1.6–6.7 | 25 ms |
| `poisson_control` | distributed control of the Poisson equation (Kundu & Wycoff test) | 2 | 1 | bounded | source m = 60u | 0.02722 exact (one linear solve) | 2–60 | 12 ms |
| `topology_mbb` | stiffest beam with half the material (MBB, top88) | 2 | 1 | bounded | density σ(4u + s), volume exactly 0.5 | none; reference 0 = log(C/218.11) from top88 | 1.8–14 | 30 ms |
| `column_pinned` | strongest column, pinned ends | 1 | 1 | bounded | area softplus(u), volume normalized | −4/3 exact (Keller 1960) | 0.4–1.1 | 20–40 ms |
| `column_clamped` | strongest column, clamped ends | 1 | 1 | bounded | same | none; reference −1.3262 (Cox–Overton, bimodal) | 0.4–0.9 | 20–40 ms |
| `goddard` | max altitude of a rocket (COPS) | 1 | 1 | bounded (time) | thrust 3.5·σ(u) | none; reference −12.837 (h = 1.01284, COPS) | 0.8–5.6 | ms |
| `orbit_transfer` | max-radius orbit transfer (Bryson–Ho) | 1 | 2 | bounded (time) | thrust direction (a, b)/‖·‖ | none; reference −1.5253 (Bryson & Ho) | 1.2–3.4 | ms |

## Questions for a physicist

- Are any of these too easy or too textbook to be interesting (drum λ1, qubit transfer vs X gate)?
- Are the transforms reasonable? Notable choices: Newton radial is restricted to monotone (not
  concave) profiles, which keeps Newton's body optimal; Newton 2D enforces concavity by a discrete
  concave envelope and is ~2% inaccurate near the optimum, which is comparable to the 3.4% gap
  between the radial and best non-radial bodies; the Goddard free final time is replaced by a
  fixed thrust window; the orbit transfer uses an exact (non-squared) terminal penalty.
- Are the reference values right? Least certain: the non-radial Newton value (from a 2025 arXiv
  paper) and the clamped-column value (from excerpts of Cox & Overton, matched by our own
  extrapolated optimization).
- Missing classics worth adding?
