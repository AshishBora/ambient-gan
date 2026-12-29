# AmbientGAN — Lean 4 Formalization

Zero-dependency Lean 4 (`leanprover/lean4:v4.23.0`) formalization of the complete theoretical suite in:

> **AmbientGAN: Generative Models from Lossy Measurements**  
> Ashish Bora, Eric Price, and Alexandros G. Dimakis, *ICLR 2018*

## Build & Verification

```bash
lake build
lake env lean Statements.lean
```

- **Toolchain:** `leanprover/lean4:v4.23.0`
- **External dependencies:** None (pure Lean 4 core)
- **Verification status:** `0` errors, `0` warnings, `0` `sorry`s, `0` custom `axiom`s
- **Axiom audit (`Statements.lean`):** Every headline theorem depends solely on standard Lean axioms (`[propext, Classical.choice, Quot.sound]` or a strict subset; zero `Lean.ofReduceBool` / `Lean.trustCompiler`).

## Module Layout

| Module | Contents |
|---|---|
| `AmbientGAN/Algebra.lean` | `OrderedField`, `ExpLogField` (Gibbs inequality `log x ≤ x - 1`), `absVal`, `powK`, `finSum`, `finProd`, Cauchy–Schwarz (`cauchy_schwarz_finSum`), and `‖v‖₁² ≤ n ‖v‖₂²` (`l1_sq_le_n_mul_l2_sq`) |
| `AmbientGAN/Probability.lean` | Finite distributions `FinDist`, total variation distance `tvDist`, column-stochastic `TransitionMatrix`, `empiricalDist`, `empirical_expectation_eq`, `ProbModel`, finite union bound `ProbModel.prob_finUnion_le`, and concrete `FinDist.toProbModel` non-vacuity witness |
| `AmbientGAN/GANEquilibrium.lean` | Goodfellow et al. (2014) Prop. 1 (`discriminator_optimal`) & Thm. 1 (`goodfellow_theorem_1`), **Lemma 5.1** (discrete `ambientGAN_lemma_5_1` & abstract `ambientGAN_lemma_5_1_abstract`), and **Lemma 10.1** (`empirical_gan_lemma_10_1`) |
| `AmbientGAN/GaussianProjection.lean` | **Theorem 5.2**: disintegration (`gaussian_projection_disintegration`), continuous Cramér–Wold uniqueness (`gaussian_projection_uniqueness_continuous`), and an **unconditional** constructive Finite-Support Cramér–Wold theorem (`finite_support_cramer_wold`) & Gaussian-Projection uniqueness (`gaussian_projection_uniqueness_finite_support`) via moment-curve separation |
| `AmbientGAN/ConvolveNoise.lean` | **Theorem 5.3** (`convolve_noise_uniqueness`), **Remark 5.3** (`invertible_transform_noise_uniqueness`), signal & noise deconvolution lemmas, and concrete `ℤ/2ℤ` circular-convolution + 2-point DFT non-vacuity witness (`z2FourierDeconvModel`) |
| `AmbientGAN/BlockPixels.lean` | **Theorem 5.4 (Part 1 & Stability)**: single-pixel kernel `B` & exact inverse `B⁻¹`, Kronecker matrix `A = B^{⊗ n}`, lower-triangularity (`blockPixels_lower_triangular`), exact diagonal `A(x,x) = (1-p)^{n - z(x)} ≥ (1-p)^n` (`blockPixels_diag_eq`, `blockPixels_diag_ge`), explicit inverse `A⁻¹ = (B⁻¹)^{⊗ n}` (`blockPixels_matVec_inv`), uniqueness (`blockPixels_uniqueness`), and exact TV stability `d_TV(p_x^g, p_x^r) ≤ ((1+p)/(1-p))^n d_TV(A p_x^g, A p_x^r)` (`blockPixels_tvDist_stability`) |
| `AmbientGAN/SampleComplexity.lean` | **Theorem 5.4 (Part 2)**: uniform empirical concentration (`uniform_empirical_concentration`), general invertible transition-matrix stability & sample complexity (`general_matrix_tv_bound`, `general_matrix_sample_complexity`), Block-Pixels finite-sample complexity (`blockPixels_sample_complexity`), and population consistency corollary (`ambientGAN_blockPixels_recovery`) |
| `AmbientGAN/PatchModels.lean` | **Unproved Patch Models (Section 4)**: bitstring parity library (`uniformBitDist`, `evenParityDist`, `oddParityDist`, `tvDist_even_odd_eq_one`, `tvDist_uniform_even_eq_half`), **Block-Patch** non-uniqueness (`blockPatch_non_unique`) & no-blocking restoration (`blockPatch_unique_with_noBlock_prob`), **Keep-Patch** parity & 2-corner non-uniqueness (`keepPatch_non_unique_parity`, `keepPatch_non_unique_two_corner`), and **Extract-Patch** deterministic single-image non-uniqueness (`extractPatch_non_unique_deterministic`) |
| `AmbientGAN/RotateProject.lean` | **Unproved Rotational Models (Section 4)**: **Pad-Rotate-Project-$\theta$** 1-angle rank-1 vs. rank-3 Hessian Gaussian counterexample (`hessian_variance_identity`, `pad_rotate_project_theta_non_unique`, also ruling out $O(2)$ equivalence for **Pad-Rotate-Project** without $\theta$), **2-angle** Gaussian positive identifiability (`two_angle_separates_hessian`, `two_angle_gaussian_identifiability`), and **any fixed $m \ge 1$ angles** non-Gaussian counterexample (`m_angle_non_gaussian_non_unique`) |
| `AmbientGAN/SimplicialWalsh.lean` | **Cross-Area Bridge I (Simplicial Complexes & Boolean Harmonic Analysis)**: Walsh–Fourier orthogonality, inversion (`walsh_inversion`), Parseval (`walsh_parseval`), exact simplicial-complex identifiability iff (`simplicial_walsh_identifiability`), and exact $2^n$-cancelling $f$-vector TV stability `d_TV(p, q)² ≤ (|Δ(F)| - 1) η²` (`simplicial_fvector_tv_stability`) |
| `AmbientGAN/CodingObstructions.lean` | **Cross-Area Bridge II (Algebraic Coding Theory)**: binary linear codes `LinearCode`, dual code `dualMem`, exact coset Walsh spectrum (`walshHat_cosetDist`), general dual-distance obstruction (`coding_dual_distance_obstruction`), and concrete `[7, 4, 3]` Hamming code witness (`hamming74_dual_distance`, `hamming74_obstruction`, `d⊥ = 4`) defeating all 3-pixel masking models with `d_TV = 1` |
| `AmbientGAN/ExteriorRadon.lean` | **Cross-Area Bridge III (Exterior Algebra $\Lambda^2 \mathbb{R}^d$ & Unified $(d, k, m)$ Radon Thresholds)**: Lagrange exterior-product identity (`lagrange_exterior_identity`), all-dimensional $d \ge 2$ Laplacian vs. Hessian Radon counterexample + non-congruence (`exterior_hessian_non_unique_all_dim`), and unified $(d, k, m)$ moment-order threshold (`moment_covering_threshold_positive`, `moment_covering_threshold_negative`) |
| `AmbientGAN.lean` | Root library re-export |
| `Statements.lean` | 1-to-1 paper-to-Lean `#check` and `#print axioms` audit |

## Paper-to-Lean Theorem Mapping

| Paper Result | Lean Declaration | Module | Proof Status / Bridge Hypotheses |
|---|---|---|---|
| Goodfellow (2014) Prop. 1 & Thm. 1 | `discriminator_optimal`, `goodfellow_theorem_1` | `GANEquilibrium.lean` | **Unconditional** over any `ExpLogField K` (proved from `log x ≤ x - 1`) |
| **Lemma 5.1** (AmbientGAN Consistency) | `ambientGAN_lemma_5_1`, `ambientGAN_lemma_5_1_abstract` | `GANEquilibrium.lean` | **Unconditional** (discrete proved from scratch; abstract parameterized by Goodfellow criterion) |
| **Theorem 5.2** (Gaussian-Projection, General) | `gaussian_projection_uniqueness_continuous`, `ambientGAN_gaussian_projection_recovery` | `GaussianProjection.lean` | Disintegration proved unconditionally; classical Cramér–Wold (`cramer_wold`) isolated as explicit bridge field |
| **Theorem 5.2** (Gaussian-Projection, Finite Support) | `finite_support_cramer_wold`, `gaussian_projection_uniqueness_finite_support` | `GaussianProjection.lean` | **Unconditional** over any `OrderedField K` (constructive moment-curve separating direction; zero analytic bridge hypotheses) |
| **Theorem 5.3** (Convolve+Noise Uniqueness) | `signal_convolution_injective`, `noise_convolution_injective`, `convolve_noise_uniqueness`, `ambientGAN_convolve_noise_recovery` | `ConvolveNoise.lean` | Proved unconditionally from `FourierDeconvModel` (convolution theorem + FT injectivity); non-vacuity certified by `z2FourierDeconvModel` |
| **Remark 5.3** (Invertible Transform + Noise) | `invertible_transform_noise_uniqueness` | `ConvolveNoise.lean` | **Unconditional** over `FourierDeconvModel` for any left-invertible `h` |
| **Lemma 10.1** (Empirical GAN Optimality) | `empiricalGANObjective_eq_vanilla`, `empirical_gan_lemma_10_1` | `GANEquilibrium.lean` | **Unconditional** over any `ExpLogField K` |
| **Theorem 5.4, Part 1** (Block-Pixels Uniqueness) | `blockPixels_lower_triangular`, `blockPixels_diag_eq`, `blockPixels_diag_ge`, `blockPixels_matVec_inv`, `blockPixels_uniqueness`, `ambientGAN_blockPixels_recovery` | `BlockPixels.lean`, `SampleComplexity.lean` | **Unconditional** over any `OrderedField K` (explicit Kronecker inverse `A⁻¹ = (B⁻¹)^{⊗ n}`) |
| **Theorem 5.4, Part 2** (Sample Complexity) | `blockPixels_tvDist_stability`, `general_matrix_tv_bound`, `general_matrix_sample_complexity`, `blockPixels_sample_complexity` | `BlockPixels.lean`, `SampleComplexity.lean` | TV stability, Cauchy–Schwarz, union bound, and log/exp algebra proved **unconditionally**; standard two-sided scalar Hoeffding bound (`EmpiricalHoeffdingBound`) isolated as explicit hypothesis |
| **Pad-Rotate-Project-$\theta$ & Pad-Rotate-Project** (1 angle) | `hessian_variance_identity`, `pad_rotate_project_theta_non_unique` | `RotateProject.lean` | **Unconditional** over any `OrderedField K`: rank-1 isotropic Laplacian `Σ₁` vs. rank-3 anisotropic Hessian `Σ₂` give identical 1D variance `1` for all `(c, s) ∈ S¹` and are not congruent under any invertible linear / `O(2)` map |
| **Pad-Rotate-Project-$\theta$** ($m = 2$ angles, Gaussian) | `two_angle_separates_hessian`, `two_angle_gaussian_identifiability` | `RotateProject.lean` | **Unconditional** given 2D polar representation `hpolar`: 2-angle slice covariances uniquely determine the full 2-point Fourier covariance kernel |
| **Pad-Rotate-Project-$\theta$** (any fixed $m \ge 1$ angles, non-Gaussian) | `m_angle_non_gaussian_non_unique` | `RotateProject.lean` | **Unconditional** over any `OrderedField K`: `uniformBitDist (m+1)` vs. `evenParityDist (m+1)` have `d_TV = 1/2` yet identical `m`-projection expectations whenever `m` angles miss at least one of `m+1` disjoint Fourier cones |
| **Block-Patch** ($1 \le k \le d$) | `blockPatch_non_unique`, `blockPatch_unique_with_noBlock_prob` | `PatchModels.lean` | **Unconditional**: even/odd parity (`d_TV = 1`) agree on all `(d² - k²)`-complement observables; adding no-blocking probability `q > 0` restores unconditional uniqueness |
| **Keep-Patch** ($1 \le k < d$) | `keepPatch_non_unique_parity`, `keepPatch_non_unique_two_corner` | `PatchModels.lean` | **Unconditional**: even/odd parity (`d_TV = 1`) and 2-corner correlation (`d_TV = 1/2`) agree on all `k × k` patch observables |
| **Extract-Patch** ($1 \le k < d$, $d \ge 2k$) | `extractPatch_non_unique_deterministic` | `PatchModels.lean` | **Unconditional**: distinct deterministic single images `e_{(k-1,k-1)} ≠ e_{(k,k-1)}` produce identical `k × k` extracted patch counts for every patch `P` |
| **Simplicial Walsh–Fourier Identifiability & $f$-Vector Stability** | `simplicial_walsh_identifiability`, `simplicial_fvector_tv_stability` | `SimplicialWalsh.lean` | **Unconditional** over any `OrderedField K`: iff characterization via `Δ(F)` and exact $2^n$-cancelling TV stability `d_TV(p, q)² ≤ (|Δ(F)| - 1) η²` |
| **Coding-Theoretic Dual-Distance Obstruction & `[7,4,3]` Hamming Witness** | `walshHat_cosetDist`, `coding_dual_distance_obstruction`, `hamming74_obstruction` | `CodingObstructions.lean` | **Unconditional** over any `OrderedField K`: any code `C ⊆ F₂ⁿ` with `d⊥(C) ≥ t + 1` gives `Unif(C)` vs. `Unif(C+v)` (`d_TV = 1`) indistinguishable on all masks of size `≤ t`; concrete `[7,4,3]` Hamming witness (`d⊥ = 4`) |
| **All-Dimensional Exterior-Algebra Radon Counterexample ($d \ge 2$)** | `lagrange_exterior_identity`, `exterior_hessian_non_unique_all_dim` | `ExteriorRadon.lean` | **Unconditional** over any `OrderedField K`: Lagrange identity in `Λ² K^d`, identical 1D Radon variances for all `u ∈ K^d`, strict separation and non-congruence modulo `GL(d)` / `O(d)` |
| **Unified $(d, k, m)$ Moment-Order Threshold** | `moment_covering_threshold_positive`, `moment_covering_threshold_negative` | `ExteriorRadon.lean` | **Unconditional** over any `OrderedField K`: every `r`-tuple (`r ≤ m k`) is covered by `m` subspaces of dim `≤ k`; sharp `m k + 1` parity-coset obstruction with `d_TV = 1` |

## Mathematical Note on Theorem 5.4 (Appendix A.10.4)

In Appendix A.10.4 (p. 15–16), the paper bounds `‖A⁻¹‖₂ ≤ 1 / λ` where `λ = (1 - p)^n` is the minimum eigenvalue of the lower-triangular Block-Pixels transition matrix `A`. Because `A` is non-normal (non-symmetric) for `p > 0`, its minimum singular value `σ_min(A) = 1 / ‖A⁻¹‖₂` is strictly smaller than `λ_min(A) = (1 - p)^n` (for example, for a single pixel with `p = 0.5`, `‖B⁻¹‖₂ = √(3 + √5) ≈ 2.288 > 2 = 1 / (1 - p)`).

Our formalization resolves this cleanly in two complementary ways:
1. **General discrete transition matrices (`general_matrix_tv_bound`, `general_matrix_sample_complexity`):** Parameterized by the rigorous ℓ₂ spectral bound `σ² ‖A⁻¹ v‖₂² ≤ ‖v‖₂²` (i.e. `σ ≤ σ_min(A)`), yielding the exact sample complexity `s ≥ (t² / (2 σ² ε²)) log(2 t / δ)`.
2. **Block-Pixels (`blockPixels_matVec_inv`, `blockPixels_tvDist_stability`, `blockPixels_sample_complexity`):** Exploiting the exact Kronecker factorization `A = B^{⊗ n}`, we construct the explicit inverse `A⁻¹ = (B⁻¹)^{⊗ n}` and prove the exact ℓ₁ operator norm bound `‖A⁻¹‖₁ ≤ ((1 + p) / (1 - p))^n`, yielding the unconditional stability inequality
   $$d_{\mathrm{TV}}(p_x^g, p_x^r) \le \left(\frac{1 + p}{1 - p}\right)^n d_{\mathrm{TV}}(A p_x^g, A p_x^r)$$
   and the rigorous finite-sample complexity
   $$s \ge \frac{|P|^{2n}}{8 \varepsilon^2} \left(\frac{1 + p}{1 - p}\right)^{2n} \log\!\left(\frac{2 |P|^n}{\delta}\right).$$
