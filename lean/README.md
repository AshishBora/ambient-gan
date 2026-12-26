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

## Mathematical Note on Theorem 5.4 (Appendix A.10.4)

In Appendix A.10.4 (p. 15–16), the paper bounds `‖A⁻¹‖₂ ≤ 1 / λ` where `λ = (1 - p)^n` is the minimum eigenvalue of the lower-triangular Block-Pixels transition matrix `A`. Because `A` is non-normal (non-symmetric) for `p > 0`, its minimum singular value `σ_min(A) = 1 / ‖A⁻¹‖₂` is strictly smaller than `λ_min(A) = (1 - p)^n` (for example, for a single pixel with `p = 0.5`, `‖B⁻¹‖₂ = √(3 + √5) ≈ 2.288 > 2 = 1 / (1 - p)`).

Our formalization resolves this cleanly in two complementary ways:
1. **General discrete transition matrices (`general_matrix_tv_bound`, `general_matrix_sample_complexity`):** Parameterized by the rigorous ℓ₂ spectral bound `σ² ‖A⁻¹ v‖₂² ≤ ‖v‖₂²` (i.e. `σ ≤ σ_min(A)`), yielding the exact sample complexity `s ≥ (t² / (2 σ² ε²)) log(2 t / δ)`.
2. **Block-Pixels (`blockPixels_matVec_inv`, `blockPixels_tvDist_stability`, `blockPixels_sample_complexity`):** Exploiting the exact Kronecker factorization `A = B^{⊗ n}`, we construct the explicit inverse `A⁻¹ = (B⁻¹)^{⊗ n}` and prove the exact ℓ₁ operator norm bound `‖A⁻¹‖₁ ≤ ((1 + p) / (1 - p))^n`, yielding the unconditional stability inequality
   $$d_{\mathrm{TV}}(p_x^g, p_x^r) \le \left(\frac{1 + p}{1 - p}\right)^n d_{\mathrm{TV}}(A p_x^g, A p_x^r)$$
   and the rigorous finite-sample complexity
   $$s \ge \frac{|P|^{2n}}{8 \varepsilon^2} \left(\frac{1 + p}{1 - p}\right)^{2n} \log\!\left(\frac{2 |P|^n}{\delta}\right).$$
