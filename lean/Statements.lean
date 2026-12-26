/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Statements.lean — Headline 1-to-1 paper-to-Lean verification & `#print axioms` audit
for *AmbientGAN: Generative Models from Lossy Measurements* (Bora, Price, Dimakis, ICLR 2018).
-/
import AmbientGAN

open AmbientGAN

-- 1. Goodfellow et al. (2014) Proposition 1 & Theorem 1 (used in Lemma 5.1 & Lemma 10.1)
#check @discriminator_optimal
#check @goodfellow_theorem_1

-- 2. Lemma 5.1 (AmbientGAN Consistency: Discrete & Abstract)
#check @ambientGAN_lemma_5_1
#check @ambientGAN_lemma_5_1_abstract

-- 3. Theorem 5.2 (Gaussian-Projection Measurement Model Uniqueness)
#check @gaussian_projection_disintegration
#check @gaussian_projection_uniqueness_continuous
#check @ambientGAN_gaussian_projection_recovery
#check @finite_support_cramer_wold
#check @gaussian_projection_uniqueness_finite_support

-- 4. Theorem 5.3 & Remark 5.3 (Convolve+Noise & Invertible Transform + Noise Uniqueness)
#check @signal_convolution_injective
#check @noise_convolution_injective
#check @convolve_noise_uniqueness
#check @invertible_transform_noise_uniqueness
#check @ambientGAN_convolve_noise_recovery
#check @z2FourierDeconvModel

-- 5. Lemma 10.1 (Empirical Vanilla GAN Objective Optimality, Appendix A.10.4)
#check @empiricalGANObjective_eq_vanilla
#check @empirical_gan_lemma_10_1

-- 6. Theorem 5.4 (Part 1: Block-Pixels Lower-Triangularity, Diagonal Bound, Exact Inverse, Uniqueness, TV Stability)
#check @blockPixels_lower_triangular
#check @blockPixels_diag_eq
#check @blockPixels_diag_ge
#check @blockPixels_matVec_inv
#check @blockPixels_uniqueness
#check @blockPixels_tvDist_stability
#check @ambientGAN_blockPixels_recovery

-- 7. Theorem 5.4 (Part 2: General Invertible Transition Matrix & Block-Pixels Sample Complexity)
#check @uniform_empirical_concentration
#check @general_matrix_tv_bound
#check @general_matrix_sample_complexity
#check @blockPixels_sample_complexity

-- Axiom Audit: every headline theorem must depend ONLY on standard Lean axioms
-- (`propext`, `Classical.choice`, `Quot.sound`, or a subset thereof).
#print axioms discriminator_optimal
#print axioms goodfellow_theorem_1
#print axioms ambientGAN_lemma_5_1
#print axioms ambientGAN_lemma_5_1_abstract
#print axioms gaussian_projection_uniqueness_continuous
#print axioms ambientGAN_gaussian_projection_recovery
#print axioms finite_support_cramer_wold
#print axioms gaussian_projection_uniqueness_finite_support
#print axioms convolve_noise_uniqueness
#print axioms invertible_transform_noise_uniqueness
#print axioms ambientGAN_convolve_noise_recovery
#print axioms empirical_gan_lemma_10_1
#print axioms blockPixels_lower_triangular
#print axioms blockPixels_diag_eq
#print axioms blockPixels_diag_ge
#print axioms blockPixels_matVec_inv
#print axioms blockPixels_uniqueness
#print axioms blockPixels_tvDist_stability
#print axioms ambientGAN_blockPixels_recovery
#print axioms general_matrix_tv_bound
#print axioms general_matrix_sample_complexity
#print axioms blockPixels_sample_complexity
