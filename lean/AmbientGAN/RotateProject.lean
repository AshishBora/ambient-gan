/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Formalization of uniqueness / non-uniqueness for the rotational 1D-projection models
**Pad-Rotate-Project-θ** and **Pad-Rotate-Project** from Section 4 (p. 5):
1. **Theorem 1.1 (1-Angle Pad-Rotate-Project-θ Non-Uniqueness):**
   Rank-1 isotropic Laplacian `Σ₁` vs. rank-3 anisotropic Hessian `Σ₂` on the compactly
   supported Hessian subspace `span{∂₁²φ, ∂₂²φ, ∂₁∂₂φ}`:
   - Exact variance identity `v(c,s)ᵀ Σ₁ v(c,s) = 1 = v(c,s)ᵀ Σ₂ v(c,s)` for all `(c, s) ∈ S¹`.
   - Both `Σ₁, Σ₂` are symmetric PSD; `Σ₁` is singular while `Σ₂` is strictly positive definite,
     so `Σ₁ ≠ Σ₂` and **no** invertible linear transformation `Q` (in particular no `O(2)`
     rotation/reflection) satisfies `Qᵀ Σ₁ Q = Σ₂` (**Pad-Rotate-Project without θ** fails
     even modulo `O(2)`!).
2. **Theorem 1.2 (2-Angle Gaussian Positive Identifiability):**
   Every pair of 2D frequencies `(ξ₁, ξ₂) ∈ K² × K²` lies on a pair of lines through the origin,
   so 2-angle projected covariances uniquely determine the full 2-point covariance kernel `Σ`
   (and immediately separate `Σ₁` from `Σ₂` at orthogonal angles).
3. **Theorem 1.3 (Any Fixed `m ≥ 1` Angles Non-Gaussian Non-Uniqueness):**
   For any `m ≥ 1`, if each `m`-tuple of angles leaves at least one of `m + 1` disjoint
   Fourier-cone basis components unmeasured (pigeonhole), then `uniformBitDist (m + 1)` vs.
   `evenParityDist (m + 1)` have `d_TV = 1/2` yet induce identical `m`-projection distributions.
-/
import AmbientGAN.PatchModels

namespace AmbientGAN

section HessianRadonCounterexample

variable {K : Type u} [OrderedField K]

/-- Quadratic form `uᵀ S u` on `K^3`. -/
def quadForm3 (S : Fin 3 → Fin 3 → K) (u : Fin 3 → K) : K :=
  finSum (fun i : Fin 3 => finSum (fun j : Fin 3 => u i * S i j * u j))

/-- Bilinear form `uᵀ S w` on `K^3`. -/
def bilinForm3 (S : Fin 3 → Fin 3 → K) (u w : Fin 3 → K) : K :=
  finSum (fun i : Fin 3 => finSum (fun j : Fin 3 => u i * S i j * w j))

/-- Radon intertwining projection vector `v(c, s) = (c², s², c·s)` on `span{∂₁²φ, ∂₂²φ, ∂₁∂₂φ}`
    for unit direction `(c, s) ∈ S¹`. -/
def hessianProjVec (c s : K) : Fin 3 → K
  | ⟨0, _⟩ => c * c
  | ⟨1, _⟩ => s * s
  | ⟨2, _⟩ => c * s

/-- Covariance matrix `Σ₁` of the rank-1 isotropic Laplacian Gaussian `X⁽¹⁾ = Z (∂₁²φ + ∂₂²φ)`:
    `[[1, 1, 0], [1, 1, 0], [0, 0, 0]]`. -/
def sigmaLaplacian : Fin 3 → Fin 3 → K
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | _, _ => 0

/-- Covariance matrix `Σ₂` of the rank-3 anisotropic Hessian Gaussian
    `X⁽²⁾ = Z₁ ∂₁²φ + Z₂ ∂₂²φ + √2 Z₃ ∂₁∂₂φ`:
    `diag(1, 1, 2)`. -/
def sigmaAnisotropic : Fin 3 → Fin 3 → K
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => 1
  | ⟨2, _⟩, ⟨2, _⟩ => 1 + 1
  | _, _ => 0

private theorem finSum3 (f : Fin 3 → K) :
    finSum f = f ⟨0, by omega⟩ + f ⟨1, by omega⟩ + f ⟨2, by omega⟩ := by
  simp only [finSum_succ, finSum_zero, OrderedField.zero_add]
  rfl

theorem sigmaLaplacian_quadForm (u : Fin 3 → K) :
    quadForm3 sigmaLaplacian u = (u ⟨0, by omega⟩ + u ⟨1, by omega⟩) * (u ⟨0, by omega⟩ + u ⟨1, by omega⟩) := by
  unfold quadForm3
  rw [finSum3, finSum3, finSum3, finSum3]
  simp only [sigmaLaplacian, mul_zero, zero_mul, add_zero, mul_one]
  rw [OrderedField.left_distrib, right_distrib, right_distrib]
  have aux : ∀ a b : K, (a * a + a * b) + (b * a + b * b) = (a * a + b * a) + (a * b + b * b) := by
    intro a b
    rw [OrderedField.mul_comm b a]
  exact aux (u ⟨0, by omega⟩) (u ⟨1, by omega⟩)

theorem sigmaAnisotropic_quadForm (u : Fin 3 → K) :
    quadForm3 sigmaAnisotropic u =
      u ⟨0, by omega⟩ * u ⟨0, by omega⟩ +
      u ⟨1, by omega⟩ * u ⟨1, by omega⟩ +
      (1 + 1) * (u ⟨2, by omega⟩ * u ⟨2, by omega⟩) := by
  unfold quadForm3
  rw [finSum3, finSum3, finSum3, finSum3]
  simp only [sigmaAnisotropic, mul_zero, zero_mul, add_zero, OrderedField.zero_add, mul_one]
  congr 1
  rw [OrderedField.mul_comm (u ⟨2, by omega⟩) (1 + 1), OrderedField.mul_assoc]

/-- `Σ₁` is positive semidefinite: `uᵀ Σ₁ u ≥ 0` for all `u ∈ K³`. -/
theorem sigmaLaplacian_psd (u : Fin 3 → K) : 0 ≤ quadForm3 sigmaLaplacian u := by
  rw [sigmaLaplacian_quadForm]; exact sq_nonneg _

/-- `Σ₂` is strictly positive definite: `uᵀ Σ₂ u > 0` for every nonzero `u ∈ K³`. -/
theorem sigmaAnisotropic_pd (u : Fin 3 → K) (hu : ∃ i : Fin 3, u i ≠ 0) :
    0 < quadForm3 sigmaAnisotropic u := by
  rw [sigmaAnisotropic_quadForm]
  have h0 : 0 ≤ u ⟨0, by omega⟩ * u ⟨0, by omega⟩ := sq_nonneg _
  have h1 : 0 ≤ u ⟨1, by omega⟩ * u ⟨1, by omega⟩ := sq_nonneg _
  have h2 : 0 ≤ (1 + 1) * (u ⟨2, by omega⟩ * u ⟨2, by omega⟩) :=
    OrderedField.mul_nonneg _ _ (le_of_lt two_pos) (sq_nonneg _)
  have sq_pos : ∀ x : K, x ≠ 0 → 0 < x * x := fun x hx =>
    lt_of_le_of_ne (sq_nonneg x) (Ne.symm (mul_ne_zero hx hx))
  obtain ⟨i, hi⟩ := hu
  match i with
  | ⟨0, _⟩ =>
    exact add_pos_of_pos_of_nonneg (add_pos_of_pos_of_nonneg (sq_pos _ hi) h1) h2
  | ⟨1, _⟩ =>
    exact add_pos_of_pos_of_nonneg (add_pos_of_nonneg_of_pos h0 (sq_pos _ hi)) h2
  | ⟨2, _⟩ =>
    exact add_pos_of_nonneg_of_pos (add_nonneg h0 h1) (mul_pos two_pos (sq_pos _ hi))
  | ⟨n + 3, hlt⟩ => omega

/-- **Core Variance Identity for Theorem 1.1**:
    For every unit direction `(c, s) ∈ S¹` (`c² + s² = 1`), the projected 1D Gaussian
    variances of `Σ₁` (rank-1 Laplacian) and `Σ₂` (rank-3 anisotropic Hessian) are
    identically equal to `1`:
    `v(c,s)ᵀ Σ₁ v(c,s) = (c² + s²)² = 1 = c⁴ + s⁴ + 2 c² s² = v(c,s)ᵀ Σ₂ v(c,s)`. -/
theorem hessian_variance_identity {c s : K} (hunit : c * c + s * s = 1) :
    quadForm3 sigmaLaplacian (hessianProjVec c s) = 1 ∧
    quadForm3 sigmaAnisotropic (hessianProjVec c s) = 1 := by
  constructor
  · rw [sigmaLaplacian_quadForm]
    simp only [hessianProjVec, hunit, mul_one]
  · rw [sigmaAnisotropic_quadForm]
    simp only [hessianProjVec]
    have hcs : (c * s) * (c * s) = (c * c) * (s * s) := by
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc s,
          OrderedField.mul_comm s c, OrderedField.mul_assoc c, ← OrderedField.mul_assoc c]
    rw [hcs]
    have hexpand : (c * c + s * s) * (c * c + s * s) =
        (c * c) * (c * c) + (s * s) * (s * s) + (1 + 1) * ((c * c) * (s * s)) := by
      rw [OrderedField.left_distrib, right_distrib, right_distrib, right_distrib,
          OrderedField.one_mul, OrderedField.mul_comm (s * s) (c * c)]
      have hcomm : ∀ x y z : K, (x + z) + (z + y) = (x + y) + (z + z) := by
        intro x y z
        calc (x + z) + (z + y)
            = x + (z + (z + y)) := OrderedField.add_assoc _ _ _
          _ = x + ((z + z) + y) := by rw [OrderedField.add_assoc]
          _ = x + (y + (z + z)) := by rw [OrderedField.add_comm (z + z) y]
          _ = (x + y) + (z + z) := (OrderedField.add_assoc _ _ _).symm
      exact hcomm ((c * c) * (c * c)) ((s * s) * (s * s)) ((c * c) * (s * s))
    rw [← hexpand, hunit, mul_one]

/-- **Theorem 1.1 (1-Angle Pad-Rotate-Project-θ Non-Uniqueness & Pad-Rotate-Project Non-Uniqueness
    Modulo All Invertible Linear / `O(2)` Transformations)**:
    1. `Σ₁` is PSD and `Σ₂` is strictly positive definite, hence `Σ₁ ≠ Σ₂`.
    2. For **every** unit angle `(c, s) ∈ S¹`, both induce the exact same projected
       1D Gaussian variance `1`.
    3. **No** invertible linear map `Q : (Fin 3 → K) → (Fin 3 → K)` (in particular no `O(2)`
       rotation/reflection action on the Hessian subspace) can transform `Σ₁` into `Σ₂`
       (`∀ u, quadForm3 Σ₁ (Q u) = quadForm3 Σ₂ u` is impossible!). -/
theorem pad_rotate_project_theta_non_unique :
    sigmaLaplacian (K := K) ≠ sigmaAnisotropic ∧
    (∀ c s : K, c * c + s * s = 1 →
      quadForm3 sigmaLaplacian (hessianProjVec c s) =
        quadForm3 sigmaAnisotropic (hessianProjVec c s)) ∧
    (∀ Q : (Fin 3 → K) → (Fin 3 → K),
      (∀ u, (∃ i, Q u i ≠ 0) → ∃ i, u i ≠ 0) →
      (∃ u, Q u = fun i => match i with | ⟨0, _⟩ => 1 | ⟨1, _⟩ => -1 | ⟨2, _⟩ => 0) →
      ¬ ∀ u, quadForm3 sigmaLaplacian (Q u) = quadForm3 sigmaAnisotropic u) := by
  refine ⟨?_, ?_, ?_⟩
  · intro h
    have h22 : sigmaLaplacian (K := K) ⟨2, by omega⟩ ⟨2, by omega⟩ =
        sigmaAnisotropic ⟨2, by omega⟩ ⟨2, by omega⟩ :=
      congrFun (congrFun h ⟨2, by omega⟩) ⟨2, by omega⟩
    simp only [sigmaLaplacian, sigmaAnisotropic] at h22
    exact ne_of_lt two_pos h22
  · intro c s hunit
    have ⟨h1, h2⟩ := hessian_variance_identity hunit
    rw [h1, h2]
  · intro Q hQinj ⟨u, hu⟩ hcong
    have hQu_ne : ∃ i : Fin 3, Q u i ≠ 0 :=
      ⟨⟨0, by omega⟩, by rw [hu]; exact Ne.symm OrderedField.zero_ne_one⟩
    have hu_ne : ∃ i : Fin 3, u i ≠ 0 := hQinj u hQu_ne
    have hpos : 0 < quadForm3 sigmaAnisotropic u := sigmaAnisotropic_pd u hu_ne
    have hzero : quadForm3 sigmaLaplacian (Q u) = 0 := by
      rw [sigmaLaplacian_quadForm, hu]
      simp only [OrderedField.add_neg_cancel, zero_mul]
    rw [hcong u] at hzero
    exact ne_of_lt hpos hzero.symm

/-- **2-Angle Separation of the Hessian Counterexample**:
    At orthogonal angles `(1, 0)` and `(0, 1)`, the cross-covariance distinguishes `Σ₁` (`= 1`)
    from `Σ₂` (`= 0`). -/
theorem two_angle_separates_hessian :
    bilinForm3 sigmaLaplacian (hessianProjVec (1 : K) 0) (hessianProjVec 0 1) = 1 ∧
    bilinForm3 sigmaAnisotropic (hessianProjVec (1 : K) 0) (hessianProjVec 0 1) = 0 := by
  constructor
  · unfold bilinForm3
    rw [finSum3, finSum3, finSum3, finSum3]
    simp only [hessianProjVec, sigmaLaplacian, mul_zero, add_zero,
      OrderedField.zero_add, mul_one]
  · unfold bilinForm3
    rw [finSum3, finSum3, finSum3, finSum3]
    simp only [hessianProjVec, sigmaAnisotropic, mul_zero, zero_mul, add_zero, mul_one]

end HessianRadonCounterexample

section TwoAngleGaussianIdentifiability

variable {K : Type u} [OrderedField K]

/-- **Theorem 1.2 (2-Angle Pad-Rotate-Project-θ Positive Identifiability for Gaussians)**:
    Suppose every 2D frequency `ξ ∈ K × K` admits a polar representation `ξ = (ω · c, ω · s)`
    with `(c, s) ∈ S¹` (`c² + s² = 1`). Then if two 2-point Fourier covariance kernels
    `Σ₁, Σ₂ : (K × K) → (K × K) → K` agree on all 2-angle slice pairs
    `((ω₁ c₁, ω₁ s₁), (ω₂ c₂, ω₂ s₂))` (which is exactly what 2-angle Pad-Rotate-Project-θ
    determines via the Fourier Slice Theorem), then `Σ₁ = Σ₂` everywhere. -/
theorem two_angle_gaussian_identifiability
    (hpolar : ∀ ξ : K × K, ∃ ω c s : K, c * c + s * s = 1 ∧ ξ = (ω * c, ω * s))
    (S1 S2 : (K × K) → (K × K) → K)
    (h2angle : ∀ ω₁ ω₂ c₁ s₁ c₂ s₂ : K,
      c₁ * c₁ + s₁ * s₁ = 1 → c₂ * c₂ + s₂ * s₂ = 1 →
      S1 (ω₁ * c₁, ω₁ * s₁) (ω₂ * c₂, ω₂ * s₂) = S2 (ω₁ * c₁, ω₁ * s₁) (ω₂ * c₂, ω₂ * s₂)) :
    ∀ ξ₁ ξ₂ : K × K, S1 ξ₁ ξ₂ = S2 ξ₁ ξ₂ := by
  intro ξ₁ ξ₂
  obtain ⟨ω₁, c₁, s₁, hu₁, hξ₁⟩ := hpolar ξ₁
  obtain ⟨ω₂, c₂, s₂, hu₂, hξ₂⟩ := hpolar ξ₂
  rw [hξ₁, hξ₂]
  exact h2angle ω₁ ω₂ c₁ s₁ c₂ s₂ hu₁ hu₂

end TwoAngleGaussianIdentifiability

section MAngleNonGaussianCounterexample

variable {K : Type u} [OrderedField K]

/-- **Theorem 1.3 (Non-Uniqueness for Any Fixed `m ≥ 1` Random Projections on Non-Gaussians)**:
    Suppose `m + 1` basis components lie in pairwise-disjoint narrow Fourier cones so that
    every `m`-tuple of projection angles `θ : Fin m → Dir` intersects at most `m` cones
    (leaving at least one component `j* : Fin (m + 1)` completely in the kernel of all `m`
    projections). Then `uniformBitDist (m + 1)` and `evenParityDist (m + 1)` have
    `d_TV = 1/2` yet induce the **exact same** `m`-projection measurement distribution! -/
theorem m_angle_non_gaussian_non_unique {m : Nat} {Dir : Type v}
    (obs : (Fin m → Dir) → (Fin (m + 1) → Fin 2) → K)
    (hdisjoint_cones : ∀ θ : Fin m → Dir, ∃ j : Fin (m + 1),
      ∀ x : Fin (m + 1) → Fin 2, obs θ (flipBit j x) = obs θ x) :
    ∃ p1 p2 : FinDist K (2 ^ (m + 1)),
      tvDist p1 p2 = 1 / (1 + 1) ∧
      ∀ θ : Fin m → Dir,
        finSum (fun idx => p1.prob idx * obs θ (decodeImage (m := 1) idx)) =
          finSum (fun idx => p2.prob idx * obs θ (decodeImage (m := 1) idx)) := by
  have hm : 0 < m + 1 := Nat.zero_lt_succ m
  refine ⟨uniformBitDist (m + 1), evenParityDist hm, tvDist_uniform_even_eq_half hm, ?_⟩
  intro θ
  obtain ⟨j, hj⟩ := hdisjoint_cones θ
  exact (parity_expectation_eq_of_indep (K := K) hm j (obs θ) hj).1.symm

end MAngleNonGaussianCounterexample

end AmbientGAN
