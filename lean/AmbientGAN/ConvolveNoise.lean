/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Formalization of Theorem 5.3 & Remark 5.3 (Convolve+Noise Measurement Model Uniqueness):
1. Fourier deconvolution of deterministic signal convolution `Z = k * X` when `F(k)` is nowhere 0.
2. Fourier deconvolution of additive independent noise `Y = Z + Θ` when `F(p_θ)` is nowhere 0.
3. Composition giving Theorem 5.3 (Convolve+Noise uniqueness) and Remark 5.3 (general
   invertible transform + additive noise uniqueness).
4. Concrete instantiation on circular convolution over `ℤ/2ℤ` with 2-point DFT over any
   `OrderedField K`, certifying 100% non-vacuity of the abstract Fourier framework.
-/
import AmbientGAN.GANEquilibrium

namespace AmbientGAN

section ConvolveNoiseAbstract

/-- Minimal algebraic interface for a frequency-domain scalar type (e.g. `ℂ` or `K`)
    having cancellation by nonzero elements (integral domain / field property). -/
class NoZeroDivisorsMul (C : Type u) extends Zero C, Mul C where
  mul_left_cancel_of_ne_zero : ∀ {a b c : C}, a ≠ 0 → a * b = a * c → b = c
  mul_right_cancel_of_ne_zero : ∀ {a b c : C}, c ≠ 0 → a * c = b * c → a = b

/-- Every `OrderedField K` satisfies `NoZeroDivisorsMul K`. -/
instance orderedFieldNoZeroDivisors {K : Type u} [OrderedField K] : NoZeroDivisorsMul K where
  mul_left_cancel_of_ne_zero := fun {a b c} ha h => by
    have hmul : a⁻¹ * (a * b) = a⁻¹ * (a * c) := congrArg (a⁻¹ * ·) h
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
        inv_mul_cancel ha, OrderedField.one_mul, OrderedField.one_mul] at hmul
    exact hmul
  mul_right_cancel_of_ne_zero := fun {a b c} hc h => by
    have hmul : (a * c) * c⁻¹ = (b * c) * c⁻¹ := congrArg (· * c⁻¹) h
    rw [OrderedField.mul_assoc, OrderedField.mul_assoc,
        OrderedField.mul_inv_cancel c hc, mul_one, mul_one] at hmul
    exact hmul

/-- Abstract Fourier-convolution model matching Section 5 & Appendix A.10.3:
    captures both signal-domain convolution `Z = k * X` and density-domain convolution
    `p_y = p_z * p_θ`, together with the Fourier convolution theorem, injectivity of
    the Fourier transform, and pushforward functoriality. -/
structure FourierDeconvModel (Sig : Type u1) (Dens : Type u2) (Freq : Type u3)
    (C : Type u4) [NoZeroDivisorsMul C] where
  /-- Signal convolution `k * x`. -/
  convSig : Sig → Sig → Sig
  /-- Fourier transform on signals `F(x)`. -/
  FT_sig : Sig → Freq → C
  /-- Signal convolution theorem: `F(k * x)(ω) = F(k)(ω) · F(x)(ω)`. -/
  FT_sig_conv : ∀ k x ω, FT_sig (convSig k x) ω = FT_sig k ω * FT_sig x ω
  /-- Uniqueness / invertibility of the signal Fourier transform. -/
  FT_sig_injective : ∀ x1 x2, (∀ ω, FT_sig x1 ω = FT_sig x2 ω) → x1 = x2
  /-- Density convolution `p_z * p_θ` (distribution of `Z + Θ` for independent `Z, Θ`). -/
  convDens : Dens → Dens → Dens
  /-- Fourier transform (characteristic function) on densities `F(p)`. -/
  FT_dens : Dens → Freq → C
  /-- Density convolution theorem: `F(p_z * p_θ)(ω) = F(p_z)(ω) · F(p_θ)(ω)`. -/
  FT_dens_conv : ∀ p q ω, FT_dens (convDens p q) ω = FT_dens p ω * FT_dens q ω
  /-- Uniqueness / invertibility of the density Fourier transform. -/
  FT_dens_injective : ∀ p1 p2, (∀ ω, FT_dens p1 ω = FT_dens p2 ω) → p1 = p2
  /-- Pushforward of a density along a deterministic map `h : Sig → Sig`. -/
  pushforward : (Sig → Sig) → Dens → Dens
  /-- Pushforward functoriality: `(g ∘ h)_# p = g_# (h_# p)`. -/
  pushforward_comp : ∀ (g h : Sig → Sig) (p : Dens),
    pushforward (fun x => g (h x)) p = pushforward g (pushforward h p)
  /-- Pushforward of the identity map is the identity. -/
  pushforward_id : ∀ p : Dens, pushforward id p = p

/-- Convolve+Noise measurement distribution map:
    `M_{k, p_θ}(p_x) = (k * ·)_#(p_x) * p_θ`. -/
def FourierDeconvModel.convolveNoiseMap {Sig : Type u1} {Dens : Type u2} {Freq : Type u3}
    {C : Type u4} [NoZeroDivisorsMul C]
    (M : FourierDeconvModel Sig Dens Freq C) (k : Sig) (p_theta : Dens) (px : Dens) : Dens :=
  M.convDens (M.pushforward (M.convSig k) px) p_theta

/-- Step 1 of Theorem 5.3 (Signal Deconvolution):
    If `F(k)` is nowhere zero (`supp(F(k))^c = ∅`), then `x ↦ k * x` is injective. -/
theorem signal_convolution_injective {Sig : Type u1} {Dens : Type u2} {Freq : Type u3}
    {C : Type u4} [NoZeroDivisorsMul C]
    (M : FourierDeconvModel Sig Dens Freq C) (k : Sig)
    (hk : ∀ ω, M.FT_sig k ω ≠ 0) :
    ∀ x1 x2 : Sig, M.convSig k x1 = M.convSig k x2 → x1 = x2 := by
  intro x1 x2 hconv
  apply M.FT_sig_injective
  intro ω
  have h1 := congrFun (congrArg M.FT_sig hconv) ω
  rw [M.FT_sig_conv, M.FT_sig_conv] at h1
  exact NoZeroDivisorsMul.mul_left_cancel_of_ne_zero (hk ω) h1

/-- Any injective function on a nonempty type admits a classical left inverse. -/
theorem exists_left_inverse_of_injective {α : Type u1} {β : Type u2} [Nonempty α]
    (h : α → β) (hinj : ∀ x1 x2, h x1 = h x2 → x1 = x2) :
    ∃ h_inv : β → α, ∀ x, h_inv (h x) = x := by
  let a0 : α := Classical.choice ‹Nonempty α›
  letI : ∀ y, Decidable (∃ x, h x = y) := fun y => Classical.propDecidable _
  refine ⟨fun y =>
    if hex : ∃ x, h x = y then Classical.choose hex else a0, ?_⟩
  intro x
  have hex : ∃ x', h x' = h x := ⟨x, rfl⟩
  simp only [dif_pos hex]
  exact hinj _ _ (Classical.choose_spec hex)

/-- Pushforward along any map `h : Sig → Sig` admitting a left inverse `h_inv` is injective
    on densities (abstracting the change-of-variables formula `p_x(·) = p_z(h(·)) |det J_h(·)|`). -/
theorem pushforward_injective_of_left_inverse {Sig : Type u1} {Dens : Type u2} {Freq : Type u3}
    {C : Type u4} [NoZeroDivisorsMul C]
    (M : FourierDeconvModel Sig Dens Freq C)
    (h h_inv : Sig → Sig) (hinv : ∀ x, h_inv (h x) = x) :
    ∀ p1 p2 : Dens, M.pushforward h p1 = M.pushforward h p2 → p1 = p2 := by
  intro p1 p2 hpush
  have hcomp : (fun x => h_inv (h x)) = id := funext hinv
  calc p1 = M.pushforward id p1 := (M.pushforward_id p1).symm
    _ = M.pushforward (fun x => h_inv (h x)) p1 := by rw [hcomp]
    _ = M.pushforward h_inv (M.pushforward h p1) := M.pushforward_comp h_inv h p1
    _ = M.pushforward h_inv (M.pushforward h p2) := by rw [hpush]
    _ = M.pushforward (fun x => h_inv (h x)) p2 := (M.pushforward_comp h_inv h p2).symm
    _ = M.pushforward id p2 := by rw [hcomp]
    _ = p2 := M.pushforward_id p2

/-- Step 2 of Theorem 5.3 (Additive Noise Deconvolution):
    If `F(p_θ)` is nowhere zero (`supp(F(p_θ))^c = ∅`), then `p_z ↦ p_z * p_θ` is injective. -/
theorem noise_convolution_injective {Sig : Type u1} {Dens : Type u2} {Freq : Type u3}
    {C : Type u4} [NoZeroDivisorsMul C]
    (M : FourierDeconvModel Sig Dens Freq C) (p_theta : Dens)
    (hθ : ∀ ω, M.FT_dens p_theta ω ≠ 0) :
    ∀ pz1 pz2 : Dens, M.convDens pz1 p_theta = M.convDens pz2 p_theta → pz1 = pz2 := by
  intro pz1 pz2 hconv
  apply M.FT_dens_injective
  intro ω
  have h1 := congrFun (congrArg M.FT_dens hconv) ω
  rw [M.FT_dens_conv, M.FT_dens_conv] at h1
  exact NoZeroDivisorsMul.mul_right_cancel_of_ne_zero (hθ ω) h1

/-- **Theorem 5.3 (Convolve+Noise Measurement Model Uniqueness)**:
    If `supp(F(k))^c = ∅` (i.e. `∀ ω, F(k)(ω) ≠ 0`) and `supp(F(p_θ))^c = ∅`
    (i.e. `∀ ω, F(p_θ)(ω) ≠ 0`), then there is a unique underlying distribution `p_x`
    that induces the Convolve+Noise measurement distribution `p_y = (k * ·)_#(p_x) * p_θ`. -/
theorem convolve_noise_uniqueness {Sig : Type u1} {Dens : Type u2} {Freq : Type u3}
    {C : Type u4} [NoZeroDivisorsMul C] [Nonempty Sig]
    (M : FourierDeconvModel Sig Dens Freq C) (k : Sig) (p_theta : Dens)
    (hk : ∀ ω, M.FT_sig k ω ≠ 0)
    (hθ : ∀ ω, M.FT_dens p_theta ω ≠ 0)
    (p1 p2 : Dens)
    (hy : M.convolveNoiseMap k p_theta p1 = M.convolveNoiseMap k p_theta p2) :
    p1 = p2 := by
  unfold FourierDeconvModel.convolveNoiseMap at hy
  have hz : M.pushforward (M.convSig k) p1 = M.pushforward (M.convSig k) p2 :=
    noise_convolution_injective M p_theta hθ _ _ hy
  have hsig_inj := signal_convolution_injective M k hk
  obtain ⟨h_inv, hinv⟩ := exists_left_inverse_of_injective (M.convSig k) hsig_inj
  exact pushforward_injective_of_left_inverse M (M.convSig k) h_inv hinv p1 p2 hz

/-- **Remark after Theorem 5.3 (Generalized Invertible Transform + Additive Noise)**:
    For ANY deterministic transform `h : Sig → Sig` with left inverse `h_inv` (replacing
    convolution by `k`) and any additive noise `p_θ` with nowhere-vanishing Fourier
    transform `F(p_θ)`, the measurement distribution `h_#(p_x) * p_θ` uniquely determines `p_x`. -/
theorem invertible_transform_noise_uniqueness {Sig : Type u1} {Dens : Type u2} {Freq : Type u3}
    {C : Type u4} [NoZeroDivisorsMul C]
    (M : FourierDeconvModel Sig Dens Freq C)
    (h h_inv : Sig → Sig) (hinv : ∀ x, h_inv (h x) = x)
    (p_theta : Dens) (hθ : ∀ ω, M.FT_dens p_theta ω ≠ 0)
    (p1 p2 : Dens)
    (hy : M.convDens (M.pushforward h p1) p_theta = M.convDens (M.pushforward h p2) p_theta) :
    p1 = p2 := by
  have hz : M.pushforward h p1 = M.pushforward h p2 :=
    noise_convolution_injective M p_theta hθ _ _ hy
  exact pushforward_injective_of_left_inverse M h h_inv hinv p1 p2 hz

/-- **Corollary (Theorem 5.3 + Lemma 5.1)**:
    Under Convolve+Noise with nowhere-vanishing `F(k)` and `F(p_θ)`, an AmbientGAN
    generator is optimal if and only if `p_x^g = p_x^r`. -/
theorem ambientGAN_convolve_noise_recovery {Sig : Type u1} {Dens : Type u2} {Freq : Type u3}
    {C : Type u4} [NoZeroDivisorsMul C] [Nonempty Sig]
    (M : FourierDeconvModel Sig Dens Freq C) (k : Sig) (p_theta : Dens)
    (hk : ∀ ω, M.FT_sig k ω ≠ 0) (hθ : ∀ ω, M.FT_dens p_theta ω ≠ 0)
    (IsOptimalG : Dens → Dens → Prop)
    (hGoodfellow : ∀ pr_y pg_y, IsOptimalG pr_y pg_y ↔ pg_y = pr_y)
    (pr_x pg_x : Dens) :
    IsOptimalG (M.convolveNoiseMap k p_theta pr_x) (M.convolveNoiseMap k p_theta pg_x) ↔
      pg_x = pr_x :=
  ambientGAN_lemma_5_1_abstract (M.convolveNoiseMap k p_theta) IsOptimalG hGoodfellow pr_x
    (fun px h => convolve_noise_uniqueness M k p_theta hk hθ px pr_x h) pg_x

end ConvolveNoiseAbstract

section ConcreteZ2Instantiation

variable {K : Type u} [OrderedField K]

/-- Circular convolution on `ℤ/2ℤ` (`Fin 2 → K`). -/
def circConv2 (f g : Fin 2 → K) : Fin 2 → K
  | ⟨0, _⟩ => f ⟨0, by omega⟩ * g ⟨0, by omega⟩ + f ⟨1, by omega⟩ * g ⟨1, by omega⟩
  | ⟨1, _⟩ => f ⟨0, by omega⟩ * g ⟨1, by omega⟩ + f ⟨1, by omega⟩ * g ⟨0, by omega⟩

/-- 2-point Discrete Fourier Transform (Walsh–Hadamard) on `ℤ/2ℤ`. -/
def dft2 (f : Fin 2 → K) : Fin 2 → K
  | ⟨0, _⟩ => f ⟨0, by omega⟩ + f ⟨1, by omega⟩
  | ⟨1, _⟩ => f ⟨0, by omega⟩ - f ⟨1, by omega⟩

theorem dft2_circConv2 (f g : Fin 2 → K) (ω : Fin 2) :
    dft2 (circConv2 f g) ω = dft2 f ω * dft2 g ω := by
  match ω with
  | ⟨0, _⟩ =>
    simp only [dft2, circConv2]
    rw [OrderedField.left_distrib, right_distrib, right_distrib]
    have aux : ∀ a0 a1 b0 b1 : K,
        (a0 * b0 + a1 * b1) + (a0 * b1 + a1 * b0) =
        (a0 * b0 + a1 * b0) + (a0 * b1 + a1 * b1) := by
      intro a0 a1 b0 b1
      calc (a0 * b0 + a1 * b1) + (a0 * b1 + a1 * b0)
          = a0 * b0 + (a1 * b1 + (a0 * b1 + a1 * b0)) := OrderedField.add_assoc _ _ _
        _ = a0 * b0 + ((a0 * b1 + a1 * b0) + a1 * b1) := by rw [OrderedField.add_comm (a1 * b1)]
        _ = a0 * b0 + (a0 * b1 + (a1 * b0 + a1 * b1)) := by rw [OrderedField.add_assoc]
        _ = (a0 * b0 + a0 * b1) + (a1 * b0 + a1 * b1) := (OrderedField.add_assoc _ _ _).symm
        _ = (a0 * b0 + a1 * b0) + (a0 * b1 + a1 * b1) := by
              rw [OrderedField.add_assoc (a0 * b0), ← OrderedField.add_assoc (a0 * b1),
                  OrderedField.add_comm (a0 * b1) (a1 * b0), OrderedField.add_assoc (a1 * b0),
                  ← OrderedField.add_assoc (a0 * b0)]
    exact aux (f ⟨0, by omega⟩) (f ⟨1, by omega⟩) (g ⟨0, by omega⟩) (g ⟨1, by omega⟩)
  | ⟨1, _⟩ =>
    simp only [dft2, circConv2]
    rw [mul_sub, sub_mul, sub_mul]
    have aux : ∀ p q r s : K, (p + q) - (r + s) = (p - s) - (r - q) := by
      intro p q r s
      rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
          OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
          neg_add, neg_add, neg_neg]
      calc (p + q) + (-r + -s)
          = p + (q + (-r + -s)) := OrderedField.add_assoc _ _ _
        _ = p + ((-r + -s) + q) := by rw [OrderedField.add_comm q]
        _ = p + (-r + (-s + q)) := by rw [OrderedField.add_assoc]
        _ = p + (-r + (q + -s)) := by rw [OrderedField.add_comm (-s) q]
        _ = p + ((-r + q) + -s) := by rw [OrderedField.add_assoc]
        _ = p + (-s + (-r + q)) := by rw [OrderedField.add_comm (-r + q) (-s)]
        _ = (p + -s) + (-r + q) := (OrderedField.add_assoc _ _ _).symm
    exact aux (f ⟨0, by omega⟩ * g ⟨0, by omega⟩) (f ⟨1, by omega⟩ * g ⟨1, by omega⟩)
      (f ⟨0, by omega⟩ * g ⟨1, by omega⟩) (f ⟨1, by omega⟩ * g ⟨0, by omega⟩)
  | ⟨n + 2, hlt⟩ => omega

theorem dft2_injective (f g : Fin 2 → K) (h : ∀ ω, dft2 f ω = dft2 g ω) : f = g := by
  have h0 : f ⟨0, by omega⟩ + f ⟨1, by omega⟩ = g ⟨0, by omega⟩ + g ⟨1, by omega⟩ := h ⟨0, by omega⟩
  have h1 : f ⟨0, by omega⟩ - f ⟨1, by omega⟩ = g ⟨0, by omega⟩ - g ⟨1, by omega⟩ := h ⟨1, by omega⟩
  have hsum : (1 + 1) * f ⟨0, by omega⟩ = (1 + 1) * g ⟨0, by omega⟩ := by
    have hadd : (f ⟨0, by omega⟩ + f ⟨1, by omega⟩) + (f ⟨0, by omega⟩ - f ⟨1, by omega⟩) =
        (g ⟨0, by omega⟩ + g ⟨1, by omega⟩) + (g ⟨0, by omega⟩ - g ⟨1, by omega⟩) := by
      rw [h0, h1]
    have hsimp : ∀ x y : K, (x + y) + (x - y) = (1 + 1) * x := by
      intro x y
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
          OrderedField.add_comm y (x + -y), OrderedField.add_assoc,
          neg_add_cancel, add_zero, right_distrib, OrderedField.one_mul]
    rw [hsimp, hsimp] at hadd
    exact hadd
  have hf0 : f ⟨0, by omega⟩ = g ⟨0, by omega⟩ :=
    NoZeroDivisorsMul.mul_left_cancel_of_ne_zero (Ne.symm (ne_of_lt (two_pos (K := K)))) hsum
  have hf1 : f ⟨1, by omega⟩ = g ⟨1, by omega⟩ := by
    rw [hf0] at h0
    exact add_left_cancel h0
  funext i
  match i with
  | ⟨0, _⟩ => exact hf0
  | ⟨1, _⟩ => exact hf1
  | ⟨n + 2, hlt⟩ => omega

/-- Group addition on `ℤ/2ℤ` (`Fin 2`). -/
def addZ2 (a b : Fin 2) : Fin 2 := ⟨(a.val + b.val) % 2, Nat.mod_lt _ (by omega)⟩

/-- Character `χ_ω(a) = (-1)^{a · ω}` on `ℤ/2ℤ`. -/
def charZ2 (a ω : Fin 2) : K :=
  if a.val = 1 ∧ ω.val = 1 then -(1 : K) else 1

theorem charZ2_addZ2 (a b ω : Fin 2) :
    charZ2 (K := K) (addZ2 a b) ω = charZ2 a ω * charZ2 b ω := by
  match a, b, ω with
  | ⟨0, _⟩, ⟨0, _⟩, ⟨0, _⟩ => simp [charZ2, addZ2, mul_one]
  | ⟨0, _⟩, ⟨0, _⟩, ⟨1, _⟩ => simp [charZ2, addZ2, mul_one]
  | ⟨0, _⟩, ⟨1, _⟩, ⟨0, _⟩ => simp [charZ2, addZ2, mul_one]
  | ⟨0, _⟩, ⟨1, _⟩, ⟨1, _⟩ => simp [charZ2, addZ2, OrderedField.one_mul]
  | ⟨1, _⟩, ⟨0, _⟩, ⟨0, _⟩ => simp [charZ2, addZ2, mul_one]
  | ⟨1, _⟩, ⟨0, _⟩, ⟨1, _⟩ => simp [charZ2, addZ2, mul_one]
  | ⟨1, _⟩, ⟨1, _⟩, ⟨0, _⟩ => simp [charZ2, addZ2, mul_one]
  | ⟨1, _⟩, ⟨1, _⟩, ⟨1, _⟩ => simp [charZ2, addZ2, neg_mul_neg, mul_one]

theorem charZ2_injective (a b : Fin 2) (h : ∀ ω, charZ2 (K := K) a ω = charZ2 b ω) : a = b := by
  have h1 := h ⟨1, by omega⟩
  match a, b with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ =>
    simp only [charZ2, Nat.zero_ne_one, false_and, ↓reduceIte, and_self] at h1
    exfalso
    have h2 : (1 : K) + 1 = 0 := by
      have hadd : (1 : K) + 1 = -(1 : K) + 1 := congrArg (· + (1 : K)) h1
      rw [neg_add_cancel] at hadd
      exact hadd
    exact Ne.symm (ne_of_lt (two_pos (K := K))) h2
  | ⟨1, _⟩, ⟨0, _⟩ =>
    simp only [charZ2, Nat.zero_ne_one, false_and, ↓reduceIte, and_self] at h1
    exfalso
    have h2 : (1 : K) + 1 = 0 := by
      have hadd : (1 : K) + 1 = -(1 : K) + 1 := congrArg (· + (1 : K)) h1.symm
      rw [neg_add_cancel] at hadd
      exact hadd
    exact Ne.symm (ne_of_lt (two_pos (K := K))) h2

/-- Pushforward of a density on `Fin 2` along `h : Fin 2 → Fin 2`. -/
def pushforwardZ2 (h : Fin 2 → Fin 2) (p : Fin 2 → K) : Fin 2 → K :=
  fun y => finSum (fun x : Fin 2 => if h x = y then p x else 0)

theorem pushforwardZ2_id (p : Fin 2 → K) : pushforwardZ2 id p = p := by
  funext y
  unfold pushforwardZ2
  rw [finSum_single y]
  · simp
  · intro x hx; simp [hx]

theorem pushforwardZ2_comp (g h : Fin 2 → Fin 2) (p : Fin 2 → K) :
    pushforwardZ2 (fun x => g (h x)) p = pushforwardZ2 g (pushforwardZ2 h p) := by
  funext y
  unfold pushforwardZ2
  symm
  have hpush : finSum (fun z : Fin 2 =>
      if g z = y then finSum (fun x : Fin 2 => if h x = z then p x else 0) else 0) =
      finSum (fun z : Fin 2 =>
        finSum (fun x : Fin 2 => if g z = y then (if h x = z then p x else 0) else 0)) := by
    apply finSum_congr
    intro z
    by_cases hgz : g z = y
    · simp [hgz]
    · simp [hgz, finSum_zero_fn]
  rw [hpush, finSum_swap]
  apply finSum_congr
  intro x
  rw [finSum_single (h x)]
  · simp
  · intro z hz
    have hne : h x ≠ z := Ne.symm hz
    by_cases hgz : g z = y <;> simp [hgz, hne]

/-- Concrete non-vacuity witness: `FourierDeconvModel` instantiated on `ℤ/2ℤ`
    with character transform, circular convolution, 2-point DFT, and genuine
    pushforward of densities over any `OrderedField K`. -/
def z2FourierDeconvModel :
    FourierDeconvModel (Fin 2) (Fin 2 → K) (Fin 2) K where
  convSig := addZ2
  FT_sig := charZ2
  FT_sig_conv := charZ2_addZ2
  FT_sig_injective := charZ2_injective
  convDens := circConv2
  FT_dens := dft2
  FT_dens_conv := dft2_circConv2
  FT_dens_injective := dft2_injective
  pushforward := pushforwardZ2
  pushforward_comp := pushforwardZ2_comp
  pushforward_id := pushforwardZ2_id

end ConcreteZ2Instantiation

end AmbientGAN
