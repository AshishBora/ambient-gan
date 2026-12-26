/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Formalization of Theorem 5.4 (Part 2 — Finite-Sample Complexity):
1. Uniform empirical frequency concentration via finite union bound + Hoeffding inequality.
2. General discrete invertible transition matrix sample complexity (Appendix A.10.4, p. 15,
   using the rigorous minimum singular value bound `‖A⁻¹ v‖₂ ≤ (1/σ) ‖v‖₂`).
3. Block-Pixels finite-sample complexity combining Lemma 10.1, Hoeffding + union bound,
   and our exact unconditional TV stability bound `d_TV(p_x^g, p_x^r) ≤ ((1+p)/(1-p))^n d_TV(p_y^g, p_y^r)`.
4. End-to-end population consistency corollary (Theorem 5.4 Part 1 + Lemma 5.1).
-/
import AmbientGAN.BlockPixels

namespace AmbientGAN

section SampleComplexity

variable {K : Type u} [ExpLogField K]

/-- Standard two-sided Hoeffding concentration bound for empirical bin frequencies
    of `s` IID samples from `pr_y : FinDist K t`:
    `P(|p̂^r_y(j) - p^r_y(j)| ≥ τ) ≤ 2 exp(-2 s τ²)`. -/
def EmpiricalHoeffdingBound {Ω : Type v} {t s : Nat} (hs : 0 < s)
    (P : ProbModel K Ω) (dataset : Ω → Fin s → Fin t) (pr_y : FinDist K t) : Prop :=
  ∀ (j : Fin t) (τ : K), 0 < τ →
    P.prob (fun ω => τ ≤ absVal ((empiricalDist hs (dataset ω)).prob j - pr_y.prob j)) ≤
      (1 + 1) * ExpLogField.expK (-((1 + 1) * natCast s * (τ * τ)))

/-- **Uniform Empirical Concentration Lemma (Union Bound + Hoeffding)**:
    For `t > 0`, `s > 0`, `τ > 0`, `δ > 0`, if
    `2 s τ² ≥ log(2 t / δ)`, then with probability at least `1 - δ` over the dataset,
    every bin satisfies `|p̂^r_y(j) - p^r_y(j)| ≤ τ`. -/
theorem uniform_empirical_concentration {Ω : Type v} {t s : Nat}
    (ht : 0 < t) (hs : 0 < s)
    (P : ProbModel K Ω) (dataset : Ω → Fin s → Fin t) (pr_y : FinDist K t)
    (hHoeff : EmpiricalHoeffdingBound hs P dataset pr_y)
    {τ δ : K} (hτ : 0 < τ) (hδ : 0 < δ)
    (hsample : ExpLogField.logK ((1 + 1) * natCast t / δ) ≤
      (1 + 1) * natCast s * (τ * τ)) :
    1 - δ ≤ P.prob (fun ω =>
      ∀ j : Fin t, absVal ((empiricalDist hs (dataset ω)).prob j - pr_y.prob j) ≤ τ) := by
  have ht_pos : (0 : K) < natCast t := natCast_pos ht
  have h2t_pos : (0 : K) < (1 + 1) * natCast t := mul_pos two_pos ht_pos
  have h2t_ne : (1 + 1 : K) * natCast t ≠ 0 := Ne.symm (ne_of_lt h2t_pos)
  apply P.prob_ge_one_sub_of_compl_le
  -- ¬ (∀ j, |...| ≤ τ) → ∃ j, τ ≤ |...|
  have hcompl_imp : ∀ ω,
      (¬ ∀ j : Fin t, absVal ((empiricalDist hs (dataset ω)).prob j - pr_y.prob j) ≤ τ) →
      ∃ j : Fin t, τ ≤ absVal ((empiricalDist hs (dataset ω)).prob j - pr_y.prob j) := by
    intro ω hnot
    by_cases hex : ∃ j : Fin t, τ ≤ absVal ((empiricalDist hs (dataset ω)).prob j - pr_y.prob j)
    · exact hex
    · exfalso
      apply hnot
      intro j
      by_cases hj : absVal ((empiricalDist hs (dataset ω)).prob j - pr_y.prob j) ≤ τ
      · exact hj
      · exact absurd ⟨j, le_of_lt (lt_of_not_le hj)⟩ hex
  have h1 := P.prob_mono _ _ hcompl_imp
  have h2 := P.prob_finUnion_le (fun j ω =>
    τ ≤ absVal ((empiricalDist hs (dataset ω)).prob j - pr_y.prob j))
  have h3 : finSum (fun j : Fin t =>
      P.prob (fun ω => τ ≤ absVal ((empiricalDist hs (dataset ω)).prob j - pr_y.prob j))) ≤
      finSum (fun _ : Fin t => (1 + 1) * ExpLogField.expK (-((1 + 1) * natCast s * (τ * τ)))) :=
    finSum_le_finSum (fun j => hHoeff j τ hτ)
  rw [finSum_const] at h3
  have h4 : natCast t * ((1 + 1) * ExpLogField.expK (-((1 + 1) * natCast s * (τ * τ)))) =
      ((1 + 1) * natCast t) * ExpLogField.expK (-((1 + 1) * natCast s * (τ * τ))) := by
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm (natCast t) (1 + 1)]
  rw [h4] at h3
  -- exp(-2 s τ²) ≤ exp(-log(2t/δ)) = exp(log(δ/(2t))) = δ/(2t)
  have hexp_le : ExpLogField.expK (-((1 + 1) * natCast s * (τ * τ))) ≤
      δ / ((1 + 1) * natCast t) := by
    have hneg := neg_le_neg hsample
    have hlog_neg : -ExpLogField.logK ((1 + 1) * natCast t / δ) =
        ExpLogField.logK (δ / ((1 + 1) * natCast t)) := by
      rw [logK_div h2t_pos hδ, logK_div hδ h2t_pos, neg_sub]
    rw [hlog_neg] at hneg
    have hmono := ExpLogField.expK_mono _ _ hneg
    rw [ExpLogField.expK_logK _ (div_pos hδ h2t_pos)] at hmono
    exact hmono
  have h5 : ((1 + 1) * natCast t) * ExpLogField.expK (-((1 + 1) * natCast s * (τ * τ))) ≤ δ := by
    have hmul := mul_le_mul_of_nonneg_left hexp_le (le_of_lt h2t_pos)
    have hrhs : ((1 + 1) * natCast t) * (δ / ((1 + 1) * natCast t)) = δ := by
      rw [OrderedField.mul_comm, div_mul_cancel δ h2t_ne]
    rw [hrhs] at hmul
    exact hmul
  exact OrderedField.le_trans _ _ _ (OrderedField.le_trans _ _ _ h1 h2)
    (OrderedField.le_trans _ _ _ h3 h5)

/-- **General Discrete Invertible Transition Matrix Stability (Appendix A.10.4, p. 15)**:
    Let `A : TransitionMatrix K t t` have left inverse `A_inv` satisfying the ℓ₂ operator
    norm bound `σ² · ‖A⁻¹ v‖₂² ≤ ‖v‖₂²` (i.e. `σ_min(A) ≥ σ > 0`).
    If `∀ j, |(A p_x^g)(j) - (A p_x^r)(j)| ≤ σ ε / t`, then `2 d_TV(p_x^g, p_x^r) ≤ ε`. -/
theorem general_matrix_tv_bound {t : Nat} (ht : 0 < t)
    (A : TransitionMatrix K t t) (A_inv : Fin t → Fin t → K)
    (hinv : ∀ v : Fin t → K, matVec A_inv (matVec A.entry v) = v)
    {σ ε : K} (hσ : 0 < σ) (hε : 0 < ε)
    (hspec : ∀ v : Fin t → K, (σ * σ) * l2NormSq (matVec A_inv v) ≤ l2NormSq v)
    (pg_x pr_x : FinDist K t)
    (hclose : ∀ j : Fin t,
      absVal ((A.pushforward pg_x).prob j - (A.pushforward pr_x).prob j) ≤
        σ * ε / natCast t) :
    (1 + 1) * tvDist pg_x pr_x ≤ ε := by
  have ht_pos : (0 : K) < natCast t := natCast_pos ht
  have ht_ne : (natCast t : K) ≠ 0 := Ne.symm (ne_of_lt ht_pos)
  have hσ_ne : σ ≠ 0 := Ne.symm (ne_of_lt hσ)
  let dy : Fin t → K := fun j => (A.pushforward pg_x).prob j - (A.pushforward pr_x).prob j
  let dx : Fin t → K := fun i => pg_x.prob i - pr_x.prob i
  have hdx_eq : dx = matVec A_inv dy := by
    funext i
    rw [matVec_sub]
    have h1 := congrFun (hinv pg_x.prob) i
    have h2 := congrFun (hinv pr_x.prob) i
    show pg_x.prob i - pr_x.prob i = matVec A_inv (A.pushforward pg_x).prob i -
      matVec A_inv (A.pushforward pr_x).prob i
    rw [← h1, ← h2]; rfl
  -- Bound ‖dy‖₂² ≤ t * (σ ε / t)² = σ² ε² / t
  have hdy_l2 : l2NormSq dy ≤ (σ * σ) * (ε * ε) / natCast t := by
    unfold l2NormSq
    have hterm : ∀ j : Fin t, dy j * dy j ≤ (σ * ε / natCast t) * (σ * ε / natCast t) := by
      intro j
      rw [← absVal_sq (dy j)]
      exact mul_le_mul (hclose j) (hclose j) (absVal_nonneg _)
        (div_nonneg (OrderedField.mul_nonneg _ _ (le_of_lt hσ) (le_of_lt hε)) ht_pos)
    have hsum := finSum_le_finSum hterm
    rw [finSum_const] at hsum
    have hsimp : natCast t * ((σ * ε / natCast t) * (σ * ε / natCast t)) =
        (σ * σ) * (ε * ε) / natCast t := by
      rw [div_mul_div (hb := ht_ne) (hd := ht_ne)]
      have hnum : (σ * ε) * (σ * ε) = (σ * σ) * (ε * ε) := by
        rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc ε,
            OrderedField.mul_comm ε σ, OrderedField.mul_assoc σ,
            ← OrderedField.mul_assoc σ]
      rw [hnum]
      -- t * (N / (t * t)) = N / t
      have hmul_eq : (natCast t * (((σ * σ) * (ε * ε)) / (natCast t * natCast t))) * natCast t =
          (((σ * σ) * (ε * ε)) / natCast t) * natCast t := by
        calc (natCast t * (((σ * σ) * (ε * ε)) / (natCast t * natCast t))) * natCast t
            = (((σ * σ) * (ε * ε)) / (natCast t * natCast t)) * (natCast t * natCast t) := by
                rw [OrderedField.mul_comm (natCast t), OrderedField.mul_assoc]
          _ = (σ * σ) * (ε * ε) := div_mul_cancel _ (mul_ne_zero ht_ne ht_ne)
          _ = (((σ * σ) * (ε * ε)) / natCast t) * natCast t := (div_mul_cancel _ ht_ne).symm
      have hcan : (natCast t * (((σ * σ) * (ε * ε)) / (natCast t * natCast t)) * natCast t) *
          (natCast t : K)⁻¹ =
          (((σ * σ) * (ε * ε)) / natCast t * natCast t) * (natCast t : K)⁻¹ :=
        congrArg (· * (natCast t : K)⁻¹) hmul_eq
      rw [OrderedField.mul_assoc (natCast t * (((σ * σ) * (ε * ε)) / (natCast t * natCast t))),
          OrderedField.mul_assoc (((σ * σ) * (ε * ε)) / natCast t),
          OrderedField.mul_inv_cancel _ ht_ne, mul_one, mul_one] at hcan
      exact hcan
    rw [hsimp] at hsum
    exact hsum
  -- Bound ‖dx‖₂² ≤ ε² / t using hspec
  have hdx_l2 : l2NormSq dx ≤ (ε * ε) / natCast t := by
    rw [hdx_eq]
    have h1 := OrderedField.le_trans _ _ _ (hspec dy) hdy_l2
    have hσ2_pos : 0 < σ * σ := mul_pos hσ hσ
    have hmul := mul_le_mul_of_nonneg_left h1 (le_of_lt (inv_pos hσ2_pos))
    rw [← OrderedField.mul_assoc, inv_mul_cancel (mul_ne_zero hσ_ne hσ_ne),
        OrderedField.one_mul, mul_div_assoc, ← OrderedField.mul_assoc,
        inv_mul_cancel (mul_ne_zero hσ_ne hσ_ne), OrderedField.one_mul] at hmul
    exact hmul
  -- Cauchy-Schwarz: (2 d_TV)² = ‖dx‖₁² ≤ t · ‖dx‖₂² ≤ ε²
  have htv_sq : ((1 + 1) * tvDist pg_x pr_x) * ((1 + 1) * tvDist pg_x pr_x) ≤ ε * ε := by
    rw [two_mul_tvDist]
    have hcs := l1_sq_le_n_mul_l2_sq dx
    have hmul := mul_le_mul_of_nonneg_left hdx_l2 (le_of_lt ht_pos)
    have hrhs : natCast t * ((ε * ε) / natCast t) = ε * ε := by
      rw [OrderedField.mul_comm, div_mul_cancel (ε * ε) ht_ne]
    rw [hrhs] at hmul
    exact OrderedField.le_trans _ _ _ hcs hmul
  -- From a² ≤ ε² with a ≥ 0, ε > 0, deduce a ≤ ε
  by_cases hle : (1 + 1) * tvDist pg_x pr_x ≤ ε
  · exact hle
  · exfalso
    have hgt : ε < (1 + 1) * tvDist pg_x pr_x := lt_of_not_le hle
    have hsq_lt : ε * ε < ((1 + 1) * tvDist pg_x pr_x) * ((1 + 1) * tvDist pg_x pr_x) :=
      lt_trans (mul_lt_mul_of_pos_left hgt hε)
        (mul_lt_mul_of_pos_right hgt (lt_trans hε hgt))
    exact not_lt_of_le htv_sq hsq_lt

/-- **General Invertible Transition Matrix Sample Complexity (Appendix A.10.4, p. 15)**:
    Combining Lemma 10.1, Hoeffding + union bound, and `general_matrix_tv_bound`:
    if `s ≥ (t² / (2 σ² ε²)) log(2 t / δ)`, then with probability `≥ 1 - δ`, every
    optimal empirical AmbientGAN generator satisfies `d_TV(p_x^g, p_x^r) ≤ ε`. -/
theorem general_matrix_sample_complexity {Ω : Type v} {t s : Nat}
    (ht : 0 < t) (hs : 0 < s)
    (A : TransitionMatrix K t t) (A_inv : Fin t → Fin t → K)
    (hinv : ∀ v : Fin t → K, matVec A_inv (matVec A.entry v) = v)
    (P : ProbModel K Ω) (dataset : Ω → Fin s → Fin t) (pr_x : FinDist K t)
    (hHoeff : EmpiricalHoeffdingBound hs P dataset (A.pushforward pr_x))
    {σ ε δ : K} (hσ : 0 < σ) (hε : 0 < ε) (hδ : 0 < δ)
    (hspec : ∀ v : Fin t → K, (σ * σ) * l2NormSq (matVec A_inv v) ≤ l2NormSq v)
    (hsample : ExpLogField.logK ((1 + 1) * natCast t / δ) ≤
      (1 + 1) * natCast s * ((σ * ε / natCast t) * (σ * ε / natCast t))) :
    1 - δ ≤ P.prob (fun ω =>
      ∀ pg_x : FinDist K t,
        vanillaGANObjective (empiricalDist hs (dataset ω)) (A.pushforward pg_x)
          (optimalDiscriminator (empiricalDist hs (dataset ω)) (A.pushforward pg_x)) =
          -ExpLogField.logK ((1 + 1 : K) * (1 + 1)) →
        tvDist pg_x pr_x ≤ ε) := by
  have hτ : 0 < σ * ε / natCast t := div_pos (mul_pos hσ hε) (natCast_pos ht)
  have hconc := uniform_empirical_concentration ht hs P dataset (A.pushforward pr_x)
    hHoeff hτ hδ hsample
  refine OrderedField.le_trans _ _ _ hconc (P.prob_mono _ _ ?_)
  intro ω hclose pg_x hopt
  have hmatch : A.pushforward pg_x = empiricalDist hs (dataset ω) :=
    (empirical_gan_lemma_10_1 hs (dataset ω) (A.pushforward pg_x)).2.mp hopt
  have h2tv : (1 + 1) * tvDist pg_x pr_x ≤ ε := by
    apply general_matrix_tv_bound ht A A_inv hinv hσ hε hspec pg_x pr_x
    intro j
    rw [hmatch]
    exact hclose j
  -- tvDist pg_x pr_x ≤ (1 + 1) * tvDist pg_x pr_x ≤ ε
  have hle2 : tvDist pg_x pr_x ≤ (1 + 1) * tvDist pg_x pr_x := by
    rw [right_distrib, OrderedField.one_mul]
    have := OrderedField.add_le_add_left 0 (tvDist pg_x pr_x) (tvDist pg_x pr_x)
      (tvDist_nonneg pg_x pr_x)
    rw [add_zero] at this
    exact this
  exact OrderedField.le_trans _ _ _ hle2 h2tv

/-- **Theorem 5.4 (Part 2 — Block-Pixels Finite-Sample Complexity)**:
    Assume each of `n` image pixels takes values in a finite set `P = Fin (m + 1)`
    with `0 ∈ P`, and pixels are independently blocked with probability `p ∈ [0, 1)`.
    Let `t = |P|^n = (m + 1)^n` and `L = ((1 + p) / (1 - p))^n` be the exact ℓ₁
    stability factor of `A⁻¹`.
    For any `ε > 0`, `δ > 0`, given `s > 0` IID measurement samples satisfying
    `2 s (2 ε / (t L))² ≥ log(2 t / δ)` — i.e.,
    `s ≥ (|P|^{2n} ((1 + p)/(1 - p))^{2n} / (8 ε²)) log(2 |P|^n / δ)` —
    with probability at least `1 - δ` over the dataset, **every** optimal generator `G`
    under the optimal empirical discriminator satisfies `d_TV(p_x^g, p_x^r) ≤ ε`. -/
theorem blockPixels_sample_complexity {Ω : Type v} {m n s : Nat}
    (hs : 0 < s) {p : K} (hp0 : 0 ≤ p) (hp1 : p < 1)
    (P : ProbModel K Ω) (dataset : Ω → Fin s → Fin ((m + 1) ^ n))
    (pr_x : FinDist K ((m + 1) ^ n))
    (hHoeff : EmpiricalHoeffdingBound hs P dataset
      ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pr_x))
    {ε δ : K} (hε : 0 < ε) (hδ : 0 < δ)
    (hsample :
      ExpLogField.logK ((1 + 1) * natCast ((m + 1) ^ n) / δ) ≤
        (1 + 1) * natCast s *
          (((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n)) *
           ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n)))) :
    1 - δ ≤ P.prob (fun ω =>
      ∀ pg_x : FinDist K ((m + 1) ^ n),
        vanillaGANObjective (empiricalDist hs (dataset ω))
          ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pg_x)
          (optimalDiscriminator (empiricalDist hs (dataset ω))
            ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pg_x)) =
          -ExpLogField.logK ((1 + 1 : K) * (1 + 1)) →
        tvDist pg_x pr_x ≤ ε) := by
  have ht : 0 < (m + 1) ^ n := Nat.pow_pos (Nat.zero_lt_succ m)
  have ht_pos : (0 : K) < natCast ((m + 1) ^ n) := natCast_pos ht
  have h1p_pos : 0 < 1 - p := sub_pos.mpr hp1
  have hratio_pos : 0 < (1 + p) / (1 - p) :=
    div_pos (add_pos_of_pos_of_nonneg zero_lt_one hp0) h1p_pos
  have hL_pos : 0 < powK ((1 + p) / (1 - p)) n := powK_pos hratio_pos n
  have hdenom_pos : 0 < natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n :=
    mul_pos ht_pos hL_pos
  have hτ_pos : 0 < (1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n) :=
    div_pos (mul_pos two_pos hε) hdenom_pos
  have hconc := uniform_empirical_concentration ht hs P dataset
    ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pr_x) hHoeff hτ_pos hδ hsample
  refine OrderedField.le_trans _ _ _ hconc (P.prob_mono _ _ ?_)
  intro ω hclose pg_x hopt
  let A : TransitionMatrix K ((m + 1) ^ n) ((m + 1) ^ n) :=
    blockPixelsMatrix hp0 (le_of_lt hp1)
  have hmatch : A.pushforward pg_x = empiricalDist hs (dataset ω) :=
    (empirical_gan_lemma_10_1 hs (dataset ω) (A.pushforward pg_x)).2.mp hopt
  -- Bound d_TV(A pg_x, A pr_x) ≤ ε / L
  have htv_y : tvDist (A.pushforward pg_x) (A.pushforward pr_x) ≤
      ε / powK ((1 + p) / (1 - p)) n := by
    unfold tvDist l1Norm
    rw [hmatch]
    have hsum : finSum (fun j : Fin ((m + 1) ^ n) =>
        absVal ((empiricalDist hs (dataset ω)).prob j - (A.pushforward pr_x).prob j)) ≤
        natCast ((m + 1) ^ n) *
          ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n)) := by
      rw [← finSum_const]
      exact finSum_le_finSum hclose
    have hdiv := div_le_div_of_nonneg_right hsum (two_pos (K := K))
    have hsimp : (natCast ((m + 1) ^ n) *
        ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n))) / (1 + 1) =
        ε / powK ((1 + p) / (1 - p)) n := by
      have ht_ne : (natCast ((m + 1) ^ n) : K) ≠ 0 := Ne.symm (ne_of_lt ht_pos)
      have hL_ne : powK ((1 + p) / (1 - p)) n ≠ 0 := Ne.symm (ne_of_lt hL_pos)
      have h2_ne : (1 + 1 : K) ≠ 0 := Ne.symm (ne_of_lt two_pos)
      have hdenom_ne : natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n ≠ 0 :=
        mul_ne_zero ht_ne hL_ne
      have hmul_eq :
          ((natCast ((m + 1) ^ n) *
            ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n))) / (1 + 1)) *
          ((1 + 1) * powK ((1 + p) / (1 - p)) n) =
          (ε / powK ((1 + p) / (1 - p)) n) * ((1 + 1) * powK ((1 + p) / (1 - p)) n) := by
        calc ((natCast ((m + 1) ^ n) *
                ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n))) / (1 + 1)) *
              ((1 + 1) * powK ((1 + p) / (1 - p)) n)
            = (((natCast ((m + 1) ^ n) *
                ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n))) / (1 + 1)) *
                (1 + 1)) * powK ((1 + p) / (1 - p)) n := (OrderedField.mul_assoc _ _ _).symm
          _ = (natCast ((m + 1) ^ n) *
                ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n))) *
                powK ((1 + p) / (1 - p)) n := by rw [div_mul_cancel _ h2_ne]
          _ = ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n)) *
                (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n) := by
                rw [OrderedField.mul_comm (natCast ((m + 1) ^ n)), OrderedField.mul_assoc]
          _ = (1 + 1) * ε := div_mul_cancel _ hdenom_ne
          _ = (1 + 1) * ((ε / powK ((1 + p) / (1 - p)) n) * powK ((1 + p) / (1 - p)) n) := by
                rw [div_mul_cancel ε hL_ne]
          _ = (ε / powK ((1 + p) / (1 - p)) n) * ((1 + 1) * powK ((1 + p) / (1 - p)) n) := by
                rw [← OrderedField.mul_assoc,
                    OrderedField.mul_comm (1 + 1) (ε / powK ((1 + p) / (1 - p)) n),
                    OrderedField.mul_assoc]
      have hcan := congrArg (· * ((1 + 1) * powK ((1 + p) / (1 - p)) n)⁻¹) hmul_eq
      dsimp only at hcan
      rw [OrderedField.mul_assoc
            (natCast ((m + 1) ^ n) *
              ((1 + 1) * ε / (natCast ((m + 1) ^ n) * powK ((1 + p) / (1 - p)) n)) / (1 + 1)),
          OrderedField.mul_assoc (ε / powK ((1 + p) / (1 - p)) n),
          OrderedField.mul_inv_cancel _ (mul_ne_zero h2_ne hL_ne), mul_one, mul_one] at hcan
      exact hcan
    rw [hsimp] at hdiv
    exact hdiv
  have hstab := blockPixels_tvDist_stability hp0 hp1 pg_x pr_x
  have hmul := mul_le_mul_of_nonneg_left htv_y (le_of_lt hL_pos)
  have hrhs : powK ((1 + p) / (1 - p)) n * (ε / powK ((1 + p) / (1 - p)) n) = ε := by
    rw [OrderedField.mul_comm, div_mul_cancel ε (Ne.symm (ne_of_lt hL_pos))]
  rw [hrhs] at hmul
  exact OrderedField.le_trans _ _ _ hstab hmul

/-- **Corollary (Theorem 5.4 Part 1 + Lemma 5.1 — Population Block-Pixels Recovery)**:
    For the Block-Pixels measurement model with `p ∈ [0, 1)`, under the optimal
    discriminator `D*`, an AmbientGAN generator `p_x^g` is optimal if and only if
    `p_x^g = p_x^r`. -/
theorem ambientGAN_blockPixels_recovery {m n : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p < 1)
    (pr_x pg_x : FinDist K ((m + 1) ^ n)) :
    vanillaGANObjective
      ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pr_x)
      ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pg_x)
      (optimalDiscriminator
        ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pr_x)
        ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pg_x)) =
      -ExpLogField.logK ((1 + 1 : K) * (1 + 1)) ↔ pg_x = pr_x :=
  ambientGAN_lemma_5_1 (blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pr_x
    (fun px h => blockPixels_uniqueness hp0 hp1 px pr_x h) pg_x

end SampleComplexity

end AmbientGAN
