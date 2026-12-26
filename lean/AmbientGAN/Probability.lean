/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Discrete probability distributions, total variation distance, stochastic
transition matrices, empirical distributions, and finite union bounds.
-/
import AmbientGAN.Algebra

namespace AmbientGAN

section DiscreteProbability

variable {K : Type u} [OrderedField K]

/-- A discrete probability distribution over `Fin t` with values in `K`. -/
structure FinDist (K : Type u) [OrderedField K] (t : Nat) where
  prob : Fin t → K
  nonneg : ∀ i, 0 ≤ prob i
  sum_one : finSum prob = 1

theorem FinDist.ext {t : Nat} {p q : FinDist K t} (h : ∀ i, p.prob i = q.prob i) : p = q := by
  cases p; cases q
  simp only [FinDist.mk.injEq]
  funext i
  exact h i

theorem FinDist.prob_le_one {t : Nat} (p : FinDist K t) (i : Fin t) : p.prob i ≤ 1 := by
  rw [← p.sum_one]
  have h1 : finSum (fun j : Fin t => if j = i then p.prob i else 0) = p.prob i := by
    rw [finSum_single i (fun j => if j = i then p.prob i else 0)]
    · simp
    · intro j hj; simp [hj]
  rw [← h1]
  apply finSum_le_finSum
  intro j
  by_cases hj : j = i
  · subst hj; simp; exact OrderedField.le_refl _
  · simp [hj]; exact p.nonneg j

/-- L1 norm of a vector over `Fin t`. -/
noncomputable def l1Norm {t : Nat} (v : Fin t → K) : K :=
  finSum (fun i => absVal (v i))

/-- Squared L2 norm of a vector over `Fin t`. -/
def l2NormSq {t : Nat} (v : Fin t → K) : K :=
  finSum (fun i => v i * v i)

/-- Total variation distance between two discrete distributions:
    `d_TV(p, q) = (1/2) ∑_i |p(i) - q(i)|`. -/
noncomputable def tvDist {t : Nat} (p q : FinDist K t) : K :=
  l1Norm (fun i => p.prob i - q.prob i) / (1 + 1)

theorem two_mul_tvDist {t : Nat} (p q : FinDist K t) :
    (1 + 1) * tvDist p q = l1Norm (fun i => p.prob i - q.prob i) := by
  unfold tvDist
  rw [OrderedField.mul_comm, div_mul_cancel _ (Ne.symm (ne_of_lt (two_pos (K := K))))]

theorem tvDist_nonneg {t : Nat} (p q : FinDist K t) : 0 ≤ tvDist p q := by
  unfold tvDist l1Norm
  exact div_nonneg (finSum_nonneg (fun i => absVal_nonneg _)) two_pos

theorem tvDist_self {t : Nat} (p : FinDist K t) : tvDist p p = 0 := by
  unfold tvDist l1Norm
  have h : finSum (fun i : Fin t => absVal (p.prob i - p.prob i)) = 0 := by
    calc finSum (fun i : Fin t => absVal (p.prob i - p.prob i))
        = finSum (fun _ : Fin t => (0 : K)) := finSum_congr (fun i => by rw [sub_self, absVal_zero])
      _ = 0 := finSum_zero_fn t
  rw [h, zero_div]

theorem tvDist_comm {t : Nat} (p q : FinDist K t) : tvDist p q = tvDist q p := by
  unfold tvDist l1Norm
  congr 1
  exact finSum_congr (fun i => absVal_sub_comm _ _)

theorem tvDist_eq_zero_iff {t : Nat} (p q : FinDist K t) : tvDist p q = 0 ↔ p = q := by
  constructor
  · intro h
    have h2 : l1Norm (fun i => p.prob i - q.prob i) = 0 := by
      rw [← two_mul_tvDist, h, mul_zero]
    unfold l1Norm at h2
    have hall := (finSum_eq_zero_iff_of_nonneg (fun i => absVal_nonneg _)).mp h2
    apply FinDist.ext
    intro i
    have hsub : p.prob i - q.prob i = 0 := absVal_eq_zero.mp (hall i)
    have hadd : (p.prob i - q.prob i) + q.prob i = 0 + q.prob i :=
      congrArg (· + q.prob i) hsub
    rw [sub_add_cancel, OrderedField.zero_add] at hadd
    exact hadd
  · intro h; rw [h]; exact tvDist_self q

/-- A column-stochastic transition matrix `A ∈ K^{m × n}`, where `entry i j` is the
    probability of observing measurement `i` given true sample `j`. -/
structure TransitionMatrix (K : Type u) [OrderedField K] (m n : Nat) where
  entry : Fin m → Fin n → K
  nonneg : ∀ i j, 0 ≤ entry i j
  col_sum_one : ∀ j, finSum (fun i => entry i j) = 1

/-- Matrix-vector product `(A v)_i = ∑_j A_{ij} v_j`. -/
def matVec {m n : Nat} (A : Fin m → Fin n → K) (v : Fin n → K) : Fin m → K :=
  fun i => finSum (fun j => A i j * v j)

theorem matVec_sub {m n : Nat} (A : Fin m → Fin n → K) (u v : Fin n → K) :
    ∀ i, matVec A (fun j => u j - v j) i = matVec A u i - matVec A v i := by
  intro i
  unfold matVec
  rw [← finSum_sub]
  exact finSum_congr (fun j => mul_sub _ _ _)

/-- Induced measurement distribution `p_y = A p_x`. -/
def TransitionMatrix.pushforward {m n : Nat} (A : TransitionMatrix K m n)
    (px : FinDist K n) : FinDist K m where
  prob := matVec A.entry px.prob
  nonneg := fun i => finSum_nonneg (fun j => OrderedField.mul_nonneg _ _ (A.nonneg i j) (px.nonneg j))
  sum_one := by
    unfold matVec
    rw [finSum_swap]
    calc finSum (fun j => finSum (fun i => A.entry i j * px.prob j))
        = finSum (fun j => finSum (fun i => A.entry i j) * px.prob j) :=
          finSum_congr (fun j => finSum_mul_right _ _)
      _ = finSum (fun j => 1 * px.prob j) :=
          finSum_congr (fun j => by rw [A.col_sum_one j])
      _ = finSum px.prob := finSum_congr (fun j => OrderedField.one_mul _)
      _ = 1 := px.sum_one

/-- Indicator function `I(y = j)` in `K`. -/
def indicatorK {t : Nat} (y j : Fin t) : K :=
  if y = j then 1 else 0

/-- Empirical distribution `p̂^r_y(j) = (1/s) ∑_{k=1}^s I(y_k = j)` for a dataset
    `samples : Fin s → Fin t` with `s > 0`. -/
def empiricalDist {t s : Nat} (hs : 0 < s) (samples : Fin s → Fin t) : FinDist K t where
  prob := fun j => finSum (fun k : Fin s => indicatorK (samples k) j) / natCast s
  nonneg := fun j => by
    apply div_nonneg _ (natCast_pos hs)
    apply finSum_nonneg
    intro k
    unfold indicatorK
    by_cases h : samples k = j
    · simp [h]; exact zero_le_one
    · simp [h]; exact OrderedField.le_refl 0
  sum_one := by
    have hs_pos : (0 : K) < natCast s := natCast_pos hs
    have hs_ne : (natCast s : K) ≠ 0 := Ne.symm (ne_of_lt hs_pos)
    have hdiv : finSum (fun j : Fin t =>
        finSum (fun k : Fin s => indicatorK (K := K) (samples k) j) / natCast s) =
        finSum (fun j : Fin t => finSum (fun k : Fin s => indicatorK (K := K) (samples k) j)) / natCast s := by
      rw [OrderedField.div_eq_mul_inv (K := K), ← finSum_mul_right]
      exact finSum_congr (fun j => OrderedField.div_eq_mul_inv (K := K) _ _)
    rw [hdiv, finSum_swap]
    have hinner : ∀ k : Fin s, finSum (fun j : Fin t => indicatorK (K := K) (samples k) j) = 1 := by
      intro k
      rw [finSum_single (samples k) (fun j => indicatorK (K := K) (samples k) j)]
      · unfold indicatorK; simp
      · intro j hj; unfold indicatorK
        have hne : samples k ≠ j := Ne.symm hj
        simp [hne]
    rw [finSum_congr hinner, finSum_const, mul_one, div_self hs_ne]

/-- Empirical risk equivalence (used in Lemma 10.1):
    `(1/s) ∑_{k=1}^s f(y_k) = ∑_{j ∈ [t]} p̂^r_y(j) f(j)`. -/
theorem empirical_expectation_eq {t s : Nat} (hs : 0 < s) (samples : Fin s → Fin t)
    (f : Fin t → K) :
    finSum (fun k : Fin s => f (samples k)) / natCast s =
      finSum (fun j : Fin t => (empiricalDist (K := K) hs samples).prob j * f j) := by
  unfold empiricalDist
  simp only []
  have h1 : finSum (fun j : Fin t =>
      (finSum (fun k : Fin s => indicatorK (samples k) j) / natCast s) * f j) =
      finSum (fun j : Fin t =>
        finSum (fun k : Fin s => indicatorK (samples k) j * f j)) / natCast s := by
    rw [OrderedField.div_eq_mul_inv, ← finSum_mul_right]
    apply finSum_congr
    intro j
    rw [OrderedField.div_eq_mul_inv, OrderedField.mul_assoc,
        OrderedField.mul_comm (natCast s : K)⁻¹ (f j), ← OrderedField.mul_assoc,
        ← finSum_mul_right]
  rw [h1, finSum_swap]
  congr 1
  apply finSum_congr
  intro k
  symm
  rw [finSum_single (samples k) (fun j => indicatorK (samples k) j * f j)]
  · unfold indicatorK; simp [OrderedField.one_mul]
  · intro j hj
    unfold indicatorK
    have hne : samples k ≠ j := Ne.symm hj
    simp [hne, zero_mul]

/-- An abstract probability measure interface over a sample space `Ω` with values in `K`. -/
structure ProbModel (K : Type u) [OrderedField K] (Ω : Type v) where
  prob : (Ω → Prop) → K
  prob_nonneg : ∀ E, 0 ≤ prob E
  prob_le_one : ∀ E, prob E ≤ 1
  prob_false : prob (fun _ => False) = 0
  prob_compl : ∀ E, prob (fun ω => ¬ E ω) = 1 - prob E
  prob_mono : ∀ E F, (∀ ω, E ω → F ω) → prob E ≤ prob F
  prob_union_le : ∀ E F, prob (fun ω => E ω ∨ F ω) ≤ prob E + prob F

/-- Finite union bound over `Fin t`, proved unconditionally from `ProbModel`. -/
theorem ProbModel.prob_finUnion_le {Ω : Type v} (P : ProbModel K Ω) :
    ∀ {t : Nat} (E : Fin t → Ω → Prop),
      P.prob (fun ω => ∃ j, E j ω) ≤ finSum (fun j => P.prob (E j))
  | 0, E => by
    have hle : P.prob (fun ω => ∃ j : Fin 0, E j ω) ≤ P.prob (fun _ => False) :=
      P.prob_mono _ _ (fun _ ⟨j, _⟩ => Fin.elim0 j)
    rw [P.prob_false] at hle
    exact hle
  | t + 1, E => by
    rw [finSum_succ]
    have hsplit : ∀ ω, (∃ j : Fin (t + 1), E j ω) →
        (∃ i : Fin t, E i.castSucc ω) ∨ E (Fin.last t) ω := by
      intro ω ⟨j, hj⟩
      revert hj
      refine Fin.lastCases ?_ ?_ j
      · intro hj; exact Or.inr hj
      · intro i hj; exact Or.inl ⟨i, hj⟩
    have h1 := P.prob_mono _ _ hsplit
    have h2 := P.prob_union_le (fun ω => ∃ i : Fin t, E i.castSucc ω) (E (Fin.last t))
    have ih := ProbModel.prob_finUnion_le P (fun i : Fin t => E i.castSucc)
    exact OrderedField.le_trans _ _ _ (OrderedField.le_trans _ _ _ h1 h2)
      (add_le_add_right ih _)

theorem ProbModel.prob_ge_one_sub_of_compl_le {Ω : Type v} (P : ProbModel K Ω)
    {E : Ω → Prop} {δ : K} (h : P.prob (fun ω => ¬ E ω) ≤ δ) :
    1 - δ ≤ P.prob E := by
  rw [P.prob_compl] at h
  have h1 := add_le_add_right h (P.prob E)
  rw [sub_add_cancel] at h1
  have h2 := add_le_add_right h1 (-δ)
  rw [OrderedField.add_comm δ (P.prob E), OrderedField.add_assoc,
      OrderedField.add_neg_cancel, add_zero, ← OrderedField.sub_eq_add_neg] at h2
  exact h2

/-- Concrete instantiation of `ProbModel` from any finite distribution `FinDist K N`,
    certifying non-vacuity of `ProbModel`. -/
noncomputable def FinDist.toProbModel {N : Nat} (μ : FinDist K N) : ProbModel K (Fin N) where
  prob := fun E => finSum (fun ω => if Classical.propDecidable (E ω) |>.decide then μ.prob ω else 0)
  prob_nonneg := fun E => finSum_nonneg (fun ω => by
    by_cases h : E ω <;> simp [h]
    · exact μ.nonneg ω
    · exact OrderedField.le_refl 0)
  prob_le_one := fun E => by
    rw [← μ.sum_one]
    apply finSum_le_finSum
    intro ω
    by_cases h : E ω <;> simp [h]
    · exact OrderedField.le_refl _
    · exact μ.nonneg ω
  prob_false := by
    calc finSum (fun ω : Fin N =>
            if (Classical.propDecidable False).decide then μ.prob ω else 0)
        = finSum (fun _ : Fin N => (0 : K)) := finSum_congr (fun _ => by simp)
      _ = 0 := finSum_zero_fn N
  prob_compl := fun E => by
    have hsum : finSum (fun ω =>
          (if (Classical.propDecidable (¬ E ω)).decide then μ.prob ω else 0) +
          (if (Classical.propDecidable (E ω)).decide then μ.prob ω else 0)) = 1 := by
      rw [← μ.sum_one]
      apply finSum_congr
      intro ω
      by_cases h : E ω <;> simp [h, OrderedField.zero_add, add_zero]
    rw [finSum_add] at hsum
    have hsub :
        ((finSum (fun ω => if (Classical.propDecidable (¬ E ω)).decide then μ.prob ω else 0)) +
          finSum (fun ω => if (Classical.propDecidable (E ω)).decide then μ.prob ω else 0)) -
          finSum (fun ω => if (Classical.propDecidable (E ω)).decide then μ.prob ω else 0) =
        1 - finSum (fun ω => if (Classical.propDecidable (E ω)).decide then μ.prob ω else 0) :=
      congrArg (· - finSum (fun ω =>
        if (Classical.propDecidable (E ω)).decide then μ.prob ω else 0)) hsum
    rw [add_sub_cancel] at hsub
    exact hsub
  prob_mono := fun E F hEF => by
    apply finSum_le_finSum
    intro ω
    by_cases hE : E ω
    · have hF : F ω := hEF ω hE
      simp [hE, hF]
      exact OrderedField.le_refl _
    · by_cases hF : F ω <;> simp [hE, hF]
      · exact μ.nonneg ω
      · exact OrderedField.le_refl 0
  prob_union_le := fun E F => by
    rw [← finSum_add]
    apply finSum_le_finSum
    intro ω
    by_cases hE : E ω <;> by_cases hF : F ω <;> simp [hE, hF]
    · have := add_le_add_right (μ.nonneg ω) (μ.prob ω)
      rw [OrderedField.zero_add] at this
      exact this
    · rw [add_zero]; exact OrderedField.le_refl _
    · rw [OrderedField.zero_add]; exact OrderedField.le_refl _
    · rw [add_zero]; exact OrderedField.le_refl _

end DiscreteProbability

end AmbientGAN
