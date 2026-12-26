/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Formalization of Theorem 5.2 (Gaussian-Projection Measurement Model Uniqueness):
1. General / continuous Gaussian-Projection uniqueness via disintegration and the
   Cramér–Wold theorem (matching Appendix A.10.2).
2. Unconditional Finite-Support Cramér–Wold & Gaussian-Projection uniqueness over
   any ordered field `K` (proved constructively with zero analytic bridge axioms).
-/
import AmbientGAN.GANEquilibrium

namespace AmbientGAN

section ContinuousGaussianProjection

variable {K : Type u} [OrderedField K]

/-- Abstract Gaussian-Projection measurement model (Section 4 & Appendix A.10.2):
    Measurements are `Y = (Θ, ⟨Θ, X⟩)` where `Θ` is independent of `X` and has
    everywhere-positive density `p_θ(θ) > 0` on the direction space `Dir` (e.g. `Θ ~ N(0, I_n)`).
    Since `Θ` is included in the measurement, the joint distribution of `(Θ, ⟨Θ, X⟩)`
    at direction `θ` and 1D event `E` factors as `p_θ(θ) · projMarginal(p_x, θ, E)`. -/
structure GaussianProjectionModel (K : Type u) [OrderedField K]
    (DistX : Type u1) (Dir : Type u2) (Event1D : Type u3) where
  thetaDensity : Dir → K
  thetaDensity_pos : ∀ θ, 0 < thetaDensity θ
  projMarginal : DistX → Dir → Event1D → K
  /-- The Cramér–Wold theorem (1936): a distribution is uniquely determined by all
      its 1D linear projection marginals. -/
  cramer_wold : ∀ p1 p2 : DistX,
    (∀ θ E, projMarginal p1 θ E = projMarginal p2 θ E) → p1 = p2

/-- Induced joint measurement distribution `p_y(θ, E) = p_θ(θ) · projMarginal(p_x, θ, E)`. -/
def GaussianProjectionModel.jointMeasure {DistX : Type u1} {Dir : Type u2} {Event1D : Type u3}
    (M : GaussianProjectionModel K DistX Dir Event1D) (px : DistX) : Dir → Event1D → K :=
  fun θ E => M.thetaDensity θ * M.projMarginal px θ E

/-- Disintegration step: because `Θ` is observed in `Y = (Θ, ⟨Θ, X⟩)` and `p_θ(θ) > 0`
    everywhere, matching the joint measurement distribution implies matching all 1D marginals. -/
theorem gaussian_projection_disintegration {DistX : Type u1} {Dir : Type u2} {Event1D : Type u3}
    (M : GaussianProjectionModel K DistX Dir Event1D) {p1 p2 : DistX}
    (hjoint : M.jointMeasure p1 = M.jointMeasure p2) :
    ∀ θ E, M.projMarginal p1 θ E = M.projMarginal p2 θ E := by
  intro θ E
  have hEq : M.thetaDensity θ * M.projMarginal p1 θ E =
      M.thetaDensity θ * M.projMarginal p2 θ E :=
    congrFun (congrFun hjoint θ) E
  have hne : M.thetaDensity θ ≠ 0 := Ne.symm (ne_of_lt (M.thetaDensity_pos θ))
  have hmul : (M.thetaDensity θ)⁻¹ * (M.thetaDensity θ * M.projMarginal p1 θ E) =
      (M.thetaDensity θ)⁻¹ * (M.thetaDensity θ * M.projMarginal p2 θ E) :=
    congrArg ((M.thetaDensity θ)⁻¹ * ·) hEq
  rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
      inv_mul_cancel hne, OrderedField.one_mul, OrderedField.one_mul] at hmul
  exact hmul

/-- **Theorem 5.2 (Gaussian-Projection Measurement Model Uniqueness, Continuous/General)**:
    Under the Gaussian-Projection measurement model `Y = (Θ, ⟨Θ, X⟩)` with `Θ ~ N(0, I_n)`
    (full support), there is a unique underlying distribution `p_x^r` that induces the
    observed measurement distribution `p_y^r`. -/
theorem gaussian_projection_uniqueness_continuous
    {DistX : Type u1} {Dir : Type u2} {Event1D : Type u3}
    (M : GaussianProjectionModel K DistX Dir Event1D) (p1 p2 : DistX)
    (hjoint : M.jointMeasure p1 = M.jointMeasure p2) : p1 = p2 :=
  M.cramer_wold p1 p2 (gaussian_projection_disintegration M hjoint)

/-- **Corollary (Theorem 5.2 + Lemma 5.1)**:
    For the Gaussian-Projection measurement model, an AmbientGAN generator is optimal
    if and only if `p_x^g = p_x^r`. -/
theorem ambientGAN_gaussian_projection_recovery
    {DistX : Type u1} {Dir : Type u2} {Event1D : Type u3}
    (M : GaussianProjectionModel K DistX Dir Event1D)
    (IsOptimalG : (Dir → Event1D → K) → (Dir → Event1D → K) → Prop)
    (hGoodfellow : ∀ pr_y pg_y, IsOptimalG pr_y pg_y ↔ pg_y = pr_y)
    (pr_x pg_x : DistX) :
    IsOptimalG (M.jointMeasure pr_x) (M.jointMeasure pg_x) ↔ pg_x = pr_x :=
  ambientGAN_lemma_5_1_abstract M.jointMeasure IsOptimalG hGoodfellow pr_x
    (fun px h => gaussian_projection_uniqueness_continuous M px pr_x h) pg_x

end ContinuousGaussianProjection

section FiniteSupportCramerWold

variable {K : Type u} [OrderedField K]

/-- Euclidean inner product `⟨θ, x⟩ = ∑_i θ_i x_i` on `K^n`. -/
def innerProd {n : Nat} (θ x : Fin n → K) : K :=
  finSum (fun i => θ i * x i)

/-- Geometric sum identity: `(M - 1) * ∑_{i=0}^{k-1} M^i = M^k - 1`. -/
theorem geom_sum_mul_sub_one (M : K) :
    ∀ k : Nat, (M - 1) * finSum (fun i : Fin k => powK M i.val) = powK M k - 1
  | 0 => by rw [finSum_zero, mul_zero, powK_zero, sub_self]
  | k + 1 => by
    rw [finSum_succ, OrderedField.left_distrib]
    have hcast : finSum (fun i : Fin k => powK M i.castSucc.val) =
        finSum (fun i : Fin k => powK M i.val) :=
      finSum_congr (fun _ => rfl)
    rw [hcast, geom_sum_mul_sub_one M k]
    simp only [Fin.val_last]
    rw [sub_mul, OrderedField.one_mul, powK_succ, OrderedField.mul_comm M (powK M k)]
    have aux : ∀ x y : K, (x - 1) + (y - x) = y - 1 := by
      intro x y
      rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
          OrderedField.sub_eq_add_neg]
      calc (x + -1) + (y + -x)
          = x + (-1 + (y + -x)) := OrderedField.add_assoc _ _ _
        _ = x + ((y + -x) + -1) := by rw [OrderedField.add_comm (-1)]
        _ = x + ((-x + y) + -1) := by rw [OrderedField.add_comm y (-x)]
        _ = x + (-x + (y + -1)) := by rw [OrderedField.add_assoc]
        _ = (x + -x) + (y + -1) := (OrderedField.add_assoc _ _ _).symm
        _ = 0 + (y + -1) := by rw [OrderedField.add_neg_cancel]
        _ = y + -1 := OrderedField.zero_add _
    exact aux (powK M k) (powK M k * M)

/-- For a nonzero vector `d : Fin n → K` whose nonzero entries satisfy `c ≤ |d_i|`
    and all entries satisfy `|d_i| ≤ B` (with `0 < c`), the moment-curve direction
    `θ_i = M^i` with `M = 1 + 2 B / c` satisfies `⟨θ, d⟩ ≠ 0`. -/
theorem moment_curve_separates_vector {n : Nat} {d : Fin n → K} {c B : K}
    (hc : 0 < c)
    (hne : ∃ i : Fin n, d i ≠ 0)
    (hmin : ∀ i : Fin n, d i ≠ 0 → c ≤ absVal (d i))
    (hmax : ∀ i : Fin n, absVal (d i) ≤ B) :
    innerProd (fun i : Fin n => powK (1 + (1 + 1) * (B / c)) i.val) d ≠ 0 := by
  -- Proof by strong induction on n: split on whether the last coordinate is nonzero.
  induction n with
  | zero =>
    obtain ⟨i, _⟩ := hne
    exact Fin.elim0 i
  | succ n ih =>
    let M : K := (1 : K) + (1 + 1) * (B / c)
    unfold innerProd
    rw [finSum_succ]
    simp only [Fin.val_last]
    by_cases hlast : d (Fin.last n) = 0
    · rw [hlast, mul_zero, add_zero]
      have hne' : ∃ i : Fin n, d i.castSucc ≠ 0 := by
        obtain ⟨i, hi⟩ := hne
        revert hi
        refine Fin.lastCases ?_ ?_ i
        · intro hi; exact absurd hlast hi
        · intro j hj; exact ⟨j, hj⟩
      exact ih hne' (fun i hi => hmin i.castSucc hi) (fun i => hmax i.castSucc)
    · -- Last coordinate is nonzero: show |∑_{i < n} M^i d_i| < |M^n d_n|
      have hdn : c ≤ absVal (d (Fin.last n)) := hmin (Fin.last n) hlast
      have hB_pos : 0 < B := lt_of_lt_of_le hc (OrderedField.le_trans _ _ _ hdn (hmax (Fin.last n)))
      have hM_sub : M - 1 = (1 + 1) * (B / c) := by
        show ((1 : K) + (1 + 1) * (B / c)) - 1 = (1 + 1) * (B / c)
        rw [OrderedField.add_comm, add_sub_cancel]
      have hM_sub_pos : 0 < M - 1 := by
        rw [hM_sub]; exact mul_pos two_pos (div_pos hB_pos hc)
      have hM_gt_one : 1 < M := sub_pos.mp hM_sub_pos
      have hM_pos : 0 < M := lt_trans zero_lt_one hM_gt_one
      have hM_pow_pos : 0 < powK M n := powK_pos hM_pos n
      have hcast_sum : finSum (fun i : Fin n => powK M i.castSucc.val * d i.castSucc) =
          finSum (fun i : Fin n => powK M i.val * d i.castSucc) :=
        finSum_congr (fun _ => rfl)
      rw [hcast_sum]
      have htail_le : absVal (finSum (fun i : Fin n => powK M i.val * d i.castSucc)) ≤
          B * finSum (fun i : Fin n => powK M i.val) := by
        have hstep1 : absVal (finSum (fun i : Fin n => powK M i.val * d i.castSucc)) ≤
            finSum (fun i : Fin n => absVal (powK M i.val * d i.castSucc)) := absVal_finSum_le _
        have hstep2 : finSum (fun i : Fin n => absVal (powK M i.val * d i.castSucc)) =
            finSum (fun i : Fin n => powK M i.val * absVal (d i.castSucc)) :=
          finSum_congr (fun i => by
            rw [absVal_mul, absVal_of_nonneg (powK_nonneg (le_of_lt hM_pos) i.val)])
        have hstep3 : finSum (fun i : Fin n => powK M i.val * absVal (d i.castSucc)) ≤
            finSum (fun i : Fin n => powK M i.val * B) :=
          finSum_le_finSum (fun i =>
            mul_le_mul_of_nonneg_left (hmax i.castSucc) (powK_nonneg (le_of_lt hM_pos) i.val))
        have hstep4 : finSum (fun i : Fin n => powK M i.val * B) =
            B * finSum (fun i : Fin n => powK M i.val) := by
          rw [finSum_mul_right, OrderedField.mul_comm]
        rw [hstep2] at hstep1
        rw [hstep4] at hstep3
        exact OrderedField.le_trans _ _ _ hstep1 hstep3
      have htail_lt : B * finSum (fun i : Fin n => powK M i.val) < powK M n * c := by
        have hgeom := geom_sum_mul_sub_one M n
        have h1 : (M - 1) * (B * finSum (fun i : Fin n => powK M i.val)) =
            B * (powK M n - 1) := by
          rw [← OrderedField.mul_assoc, OrderedField.mul_comm (M - 1) B,
              OrderedField.mul_assoc, hgeom]
        have h2 : B * (powK M n - 1) < B * powK M n := by
          apply mul_lt_mul_of_pos_left _ hB_pos
          rw [OrderedField.sub_eq_add_neg]
          have hneg1 : -(1 : K) < 0 := by
            have := add_lt_add_right (zero_lt_one (K := K)) (-(1 : K))
            rw [OrderedField.zero_add, OrderedField.add_neg_cancel] at this
            exact this
          have hadd := add_lt_add_left hneg1 (powK M n)
          rw [add_zero] at hadd
          exact hadd
        have h3 : B * powK M n < (1 + 1) * (B * powK M n) := by
          have hbp : 0 < B * powK M n := mul_pos hB_pos hM_pow_pos
          rw [right_distrib, OrderedField.one_mul]
          have := add_lt_add_left hbp (B * powK M n)
          rw [add_zero] at this
          exact this
        have h4 : (1 + 1) * (B * powK M n) = (M - 1) * (powK M n * c) := by
          rw [hM_sub]
          have hc_ne : c ≠ 0 := Ne.symm (ne_of_lt hc)
          calc (1 + 1) * (B * powK M n)
              = (1 + 1) * (((B / c) * c) * powK M n) := by rw [div_mul_cancel B hc_ne]
            _ = (1 + 1) * ((B / c) * (powK M n * c)) := by
                  rw [OrderedField.mul_assoc, OrderedField.mul_comm c (powK M n)]
            _ = ((1 + 1) * (B / c)) * (powK M n * c) := (OrderedField.mul_assoc _ _ _).symm
        have hprod_lt : (M - 1) * (B * finSum (fun i : Fin n => powK M i.val)) <
            (M - 1) * (powK M n * c) := by
          rw [h1, ← h4]
          exact lt_trans h2 h3
        have hmul := mul_lt_mul_of_pos_left hprod_lt (inv_pos hM_sub_pos)
        rw [← OrderedField.mul_assoc (M - 1)⁻¹ (M - 1) (B * finSum (fun i : Fin n => powK M i.val)),
            ← OrderedField.mul_assoc (M - 1)⁻¹ (M - 1) (powK M n * c),
            inv_mul_cancel (Ne.symm (ne_of_lt hM_sub_pos)),
            OrderedField.one_mul, OrderedField.one_mul] at hmul
        exact hmul
      have hhead_ge : powK M n * c ≤ absVal (powK M n * d (Fin.last n)) := by
        rw [absVal_mul, absVal_of_nonneg (le_of_lt hM_pow_pos)]
        exact mul_le_mul_of_nonneg_left hdn (le_of_lt hM_pow_pos)
      have hstrict : absVal (finSum (fun i : Fin n => powK M i.val * d i.castSucc)) <
          absVal (powK M n * d (Fin.last n)) :=
        lt_of_lt_of_le (lt_of_le_of_lt htail_le htail_lt) hhead_ge
      intro hzero
      have hneg : finSum (fun i : Fin n => powK M i.val * d i.castSucc) =
          -(powK M n * d (Fin.last n)) := by
        have hadd : (finSum (fun i : Fin n => powK M i.val * d i.castSucc) +
            powK M n * d (Fin.last n)) + -(powK M n * d (Fin.last n)) =
            0 + -(powK M n * d (Fin.last n)) :=
          congrArg (· + -(powK M n * d (Fin.last n))) hzero
        rw [OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero,
            OrderedField.zero_add] at hadd
        exact hadd
      rw [hneg, absVal_neg] at hstrict
      exact lt_irrefl _ hstrict

/-- Helper: minimum positive absolute value and maximum absolute value over a finite
    list of vectors in `K^n`. -/
noncomputable def maxAbsVec {n : Nat} (v : Fin n → K) : K :=
  finSum (fun i => absVal (v i))

theorem absVal_le_maxAbsVec {n : Nat} (v : Fin n → K) (i : Fin n) :
    absVal (v i) ≤ maxAbsVec v := by
  unfold maxAbsVec
  have h1 : finSum (fun j : Fin n => if j = i then absVal (v i) else 0) = absVal (v i) := by
    rw [finSum_single i (fun j => if j = i then absVal (v i) else 0)]
    · simp
    · intro j hj; simp [hj]
  rw [← h1]
  apply finSum_le_finSum
  intro j
  by_cases hj : j = i
  · subst hj; simp; exact OrderedField.le_refl _
  · simp [hj]; exact absVal_nonneg _

theorem maxAbsVec_nonneg {n : Nat} (v : Fin n → K) : 0 ≤ maxAbsVec v :=
  finSum_nonneg (fun i => absVal_nonneg (v i))

/-- Constructive existence of a uniform positive lower bound `c > 0` on all nonzero
    coordinates of a finite list of vectors in `K^n`. -/
theorem exists_pos_lower_bound_fin {n : Nat} (v : Fin n → K) :
    ∃ c : K, 0 < c ∧ ∀ i : Fin n, v i ≠ 0 → c ≤ absVal (v i) := by
  induction n with
  | zero => exact ⟨1, zero_lt_one, fun i => Fin.elim0 i⟩
  | succ n ih =>
    obtain ⟨c0, hc0, hmin0⟩ := ih (fun i => v i.castSucc)
    by_cases hlast : v (Fin.last n) = 0
    · refine ⟨c0, hc0, fun i hi => ?_⟩
      revert hi
      refine Fin.lastCases ?_ ?_ i
      · intro hi; exact absurd hlast hi
      · intro j hj; exact hmin0 j hj
    · have hpos : 0 < absVal (v (Fin.last n)) :=
        lt_of_le_of_ne (absVal_nonneg _) (fun h => hlast (absVal_eq_zero.mp h.symm))
      cases OrderedField.le_total c0 (absVal (v (Fin.last n))) with
      | inl hle =>
        refine ⟨c0, hc0, fun i hi => ?_⟩
        revert hi
        refine Fin.lastCases ?_ ?_ i
        · intro _; exact hle
        · intro j hj; exact hmin0 j hj
      | inr hle =>
        refine ⟨absVal (v (Fin.last n)), hpos, fun i hi => ?_⟩
        revert hi
        refine Fin.lastCases ?_ ?_ i
        · intro _; exact OrderedField.le_refl _
        · intro j hj; exact OrderedField.le_trans _ _ _ hle (hmin0 j hj)

/-- Uniform bounds `(c, B)` over any finite list of vectors `L : List (Fin n → K)`. -/
theorem exists_uniform_bounds_list {n : Nat} (L : List (Fin n → K)) :
    ∃ c B : K, 0 < c ∧ 0 ≤ B ∧
      (∀ v ∈ L, ∀ i : Fin n, v i ≠ 0 → c ≤ absVal (v i)) ∧
      (∀ v ∈ L, ∀ i : Fin n, absVal (v i) ≤ B) := by
  induction L with
  | nil =>
    exact ⟨1, 0, zero_lt_one, OrderedField.le_refl 0,
      fun _ h => absurd h (List.not_mem_nil), fun _ h => absurd h (List.not_mem_nil)⟩
  | cons v vs ih =>
    obtain ⟨c1, B1, hc1, hB1, hmin1, hmax1⟩ := ih
    obtain ⟨c2, hc2, hmin2⟩ := exists_pos_lower_bound_fin v
    let B := B1 + maxAbsVec v
    have hB : 0 ≤ B := add_nonneg hB1 (maxAbsVec_nonneg v)
    cases OrderedField.le_total c1 c2 with
    | inl hle =>
      refine ⟨c1, B, hc1, hB, ?_, ?_⟩
      · intro w hw i hi
        cases List.mem_cons.mp hw with
        | inl heq => subst heq; exact OrderedField.le_trans _ _ _ hle (hmin2 i hi)
        | inr hmem => exact hmin1 w hmem i hi
      · intro w hw i
        cases List.mem_cons.mp hw with
        | inl heq =>
          subst heq
          have h0 := add_le_add_right hB1 (maxAbsVec w)
          rw [OrderedField.zero_add] at h0
          exact OrderedField.le_trans _ _ _ (absVal_le_maxAbsVec w i) h0
        | inr hmem =>
          have h0 := OrderedField.add_le_add_left 0 (maxAbsVec v) B1 (maxAbsVec_nonneg v)
          rw [add_zero] at h0
          exact OrderedField.le_trans _ _ _ (hmax1 w hmem i) h0
    | inr hle =>
      refine ⟨c2, B, hc2, hB, ?_, ?_⟩
      · intro w hw i hi
        cases List.mem_cons.mp hw with
        | inl heq => subst heq; exact hmin2 i hi
        | inr hmem => exact OrderedField.le_trans _ _ _ hle (hmin1 w hmem i hi)
      · intro w hw i
        cases List.mem_cons.mp hw with
        | inl heq =>
          subst heq
          have h0 := add_le_add_right hB1 (maxAbsVec w)
          rw [OrderedField.zero_add] at h0
          exact OrderedField.le_trans _ _ _ (absVal_le_maxAbsVec w i) h0
        | inr hmem =>
          have h0 := OrderedField.add_le_add_left 0 (maxAbsVec v) B1 (maxAbsVec_nonneg v)
          rw [add_zero] at h0
          exact OrderedField.le_trans _ _ _ (hmax1 w hmem i) h0

private def finList : (N : Nat) → List (Fin N)
  | 0 => []
  | N + 1 => Fin.last N :: (finList N).map Fin.castSucc

private theorem mem_finList : ∀ {N : Nat} (a : Fin N), a ∈ finList N
  | 0, a => Fin.elim0 a
  | N + 1, a => by
    unfold finList
    refine Fin.lastCases ?_ ?_ a
    · exact List.mem_cons_self
    · intro j
      exact List.mem_cons_of_mem _ (List.mem_map.mpr ⟨j, mem_finList j, rfl⟩)

/-- **Separating Projection Direction Lemma**:
    For any finite collection of points `pts : Fin N → (Fin n → K)` in `K^n`,
    there exists a projection direction `θ : Fin n → K` such that the 1D projection
    `x ↦ ⟨θ, x⟩` separates all distinct points in `pts`. -/
theorem exists_separating_direction {n N : Nat} (pts : Fin N → (Fin n → K)) :
    ∃ θ : Fin n → K, ∀ a b : Fin N, pts a ≠ pts b → innerProd θ (pts a) ≠ innerProd θ (pts b) := by
  let allPairs : List (Fin n → K) :=
    (finList N).flatMap (fun a => (finList N).map (fun b =>
      fun i => pts a i - pts b i))
  obtain ⟨c, B, hc, _, hmin, hmax⟩ := exists_uniform_bounds_list allPairs
  let θ : Fin n → K := fun i => powK (1 + (1 + 1) * (B / c)) i.val
  refine ⟨θ, fun a b hne => ?_⟩
  have hdiff_mem : (fun i => pts a i - pts b i) ∈ allPairs := by
    apply List.mem_flatMap.mpr
    refine ⟨a, mem_finList a, ?_⟩
    apply List.mem_map.mpr
    exact ⟨b, mem_finList b, rfl⟩
  have hdiff_ne : ∃ i : Fin n, pts a i - pts b i ≠ 0 := by
    by_cases hex : ∃ i : Fin n, pts a i ≠ pts b i
    · obtain ⟨i, hi⟩ := hex
      refine ⟨i, fun h0 => hi ?_⟩
      have hadd : (pts a i - pts b i) + pts b i = 0 + pts b i :=
        congrArg (· + pts b i) h0
      rw [sub_add_cancel, OrderedField.zero_add] at hadd
      exact hadd
    · exfalso
      apply hne
      funext i
      by_cases hi : pts a i = pts b i
      · exact hi
      · exact absurd ⟨i, hi⟩ hex
  have hsep := moment_curve_separates_vector (d := fun i => pts a i - pts b i)
    hc hdiff_ne (hmin _ hdiff_mem) (hmax _ hdiff_mem)
  intro heq
  apply hsep
  unfold innerProd at heq ⊢
  have hsub : finSum (fun i => θ i * (pts a i - pts b i)) =
      finSum (fun i => θ i * pts a i) - finSum (fun i => θ i * pts b i) := by
    rw [← finSum_sub]
    exact finSum_congr (fun i => mul_sub _ _ _)
  rw [hsub, heq, sub_self]

/-- 1D projected mass of a finitely supported distribution `(pts, μ)` at direction `θ`
    and scalar value `r ∈ K`: `P_μ(⟨θ, X⟩ = r)`. -/
noncomputable def projectedMass {n N : Nat} (pts : Fin N → (Fin n → K))
    (μ : FinDist K N) (θ : Fin n → K) (r : K) : K :=
  finSum (fun a : Fin N =>
    if Classical.propDecidable (innerProd θ (pts a) = r) |>.decide then μ.prob a else 0)

/-- **Theorem 5.2 (Unconditional Finite-Support Cramér–Wold Theorem)**:
    Let `pts : Fin N → (Fin n → K)` be any finite set of distinct points in `K^n`
    (an injective enumeration of the combined support of two discrete distributions `μ, ν`).
    If all 1D linear projections `⟨θ, X⟩` have identical distributions under `μ` and `ν`
    for all `θ ∈ K^n`, then `μ = ν` — proved **unconditionally** with zero analytic axioms. -/
theorem finite_support_cramer_wold {n N : Nat} (pts : Fin N → (Fin n → K))
    (hinj : ∀ a b : Fin N, pts a = pts b → a = b)
    (μ ν : FinDist K N)
    (hproj : ∀ θ : Fin n → K, ∀ r : K, projectedMass pts μ θ r = projectedMass pts ν θ r) :
    μ = ν := by
  obtain ⟨θ, hsep⟩ := exists_separating_direction pts
  apply FinDist.ext
  intro a
  have hEq := hproj θ (innerProd θ (pts a))
  have hμ : projectedMass pts μ θ (innerProd θ (pts a)) = μ.prob a := by
    unfold projectedMass
    rw [finSum_single a]
    · simp
    · intro b hb
      have hne : innerProd θ (pts b) ≠ innerProd θ (pts a) :=
        hsep b a (fun heq => hb (hinj b a heq))
      simp [hne]
  have hν : projectedMass pts ν θ (innerProd θ (pts a)) = ν.prob a := by
    unfold projectedMass
    rw [finSum_single a]
    · simp
    · intro b hb
      have hne : innerProd θ (pts b) ≠ innerProd θ (pts a) :=
        hsep b a (fun heq => hb (hinj b a heq))
      simp [hne]
  rw [hμ, hν] at hEq
  exact hEq

/-- **Theorem 5.2 (Unconditional Finite-Support Gaussian-Projection Uniqueness)**:
    For any everywhere-positive direction density `p_θ : (Fin n → K) → K` (`p_θ(θ) > 0`),
    if two distributions `μ, ν` on distinct support points `pts` induce the same joint
    Gaussian-Projection distribution `p_θ(θ) · P(⟨θ, X⟩ = r)`, then `μ = ν`. -/
theorem gaussian_projection_uniqueness_finite_support {n N : Nat}
    (pts : Fin N → (Fin n → K))
    (hinj : ∀ a b : Fin N, pts a = pts b → a = b)
    (p_theta : (Fin n → K) → K)
    (hpos : ∀ θ, 0 < p_theta θ)
    (μ ν : FinDist K N)
    (hjoint : ∀ θ r, p_theta θ * projectedMass pts μ θ r = p_theta θ * projectedMass pts ν θ r) :
    μ = ν := by
  apply finite_support_cramer_wold pts hinj μ ν
  intro θ r
  have hEq := hjoint θ r
  have hne : p_theta θ ≠ 0 := Ne.symm (ne_of_lt (hpos θ))
  have hmul : (p_theta θ)⁻¹ * (p_theta θ * projectedMass pts μ θ r) =
      (p_theta θ)⁻¹ * (p_theta θ * projectedMass pts ν θ r) :=
    congrArg ((p_theta θ)⁻¹ * ·) hEq
  rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
      inv_mul_cancel hne, OrderedField.one_mul, OrderedField.one_mul] at hmul
  exact hmul

end FiniteSupportCramerWold

end AmbientGAN
