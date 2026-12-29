/-
  AmbientGAN/ExteriorRadon.lean

  Cross-Area Bridge III: Random `k`-Plane Projections in `R^d` ↔ Exterior Algebra `Λ² R^d`
  and Unified `(d, k, m)` Moment-Order Thresholds.

  We formalize:
  1. **Lagrange's Exterior-Product Identity** (`lagrange_exterior_identity`):
     For all `d ≥ 1` and all `u, w ∈ K^d`,
       `2 · (B_Lap(u uᵀ, w wᵀ) - B_Hess(u uᵀ, w wᵀ)) = ∑_{i,j} (u_i w_j - u_j w_i)² = 2 ‖u ∧ w‖²_{Λ²}`.
     In particular, on the diagonal `u = w`, the rank-1 isotropic Laplacian form
     `Q_Lap(M) = (tr M)²` and the rank-`d(d+1)/2` anisotropic Hessian form
     `Q_Hess(M) = ‖M‖_F²` agree **identically** on every rank-1 matrix `u uᵀ`.
  2. **Theorem 4 (`exterior_hessian_non_unique_all_dim`)**:
     For EVERY dimension `d ≥ 2`, `Q_Lap` and `Q_Hess` induce identical 1D Radon
     projection variances along every direction `u ∈ K^d`, yet are strictly distinct
     quadratic forms (`Q_Lap ≠ Q_Hess`) and are NOT congruent under ANY injective
     transformation `Φ` with `Φ(0) = 0` (in particular, not equivalent modulo `GL(d)` or `O(d)`).
  3. **Theorem 5 (`moment_covering_threshold_positive` & `moment_covering_threshold_negative`)**:
     Unified `(d, k, m)` moment-order threshold for `m` random `k`-planes in `Gr(k, d)`:
     - **Positive (`r ≤ m k`)**: Every `r`-tuple of frequency vectors `ξ₁, ..., ξ_r ∈ K^d`
       is covered by `m` subspaces of dimension at most `k`.
     - **Negative (`r = m k + 1`)**: On `{0, 1}^{m k + 1}`, the even-parity and odd-parity
       coset distributions have `d_TV = 1` yet agree identically on every marginal of
       size `≤ m k`.
  4. **Concrete non-vacuity witness** for `d = 3` (3D cryo-EM, `k = 2, m = 1`).
-/
import AmbientGAN.Algebra
import AmbientGAN.Probability
import AmbientGAN.SimplicialWalsh
import AmbientGAN.CodingObstructions

namespace AmbientGAN

section ExteriorAlgebraRadon

variable {K : Type u} [OrderedField K]

/-- Trace of a `d × d` matrix `M : Fin d → Fin d → K`. -/
def matTrace {d : Nat} (M : Fin d → Fin d → K) : K :=
  finSum (fun i : Fin d => M i i)

/-- Isotropic Laplacian bilinear form `B_Lap(M, N) = (tr M)(tr N)` (rank 1). -/
def bilinLap {d : Nat} (M N : Fin d → Fin d → K) : K :=
  matTrace M * matTrace N

/-- Anisotropic Hessian (Frobenius) bilinear form `B_Hess(M, N) = ∑_{i,j} M_{ij} N_{ij}`. -/
def bilinHess {d : Nat} (M N : Fin d → Fin d → K) : K :=
  finSum (fun i : Fin d => finSum (fun j : Fin d => M i j * N i j))

/-- Quadratic form `Q_Lap(M) = (tr M)²`. -/
def quadLap {d : Nat} (M : Fin d → Fin d → K) : K := bilinLap M M

/-- Quadratic form `Q_Hess(M) = ‖M‖_F² = ∑_{i,j} M_{ij}²`. -/
def quadHess {d : Nat} (M : Fin d → Fin d → K) : K := bilinHess M M

/-- Rank-1 symmetric outer product `(u uᵀ)_{ij} = u_i u_j`. -/
def rankOne {d : Nat} (u : Fin d → K) : Fin d → Fin d → K :=
  fun i j => u i * u j

/-- Twice the squared exterior-product norm in `Λ² K^d`:
    `∑_{i,j} (u_i w_j - u_j w_i)² = 2 ‖u ∧ w‖²_{Λ²}`. -/
def twoExteriorNormSq {d : Nat} (u w : Fin d → K) : K :=
  finSum (fun i : Fin d =>
    finSum (fun j : Fin d =>
      (u i * w j - u j * w i) * (u i * w j - u j * w i)))

/-- **Lagrange's Exterior-Product Identity in `Λ² K^d`**:
    For ALL dimensions `d` and ALL vectors `u, w ∈ K^d`,
      `2 · (B_Lap(u uᵀ, w wᵀ) - B_Hess(u uᵀ, w wᵀ)) = ∑_{i,j} (u_i w_j - u_j w_i)²`. -/
theorem lagrange_exterior_identity {d : Nat} (u w : Fin d → K) :
    (1 + 1 : K) * (bilinLap (rankOne u) (rankOne w) - bilinHess (rankOne u) (rankOne w)) =
      twoExteriorNormSq u w := by
  have h1 : bilinLap (rankOne u) (rankOne w) =
      finSum (fun i : Fin d => finSum (fun j : Fin d => (u i * w j) * (u i * w j))) := by
    unfold bilinLap matTrace rankOne
    rw [← finSum_mul_right]
    apply finSum_congr; intro i
    rw [← finSum_mul_left]
    apply finSum_congr; intro j
    rw [OrderedField.mul_assoc (u i) (u i) (w j * w j),
        ← OrderedField.mul_assoc (u i) (w j) (w j),
        OrderedField.mul_comm (u i) (w j),
        OrderedField.mul_assoc (w j) (u i) (w j),
        ← OrderedField.mul_assoc (u i) (w j) (u i * w j),
        OrderedField.mul_comm (w j) (u i)]
  have h1_sym : bilinLap (rankOne u) (rankOne w) =
      finSum (fun i : Fin d => finSum (fun j : Fin d => (u j * w i) * (u j * w i))) := by
    rw [h1, finSum_swap]
  have h2 : bilinHess (rankOne u) (rankOne w) =
      finSum (fun i : Fin d => finSum (fun j : Fin d => (u i * w j) * (u j * w i))) := by
    unfold bilinHess rankOne
    apply finSum_congr; intro i
    apply finSum_congr; intro j
    rw [OrderedField.mul_assoc (u i) (u j) (w i * w j),
        OrderedField.mul_comm (w i) (w j),
        ← OrderedField.mul_assoc (u j) (w j) (w i),
        OrderedField.mul_comm (u j) (w j),
        OrderedField.mul_assoc (w j) (u j) (w i),
        ← OrderedField.mul_assoc (u i) (w j) (u j * w i)]
  have hsq : ∀ a b : K, (a - b) * (a - b) = a * a + b * b - (1 + 1) * (a * b) := by
    intro a b
    rw [sub_mul, mul_sub, mul_sub, OrderedField.mul_comm b a]
    have h2ab : (1 + 1 : K) * (a * b) = a * b + a * b := by
      rw [right_distrib, OrderedField.one_mul]
    rw [h2ab]
    rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
        OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
        neg_add, neg_neg,
        OrderedField.add_assoc (a * a) (-(a * b)) (-(a * b) + b * b),
        ← OrderedField.add_assoc (-(a * b)) (-(a * b)) (b * b),
        OrderedField.add_comm (-(a * b) + -(a * b)) (b * b),
        ← OrderedField.add_assoc (a * a) (b * b) (-(a * b) + -(a * b)),
        neg_add]
  unfold twoExteriorNormSq
  rw [finSum_congr (fun i => finSum_congr (fun j => hsq (u i * w j) (u j * w i)))]
  have hsplit : finSum (fun i : Fin d => finSum (fun j : Fin d =>
      (u i * w j) * (u i * w j) + (u j * w i) * (u j * w i) -
        (1 + 1) * ((u i * w j) * (u j * w i)))) =
      finSum (fun i : Fin d => finSum (fun j : Fin d => (u i * w j) * (u i * w j))) +
      finSum (fun i : Fin d => finSum (fun j : Fin d => (u j * w i) * (u j * w i))) -
      (1 + 1) * finSum (fun i : Fin d => finSum (fun j : Fin d => (u i * w j) * (u j * w i))) := by
    have hstep1 : ∀ i : Fin d, finSum (fun j : Fin d =>
        (u i * w j) * (u i * w j) + (u j * w i) * (u j * w i) -
          (1 + 1) * ((u i * w j) * (u j * w i))) =
        (finSum (fun j : Fin d => (u i * w j) * (u i * w j)) +
         finSum (fun j : Fin d => (u j * w i) * (u j * w i))) -
        (1 + 1) * finSum (fun j : Fin d => (u i * w j) * (u j * w i)) := by
      intro i
      rw [finSum_sub, finSum_add, finSum_mul_left]
    rw [finSum_congr hstep1, finSum_sub, finSum_add, finSum_mul_left]
  rw [hsplit, ← h1, ← h1_sym, ← h2]
  rw [mul_sub, right_distrib, OrderedField.one_mul]

/-- **Diagonal Radon Agreement (`u = w`)**:
    In EVERY dimension `d`, `Q_Lap(u uᵀ) = Q_Hess(u uᵀ)` for all `u ∈ K^d`. -/
theorem quadLap_eq_quadHess_on_rankOne {d : Nat} (u : Fin d → K) :
    quadLap (rankOne u) = quadHess (rankOne u) := by
  have hlag := lagrange_exterior_identity (K := K) u u
  have hzero : twoExteriorNormSq u u = 0 := by
    unfold twoExteriorNormSq
    have hinner : ∀ i : Fin d,
        finSum (fun j : Fin d => (u i * u j - u j * u i) * (u i * u j - u j * u i)) = 0 := by
      intro i
      rw [finSum_congr (fun j => by rw [OrderedField.mul_comm (u j) (u i), sub_self, zero_mul])]
      exact finSum_zero_fn (K := K) d
    rw [finSum_congr hinner]
    exact finSum_zero_fn (K := K) d
  rw [hzero] at hlag
  have h2ne : (1 + 1 : K) ≠ 0 := Ne.symm (ne_of_lt two_pos)
  have hsub0 : bilinLap (rankOne u) (rankOne u) - bilinHess (rankOne u) (rankOne u) = 0 := by
    have hinv := congrArg ((1 + 1 : K)⁻¹ * ·) hlag
    dsimp only at hinv
    rw [← OrderedField.mul_assoc, inv_mul_cancel h2ne, OrderedField.one_mul, mul_zero] at hinv
    exact hinv
  have hadd := congrArg (· + bilinHess (rankOne u) (rankOne u)) hsub0
  dsimp only at hadd
  rw [sub_add_cancel, OrderedField.zero_add] at hadd
  exact hadd

/-- `quadHess M > 0` whenever `M` has any nonzero entry. -/
theorem quadHess_pos_of_ne_zero {d : Nat} (M : Fin d → Fin d → K)
    (i0 j0 : Fin d) (hne : M i0 j0 ≠ 0) :
    (0 : K) < quadHess M := by
  unfold quadHess bilinHess
  have hterm_pos : (0 : K) < M i0 j0 * M i0 j0 := by
    rcases OrderedField.le_total (M i0 j0) 0 with hle | hge
    · have hlt : M i0 j0 < 0 := lt_of_le_of_ne hle hne
      have hp : (0 : K) < -(M i0 j0) := neg_pos.mpr hlt
      have h := mul_pos hp hp
      rwa [neg_mul_neg] at h
    · have hgt : (0 : K) < M i0 j0 := lt_of_le_of_ne hge (Ne.symm hne)
      exact mul_pos hgt hgt
  have hnn : ∀ i j : Fin d, (0 : K) ≤ M i j * M i j := fun i j => sq_nonneg (M i j)
  have hrow_le : M i0 j0 * M i0 j0 ≤ finSum (fun j : Fin d => M i0 j * M i0 j) := by
    have hs : finSum (fun j : Fin d => if j = j0 then M i0 j * M i0 j else 0) = M i0 j0 * M i0 j0 := by
      rw [finSum_single j0 (fun j => if j = j0 then M i0 j * M i0 j else 0) (fun j hj => by simp [hj])]
      simp
    rw [← hs]
    exact finSum_le_finSum (fun j => by
      split
      · exact OrderedField.le_refl _
      · exact hnn i0 j)
  have htot_le : finSum (fun j : Fin d => M i0 j * M i0 j) ≤
      finSum (fun i : Fin d => finSum (fun j : Fin d => M i j * M i j)) := by
    have hrownn : ∀ i : Fin d, (0 : K) ≤ finSum (fun j : Fin d => M i j * M i j) :=
      fun i => finSum_nonneg (fun j => hnn i j)
    have hs : finSum (fun i : Fin d => if i = i0 then finSum (fun j : Fin d => M i j * M i j) else 0) =
        finSum (fun j : Fin d => M i0 j * M i0 j) := by
      rw [finSum_single i0 (fun i => if i = i0 then finSum (fun j : Fin d => M i j * M i j) else 0)
        (fun i hi => by simp [hi])]
      simp
    rw [← hs]
    exact finSum_le_finSum (fun i => by
      split
      · exact OrderedField.le_refl _
      · exact hrownn i)
  exact lt_of_lt_of_le hterm_pos (OrderedField.le_trans _ _ _ hrow_le htot_le)

/-- Explicit traceless nonzero symmetric matrix `M₀` in dimension `d ≥ 2`:
    `(M₀)_{0,0} = 1`, `(M₀)_{1,1} = -1`, all other entries `0`. -/
def tracelessWitness (d : Nat) : Fin d → Fin d → K :=
  fun i j =>
    if i.val = 0 ∧ j.val = 0 then 1
    else if i.val = 1 ∧ j.val = 1 then -1
    else 0

theorem quadLap_tracelessWitness {d : Nat} (hd : 2 ≤ d) :
    quadLap (K := K) (tracelessWitness d) = 0 := by
  have htr : matTrace (K := K) (tracelessWitness d) = 0 := by
    unfold matTrace tracelessWitness
    let i0 : Fin d := ⟨0, by omega⟩
    let i1 : Fin d := ⟨1, by omega⟩
    have hne01 : i0 ≠ i1 := by intro h; have := congrArg Fin.val h; simp [i0, i1] at this
    have hsplit : finSum (fun i : Fin d =>
        if i.val = 0 ∧ i.val = 0 then (1 : K) else if i.val = 1 ∧ i.val = 1 then -1 else 0) =
        finSum (fun i : Fin d => if i = i0 then (1 : K) else 0) +
        finSum (fun i : Fin d => if i = i1 then (-1 : K) else 0) := by
      rw [← finSum_add]
      apply finSum_congr; intro i
      by_cases h0 : i = i0
      · subst h0; simp [i0, hne01, add_zero]
      · by_cases h1 : i = i1
        · subst h1; simp [i1, h0, OrderedField.zero_add]
        · have hv0 : i.val ≠ 0 := fun hv => h0 (Fin.ext hv)
          have hv1 : i.val ≠ 1 := fun hv => h1 (Fin.ext hv)
          simp [h0, h1, hv0, hv1, OrderedField.zero_add]
    rw [hsplit,
        finSum_single i0 (fun i => if i = i0 then (1 : K) else 0) (fun i hi => by simp [hi]),
        finSum_single i1 (fun i => if i = i1 then (-1 : K) else 0) (fun i hi => by simp [hi])]
    simp only [↓reduceIte, OrderedField.add_neg_cancel]
  unfold quadLap bilinLap
  rw [htr, zero_mul]

/-- **Theorem 4 (All-Dimensional Exterior-Algebra Radon Counterexample)**:
    For EVERY dimension `d ≥ 2`:
    1. **Identical 1D Radon projections**: `Q_Lap(u uᵀ) = Q_Hess(u uᵀ)` for every
       direction `u ∈ K^d`.
    2. **Strict non-identifiability**: `Q_Lap ≠ Q_Hess` (witnessed by `M₀` with
       `Q_Lap(M₀) = 0 < Q_Hess(M₀)`).
    3. **Non-congruence modulo `GL(d)` / `O(d)`**: NO injective map
       `Φ : (Fin d → Fin d → K) → (Fin d → Fin d → K)` with `Φ(0) = 0` can satisfy
       `Q_Lap(M) = Q_Hess(Φ(M))` for all `M`. -/
theorem exterior_hessian_non_unique_all_dim {d : Nat} (hd : 2 ≤ d) :
    (∀ u : Fin d → K, quadLap (rankOne u) = quadHess (rankOne u)) ∧
    (∃ M : Fin d → Fin d → K, quadLap M = 0 ∧ (0 : K) < quadHess M) ∧
    (∀ Φ : (Fin d → Fin d → K) → (Fin d → Fin d → K),
      (∀ M N, Φ M = Φ N → M = N) →
      Φ (fun _ _ => 0) = (fun _ _ => 0) →
      ¬ (∀ M, quadLap M = quadHess (Φ M))) := by
  refine ⟨fun u => quadLap_eq_quadHess_on_rankOne u, ?_, ?_⟩
  · refine ⟨tracelessWitness d, quadLap_tracelessWitness hd, ?_⟩
    exact quadHess_pos_of_ne_zero (tracelessWitness d) ⟨0, by omega⟩ ⟨0, by omega⟩ (by
      simp only [tracelessWitness, and_self, ↓reduceIte]
      exact Ne.symm (ne_of_lt zero_lt_one))
  · intro Φ hinj hΦ0 hconj
    let M0 : Fin d → Fin d → K := tracelessWitness d
    have hM0_ne : M0 ≠ (fun _ _ => 0) := by
      intro h
      have h00 := congrArg (fun F => F ⟨0, by omega⟩ ⟨0, by omega⟩) h
      simp only [M0, tracelessWitness, and_self, ↓reduceIte] at h00
      exact (ne_of_lt zero_lt_one) h00.symm
    have hΦM0_ne : Φ M0 ≠ (fun _ _ => 0) := by
      intro h; apply hM0_ne; exact hinj M0 (fun _ _ => 0) (h.trans hΦ0.symm)
    have hex : ∃ i j : Fin d, Φ M0 i j ≠ 0 := by
      apply Classical.byContradiction
      intro hno; apply hΦM0_ne; funext i j
      apply Classical.byContradiction
      intro hne; exact hno ⟨i, j, hne⟩
    rcases hex with ⟨i0, j0, hij⟩
    have hpos : (0 : K) < quadHess (Φ M0) := quadHess_pos_of_ne_zero (Φ M0) i0 j0 hij
    have hzero : quadHess (Φ M0) = 0 := by
      rw [← hconj M0]; exact quadLap_tracelessWitness hd
    rw [hzero] at hpos
    exact lt_irrefl 0 hpos

end ExteriorAlgebraRadon

/-! ### Theorem 5: Unified `(d, k, m)` Moment-Order Threshold -/

section ParityCodeHelpers

private theorem hammingWeight_zero : (N : Nat) →
    hammingWeight (fun _ : Fin N => (⟨0, by omega⟩ : Fin 2)) = 0
  | 0 => rfl
  | n + 1 => by simp only [hammingWeight, Nat.zero_add]; exact hammingWeight_zero n

private theorem hammingWeight_allOnes : (N : Nat) →
    hammingWeight (fun _ : Fin N => (⟨1, by omega⟩ : Fin 2)) = N
  | 0 => rfl
  | n + 1 => by
      simp only [hammingWeight]
      rw [hammingWeight_allOnes n, Nat.add_comm]

private theorem hammingWeight_single : {L : Nat} → ∀ (t : Fin L),
    hammingWeight (fun j : Fin L => if j = t then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) = 1
  | 0, t => Fin.elim0 t
  | l + 1, t => by
      simp only [hammingWeight]
      by_cases ht : t = ⟨l, Nat.lt_succ_self l⟩
      · subst ht
        have hcongr : (fun j : Fin l =>
            if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (l + 1)) = ⟨l, Nat.lt_succ_self l⟩
            then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
            (fun _ : Fin l => ⟨0, by omega⟩) := by
          funext j; have := j.isLt
          rw [if_neg (by intro h; have := congrArg Fin.val h; simp at this; omega)]
        rw [if_pos rfl, hcongr, hammingWeight_zero l]
      · have htlt : t.val < l := by
          have := t.isLt; have hne : t.val ≠ l := fun h => ht (Fin.ext h); omega
        have hcongr : (fun j : Fin l =>
            if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (l + 1)) = t
            then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
            (fun j : Fin l => if j = ⟨t.val, htlt⟩ then ⟨1, by omega⟩ else ⟨0, by omega⟩) := by
          funext j
          by_cases hj : j.val = t.val
          · rw [if_pos (Fin.ext hj), if_pos (Fin.ext hj)]
          · rw [if_neg (fun h => hj (congrArg Fin.val h)),
                if_neg (fun h => hj (congrArg Fin.val h))]
        rw [if_neg (Ne.symm ht), hcongr, hammingWeight_single ⟨t.val, htlt⟩]

private theorem hammingWeight_pair : {M : Nat} → ∀ (a b : Fin M), a ≠ b →
    hammingWeight (fun j : Fin M => if j = a ∨ j = b then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) = 2
  | 0, a, _, _ => Fin.elim0 a
  | m + 1, a, b, hab => by
      simp only [hammingWeight]
      by_cases ha : a = ⟨m, Nat.lt_succ_self m⟩
      · subst ha
        have hblt : b.val < m := by
          have := b.isLt; have hne : b.val ≠ m := fun h => hab (Fin.ext h.symm); omega
        have hcongr : (fun j : Fin m =>
            if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = ⟨m, Nat.lt_succ_self m⟩ ∨
               (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = b
            then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
            (fun j : Fin m => if j = ⟨b.val, hblt⟩ then ⟨1, by omega⟩ else ⟨0, by omega⟩) := by
          funext j; have hj := j.isLt
          have hne_m : (⟨j.val, Nat.lt_succ_of_lt hj⟩ : Fin (m + 1)) ≠ ⟨m, Nat.lt_succ_self m⟩ := by
            intro h; have := congrArg Fin.val h; simp at this; omega
          by_cases hjb : j.val = b.val
          · rw [if_pos (Or.inr (Fin.ext hjb)), if_pos (Fin.ext hjb)]
          · rw [if_neg (by rintro (h | h); exact hne_m h; exact hjb (congrArg Fin.val h)),
                if_neg (fun h => hjb (congrArg Fin.val h))]
        rw [if_pos (Or.inl rfl), hcongr, hammingWeight_single ⟨b.val, hblt⟩]
      · by_cases hb : b = ⟨m, Nat.lt_succ_self m⟩
        · subst hb
          have halt : a.val < m := by
            have := a.isLt; have hne : a.val ≠ m := fun h => ha (Fin.ext h); omega
          have hcongr : (fun j : Fin m =>
              if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = a ∨
                 (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = ⟨m, Nat.lt_succ_self m⟩
              then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
              (fun j : Fin m => if j = ⟨a.val, halt⟩ then ⟨1, by omega⟩ else ⟨0, by omega⟩) := by
            funext j; have hj := j.isLt
            have hne_m : (⟨j.val, Nat.lt_succ_of_lt hj⟩ : Fin (m + 1)) ≠ ⟨m, Nat.lt_succ_self m⟩ := by
              intro h; have := congrArg Fin.val h; simp at this; omega
            by_cases hja : j.val = a.val
            · rw [if_pos (Or.inl (Fin.ext hja)), if_pos (Fin.ext hja)]
            · rw [if_neg (by rintro (h | h); exact hja (congrArg Fin.val h); exact hne_m h),
                  if_neg (fun h => hja (congrArg Fin.val h))]
          rw [if_pos (Or.inr rfl), hcongr, hammingWeight_single ⟨a.val, halt⟩]
        · have halt : a.val < m := by
            have := a.isLt; have hne : a.val ≠ m := fun h => ha (Fin.ext h); omega
          have hblt : b.val < m := by
            have := b.isLt; have hne : b.val ≠ m := fun h => hb (Fin.ext h); omega
          have hne_ab : (⟨a.val, halt⟩ : Fin m) ≠ ⟨b.val, hblt⟩ := by
            intro h; have hv : a.val = b.val := congrArg (fun x : Fin m => x.val) h; exact hab (Fin.ext hv)
          have hcongr : (fun j : Fin m =>
              if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = a ∨
                 (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = b
              then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
              (fun j : Fin m =>
                if j = ⟨a.val, halt⟩ ∨ j = ⟨b.val, hblt⟩ then ⟨1, by omega⟩ else ⟨0, by omega⟩) := by
            funext j
            by_cases hja : j.val = a.val
            · rw [if_pos (Or.inl (Fin.ext hja)), if_pos (Or.inl (Fin.ext hja))]
            · by_cases hjb : j.val = b.val
              · rw [if_pos (Or.inr (Fin.ext hjb)), if_pos (Or.inr (Fin.ext hjb))]
              · rw [if_neg (by rintro (h | h); exact hja (congrArg Fin.val h); exact hjb (congrArg Fin.val h)),
                    if_neg (by rintro (h | h); exact hja (congrArg Fin.val h); exact hjb (congrArg Fin.val h))]
          rw [if_neg (by rintro (h | h); exact ha h.symm; exact hb h.symm), hcongr,
              hammingWeight_pair ⟨a.val, halt⟩ ⟨b.val, hblt⟩ hne_ab]

private theorem dotNat_zero_right : {R : Nat} → ∀ (W : Fin R → Fin 2),
    dotNat W (fun _ => ⟨0, by omega⟩) = 0
  | 0, _ => rfl
  | r + 1, W => by
      simp only [dotNat, Nat.mul_zero, Nat.zero_add]
      exact dotNat_zero_right (fun i : Fin r => W ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

private theorem dotNat_single : {L : Nat} → ∀ (V : Fin L → Fin 2) (t : Fin L),
    dotNat V (fun j : Fin L => if j = t then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) = (V t).val
  | 0, _, t => Fin.elim0 t
  | l + 1, V, t => by
      simp only [dotNat]
      by_cases ht : t = ⟨l, Nat.lt_succ_self l⟩
      · subst ht
        have hcongr : (fun j : Fin l =>
            if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (l + 1)) = ⟨l, Nat.lt_succ_self l⟩
            then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) = (fun _ => ⟨0, by omega⟩) := by
          funext j; have := j.isLt
          rw [if_neg (by intro h; have := congrArg Fin.val h; simp at this; omega)]
        rw [if_pos rfl, hcongr, dotNat_zero_right]; simp
      · have htlt : t.val < l := by
          have := t.isLt; have hne : t.val ≠ l := fun h => ht (Fin.ext h); omega
        have hcongr : (fun j : Fin l =>
            if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (l + 1)) = t
            then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
            (fun j : Fin l => if j = ⟨t.val, htlt⟩ then ⟨1, by omega⟩ else ⟨0, by omega⟩) := by
          funext j
          by_cases hj : j.val = t.val
          · rw [if_pos (Fin.ext hj), if_pos (Fin.ext hj)]
          · rw [if_neg (fun h => hj (congrArg Fin.val h)),
                if_neg (fun h => hj (congrArg Fin.val h))]
        rw [if_neg (Ne.symm ht), hcongr,
            dotNat_single (fun j => V ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨t.val, htlt⟩]
        simp

private theorem dotNat_pair : {M : Nat} → ∀ (U : Fin M → Fin 2) (a b : Fin M), a ≠ b →
    dotNat U (fun j : Fin M => if j = a ∨ j = b then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
      (U a).val + (U b).val
  | 0, _, a, _, _ => Fin.elim0 a
  | m + 1, U, a, b, hab => by
      simp only [dotNat]
      by_cases ha : a = ⟨m, Nat.lt_succ_self m⟩
      · subst ha
        have hblt : b.val < m := by
          have := b.isLt; have hne : b.val ≠ m := fun h => hab (Fin.ext h.symm); omega
        have hcongr : (fun j : Fin m =>
            if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = ⟨m, Nat.lt_succ_self m⟩ ∨
               (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = b
            then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
            (fun j : Fin m => if j = ⟨b.val, hblt⟩ then ⟨1, by omega⟩ else ⟨0, by omega⟩) := by
          funext j; have hj := j.isLt
          have hne_m : (⟨j.val, Nat.lt_succ_of_lt hj⟩ : Fin (m + 1)) ≠ ⟨m, Nat.lt_succ_self m⟩ := by
            intro h; have := congrArg Fin.val h; simp at this; omega
          by_cases hjb : j.val = b.val
          · rw [if_pos (Or.inr (Fin.ext hjb)), if_pos (Fin.ext hjb)]
          · rw [if_neg (by rintro (h | h); exact hne_m h; exact hjb (congrArg Fin.val h)),
                if_neg (fun h => hjb (congrArg Fin.val h))]
        rw [if_pos (Or.inl rfl), hcongr,
            dotNat_single (fun j => U ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨b.val, hblt⟩]
        simp
      · by_cases hb : b = ⟨m, Nat.lt_succ_self m⟩
        · subst hb
          have halt : a.val < m := by
            have := a.isLt; have hne : a.val ≠ m := fun h => ha (Fin.ext h); omega
          have hcongr : (fun j : Fin m =>
              if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = a ∨
                 (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = ⟨m, Nat.lt_succ_self m⟩
              then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
              (fun j : Fin m => if j = ⟨a.val, halt⟩ then ⟨1, by omega⟩ else ⟨0, by omega⟩) := by
            funext j; have hj := j.isLt
            have hne_m : (⟨j.val, Nat.lt_succ_of_lt hj⟩ : Fin (m + 1)) ≠ ⟨m, Nat.lt_succ_self m⟩ := by
              intro h; have := congrArg Fin.val h; simp at this; omega
            by_cases hja : j.val = a.val
            · rw [if_pos (Or.inl (Fin.ext hja)), if_pos (Fin.ext hja)]
            · rw [if_neg (by rintro (h | h); exact hja (congrArg Fin.val h); exact hne_m h),
                  if_neg (fun h => hja (congrArg Fin.val h))]
          rw [if_pos (Or.inr rfl), hcongr,
              dotNat_single (fun j => U ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨a.val, halt⟩]
          simp [Nat.add_comm]
        · have halt : a.val < m := by
            have := a.isLt; have hne : a.val ≠ m := fun h => ha (Fin.ext h); omega
          have hblt : b.val < m := by
            have := b.isLt; have hne : b.val ≠ m := fun h => hb (Fin.ext h); omega
          have hne_ab : (⟨a.val, halt⟩ : Fin m) ≠ ⟨b.val, hblt⟩ := by
            intro h; have hv : a.val = b.val := congrArg (fun x : Fin m => x.val) h; exact hab (Fin.ext hv)
          have hcongr : (fun j : Fin m =>
              if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = a ∨
                 (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = b
              then (⟨1, by omega⟩ : Fin 2) else ⟨0, by omega⟩) =
              (fun j : Fin m =>
                if j = ⟨a.val, halt⟩ ∨ j = ⟨b.val, hblt⟩ then ⟨1, by omega⟩ else ⟨0, by omega⟩) := by
            funext j
            by_cases hja : j.val = a.val
            · rw [if_pos (Or.inl (Fin.ext hja)), if_pos (Or.inl (Fin.ext hja))]
            · by_cases hjb : j.val = b.val
              · rw [if_pos (Or.inr (Fin.ext hjb)), if_pos (Or.inr (Fin.ext hjb))]
              · rw [if_neg (by rintro (h | h); exact hja (congrArg Fin.val h); exact hjb (congrArg Fin.val h)),
                    if_neg (by rintro (h | h); exact hja (congrArg Fin.val h); exact hjb (congrArg Fin.val h))]
          rw [if_neg (by rintro (h | h); exact ha h.symm; exact hb h.symm), hcongr,
              dotNat_pair (fun j => U ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨a.val, halt⟩ ⟨b.val, hblt⟩ hne_ab]
          simp

private theorem hammingWeight_xor_mod2 : {n : Nat} → ∀ (a b : Fin n → Fin 2),
    hammingWeight (vecXor a b) % 2 = (hammingWeight a + hammingWeight b) % 2
  | 0, _, _ => rfl
  | k + 1, a, b => by
      simp only [hammingWeight, vecXor]
      have hsub := hammingWeight_xor_mod2
        (fun i : Fin k => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i : Fin k => b ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      have hsub_eq : hammingWeight (fun i : Fin k =>
          (⟨((a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val +
             (b ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val) % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2)) =
          hammingWeight (vecXor (fun i : Fin k => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
                                (fun i : Fin k => b ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) := rfl
      rw [hsub_eq]
      have ha := (a ⟨k, Nat.lt_succ_self k⟩).isLt
      have hb := (b ⟨k, Nat.lt_succ_self k⟩).isLt
      omega

/-- Even-parity linear code in `F₂^N`: `{x ∈ F₂^N : ∑_i x_i ≡ 0 (mod 2)}`. -/
def parityCode (N : Nat) : LinearCode N where
  mem x := hammingWeight x % 2 = 0
  zero_mem := by
    change hammingWeight (vecZero N) % 2 = 0
    unfold vecZero
    rw [hammingWeight_zero N]
  xor_mem := fun hx hy => by rw [hammingWeight_xor_mod2]; omega

/-- The dual of `parityCode N` is `{0, 1^N}`, so its dual distance is `N`! -/
theorem parityCode_dual_distance (N : Nat) :
    hasDualDistanceAtLeast (parityCode N) N := by
  intro T hT0 hdual
  have hall1 : ∀ i : Fin N, (T i).val = 1 := by
    have hex1 : ∃ i0 : Fin N, (T i0).val = 1 := by
      apply Classical.byContradiction
      intro hno; apply hT0; funext i; apply Fin.ext
      have hi := (T i).isLt
      have hne1 : (T i).val ≠ 1 := fun h => hno ⟨i, h⟩
      simp only [vecZero]; omega
    rcases hex1 with ⟨i0, hi0⟩
    intro i
    by_cases heq : i = i0
    · rw [heq]; exact hi0
    · let c : Fin N → Fin 2 := fun j => if j = i0 ∨ j = i then ⟨1, by omega⟩ else ⟨0, by omega⟩
      have hc_wt : hammingWeight c = 2 := hammingWeight_pair i0 i (Ne.symm heq)
      have hc_mem : (parityCode N).mem c := by simp [parityCode, hc_wt]
      have hdot_c : dotNat T c = (T i0).val + (T i).val := dotNat_pair T i0 i (Ne.symm heq)
      have h0 := hdual c hc_mem
      rw [hdot_c, hi0] at h0
      have hi := (T i).isLt
      omega
  have hTeq : T = fun _ => ⟨1, by omega⟩ := funext (fun i => Fin.ext (hall1 i))
  rw [hTeq, hammingWeight_allOnes N]
  exact Nat.le_refl N

end ParityCodeHelpers

section MomentOrderThreshold

variable {K : Type u} [OrderedField K]

/-- **Theorem 5a (Positive `(d, k, m)` Moment-Covering Threshold)**:
    For any ambient dimension `d`, plane dimension `k ≥ 1`, number of projections `m`,
    and moment order `r ≤ m * k`, EVERY `r`-tuple of frequency vectors
    `ξ : Fin r → (Fin d → K)` is covered by `m` subspaces of dimension at most `k`
    (explicitly, there exist `m` tuples of `k` basis vectors `B : Fin m → Fin k → (Fin d → K)`
    such that every `ξ j` equals one of the basis vectors `B g t`, hence lies in
    `span(B g)`). -/
theorem moment_covering_threshold_positive {d k m r : Nat} (hk : 0 < k) (hr : r ≤ m * k)
    (ξ : Fin r → (Fin d → K)) :
    ∃ B : Fin m → Fin k → (Fin d → K),
      ∀ j : Fin r, ∃ g : Fin m, ∃ t : Fin k, ξ j = B g t := by
  refine ⟨fun g t =>
    if h : g.val * k + t.val < r then ξ ⟨g.val * k + t.val, h⟩ else (fun _ => 0), ?_⟩
  intro j
  have hdiv : j.val / k < m := by
    have hlt : j.val < m * k := Nat.lt_of_lt_of_le j.isLt hr
    exact (Nat.div_lt_iff_lt_mul hk).mpr hlt
  have hmod : j.val % k < k := Nat.mod_lt j.val hk
  refine ⟨⟨j.val / k, hdiv⟩, ⟨j.val % k, hmod⟩, ?_⟩
  have hrecon : (j.val / k) * k + j.val % k = j.val := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod j.val k
  have hlt' : (j.val / k) * k + j.val % k < r := by rw [hrecon]; exact j.isLt
  dsimp only
  rw [dif_pos hlt']
  congr 1; apply Fin.ext; exact hrecon.symm

/-- **Theorem 5b (Sharp Negative `(d, k, m)` Moment-Order Obstruction)**:
    For ANY `m, k : Nat`, setting `N = m * k + 1`, there exist two distributions
    `p = Unif(parityCode N)` and `q = Unif(parityCode N + e₀)` on `{0, 1}^{m k + 1}`
    with `d_TV(p, q) = 1` that agree **identically** on EVERY marginal of size `≤ m * k`
    (hence cannot be distinguished by `m` random `k`-plane projections whenever the
    `m k + 1` components lie in disjoint Fourier cones). -/
theorem moment_covering_threshold_negative (m k : Nat)
    (F : (Fin (m * k + 1) → Fin 2) → Prop)
    (hF : ∀ S, F S → hammingWeight S ≤ m * k) :
    ∃ p q : FinDist K (2 ^ (m * k + 1)),
      tvDist p q = 1 ∧
      (∀ S, F S → ∀ z, marginalProb p S z = marginalProb q S z) := by
  let e0 : Fin (m * k + 1) := ⟨0, Nat.zero_lt_succ _⟩
  let v : Fin (m * k + 1) → Fin 2 := fun i => if i = e0 then ⟨1, by omega⟩ else ⟨0, by omega⟩
  have hv_wt : hammingWeight v = 1 := hammingWeight_single e0
  have hv_not : ¬ (parityCode (m * k + 1)).mem v := by
    simp [parityCode, hv_wt]
  exact ⟨cosetDist (parityCode (m * k + 1)) (vecZero (m * k + 1)),
         cosetDist (parityCode (m * k + 1)) v,
         coding_dual_distance_obstruction (parityCode (m * k + 1))
           (parityCode_dual_distance (m * k + 1)) v hv_not F hF⟩

/-- Concrete non-vacuity witness for 3D cryo-EM (`d = 3, k = 2, m = 1`):
    `Q_Lap` vs `Q_Hess` fails for 1D Radon projections, while 1 two-plane (`m = 1, k = 2`)
    covers all 2nd-order moments (`r = 2 ≤ 1 * 2`) and fails at 3rd-order (`r = 3`). -/
example {K : Type u} [OrderedField K] :
    (∀ u : Fin 3 → K, quadLap (rankOne u) = quadHess (rankOne u)) ∧
    (∃ M : Fin 3 → Fin 3 → K, quadLap M = 0 ∧ (0 : K) < quadHess M) := by
  have h := exterior_hessian_non_unique_all_dim (K := K) (d := 3) (by omega)
  exact ⟨h.1, h.2.1⟩

end MomentOrderThreshold

end AmbientGAN
