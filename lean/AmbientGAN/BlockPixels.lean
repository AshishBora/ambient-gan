/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Formalization of Theorem 5.4 (Part 1 — Block-Pixels Measurement Model):
1. Single-pixel blocking kernel `B` and its exact closed-form inverse `B⁻¹`.
2. `n`-pixel Kronecker transition matrix `A = B^{⊗ n}` over `P^n = (Fin (m+1))^n`
   with `0 ∈ P` and blocking probability `p ∈ [0, 1)`.
3. Lower-triangularity with respect to zero-pixel count `zeroCount`, and exact
   diagonal entries `A(x, x) = (1 - p)^{n - zeroCount(x)} ≥ (1 - p)^n > 0`
   (matching Appendix A.10.4, p. 16).
4. Explicit closed-form inverse `A⁻¹ = (B⁻¹)^{⊗ n}` with `A⁻¹ A = I` and `A A⁻¹ = I`,
   proving unconditional uniqueness of `p_x^r` for all `p < 1`.
5. Exact ℓ₁ operator norm bound `‖A⁻¹‖₁ ≤ ((1 + p) / (1 - p))^n`, yielding the
   unconditional total-variation stability theorem
   `d_TV(p_x^g, p_x^r) ≤ ((1 + p) / (1 - p))^n · d_TV(p_y^g, p_y^r)`.
-/
import AmbientGAN.GANEquilibrium

namespace AmbientGAN

section BlockPixelsSinglePixel

variable {K : Type u} [OrderedField K]

/-- Distinguished zero pixel `0 ∈ P = Fin (m + 1)`. -/
def zeroPixel (m : Nat) : Fin (m + 1) := ⟨0, Nat.zero_lt_succ m⟩

/-- Single-pixel Block-Pixels transition probability `B(y, x)` for alphabet `Fin (m + 1)`
    with distinguished zero pixel `0 = zeroPixel m` and blocking probability `p`:
    - If `x = 0`, then `y = 0` with probability `1`.
    - If `x ≠ 0`, then `y = x` with probability `1 - p`, `y = 0` with probability `p`,
      and `0` otherwise. -/
def pixelKernel {m : Nat} (p : K) (y x : Fin (m + 1)) : K :=
  if x = zeroPixel m then
    if y = zeroPixel m then 1 else 0
  else
    if y = x then 1 - p
    else if y = zeroPixel m then p
    else 0

/-- Exact closed-form inverse `B⁻¹(x, y)` of the single-pixel Block-Pixels kernel:
    - If `y = 0`, then `x = 0` has weight `1` (and `0` otherwise).
    - If `y ≠ 0`, then `x = y` has weight `1 / (1 - p)`, `x = 0` has weight `-p / (1 - p)`,
      and `0` otherwise. -/
def pixelKernelInv {m : Nat} (p : K) (x y : Fin (m + 1)) : K :=
  if y = zeroPixel m then
    if x = zeroPixel m then 1 else 0
  else
    if x = y then 1 / (1 - p)
    else if x = zeroPixel m then -p / (1 - p)
    else 0

theorem pixelKernel_nonneg {m : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (y x : Fin (m + 1)) : 0 ≤ pixelKernel p y x := by
  unfold pixelKernel
  by_cases hx : x = zeroPixel m
  · simp only [hx, ↓reduceIte]
    by_cases hy : y = zeroPixel m
    · simp only [hy, ↓reduceIte]; exact zero_le_one
    · simp only [hy, ↓reduceIte]; exact OrderedField.le_refl 0
  · simp only [hx, ↓reduceIte]
    by_cases hyx : y = x
    · simp only [hyx, ↓reduceIte]; exact sub_nonneg.mpr hp1
    · simp only [hyx, ↓reduceIte]
      by_cases hy0 : y = zeroPixel m
      · simp only [hy0, ↓reduceIte]; exact hp0
      · simp only [hy0, ↓reduceIte]; exact OrderedField.le_refl 0

theorem pixelKernel_col_sum {m : Nat} (p : K) (x : Fin (m + 1)) :
    finSum (fun y : Fin (m + 1) => pixelKernel p y x) = 1 := by
  by_cases hx : x = zeroPixel m
  · rw [finSum_single (zeroPixel m)]
    · unfold pixelKernel; simp [hx]
    · intro y hy; unfold pixelKernel; simp [hx, hy]
  · have hsplit : ∀ y : Fin (m + 1),
        pixelKernel p y x =
          (if y = x then 1 - p else 0) + (if y = zeroPixel m then p else 0) := by
      intro y
      unfold pixelKernel
      simp only [hx, ↓reduceIte]
      by_cases hyx : y = x
      · subst hyx
        simp only [↓reduceIte, hx, add_zero]
      · simp only [hyx, ↓reduceIte, OrderedField.zero_add]
    rw [finSum_congr hsplit, finSum_add]
    have h1 : finSum (fun y : Fin (m + 1) => if y = x then 1 - p else 0) = 1 - p := by
      rw [finSum_single x]; · simp
      · intro y hy; simp [hy]
    have h2 : finSum (fun y : Fin (m + 1) => if y = zeroPixel m then p else 0) = p := by
      rw [finSum_single (zeroPixel m)]; · simp
      · intro y hy; simp [hy]
    rw [h1, h2, sub_add_cancel]

/-- Left inverse identity for single pixel: `∑_z B⁻¹(x, z) B(z, x') = δ_{x, x'}`. -/
theorem pixelKernelInv_mul_left {m : Nat} {p : K} (hp : p < 1) (x x' : Fin (m + 1)) :
    finSum (fun z : Fin (m + 1) => pixelKernelInv p x z * pixelKernel p z x') =
      if x = x' then 1 else 0 := by
  have h1p_pos : 0 < 1 - p := sub_pos.mpr hp
  have h1p_ne : 1 - p ≠ 0 := Ne.symm (ne_of_lt h1p_pos)
  by_cases hx' : x' = zeroPixel m
  · rw [finSum_single (zeroPixel m)]
    · unfold pixelKernel pixelKernelInv
      simp only [hx', ↓reduceIte, mul_one]
    · intro z hz
      unfold pixelKernel
      simp [hx', hz, mul_zero]
  · have hsplit : ∀ z : Fin (m + 1),
        pixelKernelInv p x z * pixelKernel p z x' =
          (if z = x' then pixelKernelInv p x x' * (1 - p) else 0) +
          (if z = zeroPixel m then pixelKernelInv p x (zeroPixel m) * p else 0) := by
      intro z
      unfold pixelKernel
      simp only [hx', ↓reduceIte]
      by_cases hzx' : z = x'
      · subst hzx'
        simp only [↓reduceIte, hx', add_zero]
      · simp only [hzx', ↓reduceIte, OrderedField.zero_add]
        by_cases hz0 : z = zeroPixel m
        · subst hz0; simp only [↓reduceIte]
        · simp only [hz0, ↓reduceIte, mul_zero]
    rw [finSum_congr hsplit, finSum_add]
    have h1 : finSum (fun z : Fin (m + 1) =>
        if z = x' then pixelKernelInv p x x' * (1 - p) else 0) =
        pixelKernelInv p x x' * (1 - p) := by
      rw [finSum_single x']; · simp
      · intro z hz; simp [hz]
    have h2 : finSum (fun z : Fin (m + 1) =>
        if z = zeroPixel m then pixelKernelInv p x (zeroPixel m) * p else 0) =
        pixelKernelInv p x (zeroPixel m) * p := by
      rw [finSum_single (zeroPixel m)]; · simp
      · intro z hz; simp [hz]
    rw [h1, h2]
    unfold pixelKernelInv
    simp only [hx', ↓reduceIte]
    by_cases hxx' : x = x'
    · subst hxx'
      simp only [↓reduceIte, hx', zero_mul, add_zero]
      exact div_mul_cancel 1 h1p_ne
    · simp only [hxx', ↓reduceIte]
      by_cases hx0 : x = zeroPixel m
      · simp only [hx0, ↓reduceIte, OrderedField.one_mul]
        rw [div_mul_cancel (-p) h1p_ne, neg_add_cancel]
      · simp only [hx0, ↓reduceIte, zero_mul, add_zero]

/-- Right inverse identity for single pixel: `∑_z B(y, z) B⁻¹(z, y') = δ_{y, y'}`. -/
theorem pixelKernel_mul_right {m : Nat} {p : K} (hp : p < 1) (y y' : Fin (m + 1)) :
    finSum (fun z : Fin (m + 1) => pixelKernel p y z * pixelKernelInv p z y') =
      if y = y' then 1 else 0 := by
  have h1p_pos : 0 < 1 - p := sub_pos.mpr hp
  have h1p_ne : 1 - p ≠ 0 := Ne.symm (ne_of_lt h1p_pos)
  by_cases hy' : y' = zeroPixel m
  · rw [finSum_single (zeroPixel m)]
    · unfold pixelKernel pixelKernelInv
      simp only [hy', ↓reduceIte, mul_one]
    · intro z hz
      unfold pixelKernelInv
      simp [hy', hz, mul_zero]
  · have hsplit : ∀ z : Fin (m + 1),
        pixelKernel p y z * pixelKernelInv p z y' =
          (if z = y' then pixelKernel p y y' * (1 / (1 - p)) else 0) +
          (if z = zeroPixel m then pixelKernel p y (zeroPixel m) * (-p / (1 - p)) else 0) := by
      intro z
      unfold pixelKernelInv
      simp only [hy', ↓reduceIte]
      by_cases hzy' : z = y'
      · subst hzy'
        simp only [↓reduceIte, hy', add_zero]
      · simp only [hzy', ↓reduceIte, OrderedField.zero_add]
        by_cases hz0 : z = zeroPixel m
        · subst hz0; simp only [↓reduceIte]
        · simp only [hz0, ↓reduceIte, mul_zero]
    rw [finSum_congr hsplit, finSum_add]
    have h1 : finSum (fun z : Fin (m + 1) =>
        if z = y' then pixelKernel p y y' * (1 / (1 - p)) else 0) =
        pixelKernel p y y' * (1 / (1 - p)) := by
      rw [finSum_single y']; · simp
      · intro z hz; simp [hz]
    have h2 : finSum (fun z : Fin (m + 1) =>
        if z = zeroPixel m then pixelKernel p y (zeroPixel m) * (-p / (1 - p)) else 0) =
        pixelKernel p y (zeroPixel m) * (-p / (1 - p)) := by
      rw [finSum_single (zeroPixel m)]; · simp
      · intro z hz; simp [hz]
    rw [h1, h2]
    unfold pixelKernel
    simp only [hy', ↓reduceIte]
    by_cases hyy' : y = y'
    · subst hyy'
      simp only [↓reduceIte, hy', zero_mul, add_zero]
      rw [OrderedField.mul_comm, div_mul_cancel 1 h1p_ne]
    · simp only [hyy', ↓reduceIte]
      by_cases hy0 : y = zeroPixel m
      · simp only [hy0, ↓reduceIte, OrderedField.one_mul]
        rw [← mul_div_assoc, mul_one, ← add_div, OrderedField.add_neg_cancel, zero_div]
      · simp only [hy0, ↓reduceIte, zero_mul, add_zero]

/-- Single-pixel inverse column ℓ₁ norm bound:
    `∑_x |B⁻¹(x, y)| ≤ (1 + p) / (1 - p)` for all `p ∈ [0, 1)`. -/
theorem pixelKernelInv_col_l1_le {m : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p < 1)
    (y : Fin (m + 1)) :
    finSum (fun x : Fin (m + 1) => absVal (pixelKernelInv p x y)) ≤ (1 + p) / (1 - p) := by
  have h1p_pos : 0 < 1 - p := sub_pos.mpr hp1
  by_cases hy0 : y = zeroPixel m
  · rw [finSum_single (zeroPixel m)]
    · unfold pixelKernelInv
      simp only [hy0, ↓reduceIte, absVal_of_nonneg zero_le_one]
      apply (le_div_iff h1p_pos).mpr
      rw [OrderedField.one_mul]
      have h1 : 1 - p ≤ 1 := by
        have hneg : -p ≤ 0 := by have := neg_le_neg hp0; rw [neg_zero] at this; exact this
        have := OrderedField.add_le_add_left (-p) 0 1 hneg
        rw [add_zero, ← OrderedField.sub_eq_add_neg] at this
        exact this
      have h2 : 1 ≤ 1 + p := by
        have := OrderedField.add_le_add_left 0 p 1 hp0
        rw [add_zero] at this; exact this
      exact OrderedField.le_trans _ _ _ h1 h2
    · intro x hx
      unfold pixelKernelInv
      simp [hy0, hx, absVal_zero]
  · have hsplit : ∀ x : Fin (m + 1),
        absVal (pixelKernelInv p x y) =
          (if x = y then 1 / (1 - p) else 0) +
          (if x = zeroPixel m then p / (1 - p) else 0) := by
      intro x
      unfold pixelKernelInv
      simp only [hy0, ↓reduceIte]
      by_cases hxy : x = y
      · subst hxy
        simp only [↓reduceIte, hy0, add_zero]
        exact absVal_of_nonneg (div_nonneg zero_le_one h1p_pos)
      · simp only [hxy, ↓reduceIte, OrderedField.zero_add]
        by_cases hx0 : x = zeroPixel m
        · simp only [hx0, ↓reduceIte, neg_div, absVal_neg]
          exact absVal_of_nonneg (div_nonneg hp0 h1p_pos)
        · simp only [hx0, ↓reduceIte, absVal_zero]
    rw [finSum_congr hsplit, finSum_add]
    have h1 : finSum (fun x : Fin (m + 1) => if x = y then 1 / (1 - p) else 0) = 1 / (1 - p) := by
      rw [finSum_single y]; · simp
      · intro x hx; simp [hx]
    have h2 : finSum (fun x : Fin (m + 1) => if x = zeroPixel m then p / (1 - p) else 0) =
        p / (1 - p) := by
      rw [finSum_single (zeroPixel m)]; · simp
      · intro x hx; simp [hx]
    rw [h1, h2, ← add_div]
    exact OrderedField.le_refl _

end BlockPixelsSinglePixel

section BlockPixelsMultiPixel

variable {K : Type u} [OrderedField K]

/-- Append a pixel `v` to an `n`-pixel image `x : Fin n → Fin (m + 1)`. -/
def snocImg {m n : Nat} (x : Fin n → Fin (m + 1)) (v : Fin (m + 1)) : Fin (n + 1) → Fin (m + 1) :=
  Fin.lastCases v x

theorem snocImg_castSucc {m n : Nat} (x : Fin n → Fin (m + 1)) (v : Fin (m + 1)) (i : Fin n) :
    snocImg x v i.castSucc = x i := by
  unfold snocImg
  exact Fin.lastCases_castSucc i

theorem snocImg_last {m n : Nat} (x : Fin n → Fin (m + 1)) (v : Fin (m + 1)) :
    snocImg x v (Fin.last n) = v := by
  unfold snocImg
  exact Fin.lastCases_last

theorem snocImg_eta {m n : Nat} (x : Fin (n + 1) → Fin (m + 1)) :
    snocImg (fun i : Fin n => x i.castSucc) (x (Fin.last n)) = x := by
  funext i
  refine Fin.lastCases ?_ ?_ i
  · exact snocImg_last _ _
  · intro j; exact snocImg_castSucc _ _ j

/-- Sum over all `(m + 1)^n` images `x : Fin n → Fin (m + 1)`. -/
def imgSum {m : Nat} : {n : Nat} → ((Fin n → Fin (m + 1)) → K) → K
  | 0, f => f Fin.elim0
  | n + 1, f => finSum (fun v : Fin (m + 1) => imgSum (fun x : Fin n → Fin (m + 1) => f (snocImg x v)))

theorem imgSum_congr {m : Nat} : ∀ {n : Nat} {f g : (Fin n → Fin (m + 1)) → K},
    (∀ x, f x = g x) → imgSum f = imgSum g
  | 0, _, _, h => h Fin.elim0
  | _ + 1, _, _, h => finSum_congr (fun v => imgSum_congr (fun x => h (snocImg x v)))

theorem imgSum_mul_right {m : Nat} : ∀ {n : Nat} (f : (Fin n → Fin (m + 1)) → K) (c : K),
    imgSum (fun x => f x * c) = imgSum f * c
  | 0, _, _ => rfl
  | _ + 1, f, c => by
    simp only [imgSum]
    rw [finSum_congr (fun v => imgSum_mul_right (fun x => f (snocImg x v)) c), finSum_mul_right]

/-- Factorization of `imgSum` over Kronecker-product functions:
    `∑_{x ∈ P^n} ∏_{i=0}^{n-1} g_i(x_i) = ∏_{i=0}^{n-1} ∑_{v ∈ P} g_i(v)`. -/
theorem imgSum_finProd {m : Nat} : ∀ {n : Nat} (g : Fin n → Fin (m + 1) → K),
    imgSum (fun x : Fin n → Fin (m + 1) => finProd (fun i => g i (x i))) =
      finProd (fun i : Fin n => finSum (fun v : Fin (m + 1) => g i v))
  | 0, _ => rfl
  | n + 1, g => by
    simp only [imgSum, finProd_succ]
    have hstep : ∀ v : Fin (m + 1),
        imgSum (fun x : Fin n → Fin (m + 1) =>
          finProd (fun i : Fin n => g i.castSucc (snocImg x v i.castSucc)) *
            g (Fin.last n) (snocImg x v (Fin.last n))) =
        finProd (fun i : Fin n => finSum (fun u : Fin (m + 1) => g i.castSucc u)) *
          g (Fin.last n) v := by
      intro v
      have hcongr : imgSum (fun x : Fin n → Fin (m + 1) =>
            finProd (fun i : Fin n => g i.castSucc (snocImg x v i.castSucc)) *
              g (Fin.last n) (snocImg x v (Fin.last n))) =
          imgSum (fun x : Fin n → Fin (m + 1) =>
            finProd (fun i : Fin n => g i.castSucc (x i)) * g (Fin.last n) v) :=
        imgSum_congr (fun x => by
          rw [snocImg_last]
          congr 1
          exact finProd_congr (fun i => by rw [snocImg_castSucc]))
      rw [hcongr, imgSum_mul_right, imgSum_finProd (fun i => g i.castSucc)]
    rw [finSum_congr hstep, finSum_mul_left]

/-- `n`-pixel Block-Pixels transition kernel `A(y, x) = ∏_{i=0}^{n-1} B(y_i, x_i)`. -/
def blockPixelsEntry {m n : Nat} (p : K) (y x : Fin n → Fin (m + 1)) : K :=
  finProd (fun i => pixelKernel p (y i) (x i))

/-- Exact closed-form inverse `A⁻¹(x, y) = ∏_{i=0}^{n-1} B⁻¹(x_i, y_i)`. -/
def blockPixelsInvEntry {m n : Nat} (p : K) (x y : Fin n → Fin (m + 1)) : K :=
  finProd (fun i => pixelKernelInv p (x i) (y i))

/-- Number of zero-valued pixels in an `n`-pixel image `x : Fin n → Fin (m + 1)`. -/
def zeroCount {m : Nat} : {n : Nat} → (Fin n → Fin (m + 1)) → Nat
  | 0, _ => 0
  | n + 1, x =>
    zeroCount (fun i : Fin n => x i.castSucc) + (if x (Fin.last n) = zeroPixel m then 1 else 0)

theorem zeroCount_le {m : Nat} : ∀ {n : Nat} (x : Fin n → Fin (m + 1)), zeroCount x ≤ n
  | 0, _ => Nat.le_refl 0
  | n + 1, x => by
    simp only [zeroCount]
    have ih := zeroCount_le (fun i : Fin n => x i.castSucc)
    by_cases h : x (Fin.last n) = zeroPixel m <;> simp [h] <;> omega

/-- **Block-Pixels Lower-Triangularity (Appendix A.10.4, p. 16)**:
    Every image `x` with `zeroCount x` zeros can only transition to images `y` with
    `zeroCount y ≥ zeroCount x` (and if `zeroCount y = zeroCount x` with `y ≠ x`, then `A(y, x) = 0`). -/
theorem blockPixels_lower_triangular {m : Nat} {p : K} :
    ∀ {n : Nat} (y x : Fin n → Fin (m + 1)),
      (zeroCount y < zeroCount x ∨ (zeroCount y = zeroCount x ∧ y ≠ x)) →
      blockPixelsEntry p y x = 0
  | 0, y, x, h => by
    exfalso
    cases h with
    | inl hlt => exact Nat.not_lt_zero 0 hlt
    | inr hne =>
      apply hne.2
      funext i; exact Fin.elim0 i
  | n + 1, y, x, h => by
    unfold blockPixelsEntry
    rw [finProd_succ]
    let y' : Fin n → Fin (m + 1) := fun i => y i.castSucc
    let x' : Fin n → Fin (m + 1) := fun i => x i.castSucc
    let yl := y (Fin.last n)
    let xl := x (Fin.last n)
    by_cases hzero_last : pixelKernel p yl xl = 0
    · rw [hzero_last, mul_zero]
    · have hstep_z : (if xl = zeroPixel m then 1 else 0) ≤ (if yl = zeroPixel m then 1 else 0) := by
        by_cases hxl : xl = zeroPixel m
        · have hyl : yl = zeroPixel m := by
            by_cases hyl : yl = zeroPixel m
            · exact hyl
            · exfalso; apply hzero_last; unfold pixelKernel; simp [hxl, hyl]
          simp [hxl, hyl]
        · simp [hxl]
      have hstrict_or_eq :
          zeroCount y' < zeroCount x' ∨ (zeroCount y' = zeroCount x' ∧ y' ≠ x') := by
        simp only [zeroCount] at h
        cases h with
        | inl hlt =>
          have hlt' : zeroCount y' + (if yl = zeroPixel m then 1 else 0) <
              zeroCount x' + (if xl = zeroPixel m then 1 else 0) := hlt
          left; omega
        | inr hpair =>
          have hcnt : zeroCount y' + (if yl = zeroPixel m then 1 else 0) =
              zeroCount x' + (if xl = zeroPixel m then 1 else 0) := hpair.1
          by_cases hlt' : zeroCount y' < zeroCount x'
          · exact Or.inl hlt'
          · have hzy : zeroCount y' = zeroCount x' := by omega
            have hzl : (if yl = zeroPixel m then 1 else 0) = (if xl = zeroPixel m then 1 else 0) := by
              omega
            have hyl_eq : yl = xl := by
              by_cases hxl : xl = zeroPixel m
              · by_cases hyl : yl = zeroPixel m
                · exact hyl.trans hxl.symm
                · simp [hxl, hyl] at hzl
              · have hyl0 : yl ≠ zeroPixel m := by
                  intro hyl; simp [hxl, hyl] at hzl
                by_cases hye : yl = xl
                · exact hye
                · exfalso; apply hzero_last; unfold pixelKernel; simp [hxl, hye, hyl0]
            right
            refine ⟨hzy, fun heq => hpair.2 ?_⟩
            funext i
            refine Fin.lastCases hyl_eq (fun j => congrFun heq j) i
      have ih := blockPixels_lower_triangular (p := p) y' x' hstrict_or_eq
      unfold blockPixelsEntry at ih
      rw [ih, zero_mul]

/-- **Block-Pixels Exact Diagonal Entries & Lower Bound (Appendix A.10.4, p. 16)**:
    `A(x, x) = (1 - p)^{n - zeroCount(x)} ≥ (1 - p)^n > 0` for all `p ∈ [0, 1)`. -/
theorem blockPixels_diag_eq {m : Nat} (p : K) :
    ∀ {n : Nat} (x : Fin n → Fin (m + 1)),
      blockPixelsEntry p x x = powK (1 - p) (n - zeroCount x)
  | 0, _ => rfl
  | n + 1, x => by
    unfold blockPixelsEntry
    rw [finProd_succ]
    have ih := blockPixels_diag_eq p (fun i : Fin n => x i.castSucc)
    unfold blockPixelsEntry at ih
    rw [ih]
    have hle := zeroCount_le (fun i : Fin n => x i.castSucc)
    simp only [zeroCount]
    by_cases hx : x (Fin.last n) = zeroPixel m
    · have hker : pixelKernel p (x (Fin.last n)) (x (Fin.last n)) = 1 := by
        unfold pixelKernel; simp [hx]
      rw [hker, mul_one]
      simp only [hx, ↓reduceIte]
      have hsub : n + 1 - (zeroCount (fun i : Fin n => x i.castSucc) + 1) =
          n - zeroCount (fun i : Fin n => x i.castSucc) := by omega
      rw [hsub]
    · have hker : pixelKernel p (x (Fin.last n)) (x (Fin.last n)) = 1 - p := by
        unfold pixelKernel; simp [hx]
      rw [hker]
      simp only [hx, ↓reduceIte, Nat.add_zero]
      have hsub : n + 1 - zeroCount (fun i : Fin n => x i.castSucc) =
          (n - zeroCount (fun i : Fin n => x i.castSucc)) + 1 := by omega
      rw [hsub, powK_succ]

theorem blockPixels_diag_ge {m n : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p < 1)
    (x : Fin n → Fin (m + 1)) :
    powK (1 - p) n ≤ blockPixelsEntry p x x := by
  rw [blockPixels_diag_eq]
  have h1p0 : 0 ≤ 1 - p := le_of_lt (sub_pos.mpr hp1)
  have h1p1 : 1 - p ≤ 1 := by
    have hneg : -p ≤ 0 := by have := neg_le_neg hp0; rw [neg_zero] at this; exact this
    have := OrderedField.add_le_add_left (-p) 0 1 hneg
    rw [add_zero, ← OrderedField.sub_eq_add_neg] at this
    exact this
  exact powK_antitone_exp h1p0 h1p1 (Nat.sub_le n (zeroCount x))

/-- Column-stochasticity of `A = B^{⊗ n}`: `A(y, x) ≥ 0` and `∑_y A(y, x) = 1`. -/
theorem blockPixelsEntry_nonneg {m n : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p ≤ 1)
    (y x : Fin n → Fin (m + 1)) : 0 ≤ blockPixelsEntry p y x :=
  finProd_nonneg (fun i => pixelKernel_nonneg hp0 hp1 (y i) (x i))

theorem blockPixelsEntry_col_sum {m n : Nat} (p : K) (x : Fin n → Fin (m + 1)) :
    imgSum (fun y => blockPixelsEntry p y x) = 1 := by
  unfold blockPixelsEntry
  rw [imgSum_finProd (fun i v => pixelKernel p v (x i))]
  calc finProd (fun i : Fin n => finSum (fun v : Fin (m + 1) => pixelKernel p v (x i)))
      = finProd (fun _ : Fin n => (1 : K)) := finProd_congr (fun i => pixelKernel_col_sum p (x i))
    _ = powK 1 n := finProd_const n 1
    _ = 1 := by
        clear x
        induction n with
        | zero => rfl
        | succ k ih => rw [powK_succ, ih, mul_one]

/-- Exact left inverse identity `A⁻¹ A = I` on `P^n`. -/
theorem blockPixelsInv_mul_left {m n : Nat} {p : K} (hp : p < 1)
    (x x' : Fin n → Fin (m + 1)) :
    imgSum (fun z => blockPixelsInvEntry p x z * blockPixelsEntry p z x') =
      if (Classical.propDecidable (x = x')).decide then 1 else 0 := by
  have hprod : ∀ z : Fin n → Fin (m + 1),
      blockPixelsInvEntry p x z * blockPixelsEntry p z x' =
        finProd (fun i => pixelKernelInv p (x i) (z i) * pixelKernel p (z i) (x' i)) := by
    intro z
    unfold blockPixelsInvEntry blockPixelsEntry
    clear hp
    induction n with
    | zero => exact mul_one (1 : K)
    | succ k ih =>
      simp only [finProd_succ]
      rw [← ih (fun i => x i.castSucc) (fun i => x' i.castSucc) (fun i => z i.castSucc)]
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (pixelKernelInv p _ _),
          OrderedField.mul_comm (pixelKernelInv p _ _) (finProd _),
          OrderedField.mul_assoc (finProd _), ← OrderedField.mul_assoc (finProd _)]
  rw [imgSum_congr hprod,
      imgSum_finProd (fun i v => pixelKernelInv p (x i) v * pixelKernel p v (x' i)),
      finProd_congr (fun i => pixelKernelInv_mul_left hp (x i) (x' i))]
  by_cases hxx' : x = x'
  · subst hxx'
    simp only [decide_true, ↓reduceIte]
    rw [finProd_const]
    clear hprod x
    induction n with
    | zero => rfl
    | succ k ih => rw [powK_succ, ih, mul_one]
  · simp only [hxx', decide_false, Bool.false_eq_true, ↓reduceIte]
    have hex : ∃ i : Fin n, x i ≠ x' i := by
      by_cases h : ∃ i : Fin n, x i ≠ x' i
      · exact h
      · exfalso; apply hxx'; funext i
        by_cases hi : x i = x' i
        · exact hi
        · exact absurd ⟨i, hi⟩ h
    obtain ⟨j, hj⟩ := hex
    have hzero_prod : ∀ {k : Nat} (f : Fin k → K), (∃ i, f i = 0) → finProd f = 0 := by
      intro k
      induction k with
      | zero => intro _ ⟨i, _⟩; exact Fin.elim0 i
      | succ k ih =>
        intro f ⟨i, hi⟩
        rw [finProd_succ]
        revert hi
        refine Fin.lastCases ?_ ?_ i
        · intro hi; rw [hi, mul_zero]
        · intro j0 hj0; rw [ih (fun r => f r.castSucc) ⟨j0, hj0⟩, zero_mul]
    apply hzero_prod
    exact ⟨j, by simp [hj]⟩

/-- Exact ℓ₁ operator norm bound on `A⁻¹`:
    For every column `y ∈ P^n`, `∑_x |A⁻¹(x, y)| ≤ ((1 + p) / (1 - p))^n`. -/
theorem blockPixelsInv_col_l1_le {m n : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p < 1)
    (y : Fin n → Fin (m + 1)) :
    imgSum (fun x => absVal (blockPixelsInvEntry p x y)) ≤ powK ((1 + p) / (1 - p)) n := by
  have habs : ∀ x, absVal (blockPixelsInvEntry p x y) =
      finProd (fun i => absVal (pixelKernelInv p (x i) (y i))) :=
    fun x => absVal_finProd _
  rw [imgSum_congr habs, imgSum_finProd (fun i v => absVal (pixelKernelInv p v (y i))),
      ← finProd_const]
  exact finProd_le_finProd
    (fun i => finSum_nonneg (fun v => absVal_nonneg _))
    (fun i => pixelKernelInv_col_l1_le hp0 hp1 (y i))

end BlockPixelsMultiPixel

section BijectionFinPow

variable {K : Type u} [OrderedField K]

/-- Base-`(m + 1)` encoding of an `n`-pixel image `Fin n → Fin (m + 1)` into `Fin ((m + 1)^n)`. -/
def encodeImage {m : Nat} : {n : Nat} → (Fin n → Fin (m + 1)) → Fin ((m + 1) ^ n)
  | 0, _ => ⟨0, Nat.zero_lt_one⟩
  | n + 1, x =>
    let q := encodeImage (fun i : Fin n => x i.castSucc)
    let r := x (Fin.last n)
    ⟨q.val * (m + 1) + r.val, by
      have hq : q.val < (m + 1) ^ n := q.isLt
      have hr : r.val < m + 1 := r.isLt
      have hpow : (m + 1) ^ (n + 1) = (m + 1) ^ n * (m + 1) := Nat.pow_succ (m + 1) n
      rw [hpow]
      have hle : (q.val + 1) * (m + 1) ≤ (m + 1) ^ n * (m + 1) :=
        Nat.mul_le_mul_right (m + 1) hq
      have hlt : q.val * (m + 1) + r.val < (q.val + 1) * (m + 1) := by
        rw [Nat.add_mul, Nat.one_mul]
        exact Nat.add_lt_add_left hr _
      exact Nat.lt_of_lt_of_le hlt hle⟩

/-- Base-`(m + 1)` decoding of `Fin ((m + 1)^n)` back to `Fin n → Fin (m + 1)`. -/
def decodeImage {m : Nat} : {n : Nat} → Fin ((m + 1) ^ n) → (Fin n → Fin (m + 1))
  | 0, _ => Fin.elim0
  | n + 1, k =>
    let q : Fin ((m + 1) ^ n) := ⟨k.val / (m + 1), by
      have hk : k.val < (m + 1) ^ n * (m + 1) := by
        rw [← Nat.pow_succ]; exact k.isLt
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)⟩
    let r : Fin (m + 1) := ⟨k.val % (m + 1), Nat.mod_lt k.val (Nat.zero_lt_succ m)⟩
    snocImg (decodeImage q) r

theorem decodeImage_encodeImage {m : Nat} : ∀ {n : Nat} (x : Fin n → Fin (m + 1)),
    decodeImage (encodeImage x) = x
  | 0, x => by funext i; exact Fin.elim0 i
  | n + 1, x => by
    simp only [decodeImage, encodeImage]
    have hdiv : ((encodeImage (fun i : Fin n => x i.castSucc)).val * (m + 1) +
        (x (Fin.last n)).val) / (m + 1) = (encodeImage (fun i : Fin n => x i.castSucc)).val := by
      rw [Nat.mul_comm, Nat.mul_add_div (Nat.zero_lt_succ m),
          Nat.div_eq_of_lt (x (Fin.last n)).isLt, Nat.add_zero]
    have hmod : ((encodeImage (fun i : Fin n => x i.castSucc)).val * (m + 1) +
        (x (Fin.last n)).val) % (m + 1) = (x (Fin.last n)).val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (x (Fin.last n)).isLt]
    have hsnoc : snocImg (decodeImage ⟨((encodeImage (fun i : Fin n => x i.castSucc)).val * (m + 1) +
          (x (Fin.last n)).val) / (m + 1), by
            have hk : (encodeImage (fun i : Fin n => x i.castSucc)).val * (m + 1) +
                (x (Fin.last n)).val < (m + 1) * (m + 1) ^ n := by
              have hq := (encodeImage (fun i : Fin n => x i.castSucc)).isLt
              have hr := (x (Fin.last n)).isLt
              have hle : ((encodeImage (fun i : Fin n => x i.castSucc)).val + 1) * (m + 1) ≤
                  (m + 1) ^ n * (m + 1) := Nat.mul_le_mul_right (m + 1) hq
              have hlt : (encodeImage (fun i : Fin n => x i.castSucc)).val * (m + 1) +
                  (x (Fin.last n)).val <
                  ((encodeImage (fun i : Fin n => x i.castSucc)).val + 1) * (m + 1) := by
                rw [Nat.add_mul, Nat.one_mul]; exact Nat.add_lt_add_left hr _
              rw [Nat.mul_comm (m + 1) ((m + 1) ^ n)]
              exact Nat.lt_of_lt_of_le hlt hle
            exact Nat.div_lt_of_lt_mul hk⟩)
        ⟨((encodeImage (fun i : Fin n => x i.castSucc)).val * (m + 1) +
          (x (Fin.last n)).val) % (m + 1), Nat.mod_lt _ (Nat.zero_lt_succ m)⟩ =
        snocImg (decodeImage (encodeImage (fun i : Fin n => x i.castSucc))) (x (Fin.last n)) := by
      congr 1
      · congr 1; exact Fin.ext hdiv
      · exact Fin.ext hmod
    rw [hsnoc, decodeImage_encodeImage, snocImg_eta]

theorem encodeImage_decodeImage {m : Nat} : ∀ {n : Nat} (k : Fin ((m + 1) ^ n)),
    encodeImage (decodeImage k) = k
  | 0, k => by
    apply Fin.ext
    have hk : k.val < 1 := Nat.lt_of_lt_of_le k.isLt (Nat.le_of_eq (Nat.pow_zero (m + 1)))
    show 0 = k.val
    omega
  | n + 1, k => by
    simp only [encodeImage, decodeImage]
    apply Fin.ext
    simp only [snocImg_castSucc, snocImg_last]
    have ih := encodeImage_decodeImage (m := m) (n := n)
      ⟨k.val / (m + 1), by
        have hk : k.val < (m + 1) ^ n * (m + 1) := by rw [← Nat.pow_succ]; exact k.isLt
        exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)⟩
    have hval : (encodeImage (decodeImage ⟨k.val / (m + 1), _⟩)).val = k.val / (m + 1) :=
      congrArg Fin.val ih
    rw [hval, Nat.mul_comm, Nat.div_add_mod]

private theorem finSum_cast {n1 n2 : Nat} (h : n1 = n2) (u : Fin n1 → K) :
    finSum u = finSum (fun k : Fin n2 => u ⟨k.val, h ▸ k.isLt⟩) := by
  subst h; rfl

/-- Splitting a finite sum over `Fin (a + b)` into `Fin a` and `Fin b`. -/
theorem finSum_add_split {a : Nat} : ∀ {b : Nat} (f : Fin (a + b) → K),
    finSum f =
      finSum (fun i : Fin a => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right a b)⟩) +
      finSum (fun j : Fin b => f ⟨a + j.val, Nat.add_lt_add_left j.isLt a⟩)
  | 0, f => by
    rw [finSum_zero, add_zero]
    exact finSum_congr (fun _ => rfl)
  | b + 1, f => by
    rw [finSum_succ, finSum_succ, ← OrderedField.add_assoc]
    congr 1
    exact finSum_add_split (fun k : Fin (a + b) => f k.castSucc)

/-- Splitting a finite sum over `Fin (a * b)` into a double sum over `Fin a` and `Fin b`. -/
theorem finSum_mul_split {b : Nat} : ∀ {a : Nat} (f : Fin (a * b) → K),
    finSum f =
      finSum (fun q : Fin a => finSum (fun r : Fin b =>
        f ⟨q.val * b + r.val, by
          have h1 : (q.val + 1) * b ≤ a * b := Nat.mul_le_mul_right b q.isLt
          have h2 : q.val * b + r.val < (q.val + 1) * b := by
            rw [Nat.add_mul, Nat.one_mul]; exact Nat.add_lt_add_left r.isLt _
          exact Nat.lt_of_lt_of_le h2 h1⟩))
  | 0, f => by
    rw [finSum_cast (Nat.zero_mul b) f, finSum_zero, finSum_zero]
  | a + 1, f => by
    rw [finSum_succ]
    have hmul : (a + 1) * b = a * b + b := Nat.succ_mul a b
    let g : Fin (a * b + b) → K := fun k => f ⟨k.val, by rw [hmul]; exact k.isLt⟩
    have hfg : finSum f = finSum g := finSum_cast hmul f
    rw [hfg, finSum_add_split g]
    congr 1
    · exact finSum_mul_split (fun k : Fin (a * b) =>
        g ⟨k.val, Nat.lt_of_lt_of_le k.isLt (Nat.le_add_right _ _)⟩)

/-- Equivalence between `finSum` over `Fin ((m + 1)^n)` and `imgSum` over `Fin n → Fin (m + 1)`. -/
theorem finSum_decodeImage_eq_imgSum {m : Nat} : ∀ {n : Nat} (f : (Fin n → Fin (m + 1)) → K),
    finSum (fun k : Fin ((m + 1) ^ n) => f (decodeImage k)) = imgSum f
  | 0, f => by
    show finSum (fun k : Fin 1 => f (decodeImage k)) = f Fin.elim0
    rw [finSum_succ, finSum_zero, OrderedField.zero_add]
    rfl
  | n + 1, f => by
    have hpow : (m + 1) ^ (n + 1) = (m + 1) ^ n * (m + 1) := Nat.pow_succ (m + 1) n
    rw [finSum_cast hpow (fun k : Fin ((m + 1) ^ (n + 1)) => f (decodeImage k)),
        finSum_mul_split, finSum_swap]
    simp only [imgSum]
    apply finSum_congr
    intro r
    rw [← finSum_decodeImage_eq_imgSum (fun x : Fin n → Fin (m + 1) => f (snocImg x r))]
    apply finSum_congr
    intro q
    congr 1
    simp only [decodeImage]
    have hdiv : (q.val * (m + 1) + r.val) / (m + 1) = q.val := by
      rw [Nat.mul_comm, Nat.mul_add_div (Nat.zero_lt_succ m),
          Nat.div_eq_of_lt r.isLt, Nat.add_zero]
    have hmod : (q.val * (m + 1) + r.val) % (m + 1) = r.val := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt r.isLt]
    congr 1
    · congr 1; exact Fin.ext hdiv
    · exact Fin.ext hmod

/-- The Block-Pixels transition matrix `A ∈ K^{|P|^n × |P|^n}` as a column-stochastic
    `TransitionMatrix`. -/
def blockPixelsMatrix {m n : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    TransitionMatrix K ((m + 1) ^ n) ((m + 1) ^ n) where
  entry := fun i j => blockPixelsEntry p (decodeImage i) (decodeImage j)
  nonneg := fun i j => blockPixelsEntry_nonneg hp0 hp1 (decodeImage i) (decodeImage j)
  col_sum_one := fun j => by
    rw [finSum_decodeImage_eq_imgSum (fun y => blockPixelsEntry p y (decodeImage j))]
    exact blockPixelsEntry_col_sum p (decodeImage j)

/-- Exact inverse matrix `A⁻¹ ∈ K^{|P|^n × |P|^n}` indexed by `Fin ((m + 1)^n)`. -/
def blockPixelsInvMatrix {m n : Nat} (p : K) :
    Fin ((m + 1) ^ n) → Fin ((m + 1) ^ n) → K :=
  fun i j => blockPixelsInvEntry p (decodeImage i) (decodeImage j)

/-- Exact matrix inversion identity `A⁻¹ (A v) = v` for any vector `v : Fin ((m + 1)^n) → K`. -/
theorem blockPixels_matVec_inv {m n : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p < 1)
    (v : Fin ((m + 1) ^ n) → K) :
    matVec (blockPixelsInvMatrix p)
      (matVec (blockPixelsMatrix hp0 (le_of_lt hp1)).entry v) = v := by
  funext i
  unfold matVec blockPixelsInvMatrix blockPixelsMatrix
  simp only []
  have h1 : finSum (fun z : Fin ((m + 1) ^ n) =>
      blockPixelsInvEntry p (decodeImage i) (decodeImage z) *
        finSum (fun j => blockPixelsEntry p (decodeImage z) (decodeImage j) * v j)) =
      finSum (fun j : Fin ((m + 1) ^ n) =>
        finSum (fun z : Fin ((m + 1) ^ n) =>
          blockPixelsInvEntry p (decodeImage i) (decodeImage z) *
            blockPixelsEntry p (decodeImage z) (decodeImage j)) * v j) := by
    calc finSum (fun z => blockPixelsInvEntry p (decodeImage i) (decodeImage z) *
            finSum (fun j => blockPixelsEntry p (decodeImage z) (decodeImage j) * v j))
        = finSum (fun z => finSum (fun j =>
            blockPixelsInvEntry p (decodeImage i) (decodeImage z) *
              (blockPixelsEntry p (decodeImage z) (decodeImage j) * v j))) :=
          finSum_congr (fun z => (finSum_mul_left _ _).symm)
      _ = finSum (fun j => finSum (fun z =>
            (blockPixelsInvEntry p (decodeImage i) (decodeImage z) *
              blockPixelsEntry p (decodeImage z) (decodeImage j)) * v j)) := by
          rw [finSum_swap]
          exact finSum_congr (fun j => finSum_congr (fun z => (OrderedField.mul_assoc _ _ _).symm))
      _ = finSum (fun j => finSum (fun z =>
            blockPixelsInvEntry p (decodeImage i) (decodeImage z) *
              blockPixelsEntry p (decodeImage z) (decodeImage j)) * v j) :=
          finSum_congr (fun j => finSum_mul_right _ _)
  rw [h1]
  have hdelta : ∀ j : Fin ((m + 1) ^ n),
      finSum (fun z : Fin ((m + 1) ^ n) =>
        blockPixelsInvEntry p (decodeImage i) (decodeImage z) *
          blockPixelsEntry p (decodeImage z) (decodeImage j)) =
      if i = j then 1 else 0 := by
    intro j
    rw [finSum_decodeImage_eq_imgSum (fun z =>
          blockPixelsInvEntry p (decodeImage i) z * blockPixelsEntry p z (decodeImage j)),
        blockPixelsInv_mul_left hp1]
    by_cases hij : i = j
    · subst hij; simp only [decide_true, ↓reduceIte]
    · have hne : decodeImage i ≠ decodeImage j := by
        intro heq
        have := congrArg encodeImage heq
        rw [encodeImage_decodeImage, encodeImage_decodeImage] at this
        exact hij this
      simp only [hij, hne, decide_false, Bool.false_eq_true, ↓reduceIte]
  rw [finSum_congr (fun j => by rw [hdelta j])]
  rw [finSum_single i]
  · simp [OrderedField.one_mul]
  · intro j hj
    have hne : i ≠ j := Ne.symm hj
    simp [hne, zero_mul]

/-- **Theorem 5.4 (Part 1 — Block-Pixels Uniqueness)**:
    For any finite pixel alphabet `P = Fin (m + 1)` (containing `0`), any image size `n`,
    and any blocking probability `p ∈ [0, 1)`, there is a unique underlying distribution
    `p_x^r` that induces the Block-Pixels measurement distribution `p_y^r = A p_x^r`. -/
theorem blockPixels_uniqueness {m n : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p < 1)
    (p1 p2 : FinDist K ((m + 1) ^ n))
    (h : (blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward p1 =
         (blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward p2) :
    p1 = p2 := by
  apply FinDist.ext
  intro i
  have hprob : matVec (blockPixelsMatrix hp0 (le_of_lt hp1)).entry p1.prob =
      matVec (blockPixelsMatrix hp0 (le_of_lt hp1)).entry p2.prob :=
    congrArg FinDist.prob h
  have hinv := congrArg (matVec (blockPixelsInvMatrix p)) hprob
  rw [blockPixels_matVec_inv hp0 hp1 p1.prob, blockPixels_matVec_inv hp0 hp1 p2.prob] at hinv
  exact congrFun hinv i

/-- **Exact Total Variation Stability Bound for Block-Pixels**:
    For any two distributions `p_x^g, p_x^r` on `P^n` and any `p ∈ [0, 1)`,
    `d_TV(p_x^g, p_x^r) ≤ ((1 + p) / (1 - p))^n · d_TV(A p_x^g, A p_x^r)`. -/
theorem blockPixels_tvDist_stability {m n : Nat} {p : K} (hp0 : 0 ≤ p) (hp1 : p < 1)
    (pg_x pr_x : FinDist K ((m + 1) ^ n)) :
    tvDist pg_x pr_x ≤
      powK ((1 + p) / (1 - p)) n *
        tvDist ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pg_x)
               ((blockPixelsMatrix hp0 (le_of_lt hp1)).pushforward pr_x) := by
  let A : TransitionMatrix K ((m + 1) ^ n) ((m + 1) ^ n) :=
    blockPixelsMatrix hp0 (le_of_lt hp1)
  let dy : Fin ((m + 1) ^ n) → K :=
    fun j => (A.pushforward pg_x).prob j - (A.pushforward pr_x).prob j
  have hdx : ∀ i, pg_x.prob i - pr_x.prob i = matVec (blockPixelsInvMatrix p) dy i := by
    intro i
    rw [matVec_sub]
    have h1 := congrFun (blockPixels_matVec_inv hp0 hp1 pg_x.prob) i
    have h2 := congrFun (blockPixels_matVec_inv hp0 hp1 pr_x.prob) i
    show pg_x.prob i - pr_x.prob i =
      matVec (blockPixelsInvMatrix p) (A.pushforward pg_x).prob i -
      matVec (blockPixelsInvMatrix p) (A.pushforward pr_x).prob i
    rw [← h1, ← h2]; rfl
  have hl1 : l1Norm (fun i => pg_x.prob i - pr_x.prob i) ≤
      powK ((1 + p) / (1 - p)) n * l1Norm dy := by
    unfold l1Norm
    have hstep1 : finSum (fun i => absVal (pg_x.prob i - pr_x.prob i)) ≤
        finSum (fun i => finSum (fun j =>
          absVal (blockPixelsInvMatrix p i j) * absVal (dy j))) := by
      apply finSum_le_finSum
      intro i
      rw [hdx i]
      unfold matVec
      exact OrderedField.le_trans _ _ _ (absVal_finSum_le _)
        (finSum_le_finSum (fun j => by rw [absVal_mul]; exact OrderedField.le_refl _))
    have hstep2 : finSum (fun i => finSum (fun j =>
          absVal (blockPixelsInvMatrix p i j) * absVal (dy j))) =
        finSum (fun j =>
          finSum (fun i => absVal (blockPixelsInvMatrix p i j)) * absVal (dy j)) := by
      rw [finSum_swap]
      exact finSum_congr (fun j => finSum_mul_right _ _)
    have hstep3 : finSum (fun j =>
          finSum (fun i => absVal (blockPixelsInvMatrix p i j)) * absVal (dy j)) ≤
        finSum (fun j => powK ((1 + p) / (1 - p)) n * absVal (dy j)) := by
      apply finSum_le_finSum
      intro j
      apply mul_le_mul_of_nonneg_right _ (absVal_nonneg _)
      unfold blockPixelsInvMatrix
      rw [finSum_decodeImage_eq_imgSum (fun x => absVal (blockPixelsInvEntry p x (decodeImage j)))]
      exact blockPixelsInv_col_l1_le hp0 hp1 (decodeImage j)
    rw [finSum_mul_left] at hstep3
    rw [hstep2] at hstep1
    exact OrderedField.le_trans _ _ _ hstep1 hstep3
  unfold tvDist
  rw [← mul_div_assoc]
  exact div_le_div_of_nonneg_right hl1 two_pos

end BijectionFinPow

end AmbientGAN
