/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Formalization of uniqueness / non-uniqueness for the patch-based measurement models
from Section 4 (p. 5) of AmbientGAN (Bora, Price, Dimakis, ICLR 2018):
1. Bitstring parity distributions (`uniformBitDist`, `evenParityDist`, `oddParityDist`)
   with exact TV distances (`1` and `1/2`) and exact invariance under any measurement
   that omits at least one coordinate.
2. **Block-Patch** (`1 ≤ k ≤ d`): non-unique via even/odd parity (`d_TV = 1`), plus
   positive uniqueness when no-blocking occurs with probability `q > 0` (proved via
   general lower-triangular zero-count invertibility, without observing the mask!).
3. **Keep-Patch** (`1 ≤ k < d`): non-unique via both even/odd parity (`d_TV = 1`) and
   an explicit 2-corner correlation counterexample (`d_TV = 1/2`).
4. **Extract-Patch** (`1 ≤ k < d`, `d ≥ 2k`): non-unique even for deterministic single
   images (`δ_{e_{(k-1,k-1)}}` vs. `δ_{e_{(k,k-1)}}`, `d_TV = 1`), producing identical
   extracted `k × k` patch multisets.
-/
import AmbientGAN.BlockPixels

namespace AmbientGAN

section BitstringParity

variable {K : Type u} [OrderedField K]

/-- Parity (XOR) of a binary vector `x : Fin N → Fin 2` (`false` = even, `true` = odd). -/
def bitParity : {N : Nat} → (Fin N → Fin 2) → Bool
  | 0, _ => false
  | N + 1, x => xor (bitParity (fun i : Fin N => x i.castSucc)) ((x (Fin.last N)).val == 1)

/-- Flip a single bit at index `j : Fin N` in `x : Fin N → Fin 2`. -/
def flipBit {N : Nat} (j : Fin N) (x : Fin N → Fin 2) : Fin N → Fin 2 :=
  fun i => if i = j then ⟨1 - (x i).val, by omega⟩ else x i

theorem flipBit_involutive {N : Nat} (j : Fin N) (x : Fin N → Fin 2) :
    flipBit j (flipBit j x) = x := by
  funext i
  unfold flipBit
  by_cases h : i = j
  · subst h; simp only [↓reduceIte]; apply Fin.ext; dsimp; have := (x i).isLt; omega
  · simp only [h, ↓reduceIte]

theorem flipBit_ne {N : Nat} (j : Fin N) (x : Fin N → Fin 2) {i : Fin N} (hi : i ≠ j) :
    flipBit j x i = x i := by
  unfold flipBit; simp [hi]

theorem bitParity_flipBit : ∀ {N : Nat} (j : Fin N) (x : Fin N → Fin 2),
    bitParity (flipBit j x) = !(bitParity x)
  | 0, j, _ => Fin.elim0 j
  | N + 1, j, x => by
    refine Fin.lastCases ?_ ?_ j
    · -- j = Fin.last N
      simp only [bitParity]
      have hcast : (fun i : Fin N => flipBit (Fin.last N) x i.castSucc) =
          (fun i : Fin N => x i.castSucc) := by
        funext i
        exact flipBit_ne (Fin.last N) x (by
          intro h; have := congrArg Fin.val h; exact Nat.ne_of_lt i.isLt this)
      rw [hcast]
      have hlast : ((flipBit (Fin.last N) x (Fin.last N)).val == 1) =
          !((x (Fin.last N)).val == 1) := by
        unfold flipBit; simp only [↓reduceIte]
        have hlt := (x (Fin.last N)).isLt
        match hval : (x (Fin.last N)).val with
        | 0 => rfl
        | 1 => rfl
        | n + 2 => omega
      rw [hlast]
      cases bitParity (fun i : Fin N => x i.castSucc) <;>
        cases ((x (Fin.last N)).val == 1) <;> rfl
    · -- j = j0.castSucc
      intro j0
      simp only [bitParity]
      have hcast : (fun i : Fin N => flipBit j0.castSucc x i.castSucc) =
          flipBit j0 (fun i : Fin N => x i.castSucc) := by
        funext i
        unfold flipBit
        by_cases h : i = j0
        · subst h; simp
        · have h' : i.castSucc ≠ j0.castSucc := fun heq => h (Fin.castSucc_inj.mp heq)
          simp [h, h']
      have hlast : flipBit j0.castSucc x (Fin.last N) = x (Fin.last N) :=
        flipBit_ne j0.castSucc x (by
          intro h; have := congrArg Fin.val h; exact Nat.ne_of_lt j0.isLt this.symm)
      rw [hcast, hlast, bitParity_flipBit j0]
      cases bitParity (fun i : Fin N => x i.castSucc) <;>
        cases ((x (Fin.last N)).val == 1) <;> rfl

/-- Sum over `Fin N → Fin 2` is invariant under flipping bit `j`. -/
theorem imgSum_flipBit : ∀ {N : Nat} (j : Fin N) (f : (Fin N → Fin 2) → K),
    imgSum (fun x => f (flipBit j x)) = imgSum f
  | 0, j, _ => Fin.elim0 j
  | N + 1, j, f => by
    refine Fin.lastCases ?_ ?_ j
    · -- Flip last bit: swap v = 0 and v = 1 in outer Fin 2 sum
      simp only [imgSum, finSum_succ, finSum_zero, OrderedField.zero_add]
      rw [OrderedField.add_comm]
      have h0 : imgSum (fun x : Fin N → Fin 2 =>
            f (flipBit (Fin.last N) (snocImg x ⟨0, by omega⟩))) =
          imgSum (fun x : Fin N → Fin 2 => f (snocImg x ⟨1, by omega⟩)) := by
        apply imgSum_congr; intro x; congr 1
        funext i
        refine Fin.lastCases ?_ ?_ i
        · unfold flipBit; simp [snocImg_last]
        · intro k
          rw [flipBit_ne (Fin.last N) _ (by
            intro h; have := congrArg Fin.val h; exact Nat.ne_of_lt k.isLt this),
            snocImg_castSucc, snocImg_castSucc]
      have h1 : imgSum (fun x : Fin N → Fin 2 =>
            f (flipBit (Fin.last N) (snocImg x ⟨1, by omega⟩))) =
          imgSum (fun x : Fin N → Fin 2 => f (snocImg x ⟨0, by omega⟩)) := by
        apply imgSum_congr; intro x; congr 1
        funext i
        refine Fin.lastCases ?_ ?_ i
        · unfold flipBit; simp [snocImg_last]
        · intro k
          rw [flipBit_ne (Fin.last N) _ (by
            intro h; have := congrArg Fin.val h; exact Nat.ne_of_lt k.isLt this),
            snocImg_castSucc, snocImg_castSucc]
      exact congrArg₂_add h1 h0
    · intro j0
      simp only [imgSum]
      apply finSum_congr
      intro v
      have heq : ∀ x : Fin N → Fin 2,
          flipBit j0.castSucc (snocImg x v) = snocImg (flipBit j0 x) v := by
        intro x; funext i
        refine Fin.lastCases ?_ ?_ i
        · rw [flipBit_ne j0.castSucc _ (by
            intro h; have := congrArg Fin.val h; exact Nat.ne_of_lt j0.isLt this.symm),
            snocImg_last, snocImg_last]
        · intro k
          unfold flipBit
          by_cases hk : k = j0
          · subst hk; simp [snocImg_castSucc]
          · have hk' : k.castSucc ≠ j0.castSucc := fun h => hk (Fin.castSucc_inj.mp h)
            simp [hk, hk', snocImg_castSucc]
      rw [imgSum_congr (fun x => by rw [heq x])]
      exact imgSum_flipBit j0 (fun x => f (snocImg x v))
where
  congrArg₂_add {a b c d : K} (h1 : a = c) (h2 : b = d) : a + b = c + d := by
    rw [h1, h2]

theorem natCast_pow_two : ∀ N : Nat, (natCast (2 ^ N) : K) = powK (1 + 1) N
  | 0 => by rw [Nat.pow_zero, powK_zero, natCast_one]
  | N + 1 => by
    rw [Nat.pow_succ, natCast_mul, natCast_pow_two N, powK_succ]
    congr 1
    show natCast (1 + 1) = (1 + 1 : K)
    rw [natCast_succ, natCast_one]

/-- Key symmetry lemma: for `N ≥ 1` and any function `g : (Fin N → Fin 2) → K` that
    does not depend on coordinate `j`, the even-parity sum equals the odd-parity sum
    and equals half the total sum. -/
theorem even_odd_sum_eq_of_indep {N : Nat} (j : Fin N) (g : (Fin N → Fin 2) → K)
    (hindep : ∀ x, g (flipBit j x) = g x) :
    imgSum (fun x => if bitParity x = false then g x else 0) =
      imgSum (fun x => if bitParity x = true then g x else 0) ∧
    (1 + 1) * imgSum (fun x => if bitParity x = false then g x else 0) = imgSum g := by
  have heq : imgSum (fun x => if bitParity x = false then g x else 0) =
      imgSum (fun x => if bitParity x = true then g x else 0) := by
    rw [← imgSum_flipBit j (fun x => if bitParity x = false then g x else 0)]
    apply imgSum_congr
    intro x
    rw [bitParity_flipBit, hindep x]
    cases bitParity x <;> rfl
  refine ⟨heq, ?_⟩
  have hsum : imgSum (fun x => if bitParity x = false then g x else 0) +
      imgSum (fun x => if bitParity x = true then g x else 0) = imgSum g := by
    have hadd : ∀ {M : Nat} (f1 f2 : (Fin M → Fin 2) → K),
        imgSum f1 + imgSum f2 = imgSum (fun x => f1 x + f2 x) := by
      intro M
      induction M with
      | zero => intro f1 f2; rfl
      | succ M ih =>
        intro f1 f2
        simp only [imgSum]
        rw [← finSum_add]
        exact finSum_congr (fun v => ih (fun x => f1 (snocImg x v)) (fun x => f2 (snocImg x v)))
    rw [hadd]
    apply imgSum_congr
    intro x
    cases bitParity x
    · simp [add_zero]
    · simp [OrderedField.zero_add]
  calc (1 + 1) * imgSum (fun x => if bitParity x = false then g x else 0)
      = imgSum (fun x => if bitParity x = false then g x else 0) +
        imgSum (fun x => if bitParity x = false then g x else 0) := by
          rw [right_distrib, OrderedField.one_mul]
    _ = imgSum (fun x => if bitParity x = false then g x else 0) +
        imgSum (fun x => if bitParity x = true then g x else 0) := by rw [heq]
    _ = imgSum g := hsum

/-- Uniform distribution on `{0, 1}^N` (encoded as `Fin (2^N)`). -/
def uniformBitDist (N : Nat) : FinDist K (2 ^ N) where
  prob := fun _ => (1 : K) / natCast (2 ^ N)
  nonneg := fun _ => div_nonneg zero_le_one (natCast_pos (Nat.pow_pos (by omega)))
  sum_one := by
    have hpos : (0 : K) < natCast (2 ^ N) := natCast_pos (Nat.pow_pos (by omega))
    have hne : (natCast (2 ^ N) : K) ≠ 0 := Ne.symm (ne_of_lt hpos)
    rw [finSum_const, OrderedField.mul_comm, div_mul_cancel 1 hne]

/-- Uniform distribution on even-parity bitstrings in `{0, 1}^N` (`N ≥ 1`). -/
def evenParityDist {N : Nat} (hN : 0 < N) : FinDist K (2 ^ N) where
  prob := fun k => if bitParity (decodeImage (m := 1) k) = false then (1 + 1) / natCast (2 ^ N) else 0
  nonneg := fun k => by
    by_cases h : bitParity (decodeImage (m := 1) k) = false
    · simp only [h, ↓reduceIte]
      exact div_nonneg (le_of_lt two_pos) (natCast_pos (Nat.pow_pos (by omega)))
    · simp only [h]; exact OrderedField.le_refl 0
  sum_one := by
    have hpos : (0 : K) < natCast (2 ^ N) := natCast_pos (Nat.pow_pos (by omega))
    have hne : (natCast (2 ^ N) : K) ≠ 0 := Ne.symm (ne_of_lt hpos)
    rw [finSum_decodeImage_eq_imgSum (m := 1) (n := N)
      (fun x => if bitParity x = false then (1 + 1) / natCast (2 ^ N) else 0)]
    have hfact : imgSum (fun x : Fin N → Fin 2 =>
        if bitParity x = false then (1 + 1) / natCast (2 ^ N) else 0) =
        ((1 + 1) * imgSum (fun x : Fin N → Fin 2 =>
          if bitParity x = false then (1 : K) else 0)) / natCast (2 ^ N) := by
      rw [OrderedField.div_eq_mul_inv ((1 + 1) * imgSum (fun x : Fin N → Fin 2 =>
            if bitParity x = false then (1 : K) else 0)) (natCast (2 ^ N) : K),
          OrderedField.mul_comm (1 + 1), OrderedField.mul_assoc, ← imgSum_mul_right]
      apply imgSum_congr; intro x
      by_cases h : bitParity x = false
      · simp only [h, ↓reduceIte, OrderedField.one_mul]
        rw [OrderedField.div_eq_mul_inv (1 + 1 : K) (natCast (2 ^ N) : K)]
      · simp [h, zero_mul]
    rw [hfact]
    have hhalf := (even_odd_sum_eq_of_indep (K := K) ⟨0, hN⟩ (fun _ => (1 : K)) (fun _ => rfl)).2
    rw [hhalf]
    have htot : imgSum (fun _ : Fin N → Fin 2 => (1 : K)) = natCast (2 ^ N) := by
      rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := N) (fun _ => (1 : K)),
          finSum_const, mul_one]
    rw [htot, div_self hne]

/-- Uniform distribution on odd-parity bitstrings in `{0, 1}^N` (`N ≥ 1`). -/
def oddParityDist {N : Nat} (hN : 0 < N) : FinDist K (2 ^ N) where
  prob := fun k => if bitParity (decodeImage (m := 1) k) = true then (1 + 1) / natCast (2 ^ N) else 0
  nonneg := fun k => by
    by_cases h : bitParity (decodeImage (m := 1) k) = true
    · simp only [h, ↓reduceIte]
      exact div_nonneg (le_of_lt two_pos) (natCast_pos (Nat.pow_pos (by omega)))
    · simp only [h]; exact OrderedField.le_refl 0
  sum_one := by
    have hpos : (0 : K) < natCast (2 ^ N) := natCast_pos (Nat.pow_pos (by omega))
    have hne : (natCast (2 ^ N) : K) ≠ 0 := Ne.symm (ne_of_lt hpos)
    rw [finSum_decodeImage_eq_imgSum (m := 1) (n := N)
      (fun x => if bitParity x = true then (1 + 1) / natCast (2 ^ N) else 0)]
    have hfact : imgSum (fun x : Fin N → Fin 2 =>
        if bitParity x = true then (1 + 1) / natCast (2 ^ N) else 0) =
        ((1 + 1) * imgSum (fun x : Fin N → Fin 2 =>
          if bitParity x = true then (1 : K) else 0)) / natCast (2 ^ N) := by
      rw [OrderedField.div_eq_mul_inv ((1 + 1) * imgSum (fun x : Fin N → Fin 2 =>
            if bitParity x = true then (1 : K) else 0)) (natCast (2 ^ N) : K),
          OrderedField.mul_comm (1 + 1), OrderedField.mul_assoc, ← imgSum_mul_right]
      apply imgSum_congr; intro x
      by_cases h : bitParity x = true
      · simp only [h, ↓reduceIte, OrderedField.one_mul]
        rw [OrderedField.div_eq_mul_inv (1 + 1 : K) (natCast (2 ^ N) : K)]
      · simp [h, zero_mul]
    rw [hfact]
    have hpair := even_odd_sum_eq_of_indep (K := K) ⟨0, hN⟩ (fun _ => (1 : K)) (fun _ => rfl)
    rw [← hpair.1, hpair.2]
    have htot : imgSum (fun _ : Fin N → Fin 2 => (1 : K)) = natCast (2 ^ N) := by
      rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := N) (fun _ => (1 : K)),
          finSum_const, mul_one]
    rw [htot, div_self hne]

/-- Exact TV distance `d_TV(evenParityDist N, oddParityDist N) = 1` for all `N ≥ 1`. -/
theorem tvDist_even_odd_eq_one {N : Nat} (hN : 0 < N) :
    tvDist (evenParityDist (K := K) hN) (oddParityDist (K := K) hN) = 1 := by
  have hpos : (0 : K) < natCast (2 ^ N) := natCast_pos (Nat.pow_pos (by omega))
  have hne : (natCast (2 ^ N) : K) ≠ 0 := Ne.symm (ne_of_lt hpos)
  have h2ne : (1 + 1 : K) ≠ 0 := Ne.symm (ne_of_lt two_pos)
  unfold tvDist l1Norm evenParityDist oddParityDist
  simp only []
  have hpt : ∀ k : Fin (2 ^ N),
      absVal ((if bitParity (decodeImage (m := 1) k) = false then (1 + 1 : K) / natCast (2 ^ N) else 0) -
              (if bitParity (decodeImage (m := 1) k) = true then (1 + 1 : K) / natCast (2 ^ N) else 0)) =
      (1 + 1 : K) / natCast (2 ^ N) := by
    intro k
    cases bitParity (decodeImage (m := 1) k)
    · simp only [↓reduceIte, Bool.false_eq_true, sub_zero]
      exact absVal_of_nonneg (div_nonneg (le_of_lt two_pos) hpos)
    · simp only [Bool.true_eq_false, ↓reduceIte, zero_sub, absVal_neg]
      exact absVal_of_nonneg (div_nonneg (le_of_lt two_pos) hpos)
  rw [finSum_congr hpt, finSum_const, OrderedField.mul_comm, div_mul_cancel (1 + 1) hne,
      div_self h2ne]

/-- Exact TV distance `d_TV(uniformBitDist N, evenParityDist N) = 1/2` for all `N ≥ 1`. -/
theorem tvDist_uniform_even_eq_half {N : Nat} (hN : 0 < N) :
    tvDist (uniformBitDist (K := K) N) (evenParityDist (K := K) hN) = 1 / (1 + 1) := by
  have hpos : (0 : K) < natCast (2 ^ N) := natCast_pos (Nat.pow_pos (by omega))
  have hne : (natCast (2 ^ N) : K) ≠ 0 := Ne.symm (ne_of_lt hpos)
  unfold tvDist l1Norm uniformBitDist evenParityDist
  simp only []
  have hpt : ∀ k : Fin (2 ^ N),
      absVal ((1 : K) / natCast (2 ^ N) -
        (if bitParity (decodeImage (m := 1) k) = false then (1 + 1 : K) / natCast (2 ^ N) else 0)) =
      (1 : K) / natCast (2 ^ N) := by
    intro k
    cases bitParity (decodeImage (m := 1) k)
    · simp only [↓reduceIte]
      have hsub : (1 : K) / natCast (2 ^ N) - (1 + 1) / natCast (2 ^ N) = -(1 / natCast (2 ^ N)) := by
        rw [← sub_div, ← neg_div]
        congr 1
        rw [OrderedField.sub_eq_add_neg, neg_add, ← OrderedField.add_assoc,
            OrderedField.add_neg_cancel, OrderedField.zero_add]
      rw [hsub, absVal_neg]
      exact absVal_of_nonneg (div_nonneg zero_le_one hpos)
    · simp only [Bool.true_eq_false, ↓reduceIte, sub_zero]
      exact absVal_of_nonneg (div_nonneg zero_le_one hpos)
  rw [finSum_congr hpt, finSum_const, OrderedField.mul_comm, div_mul_cancel 1 hne]

/-- **Universal Indistinguishability Theorem for Parity Distributions**:
    For ANY observable `g : (Fin N → Fin 2) → K` that does not depend on at least one
    coordinate `j : Fin N`, the expectations of `g` under `uniformBitDist N`,
    `evenParityDist hN`, and `oddParityDist hN` are ALL IDENTICAL. -/
theorem parity_expectation_eq_of_indep {N : Nat} (hN : 0 < N) (j : Fin N)
    (g : (Fin N → Fin 2) → K) (hindep : ∀ x, g (flipBit j x) = g x) :
    finSum (fun k : Fin (2 ^ N) => (evenParityDist (K := K) hN).prob k * g (decodeImage (m := 1) k)) =
      finSum (fun k : Fin (2 ^ N) => (uniformBitDist (K := K) N).prob k * g (decodeImage (m := 1) k)) ∧
    finSum (fun k : Fin (2 ^ N) => (oddParityDist (K := K) hN).prob k * g (decodeImage (m := 1) k)) =
      finSum (fun k : Fin (2 ^ N) => (uniformBitDist (K := K) N).prob k * g (decodeImage (m := 1) k)) := by
  have hpair := even_odd_sum_eq_of_indep j g hindep
  have hU : finSum (fun k : Fin (2 ^ N) => (uniformBitDist (K := K) N).prob k * g (decodeImage (m := 1) k)) =
      imgSum g / natCast (2 ^ N) := by
    unfold uniformBitDist; simp only []
    rw [finSum_decodeImage_eq_imgSum (m := 1) (n := N) (fun x => (1 / natCast (2 ^ N)) * g x),
        OrderedField.div_eq_mul_inv (imgSum g), ← imgSum_mul_right]
    apply imgSum_congr; intro x
    rw [OrderedField.div_eq_mul_inv (1 : K), OrderedField.one_mul, OrderedField.mul_comm]
  have hE : finSum (fun k : Fin (2 ^ N) => (evenParityDist (K := K) hN).prob k * g (decodeImage (m := 1) k)) =
      ((1 + 1) * imgSum (fun x => if bitParity x = false then g x else 0)) / natCast (2 ^ N) := by
    unfold evenParityDist; simp only []
    rw [finSum_decodeImage_eq_imgSum (m := 1) (n := N)
      (fun x => (if bitParity x = false then (1 + 1) / natCast (2 ^ N) else 0) * g x)]
    rw [OrderedField.div_eq_mul_inv ((1 + 1) * imgSum (fun x => if bitParity x = false then g x else 0))
          (natCast (2 ^ N) : K),
        OrderedField.mul_comm (1 + 1), OrderedField.mul_assoc, ← imgSum_mul_right]
    apply imgSum_congr; intro x
    by_cases h : bitParity x = false
    · simp only [h, ↓reduceIte]
      rw [OrderedField.div_eq_mul_inv (1 + 1 : K) (natCast (2 ^ N) : K),
          OrderedField.mul_comm ((1 + 1) * (natCast (2 ^ N) : K)⁻¹) (g x)]
    · simp [h, zero_mul]
  have hO : finSum (fun k : Fin (2 ^ N) => (oddParityDist (K := K) hN).prob k * g (decodeImage (m := 1) k)) =
      ((1 + 1) * imgSum (fun x => if bitParity x = true then g x else 0)) / natCast (2 ^ N) := by
    unfold oddParityDist; simp only []
    rw [finSum_decodeImage_eq_imgSum (m := 1) (n := N)
      (fun x => (if bitParity x = true then (1 + 1) / natCast (2 ^ N) else 0) * g x)]
    rw [OrderedField.div_eq_mul_inv ((1 + 1) * imgSum (fun x => if bitParity x = true then g x else 0))
          (natCast (2 ^ N) : K),
        OrderedField.mul_comm (1 + 1), OrderedField.mul_assoc, ← imgSum_mul_right]
    apply imgSum_congr; intro x
    by_cases h : bitParity x = true
    · simp only [h, ↓reduceIte]
      rw [OrderedField.div_eq_mul_inv (1 + 1 : K) (natCast (2 ^ N) : K),
          OrderedField.mul_comm ((1 + 1) * (natCast (2 ^ N) : K)⁻¹) (g x)]
    · simp [h, zero_mul]
  rw [hU, hE, hO, ← hpair.1, hpair.2]
  exact ⟨rfl, rfl⟩

end BitstringParity

section PatchModels

variable {K : Type u} [OrderedField K]

/-- A `k × k` patch inside a `d × d` grid, specified by top-left corner `(r0, c0)`. -/
def inPatch (k r0 c0 r c : Nat) : Prop :=
  r0 ≤ r ∧ r < r0 + k ∧ c0 ≤ c ∧ c < c0 + k

/-- Flatten `(r, c) ∈ [d] × [d]` into `Fin (d * d)`. -/
def gridIdx {d : Nat} (r c : Fin d) : Fin (d * d) :=
  ⟨r.val * d + c.val, by
    have h1 : (r.val + 1) * d ≤ d * d := Nat.mul_le_mul_right d r.isLt
    have h2 : r.val * d + c.val < (r.val + 1) * d := by
      rw [Nat.add_mul, Nat.one_mul]; exact Nat.add_lt_add_left c.isLt _
    exact Nat.lt_of_lt_of_le h2 h1⟩

/-- **Block-Patch Non-Uniqueness (Model 3, Section 4 p. 5)**:
    For any `d ≥ 1` and any patch size `1 ≤ k ≤ d`, there exist two distributions `p1, p2`
    on `d × d` binary images with maximal distance `d_TV(p1, p2) = 1` that induce the
    **exact same** distribution on every Block-Patch observation (any observable depending
    only on pixels outside a `k × k` patch `(r0, c0)`, even when `(r0, c0)` is revealed!). -/
theorem blockPatch_non_unique {d k : Nat} (hk1 : 1 ≤ k) (hkd : k ≤ d) :
    ∃ p1 p2 : FinDist K (2 ^ (d * d)),
      tvDist p1 p2 = 1 ∧
      ∀ (r0 c0 : Nat), r0 + k ≤ d → c0 + k ≤ d →
        ∀ (obs : (Fin (d * d) → Fin 2) → K),
          (∀ x y, (∀ (r c : Fin d), ¬ inPatch k r0 c0 r.val c.val →
              x (gridIdx r c) = y (gridIdx r c)) → obs x = obs y) →
          finSum (fun idx => p1.prob idx * obs (decodeImage (m := 1) idx)) =
            finSum (fun idx => p2.prob idx * obs (decodeImage (m := 1) idx)) := by
  have hd : 0 < d := Nat.lt_of_lt_of_le hk1 hkd
  have hdd : 0 < d * d := Nat.mul_pos hd hd
  refine ⟨evenParityDist hdd, oddParityDist hdd, tvDist_even_odd_eq_one hdd, ?_⟩
  intro r0 c0 hr0 hc0 obs hobs
  -- Pixel (r0, c0) lies inside the blocked patch!
  let j : Fin (d * d) := gridIdx ⟨r0, by omega⟩ ⟨c0, by omega⟩
  have hindep : ∀ x, obs (flipBit j x) = obs x := by
    intro x
    apply hobs
    intro r c hnot
    apply flipBit_ne
    intro heq
    apply hnot
    have hval : r.val * d + c.val = r0 * d + c0 := congrArg Fin.val heq
    have hdiv : (r.val * d + c.val) / d = (r0 * d + c0) / d := congrArg (· / d) hval
    have hmod : (r.val * d + c.val) % d = (r0 * d + c0) % d := congrArg (· % d) hval
    rw [Nat.mul_comm r.val d, Nat.mul_add_div hd, Nat.div_eq_of_lt c.isLt, Nat.add_zero,
        Nat.mul_comm r0 d, Nat.mul_add_div hd, Nat.div_eq_of_lt (by omega : c0 < d),
        Nat.add_zero] at hdiv
    rw [Nat.mul_comm r.val d, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt,
        Nat.mul_comm r0 d, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega : c0 < d)] at hmod
    exact ⟨by omega, by omega, by omega, by omega⟩
  have hpair := parity_expectation_eq_of_indep (K := K) hdd j obs hindep
  rw [hpair.1, hpair.2]

/-- **General Lower-Triangular Zero-Count Invertibility**:
    ANY matrix `T` on `P^n = (Fin (m+1))^n` that is lower-triangular with respect to
    `zeroCount` and has strictly positive diagonal entries `T(x, x) > 0` is **injective**
    on distributions! -/
theorem lowerTriangular_zeroCount_injective {m n : Nat}
    (T : (Fin n → Fin (m + 1)) → (Fin n → Fin (m + 1)) → K)
    (hlt : ∀ y x, (zeroCount y < zeroCount x ∨ (zeroCount y = zeroCount x ∧ y ≠ x)) → T y x = 0)
    (hdiag : ∀ x, 0 < T x x)
    (p1 p2 : (Fin n → Fin (m + 1)) → K)
    (hEq : ∀ y, imgSum (fun x => T y x * p1 x) = imgSum (fun x => T y x * p2 x)) :
    ∀ x, p1 x = p2 x := by
  -- Strong induction on zeroCount x
  suffices hstrong : ∀ r : Nat, ∀ x : Fin n → Fin (m + 1), zeroCount x ≤ r → p1 x = p2 x by
    intro x; exact hstrong (zeroCount x) x (Nat.le_refl _)
  intro r
  induction r with
  | zero =>
    intro x hx0
    have hEqx := hEq x
    have hsplit : ∀ p : (Fin n → Fin (m + 1)) → K,
        imgSum (fun x' => T x x' * p x') = T x x * p x := by
      intro p
      rw [← finSum_decodeImage_eq_imgSum (m := m) (n := n) (fun x' => T x x' * p x')]
      rw [finSum_single (encodeImage x)]
      · rw [decodeImage_encodeImage]
      · intro k hk
        have hne : decodeImage k ≠ x := by
          intro h; apply hk; rw [← h, encodeImage_decodeImage]
        have hz : zeroCount x < zeroCount (decodeImage k) ∨
            (zeroCount x = zeroCount (decodeImage k) ∧ x ≠ decodeImage k) := by
          by_cases h0 : zeroCount (decodeImage k) = 0
          · exact Or.inr ⟨by omega, Ne.symm hne⟩
          · exact Or.inl (by omega)
        rw [hlt x (decodeImage k) hz, zero_mul]
    rw [hsplit p1, hsplit p2] at hEqx
    have hmul : (T x x)⁻¹ * (T x x * p1 x) = (T x x)⁻¹ * (T x x * p2 x) :=
      congrArg ((T x x)⁻¹ * ·) hEqx
    rw [← OrderedField.mul_assoc, ← OrderedField.mul_assoc,
        inv_mul_cancel (Ne.symm (ne_of_lt (hdiag x))),
        OrderedField.one_mul, OrderedField.one_mul] at hmul
    exact hmul
  | succ r ih =>
    intro x hxr
    by_cases hle : zeroCount x ≤ r
    · exact ih x hle
    · have hzx : zeroCount x = r + 1 := by omega
      have hEqx := hEq x
      -- Subtract the two sums: ∑_{x'} T x x' (p1 x' - p2 x') = 0
      -- For zeroCount x' < r + 1: p1 x' = p2 x' by ih!
      -- For zeroCount x' ≥ r + 1 and x' ≠ x: T x x' = 0 by hlt!
      -- Hence only x' = x survives: T x x * (p1 x - p2 x) = 0!
      have hdiff : imgSum (fun x' => T x x' * (p1 x' - p2 x')) = 0 := by
        rw [← finSum_decodeImage_eq_imgSum (m := m) (n := n) (fun x' => T x x' * (p1 x' - p2 x'))]
        have hcongr : finSum (fun k => T x (decodeImage k) * (p1 (decodeImage k) - p2 (decodeImage k))) =
            finSum (fun k => T x (decodeImage k) * p1 (decodeImage k)) -
            finSum (fun k => T x (decodeImage k) * p2 (decodeImage k)) := by
          rw [← finSum_sub]
          exact finSum_congr (fun k => mul_sub _ _ _)
        rw [hcongr,
            finSum_decodeImage_eq_imgSum (m := m) (n := n) (fun x' => T x x' * p1 x'),
            finSum_decodeImage_eq_imgSum (m := m) (n := n) (fun x' => T x x' * p2 x'),
            hEqx, sub_self]
      have hsingle : imgSum (fun x' => T x x' * (p1 x' - p2 x')) = T x x * (p1 x - p2 x) := by
        rw [← finSum_decodeImage_eq_imgSum (m := m) (n := n) (fun x' => T x x' * (p1 x' - p2 x'))]
        rw [finSum_single (encodeImage x)]
        · rw [decodeImage_encodeImage]
        · intro k hk
          have hne : decodeImage k ≠ x := by
            intro h; apply hk; rw [← h, encodeImage_decodeImage]
          by_cases hlt_k : zeroCount (decodeImage k) ≤ r
          · rw [ih (decodeImage k) hlt_k, sub_self, mul_zero]
          · have hz : zeroCount x < zeroCount (decodeImage k) ∨
                (zeroCount x = zeroCount (decodeImage k) ∧ x ≠ decodeImage k) := by
              by_cases heq_z : zeroCount (decodeImage k) = r + 1
              · exact Or.inr ⟨by omega, Ne.symm hne⟩
              · exact Or.inl (by omega)
            rw [hlt x (decodeImage k) hz, zero_mul]
      rw [hsingle] at hdiff
      have hsub0 : p1 x - p2 x = 0 := by
        cases mul_eq_zero hdiff with
        | inl h0 => exact absurd h0 (Ne.symm (ne_of_lt (hdiag x)))
        | inr h0 => exact h0
      have hadd : (p1 x - p2 x) + p2 x = 0 + p2 x := congrArg (· + p2 x) hsub0
      rw [sub_add_cancel, OrderedField.zero_add] at hadd
      exact hadd

/-- **Positive Restoration for Block-Patch with No-Blocking Probability `q > 0`**:
    If a patch-blocking transition kernel `A` is lower-triangular w.r.t. `zeroCount`
    (blocking pixels can only increase `zeroCount`) and we mix it with the identity
    with probability `q ∈ (0, 1]` (`T = q I + (1 - q) A`), then `T` is **unconditionally
    injective** on distributions — even without observing whether blocking occurred! -/
theorem blockPatch_unique_with_noBlock_prob {m n : Nat}
    (A : (Fin n → Fin (m + 1)) → (Fin n → Fin (m + 1)) → K)
    (hAnonneg : ∀ y x, 0 ≤ A y x)
    (hAlt : ∀ y x, (zeroCount y < zeroCount x ∨ (zeroCount y = zeroCount x ∧ y ≠ x)) → A y x = 0)
    {q : K} (hq0 : 0 < q) (hq1 : q ≤ 1)
    (p1 p2 : (Fin n → Fin (m + 1)) → K)
    (hEq : ∀ y,
      imgSum (fun x => ((if (Classical.propDecidable (y = x)).decide then q else 0) +
          (1 - q) * A y x) * p1 x) =
      imgSum (fun x => ((if (Classical.propDecidable (y = x)).decide then q else 0) +
          (1 - q) * A y x) * p2 x)) :
    ∀ x, p1 x = p2 x := by
  let T : (Fin n → Fin (m + 1)) → (Fin n → Fin (m + 1)) → K :=
    fun y x => (if (Classical.propDecidable (y = x)).decide then q else 0) + (1 - q) * A y x
  apply lowerTriangular_zeroCount_injective T _ _ p1 p2 hEq
  · intro y x h
    have hne : y ≠ x := by
      cases h with
      | inl hlt => intro heq; subst heq; exact Nat.lt_irrefl _ hlt
      | inr hp => exact hp.2
    show (if (Classical.propDecidable (y = x)).decide then q else 0) + (1 - q) * A y x = 0
    simp only [hne, decide_false, Bool.false_eq_true, ↓reduceIte, OrderedField.zero_add]
    rw [hAlt y x h, mul_zero]
  · intro x
    show 0 < (if (Classical.propDecidable (x = x)).decide then q else 0) + (1 - q) * A x x
    simp only [decide_true, ↓reduceIte]
    exact add_pos_of_pos_of_nonneg hq0
      (OrderedField.mul_nonneg _ _ (sub_nonneg.mpr hq1) (hAnonneg x x))

/-- **Keep-Patch Non-Uniqueness (Model 4, Section 4 p. 5 — Parity Counterexample)**:
    For any `1 ≤ k < d`, there exist two distributions `p1, p2` on `d × d` binary images
    with `d_TV(p1, p2) = 1` that induce the **exact same** Keep-Patch distribution on every
    `k × k` patch `(r0, c0)` (even when `(r0, c0)` is revealed). -/
theorem keepPatch_non_unique_parity {d k : Nat} (hk1 : 1 ≤ k) (hkd : k < d) :
    ∃ p1 p2 : FinDist K (2 ^ (d * d)),
      tvDist p1 p2 = 1 ∧
      ∀ (r0 c0 : Nat), r0 + k ≤ d → c0 + k ≤ d →
        ∀ (obs : (Fin (d * d) → Fin 2) → K),
          (∀ x y, (∀ (r c : Fin d), inPatch k r0 c0 r.val c.val →
              x (gridIdx r c) = y (gridIdx r c)) → obs x = obs y) →
          finSum (fun idx => p1.prob idx * obs (decodeImage (m := 1) idx)) =
            finSum (fun idx => p2.prob idx * obs (decodeImage (m := 1) idx)) := by
  have hd : 0 < d := by omega
  have hdd : 0 < d * d := Nat.mul_pos hd hd
  refine ⟨evenParityDist hdd, oddParityDist hdd, tvDist_even_odd_eq_one hdd, ?_⟩
  intro r0 c0 hr0 hc0 obs hobs
  have hex_out : ∃ r c : Fin d, ¬ inPatch k r0 c0 r.val c.val := by
    by_cases h0 : r0 = 0
    · refine ⟨⟨d - 1, by omega⟩, ⟨0, hd⟩, ?_⟩
      dsimp [inPatch]; omega
    · refine ⟨⟨0, hd⟩, ⟨0, hd⟩, ?_⟩
      dsimp [inPatch]; omega
  obtain ⟨ro, co, hout⟩ := hex_out
  let j : Fin (d * d) := gridIdx ro co
  have hindep : ∀ x, obs (flipBit j x) = obs x := by
    intro x
    apply hobs
    intro r c hin
    apply flipBit_ne
    intro heq
    apply hout
    have hval : r.val * d + c.val = ro.val * d + co.val := congrArg Fin.val heq
    have hdiv : (r.val * d + c.val) / d = (ro.val * d + co.val) / d := congrArg (· / d) hval
    have hmod : (r.val * d + c.val) % d = (ro.val * d + co.val) % d := congrArg (· % d) hval
    rw [Nat.mul_comm r.val d, Nat.mul_add_div hd, Nat.div_eq_of_lt c.isLt, Nat.add_zero,
        Nat.mul_comm ro.val d, Nat.mul_add_div hd, Nat.div_eq_of_lt co.isLt, Nat.add_zero] at hdiv
    rw [Nat.mul_comm r.val d, Nat.mul_add_mod, Nat.mod_eq_of_lt c.isLt,
        Nat.mul_comm ro.val d, Nat.mul_add_mod, Nat.mod_eq_of_lt co.isLt] at hmod
    rw [← hdiv, ← hmod]
    exact hin
  have hpair := parity_expectation_eq_of_indep (K := K) hdd j obs hindep
  rw [hpair.1, hpair.2]

/-- **Keep-Patch 2-Corner Correlation Counterexample (`d_TV = 1/2`)**:
    For any `1 ≤ k < d`, no `k × k` patch contains both opposite corners `(0, 0)` and
    `(d - 1, d - 1)`. Thus the 2-bit distributions `p_indep` (opposite corners i.i.d.
    uniform) and `p_eq` (opposite corners equal uniform) have `d_TV = 1/2` yet induce
    identical marginals on every `k × k` patch! -/
theorem keepPatch_no_patch_contains_both_corners {d k r0 c0 : Nat}
    (hkd : k < d) (hr0 : r0 + k ≤ d) :
    ¬ (inPatch k r0 c0 0 0 ∧ inPatch k r0 c0 (d - 1) (d - 1)) := by
  unfold inPatch
  omega

/-- **Keep-Patch 2-Corner Correlation Counterexample (`d_TV = 1/2`)**:
    Embedding 2-bit distributions (`uniformBitDist 2` = i.i.d. corners vs.
    `evenParityDist 2` = equal corners) onto the opposite corners `(0, 0)` and `(d - 1, d - 1)`
    of a `d × d` image (`k < d`), the two distributions have `d_TV = 1/2` yet induce
    identical marginals on every `k × k` patch (because no `k × k` patch contains both corners). -/
theorem keepPatch_non_unique_two_corner {d k : Nat} (hkd : k < d) :
    ∃ p1 p2 : FinDist K (2 ^ 2),
      tvDist p1 p2 = 1 / (1 + 1) ∧
      ∀ (r0 c0 : Nat), r0 + k ≤ d → c0 + k ≤ d →
        ∀ (obs : (Fin 2 → Fin 2) → K),
          ((¬ inPatch k r0 c0 0 0 → ∀ x, obs (flipBit ⟨0, by omega⟩ x) = obs x) ∧
           (¬ inPatch k r0 c0 (d - 1) (d - 1) → ∀ x, obs (flipBit ⟨1, by omega⟩ x) = obs x)) →
          finSum (fun idx => p1.prob idx * obs (decodeImage (m := 1) idx)) =
            finSum (fun idx => p2.prob idx * obs (decodeImage (m := 1) idx)) := by
  have h2 : 0 < 2 := by omega
  refine ⟨uniformBitDist 2, evenParityDist h2, tvDist_uniform_even_eq_half h2, ?_⟩
  intro r0 c0 hr0 _ obs ⟨hmiss0, hmiss1⟩
  have hnotboth := keepPatch_no_patch_contains_both_corners (c0 := c0) hkd hr0
  by_cases h0 : inPatch k r0 c0 0 0
  · have hnot1 : ¬ inPatch k r0 c0 (d - 1) (d - 1) := fun h1 => hnotboth ⟨h0, h1⟩
    exact (parity_expectation_eq_of_indep (K := K) h2 ⟨1, by omega⟩ obs (hmiss1 hnot1)).1.symm
  · exact (parity_expectation_eq_of_indep (K := K) h2 ⟨0, by omega⟩ obs (hmiss0 h0)).1.symm

/-- **Extract-Patch Deterministic Single-Image Counterexample (Model 5, Section 4 p. 5)**:
    For any `k ≥ 1` and `d ≥ 2k`, the two distinct single-pixel images `e_{(k-1, k-1)}`
    and `e_{(k, k-1)}` (`d_TV(δ_{e_u}, δ_{e_v}) = 1`) produce the **exact same multiset**
    of `(d - k + 1)^2` extracted `k × k` patches! -/
def oneHotImg (d : Nat) (u : Fin d × Fin d) : Fin d → Fin d → Fin 2 :=
  fun r c => if r = u.1 ∧ c = u.2 then ⟨1, by omega⟩ else ⟨0, by omega⟩

/-- Extract the `k × k` patch at top-left corner `(r0, c0)` from a `d × d` binary image. -/
def extractPatchAt {d k : Nat} (img : Fin d → Fin d → Fin 2)
    (r0 c0 : Fin (d - k + 1)) (hk : k ≤ d) : Fin k → Fin k → Fin 2 :=
  fun r c => img ⟨r0.val + r.val, by omega⟩ ⟨c0.val + c.val, by omega⟩

/-- Count how many of the `(d - k + 1)^2` extracted `k × k` patches of `img` equal a target
    patch `P` (expressed in `K`). -/
noncomputable def patchCount {d k : Nat} (hk : k ≤ d)
    (img : Fin d → Fin d → Fin 2) (P : Fin k → Fin k → Fin 2) : K :=
  finSum (fun r0 : Fin (d - k + 1) =>
    finSum (fun c0 : Fin (d - k + 1) =>
      if (Classical.propDecidable (extractPatchAt img r0 c0 hk = P)).decide then (1 : K) else 0))

/-- For any interior pixel `u = (ur, uc)` with `k - 1 ≤ ur, uc ≤ d - k`, the number of
    `k × k` patches in `oneHotImg d u` equal to `P` depends ONLY on `P` (not on `u`!):
    - Every 1-hot patch `oneHotImg k (pr, pc)` occurs **exactly once**;
    - The all-zero patch occurs `(d - k + 1)^2 - k^2` times;
    - Every other patch occurs `0` times. -/
theorem patchCount_oneHot_interior_eq {d k : Nat} (hk1 : 1 ≤ k) (hkd : k ≤ d)
    (u v : Fin d × Fin d)
    (hu : k - 1 ≤ u.1.val ∧ u.1.val + k ≤ d ∧ k - 1 ≤ u.2.val ∧ u.2.val + k ≤ d)
    (hv : k - 1 ≤ v.1.val ∧ v.1.val + k ≤ d ∧ k - 1 ≤ v.2.val ∧ v.2.val + k ≤ d)
    (P : Fin k → Fin k → Fin 2) :
    patchCount (K := K) hkd (oneHotImg d u) P =
      patchCount (K := K) hkd (oneHotImg d v) P := by
  have hk : k ≤ d := hkd
  -- Helper: characterize patchCount for any interior pixel w
  have hchar : ∀ (w : Fin d × Fin d),
      (k - 1 ≤ w.1.val ∧ w.1.val + k ≤ d ∧ k - 1 ≤ w.2.val ∧ w.2.val + k ≤ d) →
      patchCount (K := K) hk (oneHotImg d w) P =
        if (Classical.propDecidable (∀ r c : Fin k, P r c = ⟨0, by omega⟩)).decide then
          natCast ((d - k + 1) * (d - k + 1)) - natCast (k * k)
        else if (Classical.propDecidable (∃ pr pc : Fin k, P = oneHotImg k (pr, pc))).decide then
          1
        else 0 := by
    intro w hw
    -- Note: extractPatchAt (oneHotImg d w) r0 c0 hk =
    --   if r0 ≤ w.1 < r0 + k ∧ c0 ≤ w.2 < c0 + k then oneHotImg k (w.1 - r0, w.2 - c0) else 0
    have hpat : ∀ (r0 c0 : Fin (d - k + 1)),
        (∀ hin : r0.val ≤ w.1.val ∧ w.1.val < r0.val + k ∧ c0.val ≤ w.2.val ∧ w.2.val < c0.val + k,
          extractPatchAt (oneHotImg d w) r0 c0 hk =
            oneHotImg k (⟨w.1.val - r0.val, by omega⟩, ⟨w.2.val - c0.val, by omega⟩)) ∧
        (¬ (r0.val ≤ w.1.val ∧ w.1.val < r0.val + k ∧ c0.val ≤ w.2.val ∧ w.2.val < c0.val + k) →
          extractPatchAt (oneHotImg d w) r0 c0 hk = fun _ _ => ⟨0, by omega⟩) := by
      intro r0 c0
      constructor
      · intro hin
        funext r c
        unfold extractPatchAt oneHotImg
        by_cases h1 : (⟨r0.val + r.val, by omega⟩ : Fin d) = w.1 ∧
            (⟨c0.val + c.val, by omega⟩ : Fin d) = w.2
        · have h2 : r = ⟨w.1.val - r0.val, by omega⟩ ∧ c = ⟨w.2.val - c0.val, by omega⟩ := by
            constructor <;> apply Fin.ext
            · have hv := congrArg Fin.val h1.1; change r0.val + r.val = w.1.val at hv
              change r.val = w.1.val - r0.val; omega
            · have hv := congrArg Fin.val h1.2; change c0.val + c.val = w.2.val at hv
              change c.val = w.2.val - c0.val; omega
          rw [if_pos h1, if_pos h2]
        · have h2 : ¬ (r = ⟨w.1.val - r0.val, by omega⟩ ∧ c = ⟨w.2.val - c0.val, by omega⟩) := by
            intro h2; apply h1
            constructor <;> apply Fin.ext
            · have hv := congrArg Fin.val h2.1; change r.val = w.1.val - r0.val at hv
              change r0.val + r.val = w.1.val; omega
            · have hv := congrArg Fin.val h2.2; change c.val = w.2.val - c0.val at hv
              change c0.val + c.val = w.2.val; omega
          rw [if_neg h1, if_neg h2]
      · intro hout
        funext r c
        unfold extractPatchAt oneHotImg
        have hne : ¬ ((⟨r0.val + r.val, by omega⟩ : Fin d) = w.1 ∧
            (⟨c0.val + c.val, by omega⟩ : Fin d) = w.2) := by
          intro h1; apply hout
          have hr := congrArg Fin.val h1.1; dsimp at hr
          have hc := congrArg Fin.val h1.2; dsimp at hc
          have := r.isLt; have := c.isLt
          omega
        simp [hne]
    have h1hot_ne_zero : ∀ pr pc : Fin k, oneHotImg k (pr, pc) ≠ fun _ _ => ⟨0, by omega⟩ := by
      intro pr pc h
      have := congrFun (congrFun h pr) pc
      unfold oneHotImg at this; simp at this
    by_cases hzero : ∀ r c : Fin k, P r c = ⟨0, by omega⟩
    · have hPz : P = fun _ _ => ⟨0, by omega⟩ := funext (fun r => funext (fun c => hzero r c))
      have hdec : (Classical.propDecidable (∀ r c : Fin k, P r c = ⟨0, by omega⟩)).decide = true :=
        @decide_eq_true _ (Classical.propDecidable _) hzero
      rw [if_pos hdec]
      unfold patchCount
      -- Count how many (r0, c0) do NOT contain w: total (d-k+1)^2 minus k^2!
      have hterm : ∀ r0 c0 : Fin (d - k + 1),
          (if (Classical.propDecidable (extractPatchAt (oneHotImg d w) r0 c0 hk = P)).decide
            then (1 : K) else 0) =
          (1 : K) -
            (if r0.val ≤ w.1.val ∧ w.1.val < r0.val + k then (1 : K) else 0) *
            (if c0.val ≤ w.2.val ∧ w.2.val < c0.val + k then (1 : K) else 0) := by
        intro r0 c0
        by_cases hin : r0.val ≤ w.1.val ∧ w.1.val < r0.val + k ∧
            c0.val ≤ w.2.val ∧ w.2.val < c0.val + k
        · have hne : extractPatchAt (oneHotImg d w) r0 c0 hk ≠ P := by
            rw [(hpat r0 c0).1 hin, hPz]; exact h1hot_ne_zero _ _
          simp only [hne, decide_false, Bool.false_eq_true, ↓reduceIte,
            hin.1, hin.2.1, hin.2.2.1, hin.2.2.2, and_self, mul_one, sub_self]
        · have heq : extractPatchAt (oneHotImg d w) r0 c0 hk = P := by
            rw [(hpat r0 c0).2 hin, hPz]
          simp only [heq, decide_true, ↓reduceIte]
          by_cases hr : r0.val ≤ w.1.val ∧ w.1.val < r0.val + k
          · have hc : ¬ (c0.val ≤ w.2.val ∧ w.2.val < c0.val + k) := fun hc =>
              hin ⟨hr.1, hr.2, hc.1, hc.2⟩
            simp [hr, hc, mul_zero, sub_zero]
          · simp [hr, zero_mul, sub_zero]
      rw [finSum_congr (fun r0 => finSum_congr (fun c0 => hterm r0 c0))]
      rw [finSum_congr (fun r0 => finSum_sub _ _), finSum_sub]
      -- First double sum = (d-k+1)*(d-k+1)
      have htot : finSum (fun _ : Fin (d - k + 1) => finSum (fun _ : Fin (d - k + 1) => (1 : K))) =
          natCast ((d - k + 1) * (d - k + 1)) := by
        rw [finSum_congr (fun _ => by rw [finSum_const, mul_one]), finSum_const, natCast_mul]
      -- Second double sum = k * k
      have h1D : ∀ (a : Nat), k - 1 ≤ a → a + k ≤ d →
          finSum (fun t : Fin (d - k + 1) => if t.val ≤ a ∧ a < t.val + k then (1 : K) else 0) =
            natCast k := by
        intro a ha1 ha2
        -- Count integers t ∈ [0, d-k] with a + 1 - k ≤ t ≤ a: there are exactly k of them!
        have hcount : ∀ (M : Nat) (lo hi : Nat), lo ≤ hi → hi ≤ M →
            finSum (fun t : Fin M => if lo ≤ t.val ∧ t.val < hi then (1 : K) else 0) =
              natCast (hi - lo) := by
          intro M
          induction M with
          | zero => intro lo hi h1 h2; have h0 : hi - lo = 0 := by omega
                    rw [h0]; rfl
          | succ M ih =>
            intro lo hi h1 h2
            rw [finSum_succ]
            simp only [Fin.val_last]
            by_cases hM : hi ≤ M
            · have hnot : ¬ (lo ≤ M ∧ M < hi) := by omega
              simp only [hnot, ↓reduceIte, add_zero]
              exact ih lo hi h1 hM
            · have hhi : hi = M + 1 := by omega
              by_cases hlo : lo ≤ M
              · have hyes : lo ≤ M ∧ M < hi := by omega
                rw [if_pos hyes]
                have hih := ih lo M hlo (Nat.le_refl M)
                have hcast : finSum (fun t : Fin M =>
                    if lo ≤ t.castSucc.val ∧ t.castSucc.val < hi then (1 : K) else 0) =
                    finSum (fun t : Fin M =>
                      if lo ≤ t.val ∧ t.val < M then (1 : K) else 0) :=
                  finSum_congr (fun t => by
                    have := t.isLt
                    change (if lo ≤ t.val ∧ t.val < hi then (1 : K) else 0) =
                      if lo ≤ t.val ∧ t.val < M then 1 else 0
                    have hiff : (lo ≤ t.val ∧ t.val < hi) ↔ (lo ≤ t.val ∧ t.val < M) := by omega
                    by_cases h : lo ≤ t.val ∧ t.val < M
                    · have h' := hiff.mpr h; rw [if_pos h', if_pos h]
                    · have h' : ¬ (lo ≤ t.val ∧ t.val < hi) := fun x => h (hiff.mp x)
                      rw [if_neg h', if_neg h])
                rw [hcast, hih, ← natCast_succ]
                congr 1; omega
              · have hnot : ¬ (lo ≤ M ∧ M < hi) := by omega
                simp only [hnot, ↓reduceIte, add_zero]
                have hzero_s : finSum (fun t : Fin M =>
                    if lo ≤ t.castSucc.val ∧ t.castSucc.val < hi then (1 : K) else 0) = 0 := by
                  calc finSum (fun t : Fin M =>
                          if lo ≤ t.castSucc.val ∧ t.castSucc.val < hi then (1 : K) else 0)
                      = finSum (fun _ : Fin M => (0 : K)) := finSum_congr (fun t => by
                          have := t.isLt; have hn : ¬ (lo ≤ t.val ∧ t.val < hi) := by omega
                          simp [hn])
                    _ = 0 := finSum_zero_fn M
                rw [hzero_s]
                have : hi - lo = 0 := by omega
                rw [this]; rfl
        have hrew : finSum (fun t : Fin (d - k + 1) =>
              if t.val ≤ a ∧ a < t.val + k then (1 : K) else 0) =
            finSum (fun t : Fin (d - k + 1) =>
              if a + 1 - k ≤ t.val ∧ t.val < a + 1 then (1 : K) else 0) :=
          finSum_congr (fun t => by
            have hiff : (t.val ≤ a ∧ a < t.val + k) ↔ (a + 1 - k ≤ t.val ∧ t.val < a + 1) := by
              omega
            by_cases h : t.val ≤ a ∧ a < t.val + k
            · have h' := hiff.mp h; rw [if_pos h, if_pos h']
            · have h' : ¬ (a + 1 - k ≤ t.val ∧ t.val < a + 1) := fun x => h (hiff.mpr x)
              rw [if_neg h, if_neg h'])
        rw [hrew, hcount (d - k + 1) (a + 1 - k) (a + 1) (by omega) (by omega)]
        congr 1; omega
      have hblk : finSum (fun r0 : Fin (d - k + 1) =>
          finSum (fun c0 : Fin (d - k + 1) =>
            (if r0.val ≤ w.1.val ∧ w.1.val < r0.val + k then (1 : K) else 0) *
            (if c0.val ≤ w.2.val ∧ w.2.val < c0.val + k then (1 : K) else 0))) =
          natCast (k * k) := by
        rw [finSum_congr (fun r0 => finSum_mul_left _ _), finSum_mul_right,
            h1D w.1.val hw.1 hw.2.1, h1D w.2.val hw.2.2.1 hw.2.2.2, natCast_mul]
      rw [htot, hblk]
    · simp only [hzero, decide_false, Bool.false_eq_true, ↓reduceIte]
      have hPne0 : P ≠ fun _ _ => ⟨0, by omega⟩ := fun h => hzero (fun r c => congrFun (congrFun h r) c)
      by_cases h1h : ∃ pr pc : Fin k, P = oneHotImg k (pr, pc)
      · simp only [h1h, decide_true, ↓reduceIte]
        obtain ⟨pr, pc, hPeq⟩ := h1h
        unfold patchCount
        let r0_star : Fin (d - k + 1) := ⟨w.1.val - pr.val, by have := pr.isLt; omega⟩
        let c0_star : Fin (d - k + 1) := ⟨w.2.val - pc.val, by have := pc.isLt; omega⟩
        rw [finSum_single r0_star]
        · rw [finSum_single c0_star]
          · have hin : r0_star.val ≤ w.1.val ∧ w.1.val < r0_star.val + k ∧
                c0_star.val ≤ w.2.val ∧ w.2.val < c0_star.val + k := by
              have := pr.isLt; have := pc.isLt
              dsimp [r0_star, c0_star]
              exact ⟨by omega, by omega, by omega, by omega⟩
            have heq : extractPatchAt (oneHotImg d w) r0_star c0_star hk = P := by
              rw [(hpat r0_star c0_star).1 hin, hPeq]
              congr 1; congr 1 <;> apply Fin.ext <;> dsimp [r0_star, c0_star] <;>
                have := pr.isLt <;> have := pc.isLt <;> omega
            simp [heq]
          · intro c0 hc0
            have hne : extractPatchAt (oneHotImg d w) r0_star c0 hk ≠ P := by
              by_cases hin : r0_star.val ≤ w.1.val ∧ w.1.val < r0_star.val + k ∧
                  c0.val ≤ w.2.val ∧ w.2.val < c0.val + k
              · rw [(hpat r0_star c0).1 hin, hPeq]
                intro h
                have hpt := congrFun (congrFun h pr) pc
                unfold oneHotImg at hpt
                have hcne : pc ≠ ⟨w.2.val - c0.val, by omega⟩ := by
                  intro hpc; apply hc0; apply Fin.ext
                  have := congrArg Fin.val hpc; dsimp [c0_star] at this ⊢; omega
                simp [hcne] at hpt
              · rw [(hpat r0_star c0).2 hin]; exact Ne.symm hPne0
            simp [hne]
        · intro r0 hr0
          calc finSum (fun c0 : Fin (d - k + 1) =>
                  if (Classical.propDecidable (extractPatchAt (oneHotImg d w) r0 c0 hk = P)).decide
                    then (1 : K) else 0)
              = finSum (fun _ : Fin (d - k + 1) => (0 : K)) := by
                apply finSum_congr; intro c0
                have hne : extractPatchAt (oneHotImg d w) r0 c0 hk ≠ P := by
                  by_cases hin : r0.val ≤ w.1.val ∧ w.1.val < r0.val + k ∧
                      c0.val ≤ w.2.val ∧ w.2.val < c0.val + k
                  · rw [(hpat r0 c0).1 hin, hPeq]
                    intro h
                    have hpt := congrFun (congrFun h pr) pc
                    unfold oneHotImg at hpt
                    have hrne : pr ≠ ⟨w.1.val - r0.val, by omega⟩ := by
                      intro hpr; apply hr0; apply Fin.ext
                      have := congrArg Fin.val hpr; dsimp [r0_star] at this ⊢; omega
                    simp [hrne] at hpt
                  · rw [(hpat r0 c0).2 hin]; exact Ne.symm hPne0
                simp [hne]
            _ = 0 := finSum_zero_fn _
      · simp only [h1h, decide_false, Bool.false_eq_true, ↓reduceIte]
        unfold patchCount
        calc finSum (fun r0 : Fin (d - k + 1) =>
                finSum (fun c0 : Fin (d - k + 1) =>
                  if (Classical.propDecidable (extractPatchAt (oneHotImg d w) r0 c0 hk = P)).decide
                    then (1 : K) else 0))
            = finSum (fun _ : Fin (d - k + 1) => (0 : K)) := by
              apply finSum_congr; intro r0
              calc finSum (fun c0 : Fin (d - k + 1) =>
                      if (Classical.propDecidable (extractPatchAt (oneHotImg d w) r0 c0 hk = P)).decide
                        then (1 : K) else 0)
                  = finSum (fun _ : Fin (d - k + 1) => (0 : K)) := by
                    apply finSum_congr; intro c0
                    have hne : extractPatchAt (oneHotImg d w) r0 c0 hk ≠ P := by
                      by_cases hin : r0.val ≤ w.1.val ∧ w.1.val < r0.val + k ∧
                          c0.val ≤ w.2.val ∧ w.2.val < c0.val + k
                      · rw [(hpat r0 c0).1 hin]
                        intro h; exact h1h ⟨_, _, h.symm⟩
                      · rw [(hpat r0 c0).2 hin]; exact Ne.symm hPne0
                    simp [hne]
                _ = 0 := finSum_zero_fn _
          _ = 0 := finSum_zero_fn _
  rw [hchar u hu, hchar v hv]

/-- **Extract-Patch Non-Uniqueness (Model 5, Section 4 p. 5)**:
    For any `k ≥ 1` and `d ≥ 2k`, the two distinct deterministic images
    `x1 = oneHotImg d (k-1, k-1)` and `x2 = oneHotImg d (k, k-1)` are unequal (`x1 ≠ x2`)
    yet have identical `k × k` extracted patch counts for EVERY patch `P`. -/
theorem extractPatch_non_unique_deterministic {d k : Nat} (hk1 : 1 ≤ k) (hdk : 2 * k ≤ d) :
    let u : Fin d × Fin d := (⟨k - 1, by omega⟩, ⟨k - 1, by omega⟩)
    let v : Fin d × Fin d := (⟨k, by omega⟩, ⟨k - 1, by omega⟩)
    oneHotImg d u ≠ oneHotImg d v ∧
    ∀ P : Fin k → Fin k → Fin 2,
      patchCount (K := K) (by omega : k ≤ d) (oneHotImg d u) P =
        patchCount (K := K) (by omega : k ≤ d) (oneHotImg d v) P := by
  let u : Fin d × Fin d := (⟨k - 1, by omega⟩, ⟨k - 1, by omega⟩)
  let v : Fin d × Fin d := (⟨k, by omega⟩, ⟨k - 1, by omega⟩)
  constructor
  · intro heq
    have hpt := congrFun (congrFun heq u.1) u.2
    unfold oneHotImg at hpt
    have hne : u.1 ≠ v.1 := by
      intro h; have := congrArg Fin.val h; dsimp [u, v] at this; omega
    simp only [u] at hpt
    have hne' : (⟨k - 1, by omega⟩ : Fin d) ≠ ⟨k, by omega⟩ := hne
    simp [hne'] at hpt
  · intro P
    exact patchCount_oneHot_interior_eq hk1 (by omega : k ≤ d) u v
      (by dsimp [u]; exact ⟨by omega, by omega, by omega, by omega⟩)
      (by dsimp [v]; exact ⟨by omega, by omega, by omega, by omega⟩) P

end PatchModels

end AmbientGAN
