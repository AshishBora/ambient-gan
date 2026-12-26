/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Formalization of Goodfellow et al. (2014) Theorem 1, AmbientGAN Lemma 5.1
(both discrete and abstract formulations), and Empirical Lemma 10.1.
-/
import AmbientGAN.Probability

namespace AmbientGAN

section GANEquilibrium

variable {K : Type u} [ExpLogField K]

/-- Convention `0 * log 0 = 0`: `xlog x y = if x = 0 then 0 else x * log y`. -/
noncomputable def xlog (x y : K) : K :=
  if Classical.propDecidable (x = 0) |>.decide then 0 else x * ExpLogField.logK y

theorem xlog_zero (y : K) : xlog (0 : K) y = 0 := by
  unfold xlog; simp

theorem xlog_pos {x : K} (hx : 0 < x) (y : K) : xlog x y = x * ExpLogField.logK y := by
  unfold xlog
  have hne : x ≠ 0 := Ne.symm (ne_of_lt hx)
  simp [hne]

/-- Vanilla GAN objective over a finite discrete measurement space `Fin t`:
    `V(p_r, p_g, D) = ∑_y (p_r(y) log D(y) + p_g(y) log(1 - D(y)))`. -/
noncomputable def vanillaGANObjective {t : Nat} (pr pg : FinDist K t) (D : Fin t → K) : K :=
  finSum (fun y => xlog (pr.prob y) (D y) + xlog (pg.prob y) (1 - D y))

/-- Optimal discriminator `D*(y) = p_r(y) / (p_r(y) + p_g(y))` (with default `1/2`
    when `p_r(y) + p_g(y) = 0`, where both terms contribute `0`). -/
noncomputable def optimalDiscriminator {t : Nat} (pr pg : FinDist K t) : Fin t → K :=
  fun y =>
    if Classical.propDecidable (pr.prob y + pg.prob y = 0) |>.decide then
      1 / (1 + 1)
    else
      pr.prob y / (pr.prob y + pg.prob y)

private theorem mul_right_cancel_of_ne_zero' {a b c : K} (hc : c ≠ 0) (h : a * c = b * c) :
    a = b := by
  have h1 : (a * c) * c⁻¹ = (b * c) * c⁻¹ := congrArg (· * c⁻¹) h
  rw [OrderedField.mul_assoc, OrderedField.mul_assoc,
      OrderedField.mul_inv_cancel c hc, mul_one, mul_one] at h1
  exact h1

private theorem mul_left_cancel_of_ne_zero' {a b c : K} (ha : a ≠ 0) (h : a * b = a * c) :
    b = c := by
  rw [OrderedField.mul_comm a b, OrderedField.mul_comm a c] at h
  exact mul_right_cancel_of_ne_zero' ha h

private theorem sub_add_sub_eq (p q r s : K) : (p - q) + (r - s) = (p + r) - (q + s) := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
      OrderedField.sub_eq_add_neg, neg_add]
  calc (p + -q) + (r + -s)
      = p + (-q + (r + -s)) := OrderedField.add_assoc _ _ _
    _ = p + ((r + -s) + -q) := by rw [OrderedField.add_comm (-q)]
    _ = p + (r + (-s + -q)) := by rw [OrderedField.add_assoc]
    _ = (p + r) + (-q + -s) := by
          rw [OrderedField.add_comm (-s) (-q), ← OrderedField.add_assoc]

private theorem mul_div_ratio {a b d : K} (ha : a ≠ 0) (hab : a + b ≠ 0) :
    a * (d / (a / (a + b))) = d * (a + b) := by
  have hda_ne : a / (a + b) ≠ 0 := by
    intro h0
    have hmul : (a / (a + b)) * (a + b) = 0 * (a + b) := congrArg (· * (a + b)) h0
    rw [div_mul_cancel a hab, zero_mul] at hmul
    exact ha hmul
  apply mul_right_cancel_of_ne_zero' hda_ne
  calc (a * (d / (a / (a + b)))) * (a / (a + b))
      = a * ((d / (a / (a + b))) * (a / (a + b))) := OrderedField.mul_assoc _ _ _
    _ = a * d := by rw [div_mul_cancel d hda_ne]
    _ = d * a := OrderedField.mul_comm a d
    _ = d * ((a + b) * (a / (a + b))) := by
          rw [OrderedField.mul_comm (a + b), div_mul_cancel a hab]
    _ = (d * (a + b)) * (a / (a + b)) := (OrderedField.mul_assoc _ _ _).symm

private theorem jsd_linear_term {a b : K} (ha : a ≠ 0) :
    -(a * ((a + b) / ((1 + 1) * a) - 1)) = (a - b) / (1 + 1) := by
  have h2_ne : (1 + 1 : K) ≠ 0 := Ne.symm (ne_of_lt two_pos)
  have h2a_ne : (1 + 1) * a ≠ 0 := mul_ne_zero h2_ne ha
  have h1 : a * ((a + b) / ((1 + 1) * a)) = (a + b) / (1 + 1) := by
    apply mul_right_cancel_of_ne_zero' h2a_ne
    calc (a * ((a + b) / ((1 + 1) * a))) * ((1 + 1) * a)
        = a * (((a + b) / ((1 + 1) * a)) * ((1 + 1) * a)) := OrderedField.mul_assoc _ _ _
      _ = a * (a + b) := by rw [div_mul_cancel _ h2a_ne]
      _ = (a + b) * a := OrderedField.mul_comm _ _
      _ = (((a + b) / (1 + 1)) * (1 + 1)) * a := by rw [div_mul_cancel _ h2_ne]
      _ = ((a + b) / (1 + 1)) * ((1 + 1) * a) := OrderedField.mul_assoc _ _ _
  rw [mul_sub, mul_one, h1, neg_sub]
  apply mul_right_cancel_of_ne_zero' h2_ne
  rw [sub_mul, div_mul_cancel _ h2_ne, div_mul_cancel _ h2_ne,
      OrderedField.mul_comm a (1 + 1), right_distrib, OrderedField.one_mul]
  rw [OrderedField.sub_eq_add_neg, neg_add]
  calc (a + a) + (-a + -b)
      = a + (a + (-a + -b)) := OrderedField.add_assoc _ _ _
    _ = a + ((a + -a) + -b) := by rw [OrderedField.add_assoc]
    _ = a + (0 + -b) := by rw [OrderedField.add_neg_cancel]
    _ = a + -b := by rw [OrderedField.zero_add]
    _ = a - b := (OrderedField.sub_eq_add_neg a b).symm

/-- Pointwise optimality of the discriminator (Goodfellow et al. 2014, Prop. 1):
    For `a, b ≥ 0` and any `d ∈ (0, 1)`,
    `a log d + b log(1 - d) ≤ a log(a/(a+b)) + b log(b/(a+b))`. -/
theorem pointwise_discriminator_optimal {a b d : K}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hd0 : 0 < d) (hd1 : d < 1) :
    xlog a d + xlog b (1 - d) ≤
      xlog a (a / (a + b)) + xlog b (b / (a + b)) := by
  have h1d : 0 < 1 - d := sub_pos.mpr hd1
  by_cases ha0 : a = 0
  · subst ha0
    rw [xlog_zero, xlog_zero, OrderedField.zero_add, OrderedField.zero_add]
    by_cases hb0 : b = 0
    · subst hb0; rw [xlog_zero, xlog_zero]; exact OrderedField.le_refl 0
    · have hbp : 0 < b := lt_of_le_of_ne hb (Ne.symm hb0)
      rw [xlog_pos hbp, xlog_pos hbp, OrderedField.zero_add, div_self hb0, logK_one, mul_zero]
      have hlog : ExpLogField.logK (1 - d) ≤ (1 - d) - 1 := ExpLogField.logK_le_sub_one (1 - d) h1d
      have hneg : (1 - d) - 1 ≤ 0 := by
        have hsub : (1 - d) - 1 = -d := by
          rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
              OrderedField.add_comm 1 (-d), OrderedField.add_assoc,
              OrderedField.add_neg_cancel, add_zero]
        rw [hsub]
        have := neg_le_neg (le_of_lt hd0)
        rw [neg_zero] at this
        exact this
      have hlog0 : ExpLogField.logK (1 - d) ≤ 0 := OrderedField.le_trans _ _ _ hlog hneg
      have := mul_le_mul_of_nonneg_left hlog0 hb
      rw [mul_zero] at this
      exact this
  · have hap : 0 < a := lt_of_le_of_ne ha (Ne.symm ha0)
    by_cases hb0 : b = 0
    · subst hb0
      rw [xlog_zero, xlog_zero, add_zero, add_zero, xlog_pos hap, xlog_pos hap,
          add_zero, div_self ha0, logK_one, mul_zero]
      have hlog : ExpLogField.logK d ≤ d - 1 := ExpLogField.logK_le_sub_one d hd0
      have hneg : d - 1 ≤ 0 := by
        have := add_le_add_right (le_of_lt hd1) (-1)
        rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at this
        exact this
      have hlog0 : ExpLogField.logK d ≤ 0 := OrderedField.le_trans _ _ _ hlog hneg
      have := mul_le_mul_of_nonneg_left hlog0 ha
      rw [mul_zero] at this
      exact this
    · have hbp : 0 < b := lt_of_le_of_ne hb (Ne.symm hb0)
      have hab : 0 < a + b := add_pos hap hbp
      have hab_ne : a + b ≠ 0 := Ne.symm (ne_of_lt hab)
      have hda : 0 < a / (a + b) := div_pos hap hab
      have hdb : 0 < b / (a + b) := div_pos hbp hab
      rw [xlog_pos hap, xlog_pos hbp, xlog_pos hap, xlog_pos hbp]
      have hterm1 : a * (ExpLogField.logK d - ExpLogField.logK (a / (a + b))) ≤
          d * (a + b) - a := by
        rw [← logK_div hd0 hda]
        have hle := ExpLogField.logK_le_sub_one (d / (a / (a + b))) (div_pos hd0 hda)
        have hmul := mul_le_mul_of_nonneg_left hle ha
        rw [mul_sub, mul_one, mul_div_ratio ha0 hab_ne] at hmul
        exact hmul
      have hterm2 : b * (ExpLogField.logK (1 - d) - ExpLogField.logK (b / (a + b))) ≤
          (1 - d) * (a + b) - b := by
        rw [← logK_div h1d hdb]
        have hle := ExpLogField.logK_le_sub_one ((1 - d) / (b / (a + b))) (div_pos h1d hdb)
        have hmul := mul_le_mul_of_nonneg_left hle hb
        have hba_ne : b + a ≠ 0 := by rw [OrderedField.add_comm]; exact hab_ne
        have hratio : b * ((1 - d) / (b / (a + b))) = (1 - d) * (a + b) := by
          rw [OrderedField.add_comm a b]
          exact mul_div_ratio hb0 hba_ne
        rw [mul_sub, mul_one, hratio] at hmul
        exact hmul
      have hsum := add_le_add hterm1 hterm2
      have hrhs : (d * (a + b) - a) + ((1 - d) * (a + b) - b) = 0 := by
        rw [sub_add_sub_eq, ← right_distrib, OrderedField.add_comm d (1 - d),
            sub_add_cancel, OrderedField.one_mul, sub_self]
      rw [hrhs, mul_sub, mul_sub, sub_add_sub_eq] at hsum
      have hneg := neg_le_neg hsum
      rw [neg_sub, neg_zero] at hneg
      exact sub_nonneg.mp hneg

/-- Global optimality of `optimalDiscriminator` for the vanilla GAN objective
    (Goodfellow et al. 2014, Prop. 1). -/
theorem discriminator_optimal {t : Nat} (pr pg : FinDist K t) (D : Fin t → K)
    (hD : ∀ y, 0 < D y ∧ D y < 1) :
    vanillaGANObjective pr pg D ≤ vanillaGANObjective pr pg (optimalDiscriminator pr pg) := by
  unfold vanillaGANObjective
  apply finSum_le_finSum
  intro y
  have h1 := pointwise_discriminator_optimal (pr.nonneg y) (pg.nonneg y) (hD y).1 (hD y).2
  unfold optimalDiscriminator
  by_cases h0 : pr.prob y + pg.prob y = 0
  · simp only [h0, decide_true, ↓reduceIte]
    have hpr0 : pr.prob y = 0 := by
      apply OrderedField.le_antisymm _ _ _ (pr.nonneg y)
      have := OrderedField.add_le_add_left 0 (pg.prob y) (pr.prob y) (pg.nonneg y)
      rw [add_zero, h0] at this
      exact this
    have hpg0 : pg.prob y = 0 := by
      rw [hpr0, OrderedField.zero_add] at h0; exact h0
    rw [hpr0, hpg0, xlog_zero, xlog_zero, xlog_zero, xlog_zero]
    exact OrderedField.le_refl ((0 : K) + 0)
  · simp only [h0, decide_false, Bool.false_eq_true, ↓reduceIte]
    have hsub : 1 - pr.prob y / (pr.prob y + pg.prob y) = pg.prob y / (pr.prob y + pg.prob y) := by
      have h1 : (1 : K) = (pr.prob y + pg.prob y) / (pr.prob y + pg.prob y) := (div_self h0).symm
      calc 1 - pr.prob y / (pr.prob y + pg.prob y)
          = (pr.prob y + pg.prob y) / (pr.prob y + pg.prob y) - pr.prob y / (pr.prob y + pg.prob y) := by rw [← h1]
        _ = ((pr.prob y + pg.prob y) - pr.prob y) / (pr.prob y + pg.prob y) := (sub_div _ _ _).symm
        _ = pg.prob y / (pr.prob y + pg.prob y) := by
              rw [OrderedField.add_comm (pr.prob y) (pg.prob y), add_sub_cancel]
    rw [hsub]
    exact h1

/-- Pointwise Jensen-Shannon divergence term:
    `jsdTerm a b = a log(2a/(a+b)) + b log(2b/(a+b)) ≥ 0`, with equality iff `a = b`. -/
theorem pointwise_jsd_nonneg_and_eq_iff {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    0 ≤ xlog a ((1 + 1) * a / (a + b)) + xlog b ((1 + 1) * b / (a + b)) ∧
    (xlog a ((1 + 1) * a / (a + b)) + xlog b ((1 + 1) * b / (a + b)) = 0 ↔ a = b) := by
  by_cases ha0 : a = 0
  · subst ha0
    rw [xlog_zero, OrderedField.zero_add]
    by_cases hb0 : b = 0
    · subst hb0
      rw [xlog_zero]
      exact ⟨OrderedField.le_refl 0, ⟨fun _ => rfl, fun _ => rfl⟩⟩
    · have hbp : 0 < b := lt_of_le_of_ne hb (Ne.symm hb0)
      rw [xlog_pos hbp, OrderedField.zero_add, mul_div_cancel_right _ hb0]
      have hpos : 0 < b * ExpLogField.logK (1 + 1) := mul_pos hbp logK_two_pos
      refine ⟨le_of_lt hpos, ⟨fun heq => absurd heq (Ne.symm (ne_of_lt hpos)),
        fun hab => absurd hab.symm hb0⟩⟩
  · have hap : 0 < a := lt_of_le_of_ne ha (Ne.symm ha0)
    by_cases hb0 : b = 0
    · subst hb0
      rw [xlog_zero, add_zero, xlog_pos hap, add_zero, mul_div_cancel_right _ ha0]
      have hpos : 0 < a * ExpLogField.logK (1 + 1) := mul_pos hap logK_two_pos
      refine ⟨le_of_lt hpos, ⟨fun heq => absurd heq (Ne.symm (ne_of_lt hpos)),
        fun hab => absurd hab ha0⟩⟩
    · have hbp : 0 < b := lt_of_le_of_ne hb (Ne.symm hb0)
      have hab : 0 < a + b := add_pos hap hbp
      have h2a : 0 < (1 + 1) * a := mul_pos two_pos hap
      have h2b : 0 < (1 + 1) * b := mul_pos two_pos hbp
      have h2a_ne : (1 + 1) * a ≠ 0 := Ne.symm (ne_of_lt h2a)
      have hab_ne : a + b ≠ 0 := Ne.symm (ne_of_lt hab)
      rw [xlog_pos hap, xlog_pos hbp]
      have hlog_inv_a : ExpLogField.logK ((1 + 1) * a / (a + b)) =
          -ExpLogField.logK ((a + b) / ((1 + 1) * a)) := by
        rw [logK_div h2a hab, logK_div hab h2a, neg_sub]
      have hlog_inv_b : ExpLogField.logK ((1 + 1) * b / (a + b)) =
          -ExpLogField.logK ((a + b) / ((1 + 1) * b)) := by
        rw [logK_div h2b hab, logK_div hab h2b, neg_sub]
      have hA : (a - b) / (1 + 1) ≤ a * ExpLogField.logK ((1 + 1) * a / (a + b)) := by
        rw [hlog_inv_a, mul_neg]
        have hle := ExpLogField.logK_le_sub_one ((a + b) / ((1 + 1) * a)) (div_pos hab h2a)
        have hneg := neg_le_neg (mul_le_mul_of_nonneg_left hle ha)
        rw [jsd_linear_term ha0] at hneg
        exact hneg
      have hB : (b - a) / (1 + 1) ≤ b * ExpLogField.logK ((1 + 1) * b / (a + b)) := by
        rw [hlog_inv_b, mul_neg]
        have hle := ExpLogField.logK_le_sub_one ((a + b) / ((1 + 1) * b)) (div_pos hab h2b)
        have hneg := neg_le_neg (mul_le_mul_of_nonneg_left hle hb)
        have hlin : -(b * ((a + b) / ((1 + 1) * b) - 1)) = (b - a) / (1 + 1) := by
          rw [OrderedField.add_comm a b]
          exact jsd_linear_term hb0
        rw [hlin] at hneg
        exact hneg
      have hcancel : (a - b) / (1 + 1) + (b - a) / (1 + 1) = 0 := by
        rw [← add_div, ← neg_sub a b, OrderedField.add_neg_cancel, zero_div]
      have hsum_nonneg : 0 ≤ a * ExpLogField.logK ((1 + 1) * a / (a + b)) +
          b * ExpLogField.logK ((1 + 1) * b / (a + b)) := by
        have := add_le_add hA hB
        rw [hcancel] at this
        exact this
      refine ⟨hsum_nonneg, ⟨?_, ?_⟩⟩
      · intro heq
        have hA_eq : a * ExpLogField.logK ((1 + 1) * a / (a + b)) = (a - b) / (1 + 1) := by
          apply OrderedField.le_antisymm _ _ _ hA
          have h1 := OrderedField.add_le_add_left _ _
            (a * ExpLogField.logK ((1 + 1) * a / (a + b))) hB
          rw [heq] at h1
          have h2 := add_le_add_right h1 ((a - b) / (1 + 1))
          rw [OrderedField.zero_add, OrderedField.add_assoc,
              OrderedField.add_comm ((b - a) / (1 + 1)), hcancel, add_zero] at h2
          exact h2
        rw [hlog_inv_a, mul_neg, ← jsd_linear_term ha0] at hA_eq
        have hneg_eq : a * ExpLogField.logK ((a + b) / ((1 + 1) * a)) =
            a * ((a + b) / ((1 + 1) * a) - 1) := by
          have := congrArg (- ·) hA_eq
          dsimp only at this
          rw [neg_neg, neg_neg] at this
          exact this
        have hlog_eq : ExpLogField.logK ((a + b) / ((1 + 1) * a)) =
            (a + b) / ((1 + 1) * a) - 1 :=
          mul_left_cancel_of_ne_zero' ha0 hneg_eq
        have hratio : (a + b) / ((1 + 1) * a) = 1 :=
          (ExpLogField.logK_eq_sub_one_iff _ (div_pos hab h2a)).mp hlog_eq
        have hmul : ((a + b) / ((1 + 1) * a)) * ((1 + 1) * a) = 1 * ((1 + 1) * a) :=
          congrArg (· * ((1 + 1) * a)) hratio
        rw [div_mul_cancel _ h2a_ne, OrderedField.one_mul, right_distrib, OrderedField.one_mul] at hmul
        exact (add_left_cancel hmul).symm
      · intro heq
        subst heq
        have h2aa : (1 + 1) * a = a + a := by rw [right_distrib, OrderedField.one_mul]
        rw [h2aa, div_self hab_ne, logK_one, mul_zero, add_zero]

/-- Goodfellow et al. (2014) Theorem 1 (Global optimality of virtual training criterion):
    Under the optimal discriminator `D*`, the objective satisfies
    `V(p_r, p_g, D*) ≥ -log 4`, with equality if and only if `p_g = p_r`. -/
theorem goodfellow_theorem_1 {t : Nat} (pr pg : FinDist K t) :
    -ExpLogField.logK ((1 + 1 : K) * (1 + 1)) ≤
      vanillaGANObjective pr pg (optimalDiscriminator pr pg) ∧
    (vanillaGANObjective pr pg (optimalDiscriminator pr pg) =
      -ExpLogField.logK ((1 + 1 : K) * (1 + 1)) ↔ pg = pr) := by
  have hshift : vanillaGANObjective pr pg (optimalDiscriminator pr pg) +
      ExpLogField.logK ((1 + 1 : K) * (1 + 1)) =
      finSum (fun y =>
        xlog (pr.prob y) ((1 + 1) * pr.prob y / (pr.prob y + pg.prob y)) +
        xlog (pg.prob y) ((1 + 1) * pg.prob y / (pr.prob y + pg.prob y))) := by
    have hlog4 : ExpLogField.logK ((1 + 1 : K) * (1 + 1)) =
        finSum (fun y => pr.prob y * ExpLogField.logK (1 + 1) +
          pg.prob y * ExpLogField.logK (1 + 1)) := by
      rw [finSum_add, finSum_mul_right, finSum_mul_right, pr.sum_one, pg.sum_one,
          OrderedField.one_mul, logK_four_eq]
    unfold vanillaGANObjective
    rw [hlog4, ← finSum_add]
    apply finSum_congr
    intro y
    unfold optimalDiscriminator
    by_cases h0 : pr.prob y + pg.prob y = 0
    · simp only [h0, decide_true, ↓reduceIte]
      have hpr0 : pr.prob y = 0 := by
        apply OrderedField.le_antisymm _ _ _ (pr.nonneg y)
        have := OrderedField.add_le_add_left 0 (pg.prob y) (pr.prob y) (pg.nonneg y)
        rw [add_zero, h0] at this; exact this
      have hpg0 : pg.prob y = 0 := by
        rw [hpr0, OrderedField.zero_add] at h0; exact h0
      rw [hpr0, hpg0, xlog_zero, xlog_zero, xlog_zero, zero_mul, add_zero, add_zero]
    · simp only [h0, decide_false, Bool.false_eq_true, ↓reduceIte]
      have hsub : 1 - pr.prob y / (pr.prob y + pg.prob y) =
          pg.prob y / (pr.prob y + pg.prob y) := by
        have h1 : (1 : K) = (pr.prob y + pg.prob y) / (pr.prob y + pg.prob y) := (div_self h0).symm
        calc 1 - pr.prob y / (pr.prob y + pg.prob y)
            = (pr.prob y + pg.prob y) / (pr.prob y + pg.prob y) - pr.prob y / (pr.prob y + pg.prob y) := by rw [← h1]
          _ = ((pr.prob y + pg.prob y) - pr.prob y) / (pr.prob y + pg.prob y) := (sub_div _ _ _).symm
          _ = pg.prob y / (pr.prob y + pg.prob y) := by
                rw [OrderedField.add_comm (pr.prob y) (pg.prob y), add_sub_cancel]
      rw [hsub]
      have hab : 0 < pr.prob y + pg.prob y :=
        lt_of_le_of_ne (add_nonneg (pr.nonneg y) (pg.nonneg y)) (Ne.symm h0)
      have ht1 : xlog (pr.prob y) (pr.prob y / (pr.prob y + pg.prob y)) +
          pr.prob y * ExpLogField.logK (1 + 1) =
          xlog (pr.prob y) ((1 + 1) * pr.prob y / (pr.prob y + pg.prob y)) := by
        by_cases hpr0 : pr.prob y = 0
        · rw [hpr0, xlog_zero, xlog_zero, zero_mul, add_zero]
        · have hprp : 0 < pr.prob y := lt_of_le_of_ne (pr.nonneg y) (Ne.symm hpr0)
          rw [xlog_pos hprp, xlog_pos hprp, ← OrderedField.left_distrib,
              ← ExpLogField.logK_mul _ _ (div_pos hprp hab) two_pos]
          congr 2
          rw [OrderedField.mul_comm, mul_div_assoc]
      have ht2 : xlog (pg.prob y) (pg.prob y / (pr.prob y + pg.prob y)) +
          pg.prob y * ExpLogField.logK (1 + 1) =
          xlog (pg.prob y) ((1 + 1) * pg.prob y / (pr.prob y + pg.prob y)) := by
        by_cases hpg0 : pg.prob y = 0
        · rw [hpg0, xlog_zero, xlog_zero, zero_mul, add_zero]
        · have hpgp : 0 < pg.prob y := lt_of_le_of_ne (pg.nonneg y) (Ne.symm hpg0)
          rw [xlog_pos hpgp, xlog_pos hpgp, ← OrderedField.left_distrib,
              ← ExpLogField.logK_mul _ _ (div_pos hpgp hab) two_pos]
          congr 2
          rw [OrderedField.mul_comm, mul_div_assoc]
      calc (xlog (pr.prob y) (pr.prob y / (pr.prob y + pg.prob y)) +
              xlog (pg.prob y) (pg.prob y / (pr.prob y + pg.prob y))) +
            (pr.prob y * ExpLogField.logK (1 + 1) + pg.prob y * ExpLogField.logK (1 + 1))
          = (xlog (pr.prob y) (pr.prob y / (pr.prob y + pg.prob y)) +
              pr.prob y * ExpLogField.logK (1 + 1)) +
            (xlog (pg.prob y) (pg.prob y / (pr.prob y + pg.prob y)) +
              pg.prob y * ExpLogField.logK (1 + 1)) := by
              rw [OrderedField.add_assoc, ← OrderedField.add_assoc (xlog (pg.prob y) _),
                  OrderedField.add_comm (xlog (pg.prob y) _) (pr.prob y * ExpLogField.logK (1 + 1)),
                  OrderedField.add_assoc (pr.prob y * ExpLogField.logK (1 + 1)),
                  ← OrderedField.add_assoc]
        _ = xlog (pr.prob y) ((1 + 1) * pr.prob y / (pr.prob y + pg.prob y)) +
            xlog (pg.prob y) ((1 + 1) * pg.prob y / (pr.prob y + pg.prob y)) := by
              rw [ht1, ht2]
  have hnonneg : ∀ y, 0 ≤
      xlog (pr.prob y) ((1 + 1) * pr.prob y / (pr.prob y + pg.prob y)) +
      xlog (pg.prob y) ((1 + 1) * pg.prob y / (pr.prob y + pg.prob y)) :=
    fun y => (pointwise_jsd_nonneg_and_eq_iff (pr.nonneg y) (pg.nonneg y)).1
  have hsum_ge : 0 ≤ vanillaGANObjective pr pg (optimalDiscriminator pr pg) +
      ExpLogField.logK ((1 + 1 : K) * (1 + 1)) := by
    rw [hshift]
    exact finSum_nonneg hnonneg
  constructor
  · have h1 := add_le_add_right hsum_ge (-ExpLogField.logK ((1 + 1 : K) * (1 + 1)))
    rw [OrderedField.zero_add, OrderedField.add_assoc,
        OrderedField.add_neg_cancel, add_zero] at h1
    exact h1
  · constructor
    · intro heq
      have h0 : finSum (fun y =>
          xlog (pr.prob y) ((1 + 1) * pr.prob y / (pr.prob y + pg.prob y)) +
          xlog (pg.prob y) ((1 + 1) * pg.prob y / (pr.prob y + pg.prob y))) = 0 := by
        rw [← hshift, heq, neg_add_cancel]
      have hall := (finSum_eq_zero_iff_of_nonneg hnonneg).mp h0
      apply FinDist.ext
      intro y
      exact ((pointwise_jsd_nonneg_and_eq_iff (pr.nonneg y) (pg.nonneg y)).2.mp (hall y)).symm
    · intro hpg
      subst hpg
      have h0 : finSum (fun y =>
          xlog (pg.prob y) ((1 + 1) * pg.prob y / (pg.prob y + pg.prob y)) +
          xlog (pg.prob y) ((1 + 1) * pg.prob y / (pg.prob y + pg.prob y))) = 0 := by
        apply (finSum_eq_zero_iff_of_nonneg hnonneg).mpr
        intro y
        exact (pointwise_jsd_nonneg_and_eq_iff (pg.nonneg y) (pg.nonneg y)).2.mpr rfl
      rw [← hshift] at h0
      have h1 : (vanillaGANObjective pg pg (optimalDiscriminator pg pg) +
            ExpLogField.logK ((1 + 1 : K) * (1 + 1))) +
            (-ExpLogField.logK ((1 + 1 : K) * (1 + 1))) =
          0 + (-ExpLogField.logK ((1 + 1 : K) * (1 + 1))) :=
        congrArg (· + (-ExpLogField.logK ((1 + 1 : K) * (1 + 1)))) h0
      rw [OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero,
          OrderedField.zero_add] at h1
      exact h1

/-- **Lemma 5.1 (Discrete AmbientGAN Consistency)**:
    Let `M : FinDist K n → FinDist K m` be the measurement distribution map `p_x ↦ p_y`.
    Suppose `p_x^r` is the unique distribution inducing `p_y^r = M p_x^r`.
    Then under the optimal discriminator `D*`, a generator distribution `p_x^g` achieves
    the global minimum `-log 4` of the AmbientGAN objective if and only if `p_x^g = p_x^r`. -/
theorem ambientGAN_lemma_5_1 {n m : Nat}
    (M : FinDist K n → FinDist K m) (pr_x : FinDist K n)
    (hunique : ∀ px : FinDist K n, M px = M pr_x → px = pr_x)
    (pg_x : FinDist K n) :
    vanillaGANObjective (M pr_x) (M pg_x) (optimalDiscriminator (M pr_x) (M pg_x)) =
      -ExpLogField.logK ((1 + 1 : K) * (1 + 1)) ↔ pg_x = pr_x := by
  rw [(goodfellow_theorem_1 (M pr_x) (M pg_x)).2]
  constructor
  · intro hy; exact hunique pg_x hy
  · intro hx; rw [hx]

/-- **Lemma 5.1 (Abstract AmbientGAN Consistency)**:
    General version over arbitrary distribution spaces `DistX`, `DistY` (covering both
    continuous and discrete measurement models such as Theorems 5.2, 5.3, and 5.4).
    Given any GAN optimality criterion `IsOptimalG : DistY → DistY → Prop` satisfying
    Goodfellow's characterization `IsOptimalG pr_y pg_y ↔ pg_y = pr_y`, if `pr_x` is the
    unique distribution inducing `M pr_x`, then `IsOptimalG (M pr_x) (M pg_x) ↔ pg_x = pr_x`. -/
theorem ambientGAN_lemma_5_1_abstract {DistX : Type u1} {DistY : Type u2}
    (M : DistX → DistY)
    (IsOptimalG : DistY → DistY → Prop)
    (hGoodfellow : ∀ pr_y pg_y, IsOptimalG pr_y pg_y ↔ pg_y = pr_y)
    (pr_x : DistX)
    (hunique : ∀ px : DistX, M px = M pr_x → px = pr_x)
    (pg_x : DistX) :
    IsOptimalG (M pr_x) (M pg_x) ↔ pg_x = pr_x := by
  rw [hGoodfellow (M pr_x) (M pg_x)]
  constructor
  · intro hy; exact hunique pg_x hy
  · intro hx; rw [hx]

/-- Empirical vanilla GAN objective (Appendix A, Lemma 10.1):
    `(1/s) ∑_{i=1}^s log(D(y_i)) + ∑_{j ∈ [t]} p_y^g(j) log(1 - D(j))`. -/
noncomputable def empiricalGANObjective {t s : Nat} (samples : Fin s → Fin t)
    (pg_y : FinDist K t) (D : Fin t → K) : K :=
  finSum (fun k : Fin s => ExpLogField.logK (D (samples k))) / natCast s +
    finSum (fun j : Fin t => xlog (pg_y.prob j) (1 - D j))

/-- Equivalence of the empirical GAN objective with the population objective evaluated
    at the empirical distribution `p̂^r_y`. -/
theorem empiricalGANObjective_eq_vanilla {t s : Nat} (hs : 0 < s)
    (samples : Fin s → Fin t) (pg_y : FinDist K t) (D : Fin t → K) :
    empiricalGANObjective samples pg_y D =
      vanillaGANObjective (empiricalDist hs samples) pg_y D := by
  unfold empiricalGANObjective vanillaGANObjective
  rw [finSum_add]
  congr 1
  rw [empirical_expectation_eq hs samples (fun j => ExpLogField.logK (D j))]
  apply finSum_congr
  intro j
  by_cases h0 : (empiricalDist (K := K) hs samples).prob j = 0
  · rw [h0, zero_mul, xlog_zero]
  · have hp : 0 < (empiricalDist (K := K) hs samples).prob j :=
      lt_of_le_of_ne ((empiricalDist hs samples).nonneg j) (Ne.symm h0)
    rw [xlog_pos hp]

/-- **Lemma 10.1 (Empirical AmbientGAN Optimality, Appendix A.10.4)**:
    Given `s > 0` measurement samples `y_1, ..., y_s ∈ [t]` with empirical distribution
    `p̂^r_y`,
    1. `D*(j) = p̂^r_y(j) / (p̂^r_y(j) + p_y^g(j))` maximizes the empirical GAN objective
       over all `D : Fin t → (0, 1)`;
    2. Fixing `D = D*`, any optimal generator achieves `-log 4` if and only if `p_y^g = p̂^r_y`. -/
theorem empirical_gan_lemma_10_1 {t s : Nat} (hs : 0 < s)
    (samples : Fin s → Fin t) (pg_y : FinDist K t) :
    (∀ D : Fin t → K, (∀ j, 0 < D j ∧ D j < 1) →
      empiricalGANObjective samples pg_y D ≤
        vanillaGANObjective (empiricalDist hs samples) pg_y
          (optimalDiscriminator (empiricalDist hs samples) pg_y)) ∧
    (vanillaGANObjective (empiricalDist hs samples) pg_y
        (optimalDiscriminator (empiricalDist hs samples) pg_y) =
      -ExpLogField.logK ((1 + 1 : K) * (1 + 1)) ↔ pg_y = empiricalDist hs samples) := by
  constructor
  · intro D hD
    rw [empiricalGANObjective_eq_vanilla hs samples pg_y D]
    exact discriminator_optimal (empiricalDist hs samples) pg_y D hD
  · exact (goodfellow_theorem_1 (empiricalDist hs samples) pg_y).2

end GANEquilibrium

end AmbientGAN
