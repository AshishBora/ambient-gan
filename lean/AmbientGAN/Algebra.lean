/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Zero-dependency algebraic and order-theoretic foundation for AmbientGAN.
-/

namespace AmbientGAN

/-- An ordered field with standard arithmetic and linear order axioms. -/
class OrderedField (K : Type u) extends
    Zero K, One K, Add K, Neg K, Sub K, Mul K, Inv K, Div K, LE K, LT K where
  add_assoc : ∀ a b c : K, (a + b) + c = a + (b + c)
  add_comm : ∀ a b : K, a + b = b + a
  zero_add : ∀ a : K, 0 + a = a
  add_neg_cancel : ∀ a : K, a + (-a) = 0
  sub_eq_add_neg : ∀ a b : K, a - b = a + (-b)
  mul_assoc : ∀ a b c : K, (a * b) * c = a * (b * c)
  mul_comm : ∀ a b : K, a * b = b * a
  one_mul : ∀ a : K, 1 * a = a
  left_distrib : ∀ a b c : K, a * (b + c) = a * b + a * c
  mul_inv_cancel : ∀ a : K, a ≠ 0 → a * a⁻¹ = 1
  div_eq_mul_inv : ∀ a b : K, a / b = a * b⁻¹
  zero_ne_one : (0 : K) ≠ 1
  le_refl : ∀ a : K, a ≤ a
  le_trans : ∀ a b c : K, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ a b : K, a ≤ b → b ≤ a → a = b
  le_total : ∀ a b : K, a ≤ b ∨ b ≤ a
  add_le_add_left : ∀ a b c : K, a ≤ b → c + a ≤ c + b
  mul_nonneg : ∀ a b : K, 0 ≤ a → 0 ≤ b → 0 ≤ a * b
  lt_iff_le_and_ne : ∀ a b : K, a < b ↔ a ≤ b ∧ a ≠ b

/-- An ordered field equipped with `log` and `exp` satisfying the standard
    functional and convexity inequalities (Gibbs inequality `log x ≤ x - 1`). -/
class ExpLogField (K : Type u) extends OrderedField K where
  logK : K → K
  expK : K → K
  logK_mul : ∀ a b : K, 0 < a → 0 < b → logK (a * b) = logK a + logK b
  logK_le_sub_one : ∀ x : K, 0 < x → logK x ≤ x - 1
  logK_eq_sub_one_iff : ∀ x : K, 0 < x → (logK x = x - 1 ↔ x = 1)
  expK_pos : ∀ x : K, 0 < expK x
  expK_logK : ∀ x : K, 0 < x → expK (logK x) = x
  logK_expK : ∀ x : K, logK (expK x) = x
  expK_mono : ∀ x y : K, x ≤ y → expK x ≤ expK y

section OrderedFieldLemmas

variable {K : Type u} [OrderedField K]

theorem add_zero (a : K) : a + 0 = a := by
  rw [OrderedField.add_comm, OrderedField.zero_add]

theorem neg_add_cancel (a : K) : -a + a = 0 := by
  rw [OrderedField.add_comm, OrderedField.add_neg_cancel]

theorem mul_one (a : K) : a * 1 = a := by
  rw [OrderedField.mul_comm, OrderedField.one_mul]

theorem right_distrib (a b c : K) : (a + b) * c = a * c + b * c := by
  rw [OrderedField.mul_comm, OrderedField.left_distrib,
      OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem inv_mul_cancel {a : K} (ha : a ≠ 0) : a⁻¹ * a = 1 := by
  rw [OrderedField.mul_comm, OrderedField.mul_inv_cancel a ha]

theorem add_left_cancel {a b c : K} (h : c + a = c + b) : a = b := by
  have h1 : (-c) + (c + a) = (-c) + (c + b) := congrArg ((-c) + ·) h
  rw [← OrderedField.add_assoc, ← OrderedField.add_assoc, neg_add_cancel,
      OrderedField.zero_add, OrderedField.zero_add] at h1
  exact h1

theorem add_right_cancel {a b c : K} (h : a + c = b + c) : a = b := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c] at h
  exact add_left_cancel h

theorem neg_eq_of_add_eq_zero {a b : K} (h : a + b = 0) : -a = b := by
  apply add_left_cancel (c := a)
  rw [OrderedField.add_neg_cancel, h]

theorem neg_zero : -(0 : K) = 0 :=
  neg_eq_of_add_eq_zero (add_zero 0)

theorem neg_neg (a : K) : -(-a) = a :=
  neg_eq_of_add_eq_zero (neg_add_cancel a)

theorem neg_add (a b : K) : -(a + b) = -a + -b := by
  apply neg_eq_of_add_eq_zero
  calc (a + b) + (-a + -b)
      = a + (b + (-a + -b)) := OrderedField.add_assoc _ _ _
    _ = a + ((-a + -b) + b) := by rw [OrderedField.add_comm b]
    _ = a + (-a + (-b + b)) := by rw [OrderedField.add_assoc]
    _ = a + (-a + 0) := by rw [neg_add_cancel]
    _ = a + -a := by rw [add_zero]
    _ = 0 := OrderedField.add_neg_cancel a

theorem sub_self (a : K) : a - a = 0 := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_neg_cancel]

theorem sub_zero (a : K) : a - 0 = a := by
  rw [OrderedField.sub_eq_add_neg, neg_zero, add_zero]

theorem zero_sub (a : K) : 0 - a = -a := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.zero_add]

theorem add_sub_cancel (a b : K) : (a + b) - b = a := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
      OrderedField.add_neg_cancel, add_zero]

theorem sub_add_cancel (a b : K) : (a - b) + b = a := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc,
      neg_add_cancel, add_zero]

theorem neg_sub (a b : K) : -(a - b) = b - a := by
  rw [OrderedField.sub_eq_add_neg, neg_add, neg_neg,
      OrderedField.add_comm, ← OrderedField.sub_eq_add_neg]

theorem mul_zero (a : K) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by
    rw [← OrderedField.left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : K) : 0 * a = 0 := by
  rw [OrderedField.mul_comm, mul_zero]

theorem mul_neg (a b : K) : a * (-b) = -(a * b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [← OrderedField.left_distrib, OrderedField.add_neg_cancel, mul_zero]

theorem neg_mul (a b : K) : (-a) * b = -(a * b) := by
  rw [OrderedField.mul_comm, mul_neg, OrderedField.mul_comm]

theorem neg_mul_neg (a b : K) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem mul_sub (a b c : K) : a * (b - c) = a * b - a * c := by
  rw [OrderedField.sub_eq_add_neg, OrderedField.left_distrib, mul_neg,
      ← OrderedField.sub_eq_add_neg]

theorem sub_mul (a b c : K) : (a - b) * c = a * c - b * c := by
  rw [OrderedField.mul_comm, mul_sub, OrderedField.mul_comm c a, OrderedField.mul_comm c b]

theorem mul_eq_zero {a b : K} (h : a * b = 0) : a = 0 ∨ b = 0 := by
  by_cases ha : a = 0
  · exact Or.inl ha
  · right
    calc b = 1 * b := (OrderedField.one_mul b).symm
      _ = (a⁻¹ * a) * b := by rw [inv_mul_cancel ha]
      _ = a⁻¹ * (a * b) := OrderedField.mul_assoc _ _ _
      _ = a⁻¹ * 0 := by rw [h]
      _ = 0 := mul_zero _

theorem mul_ne_zero {a b : K} (ha : a ≠ 0) (hb : b ≠ 0) : a * b ≠ 0 := by
  intro h
  cases mul_eq_zero h with
  | inl h1 => exact ha h1
  | inr h2 => exact hb h2

theorem inv_ne_zero {a : K} (ha : a ≠ 0) : a⁻¹ ≠ 0 := by
  intro h
  have h1 := OrderedField.mul_inv_cancel a ha
  rw [h, mul_zero] at h1
  exact OrderedField.zero_ne_one h1

theorem div_self {a : K} (ha : a ≠ 0) : a / a = 1 := by
  rw [OrderedField.div_eq_mul_inv, OrderedField.mul_inv_cancel a ha]

theorem zero_div (a : K) : (0 : K) / a = 0 := by
  rw [OrderedField.div_eq_mul_inv, zero_mul]

theorem div_one (a : K) : a / 1 = a := by
  have h1 : (1 : K)⁻¹ = 1 := by
    have h := OrderedField.one_mul (1 : K)⁻¹
    rw [OrderedField.mul_inv_cancel 1 (Ne.symm OrderedField.zero_ne_one)] at h
    exact h.symm
  rw [OrderedField.div_eq_mul_inv, h1, mul_one]

theorem mul_div_cancel_right (a : K) {b : K} (hb : b ≠ 0) : (a * b) / b = a := by
  rw [OrderedField.div_eq_mul_inv, OrderedField.mul_assoc,
      OrderedField.mul_inv_cancel b hb, mul_one]

theorem div_mul_cancel (a : K) {b : K} (hb : b ≠ 0) : (a / b) * b = a := by
  rw [OrderedField.div_eq_mul_inv, OrderedField.mul_assoc, inv_mul_cancel hb, mul_one]

theorem mul_div_assoc (a b c : K) : (a * b) / c = a * (b / c) := by
  rw [OrderedField.div_eq_mul_inv, OrderedField.div_eq_mul_inv, OrderedField.mul_assoc]

theorem add_div (a b c : K) : (a + b) / c = a / c + b / c := by
  rw [OrderedField.div_eq_mul_inv, right_distrib,
      ← OrderedField.div_eq_mul_inv, ← OrderedField.div_eq_mul_inv]

theorem sub_div (a b c : K) : (a - b) / c = a / c - b / c := by
  rw [OrderedField.div_eq_mul_inv, sub_mul,
      ← OrderedField.div_eq_mul_inv, ← OrderedField.div_eq_mul_inv]

theorem neg_div (a b : K) : (-a) / b = -(a / b) := by
  rw [OrderedField.div_eq_mul_inv, neg_mul, ← OrderedField.div_eq_mul_inv]

theorem div_mul_div (a b c d : K) {hb : b ≠ 0} {hd : d ≠ 0} :
    (a / b) * (c / d) = (a * c) / (b * d) := by
  have hbd : b * d ≠ 0 := mul_ne_zero hb hd
  have hinv : b⁻¹ * d⁻¹ = (b * d)⁻¹ := by
    have h : (b * d) * (b⁻¹ * d⁻¹) = 1 := by
      calc (b * d) * (b⁻¹ * d⁻¹)
          = (b * b⁻¹) * (d * d⁻¹) := by
              rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc d,
                  OrderedField.mul_comm d b⁻¹, OrderedField.mul_assoc b⁻¹,
                  ← OrderedField.mul_assoc b]
        _ = 1 * 1 := by rw [OrderedField.mul_inv_cancel b hb, OrderedField.mul_inv_cancel d hd]
        _ = 1 := mul_one 1
    calc b⁻¹ * d⁻¹ = 1 * (b⁻¹ * d⁻¹) := (OrderedField.one_mul _).symm
      _ = ((b * d)⁻¹ * (b * d)) * (b⁻¹ * d⁻¹) := by rw [inv_mul_cancel hbd]
      _ = (b * d)⁻¹ * ((b * d) * (b⁻¹ * d⁻¹)) := OrderedField.mul_assoc _ _ _
      _ = (b * d)⁻¹ * 1 := by rw [h]
      _ = (b * d)⁻¹ := mul_one _
  rw [OrderedField.div_eq_mul_inv, OrderedField.div_eq_mul_inv, OrderedField.div_eq_mul_inv]
  calc (a * b⁻¹) * (c * d⁻¹)
      = (a * c) * (b⁻¹ * d⁻¹) := by
          rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc b⁻¹,
              OrderedField.mul_comm b⁻¹ c, OrderedField.mul_assoc c,
              ← OrderedField.mul_assoc a]
    _ = (a * c) * (b * d)⁻¹ := by rw [hinv]

-- Order lemmas

theorem le_of_lt {a b : K} (h : a < b) : a ≤ b :=
  ((OrderedField.lt_iff_le_and_ne a b).mp h).1

theorem ne_of_lt {a b : K} (h : a < b) : a ≠ b :=
  ((OrderedField.lt_iff_le_and_ne a b).mp h).2

theorem lt_of_le_of_ne {a b : K} (h1 : a ≤ b) (h2 : a ≠ b) : a < b :=
  (OrderedField.lt_iff_le_and_ne a b).mpr ⟨h1, h2⟩

theorem lt_irrefl (a : K) : ¬ (a < a) := fun h => ne_of_lt h rfl

theorem lt_of_lt_of_le {a b c : K} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  apply lt_of_le_of_ne (OrderedField.le_trans a b c (le_of_lt h1) h2)
  intro heq
  rw [heq] at h1
  exact ne_of_lt h1 (OrderedField.le_antisymm c b (le_of_lt h1) h2)

theorem lt_of_le_of_lt {a b c : K} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  apply lt_of_le_of_ne (OrderedField.le_trans a b c h1 (le_of_lt h2))
  intro heq
  rw [heq] at h1
  exact ne_of_lt h2 (OrderedField.le_antisymm b c (le_of_lt h2) h1)

theorem lt_trans {a b c : K} (h1 : a < b) (h2 : b < c) : a < c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

theorem not_lt_of_le {a b : K} (h : a ≤ b) : ¬ (b < a) := fun hlt =>
  lt_irrefl a (lt_of_le_of_lt h hlt)

theorem not_le_of_lt {a b : K} (h : a < b) : ¬ (b ≤ a) := fun hle =>
  lt_irrefl a (lt_of_lt_of_le h hle)

theorem le_of_not_lt {a b : K} (h : ¬ (b < a)) : a ≤ b := by
  cases OrderedField.le_total a b with
  | inl h1 => exact h1
  | inr h2 =>
    by_cases heq : b = a
    · rw [heq]; exact OrderedField.le_refl a
    · exact False.elim (h (lt_of_le_of_ne h2 heq))

theorem lt_of_not_le {a b : K} (h : ¬ (b ≤ a)) : a < b := by
  cases OrderedField.le_total a b with
  | inl h1 =>
    apply lt_of_le_of_ne h1
    intro heq
    rw [heq] at h
    exact h (OrderedField.le_refl b)
  | inr h2 => exact False.elim (h h2)

theorem add_le_add_right {a b : K} (h : a ≤ b) (c : K) : a + c ≤ b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact OrderedField.add_le_add_left a b c h

theorem add_le_add {a b c d : K} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OrderedField.le_trans _ _ _ (add_le_add_right h1 c) (OrderedField.add_le_add_left c d b h2)

theorem add_lt_add_left {a b : K} (h : a < b) (c : K) : c + a < c + b := by
  apply lt_of_le_of_ne (OrderedField.add_le_add_left a b c (le_of_lt h))
  intro heq
  exact ne_of_lt h (add_left_cancel heq)

theorem add_lt_add_right {a b : K} (h : a < b) (c : K) : a + c < b + c := by
  rw [OrderedField.add_comm a c, OrderedField.add_comm b c]
  exact add_lt_add_left h c

theorem add_lt_add {a b c d : K} (h1 : a < b) (h2 : c < d) : a + c < b + d :=
  lt_trans (add_lt_add_right h1 c) (add_lt_add_left h2 b)

theorem add_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a + b := by
  have := add_lt_add ha hb
  rw [add_zero] at this
  exact this

theorem add_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have := add_le_add ha hb
  rw [add_zero] at this
  exact this

theorem add_pos_of_pos_of_nonneg {a b : K} (ha : 0 < a) (hb : 0 ≤ b) : 0 < a + b := by
  have h1 := add_lt_add_right ha b
  rw [OrderedField.zero_add] at h1
  exact lt_of_le_of_lt hb h1

theorem add_pos_of_nonneg_of_pos {a b : K} (ha : 0 ≤ a) (hb : 0 < b) : 0 < a + b := by
  rw [OrderedField.add_comm]
  exact add_pos_of_pos_of_nonneg hb ha

theorem sub_nonneg {a b : K} : 0 ≤ a - b ↔ b ≤ a := by
  constructor
  · intro h
    have h1 := add_le_add_right h b
    rw [OrderedField.zero_add, sub_add_cancel] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right h (-b)
    rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at h1
    exact h1

theorem sub_pos {a b : K} : 0 < a - b ↔ b < a := by
  constructor
  · intro h
    have h1 := add_lt_add_right h b
    rw [OrderedField.zero_add, sub_add_cancel] at h1
    exact h1
  · intro h
    have h1 := add_lt_add_right h (-b)
    rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at h1
    exact h1

theorem neg_nonneg {a : K} : 0 ≤ -a ↔ a ≤ 0 := by
  have h := @sub_nonneg K _ 0 a
  rw [zero_sub] at h
  exact h

theorem neg_pos {a : K} : 0 < -a ↔ a < 0 := by
  have h := @sub_pos K _ 0 a
  rw [zero_sub] at h
  exact h

theorem neg_le_neg {a b : K} (h : a ≤ b) : -b ≤ -a := by
  have h1 : 0 ≤ b - a := sub_nonneg.mpr h
  have h2 : (-a) - (-b) = b - a := by
    rw [OrderedField.sub_eq_add_neg, neg_neg, OrderedField.add_comm,
        ← OrderedField.sub_eq_add_neg]
  rw [← h2] at h1
  exact sub_nonneg.mp h1

theorem sq_nonneg (a : K) : 0 ≤ a * a := by
  cases OrderedField.le_total 0 a with
  | inl h => exact OrderedField.mul_nonneg a a h h
  | inr h =>
    have hn : 0 ≤ -a := neg_nonneg.mpr h
    have hsq := OrderedField.mul_nonneg (-a) (-a) hn hn
    rw [neg_mul_neg] at hsq
    exact hsq

theorem zero_lt_one : (0 : K) < 1 := by
  have h1 : (0 : K) ≤ 1 := by
    have h := sq_nonneg (1 : K)
    rw [mul_one] at h
    exact h
  exact lt_of_le_of_ne h1 OrderedField.zero_ne_one

theorem zero_le_one : (0 : K) ≤ 1 := le_of_lt zero_lt_one

theorem mul_le_mul_of_nonneg_left {a b c : K} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  have h1 : 0 ≤ b - a := sub_nonneg.mpr h
  have h2 : 0 ≤ c * (b - a) := OrderedField.mul_nonneg c (b - a) hc h1
  rw [mul_sub] at h2
  exact sub_nonneg.mp h2

theorem mul_le_mul_of_nonneg_right {a b c : K} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem mul_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  apply lt_of_le_of_ne (OrderedField.mul_nonneg a b (le_of_lt ha) (le_of_lt hb))
  exact Ne.symm (mul_ne_zero (Ne.symm (ne_of_lt ha)) (Ne.symm (ne_of_lt hb)))

theorem mul_lt_mul_of_pos_left {a b c : K} (h : a < b) (hc : 0 < c) : c * a < c * b := by
  have h1 : 0 < b - a := sub_pos.mpr h
  have h2 : 0 < c * (b - a) := mul_pos hc h1
  rw [mul_sub] at h2
  exact sub_pos.mp h2

theorem mul_lt_mul_of_pos_right {a b c : K} (h : a < b) (hc : 0 < c) : a * c < b * c := by
  rw [OrderedField.mul_comm a c, OrderedField.mul_comm b c]
  exact mul_lt_mul_of_pos_left h hc

theorem mul_le_mul {a b c d : K} (h1 : a ≤ b) (h2 : c ≤ d) (hc : 0 ≤ c) (hb : 0 ≤ b) :
    a * c ≤ b * d :=
  OrderedField.le_trans _ _ _ (mul_le_mul_of_nonneg_right h1 hc) (mul_le_mul_of_nonneg_left h2 hb)

theorem inv_pos {a : K} (ha : 0 < a) : 0 < a⁻¹ := by
  apply lt_of_not_le
  intro hle
  have hneg : 0 ≤ -a⁻¹ := neg_nonneg.mpr hle
  have hprod : 0 ≤ a * (-a⁻¹) := OrderedField.mul_nonneg a (-a⁻¹) (le_of_lt ha) hneg
  rw [mul_neg, OrderedField.mul_inv_cancel a (Ne.symm (ne_of_lt ha))] at hprod
  exact not_lt_of_le (neg_nonneg.mp hprod) zero_lt_one

theorem div_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  rw [OrderedField.div_eq_mul_inv]
  exact mul_pos ha (inv_pos hb)

theorem div_nonneg {a b : K} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [OrderedField.div_eq_mul_inv]
  exact OrderedField.mul_nonneg a b⁻¹ ha (le_of_lt (inv_pos hb))

theorem div_le_iff {a b c : K} (hb : 0 < b) : a / b ≤ c ↔ a ≤ c * b := by
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt hb)
    rw [div_mul_cancel a (Ne.symm (ne_of_lt hb))] at h1
    exact h1
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt (inv_pos hb))
    rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel b (Ne.symm (ne_of_lt hb)),
        mul_one, ← OrderedField.div_eq_mul_inv] at h1
    exact h1

theorem le_div_iff {a b c : K} (hc : 0 < c) : a ≤ b / c ↔ a * c ≤ b := by
  constructor
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt hc)
    rw [div_mul_cancel b (Ne.symm (ne_of_lt hc))] at h1
    exact h1
  · intro h
    have h1 := mul_le_mul_of_nonneg_right h (le_of_lt (inv_pos hc))
    rw [OrderedField.mul_assoc, OrderedField.mul_inv_cancel c (Ne.symm (ne_of_lt hc)),
        mul_one, ← OrderedField.div_eq_mul_inv] at h1
    exact h1

theorem div_le_div_of_nonneg_right {a b c : K} (h : a ≤ b) (hc : 0 < c) : a / c ≤ b / c := by
  rw [OrderedField.div_eq_mul_inv, OrderedField.div_eq_mul_inv]
  exact mul_le_mul_of_nonneg_right h (le_of_lt (inv_pos hc))

theorem two_pos : (0 : K) < 1 + 1 := add_pos zero_lt_one zero_lt_one

-- Natural number embedding into K
def natCast : Nat → K
  | 0 => 0
  | n + 1 => natCast n + 1

theorem natCast_zero : (natCast 0 : K) = 0 := rfl
theorem natCast_succ (n : Nat) : (natCast (n + 1) : K) = natCast n + 1 := rfl
theorem natCast_one : (natCast 1 : K) = 1 := OrderedField.zero_add 1

theorem natCast_nonneg : ∀ n : Nat, (0 : K) ≤ natCast n
  | 0 => OrderedField.le_refl 0
  | n + 1 => add_nonneg (natCast_nonneg n) zero_le_one

theorem natCast_pos {n : Nat} (hn : 0 < n) : (0 : K) < natCast n := by
  cases n with
  | zero => exact absurd hn (Nat.lt_irrefl 0)
  | succ m => exact add_pos_of_nonneg_of_pos (natCast_nonneg m) zero_lt_one

theorem natCast_add (m : Nat) : ∀ n : Nat, (natCast (m + n) : K) = natCast m + natCast n
  | 0 => by rw [Nat.add_zero, natCast_zero, add_zero]
  | n + 1 => by
    rw [Nat.add_succ, natCast_succ, natCast_add m n, natCast_succ, OrderedField.add_assoc]

theorem natCast_mul (m : Nat) : ∀ n : Nat, (natCast (m * n) : K) = natCast m * natCast n
  | 0 => by rw [Nat.mul_zero, natCast_zero, mul_zero]
  | n + 1 => by
    rw [Nat.mul_succ, natCast_add, natCast_mul m n, natCast_succ,
        OrderedField.left_distrib, mul_one]

-- Absolute value
noncomputable def absVal (x : K) : K :=
  if Classical.propDecidable (0 ≤ x) |>.decide then x else -x

theorem absVal_of_nonneg {x : K} (h : 0 ≤ x) : absVal x = x := by
  unfold absVal
  simp [h]

theorem absVal_of_nonpos {x : K} (h : x ≤ 0) : absVal x = -x := by
  unfold absVal
  by_cases h0 : 0 ≤ x
  · have hx : x = 0 := OrderedField.le_antisymm x 0 h h0
    simp [hx, neg_zero]
  · simp [h0]

theorem absVal_zero : absVal (0 : K) = 0 := absVal_of_nonneg (OrderedField.le_refl 0)

theorem absVal_nonneg (x : K) : 0 ≤ absVal x := by
  cases OrderedField.le_total 0 x with
  | inl h => rw [absVal_of_nonneg h]; exact h
  | inr h => rw [absVal_of_nonpos h]; exact neg_nonneg.mpr h

theorem le_absVal (x : K) : x ≤ absVal x := by
  cases OrderedField.le_total 0 x with
  | inl h => rw [absVal_of_nonneg h]; exact OrderedField.le_refl x
  | inr h =>
    rw [absVal_of_nonpos h]
    exact OrderedField.le_trans x 0 (-x) h (neg_nonneg.mpr h)

theorem neg_le_absVal (x : K) : -x ≤ absVal x := by
  cases OrderedField.le_total 0 x with
  | inl h =>
    rw [absVal_of_nonneg h]
    have h1 : -x ≤ 0 := by
      have := neg_le_neg h
      rw [neg_zero] at this
      exact this
    exact OrderedField.le_trans (-x) 0 x h1 h
  | inr h => rw [absVal_of_nonpos h]; exact OrderedField.le_refl (-x)

theorem absVal_neg (x : K) : absVal (-x) = absVal x := by
  cases OrderedField.le_total 0 x with
  | inl h =>
    have h1 : -x ≤ 0 := by
      have := neg_le_neg h; rw [neg_zero] at this; exact this
    rw [absVal_of_nonpos h1, neg_neg, absVal_of_nonneg h]
  | inr h =>
    rw [absVal_of_nonneg (neg_nonneg.mpr h), absVal_of_nonpos h]

theorem absVal_sub_comm (a b : K) : absVal (a - b) = absVal (b - a) := by
  rw [← neg_sub a b, absVal_neg]

theorem absVal_le {x a : K} : absVal x ≤ a ↔ -a ≤ x ∧ x ≤ a := by
  constructor
  · intro h
    constructor
    · have h1 := neg_le_neg (OrderedField.le_trans (-x) (absVal x) a (neg_le_absVal x) h)
      rw [neg_neg] at h1
      exact h1
    · exact OrderedField.le_trans x (absVal x) a (le_absVal x) h
  · rintro ⟨h1, h2⟩
    cases OrderedField.le_total 0 x with
    | inl h => rw [absVal_of_nonneg h]; exact h2
    | inr h =>
      rw [absVal_of_nonpos h]
      have h3 := neg_le_neg h1
      rw [neg_neg] at h3
      exact h3

theorem absVal_add_le (a b : K) : absVal (a + b) ≤ absVal a + absVal b := by
  apply absVal_le.mpr
  constructor
  · rw [neg_add]
    have ha := neg_le_neg (neg_le_absVal a); rw [neg_neg] at ha
    have hb := neg_le_neg (neg_le_absVal b); rw [neg_neg] at hb
    exact add_le_add ha hb
  · exact add_le_add (le_absVal a) (le_absVal b)

theorem absVal_mul (a b : K) : absVal (a * b) = absVal a * absVal b := by
  cases OrderedField.le_total 0 a with
  | inl ha =>
    cases OrderedField.le_total 0 b with
    | inl hb =>
      rw [absVal_of_nonneg ha, absVal_of_nonneg hb,
          absVal_of_nonneg (OrderedField.mul_nonneg a b ha hb)]
    | inr hb =>
      have hnb : 0 ≤ -b := neg_nonneg.mpr hb
      have hab : a * b ≤ 0 := by
        have h := OrderedField.mul_nonneg a (-b) ha hnb
        rw [mul_neg] at h
        exact neg_nonneg.mp h
      rw [absVal_of_nonneg ha, absVal_of_nonpos hb, absVal_of_nonpos hab, mul_neg]
  | inr ha =>
    cases OrderedField.le_total 0 b with
    | inl hb =>
      have hna : 0 ≤ -a := neg_nonneg.mpr ha
      have hab : a * b ≤ 0 := by
        have h := OrderedField.mul_nonneg (-a) b hna hb
        rw [neg_mul] at h
        exact neg_nonneg.mp h
      rw [absVal_of_nonpos ha, absVal_of_nonneg hb, absVal_of_nonpos hab, neg_mul]
    | inr hb =>
      have hna : 0 ≤ -a := neg_nonneg.mpr ha
      have hnb : 0 ≤ -b := neg_nonneg.mpr hb
      have hab : 0 ≤ a * b := by
        have h := OrderedField.mul_nonneg (-a) (-b) hna hnb
        rw [neg_mul_neg] at h
        exact h
      rw [absVal_of_nonpos ha, absVal_of_nonpos hb, absVal_of_nonneg hab, neg_mul_neg]

theorem absVal_eq_zero {x : K} : absVal x = 0 ↔ x = 0 := by
  constructor
  · intro h
    have h1 := le_absVal x
    have h2 := neg_le_absVal x
    rw [h] at h1 h2
    exact OrderedField.le_antisymm x 0 h1 (by
      have := neg_le_neg h2; rw [neg_neg, neg_zero] at this; exact this)
  · intro h; rw [h, absVal_zero]

theorem absVal_sq (x : K) : absVal x * absVal x = x * x := by
  rw [← absVal_mul, absVal_of_nonneg (sq_nonneg x)]

-- Natural powers in K
def powK (x : K) : Nat → K
  | 0 => 1
  | n + 1 => powK x n * x

theorem powK_zero (x : K) : powK x 0 = 1 := rfl
theorem powK_succ (x : K) (n : Nat) : powK x (n + 1) = powK x n * x := rfl
theorem powK_one (x : K) : powK x 1 = x := OrderedField.one_mul x

theorem powK_nonneg {x : K} (hx : 0 ≤ x) : ∀ n, 0 ≤ powK x n
  | 0 => zero_le_one
  | n + 1 => OrderedField.mul_nonneg _ _ (powK_nonneg hx n) hx

theorem powK_pos {x : K} (hx : 0 < x) : ∀ n, 0 < powK x n
  | 0 => zero_lt_one
  | n + 1 => mul_pos (powK_pos hx n) hx

theorem powK_add (x : K) (m : Nat) : ∀ n, powK x (m + n) = powK x m * powK x n
  | 0 => by rw [Nat.add_zero, powK_zero, mul_one]
  | n + 1 => by rw [Nat.add_succ, powK_succ, powK_add x m n, powK_succ, OrderedField.mul_assoc]

theorem powK_mul_base (x y : K) : ∀ n, powK (x * y) n = powK x n * powK y n
  | 0 => by simp [powK_zero, mul_one]
  | n + 1 => by
    rw [powK_succ, powK_mul_base x y n, powK_succ, powK_succ]
    calc (powK x n * powK y n) * (x * y)
        = (powK x n * x) * (powK y n * y) := by
            rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (powK y n),
                OrderedField.mul_comm (powK y n) x, OrderedField.mul_assoc x,
                ← OrderedField.mul_assoc (powK x n)]

theorem powK_le_powK {x y : K} (hx : 0 ≤ x) (hxy : x ≤ y) : ∀ n, powK x n ≤ powK y n
  | 0 => OrderedField.le_refl 1
  | n + 1 =>
    mul_le_mul (powK_le_powK hx hxy n) hxy hx (powK_nonneg (OrderedField.le_trans _ _ _ hx hxy) n)

theorem powK_antitone_exp {x : K} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) {m n : Nat} (hmn : m ≤ n) :
    powK x n ≤ powK x m := by
  have hdiff : n = m + (n - m) := (Nat.add_sub_of_le hmn).symm
  rw [hdiff, powK_add]
  have hle : powK x (n - m) ≤ 1 := by
    have h1 := powK_le_powK hx0 hx1 (n - m)
    have hone : ∀ k, powK (1 : K) k = 1 := by
      intro k; induction k with
      | zero => rfl
      | succ k ih => rw [powK_succ, ih, mul_one]
    rw [hone] at h1
    exact h1
  have h2 := mul_le_mul_of_nonneg_left hle (powK_nonneg hx0 m)
  rw [mul_one] at h2
  exact h2

theorem absVal_powK (x : K) : ∀ n, absVal (powK x n) = powK (absVal x) n
  | 0 => absVal_of_nonneg zero_le_one
  | n + 1 => by rw [powK_succ, absVal_mul, absVal_powK x n, powK_succ]

-- Finite sums and products over Fin n

def finSum : {n : Nat} → (Fin n → K) → K
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)

def finProd : {n : Nat} → (Fin n → K) → K
  | 0, _ => 1
  | n + 1, f => finProd (fun i : Fin n => f i.castSucc) * f (Fin.last n)

theorem finSum_zero (f : Fin 0 → K) : finSum f = 0 := rfl

theorem finSum_succ {n : Nat} (f : Fin (n + 1) → K) :
    finSum f = finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n) := rfl

theorem finProd_zero (f : Fin 0 → K) : finProd f = 1 := rfl

theorem finProd_succ {n : Nat} (f : Fin (n + 1) → K) :
    finProd f = finProd (fun i : Fin n => f i.castSucc) * f (Fin.last n) := rfl

theorem finSum_congr {n : Nat} {f g : Fin n → K} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum_succ]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finProd_congr {n : Nat} {f g : Fin n → K} (h : ∀ i, f i = g i) :
    finProd f = finProd g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finProd_succ]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem finSum_zero_fn (n : Nat) : finSum (fun _ : Fin n => (0 : K)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [finSum_succ, ih, add_zero]

theorem finSum_add {n : Nat} (f g : Fin n → K) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => rw [finSum_zero, finSum_zero, finSum_zero, add_zero]
  | succ n ih =>
    simp only [finSum_succ]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    calc (finSum (fun i : Fin n => f i.castSucc) + finSum (fun i : Fin n => g i.castSucc)) +
           (f (Fin.last n) + g (Fin.last n))
        = finSum (fun i : Fin n => f i.castSucc) +
          (finSum (fun i : Fin n => g i.castSucc) + (f (Fin.last n) + g (Fin.last n))) :=
            OrderedField.add_assoc _ _ _
      _ = finSum (fun i : Fin n => f i.castSucc) +
          ((finSum (fun i : Fin n => g i.castSucc) + f (Fin.last n)) + g (Fin.last n)) := by
            rw [OrderedField.add_assoc]
      _ = finSum (fun i : Fin n => f i.castSucc) +
          ((f (Fin.last n) + finSum (fun i : Fin n => g i.castSucc)) + g (Fin.last n)) := by
            rw [OrderedField.add_comm (finSum (fun i : Fin n => g i.castSucc)) (f (Fin.last n))]
      _ = finSum (fun i : Fin n => f i.castSucc) +
          (f (Fin.last n) + (finSum (fun i : Fin n => g i.castSucc) + g (Fin.last n))) := by
            rw [OrderedField.add_assoc]
      _ = (finSum (fun i : Fin n => f i.castSucc) + f (Fin.last n)) +
          (finSum (fun i : Fin n => g i.castSucc) + g (Fin.last n)) :=
            (OrderedField.add_assoc _ _ _).symm

theorem finSum_neg {n : Nat} (f : Fin n → K) :
    finSum (fun i => -f i) = -finSum f := by
  induction n with
  | zero => rw [finSum_zero, finSum_zero, neg_zero]
  | succ n ih =>
    simp only [finSum_succ]
    rw [ih (fun i => f i.castSucc), neg_add]

theorem finSum_sub {n : Nat} (f g : Fin n → K) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  have h1 : finSum (fun i => f i - g i) = finSum (fun i => f i + (-g i)) :=
    finSum_congr (fun i => OrderedField.sub_eq_add_neg _ _)
  rw [h1, finSum_add, finSum_neg, ← OrderedField.sub_eq_add_neg]

theorem finSum_mul_left {n : Nat} (c : K) (f : Fin n → K) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => rw [finSum_zero, finSum_zero, mul_zero]
  | succ n ih =>
    simp only [finSum_succ]
    rw [ih (fun i => f i.castSucc), OrderedField.left_distrib]

theorem finSum_mul_right {n : Nat} (f : Fin n → K) (c : K) :
    finSum (fun i => f i * c) = finSum f * c := by
  calc finSum (fun i => f i * c)
      = finSum (fun i => c * f i) := finSum_congr (fun i => OrderedField.mul_comm _ _)
    _ = c * finSum f := finSum_mul_left c f
    _ = finSum f * c := OrderedField.mul_comm _ _

theorem finSum_const (n : Nat) (c : K) :
    finSum (fun _ : Fin n => c) = natCast n * c := by
  induction n with
  | zero => rw [finSum_zero, natCast_zero, zero_mul]
  | succ n ih =>
    rw [finSum_succ, ih, natCast_succ, right_distrib, OrderedField.one_mul]

theorem finSum_nonneg {n : Nat} {f : Fin n → K} (h : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ n ih =>
    rw [finSum_succ]
    exact add_nonneg (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem finSum_le_finSum {n : Nat} {f g : Fin n → K} (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact OrderedField.le_refl 0
  | succ n ih =>
    rw [finSum_succ, finSum_succ]
    exact add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem finSum_eq_zero_iff_of_nonneg {n : Nat} {f : Fin n → K} (h : ∀ i, 0 ≤ f i) :
    finSum f = 0 ↔ ∀ i, f i = 0 := by
  constructor
  · intro hsum
    induction n with
    | zero => intro i; exact Fin.elim0 i
    | succ n ih =>
      rw [finSum_succ] at hsum
      have h1 : 0 ≤ finSum (fun i : Fin n => f i.castSucc) :=
        finSum_nonneg (fun i => h i.castSucc)
      have h2 : 0 ≤ f (Fin.last n) := h (Fin.last n)
      have hlast : f (Fin.last n) = 0 := by
        apply OrderedField.le_antisymm _ _ _ h2
        have := add_le_add_right h1 (f (Fin.last n))
        rw [OrderedField.zero_add, hsum] at this
        exact this
      have hrest : finSum (fun i : Fin n => f i.castSucc) = 0 := by
        rw [hlast, add_zero] at hsum; exact hsum
      have ih' := ih (fun i => h i.castSucc) hrest
      intro i
      refine Fin.lastCases hlast (fun j => ih' j) i
  · intro hall
    calc finSum f = finSum (fun _ : Fin n => (0 : K)) := finSum_congr hall
      _ = 0 := finSum_zero_fn n

theorem absVal_finSum_le {n : Nat} (f : Fin n → K) :
    absVal (finSum f) ≤ finSum (fun i => absVal (f i)) := by
  induction n with
  | zero => rw [finSum_zero, finSum_zero, absVal_zero]; exact OrderedField.le_refl 0
  | succ n ih =>
    rw [finSum_succ, finSum_succ]
    exact OrderedField.le_trans _ _ _ (absVal_add_le _ _)
      (add_le_add (ih (fun i => f i.castSucc)) (OrderedField.le_refl _))

private theorem fin_castSucc_ne_last {n : Nat} (i : Fin n) : i.castSucc ≠ Fin.last n := by
  intro h
  have hv : i.val = n := congrArg Fin.val h
  exact Nat.ne_of_lt i.isLt hv

theorem finSum_single {n : Nat} (j : Fin n) (f : Fin n → K)
    (h : ∀ i, i ≠ j → f i = 0) : finSum f = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    rw [finSum_succ]
    revert h
    refine Fin.lastCases ?_ ?_ j
    · intro h
      have hrest : finSum (fun i : Fin n => f i.castSucc) = 0 := by
        calc finSum (fun i : Fin n => f i.castSucc)
            = finSum (fun _ : Fin n => (0 : K)) :=
              finSum_congr (fun i => h i.castSucc (fin_castSucc_ne_last i))
          _ = 0 := finSum_zero_fn n
      rw [hrest, OrderedField.zero_add]
    · intro j0 h
      have hlast : f (Fin.last n) = 0 :=
        h (Fin.last n) (Ne.symm (fin_castSucc_ne_last j0))
      rw [hlast, add_zero]
      exact ih j0 (fun i => f i.castSucc) (fun i hi =>
        h i.castSucc (fun heq => hi (Fin.castSucc_inj.mp heq)))

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → K) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    rw [finSum_zero]
    symm
    calc finSum (fun j => finSum (fun i : Fin 0 => f i j))
        = finSum (fun _ : Fin n => (0 : K)) := finSum_congr (fun _ => rfl)
      _ = 0 := finSum_zero_fn n
  | succ m ih =>
    simp only [finSum_succ]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add]

theorem finProd_nonneg {n : Nat} {f : Fin n → K} (h : ∀ i, 0 ≤ f i) : 0 ≤ finProd f := by
  induction n with
  | zero => exact zero_le_one
  | succ n ih =>
    rw [finProd_succ]
    exact OrderedField.mul_nonneg _ _ (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem finProd_pos {n : Nat} {f : Fin n → K} (h : ∀ i, 0 < f i) : 0 < finProd f := by
  induction n with
  | zero => exact zero_lt_one
  | succ n ih =>
    rw [finProd_succ]
    exact mul_pos (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem finProd_const (n : Nat) (c : K) :
    finProd (fun _ : Fin n => c) = powK c n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [finProd_succ, ih, powK_succ]

theorem absVal_finProd {n : Nat} (f : Fin n → K) :
    absVal (finProd f) = finProd (fun i => absVal (f i)) := by
  induction n with
  | zero => exact absVal_of_nonneg zero_le_one
  | succ n ih =>
    rw [finProd_succ, absVal_mul, ih (fun i => f i.castSucc), finProd_succ]

theorem finProd_le_finProd {n : Nat} {f g : Fin n → K}
    (hf : ∀ i, 0 ≤ f i) (hfg : ∀ i, f i ≤ g i) :
    finProd f ≤ finProd g := by
  induction n with
  | zero => exact OrderedField.le_refl 1
  | succ n ih =>
    rw [finProd_succ, finProd_succ]
    have hg : ∀ i : Fin n, 0 ≤ g i.castSucc :=
      fun i => OrderedField.le_trans _ _ _ (hf i.castSucc) (hfg i.castSucc)
    exact mul_le_mul (ih (fun i => hf i.castSucc) (fun i => hfg i.castSucc))
      (hfg (Fin.last n)) (hf (Fin.last n)) (finProd_nonneg hg)

/-- Lagrange / Cauchy-Schwarz identity in squared form:
    `(∑ a_i b_i)² ≤ (∑ a_i²)(∑ b_i²)`. -/
theorem cauchy_schwarz_finSum {n : Nat} (a b : Fin n → K) :
    (finSum (fun i => a i * b i)) * (finSum (fun i => a i * b i)) ≤
      finSum (fun i => a i * a i) * finSum (fun i => b i * b i) := by
  -- Use ∑_i ∑_j (a_i b_j - a_j b_i)² ≥ 0
  have hnonneg : 0 ≤ finSum (fun i => finSum (fun j =>
      (a i * b j - a j * b i) * (a i * b j - a j * b i))) :=
    finSum_nonneg (fun i => finSum_nonneg (fun j => sq_nonneg _))
  have hexpand : ∀ i j : Fin n,
      (a i * b j - a j * b i) * (a i * b j - a j * b i) =
      (a i * a i) * (b j * b j) + (a j * a j) * (b i * b i) -
      (1 + 1) * ((a i * b i) * (a j * b j)) := by
    intro i j
    have h1 : (a i * b j) * (a i * b j) = (a i * a i) * (b j * b j) := by
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (b j),
          OrderedField.mul_comm (b j) (a i), OrderedField.mul_assoc (a i),
          ← OrderedField.mul_assoc (a i)]
    have h2 : (a j * b i) * (a j * b i) = (a j * a j) * (b i * b i) := by
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (b i),
          OrderedField.mul_comm (b i) (a j), OrderedField.mul_assoc (a j),
          ← OrderedField.mul_assoc (a j)]
    have h3 : (a i * b j) * (a j * b i) = (a i * b i) * (a j * b j) := by
      calc (a i * b j) * (a j * b i)
          = a i * (b j * (a j * b i)) := OrderedField.mul_assoc _ _ _
        _ = a i * ((b j * a j) * b i) := by rw [OrderedField.mul_assoc]
        _ = a i * ((a j * b j) * b i) := by rw [OrderedField.mul_comm (b j) (a j)]
        _ = a i * (b i * (a j * b j)) := by rw [OrderedField.mul_comm (a j * b j) (b i)]
        _ = (a i * b i) * (a j * b j) := (OrderedField.mul_assoc _ _ _).symm
    have h4 : (a j * b i) * (a i * b j) = (a i * b i) * (a j * b j) := by
      rw [OrderedField.mul_comm, h3]
    rw [sub_mul, mul_sub, mul_sub, h1, h2, h3, h4]
    have aux : ∀ X Y Z : K, (X - Z) - (Z - Y) = X + Y - (1 + 1) * Z := by
      intro X Y Z
      rw [right_distrib, OrderedField.one_mul]
      rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
          OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
          neg_add, neg_neg, neg_add]
      calc (X + -Z) + (-Z + Y)
          = X + (-Z + (-Z + Y)) := OrderedField.add_assoc _ _ _
        _ = X + ((-Z + -Z) + Y) := by rw [OrderedField.add_assoc]
        _ = X + (Y + (-Z + -Z)) := by rw [OrderedField.add_comm (-Z + -Z) Y]
        _ = (X + Y) + (-Z + -Z) := (OrderedField.add_assoc _ _ _).symm
    exact aux _ _ _
  have hsum : finSum (fun i => finSum (fun j =>
      (a i * b j - a j * b i) * (a i * b j - a j * b i))) =
      (1 + 1) * (finSum (fun i => a i * a i) * finSum (fun j => b j * b j) -
        finSum (fun i => a i * b i) * finSum (fun j => a j * b j)) := by
    calc finSum (fun i => finSum (fun j =>
            (a i * b j - a j * b i) * (a i * b j - a j * b i)))
        = finSum (fun i => finSum (fun j =>
            (a i * a i) * (b j * b j) + (a j * a j) * (b i * b i) -
            (1 + 1) * ((a i * b i) * (a j * b j)))) :=
          finSum_congr (fun i => finSum_congr (fun j => hexpand i j))
      _ = finSum (fun i =>
            finSum (fun j => (a i * a i) * (b j * b j)) +
            finSum (fun j => (a j * a j) * (b i * b i)) -
            finSum (fun j => (1 + 1) * ((a i * b i) * (a j * b j)))) :=
          finSum_congr (fun i => by rw [finSum_sub, finSum_add])
      _ = finSum (fun i => finSum (fun j => (a i * a i) * (b j * b j))) +
          finSum (fun i => finSum (fun j => (a j * a j) * (b i * b i))) -
          finSum (fun i => finSum (fun j => (1 + 1) * ((a i * b i) * (a j * b j)))) := by
          rw [finSum_sub, finSum_add]
      _ = finSum (fun i => a i * a i) * finSum (fun j => b j * b j) +
          finSum (fun j => a j * a j) * finSum (fun i => b i * b i) -
          (1 + 1) * (finSum (fun i => a i * b i) * finSum (fun j => a j * b j)) := by
          have t1 : finSum (fun i => finSum (fun j => (a i * a i) * (b j * b j))) =
              finSum (fun i => a i * a i) * finSum (fun j => b j * b j) := by
            rw [finSum_congr (fun i => finSum_mul_left (a i * a i) (fun j => b j * b j)),
                finSum_mul_right]
          have t2 : finSum (fun i => finSum (fun j => (a j * a j) * (b i * b i))) =
              finSum (fun j => a j * a j) * finSum (fun i => b i * b i) := by
            rw [finSum_swap]
            rw [finSum_congr (fun j => finSum_mul_left (a j * a j) (fun i => b i * b i)),
                finSum_mul_right]
          have t3 : finSum (fun i => finSum (fun j => (1 + 1) * ((a i * b i) * (a j * b j)))) =
              (1 + 1) * (finSum (fun i => a i * b i) * finSum (fun j => a j * b j)) := by
            rw [finSum_congr (fun i => by
                  rw [finSum_mul_left (1 + 1), finSum_mul_left (a i * b i)]),
                finSum_mul_left, finSum_mul_right]
          rw [t1, t2, t3]
      _ = (1 + 1) * (finSum (fun i => a i * a i) * finSum (fun j => b j * b j) -
            finSum (fun i => a i * b i) * finSum (fun j => a j * b j)) := by
          rw [mul_sub]
          congr 1
          rw [right_distrib, OrderedField.one_mul]
  rw [hsum] at hnonneg
  have hdiff : 0 ≤ finSum (fun i => a i * a i) * finSum (fun j => b j * b j) -
      finSum (fun i => a i * b i) * finSum (fun j => a j * b j) := by
    have hmul := mul_le_mul_of_nonneg_left hnonneg (le_of_lt (inv_pos (two_pos (K := K))))
    rw [mul_zero, ← OrderedField.mul_assoc,
        inv_mul_cancel (Ne.symm (ne_of_lt (two_pos (K := K)))),
        OrderedField.one_mul] at hmul
    exact hmul
  exact sub_nonneg.mp hdiff

/-- `‖v‖₁² ≤ n · ‖v‖₂²` for any vector `v : Fin n → K`. -/
theorem l1_sq_le_n_mul_l2_sq {n : Nat} (v : Fin n → K) :
    (finSum (fun i => absVal (v i))) * (finSum (fun i => absVal (v i))) ≤
      natCast n * finSum (fun i => v i * v i) := by
  have hcs := cauchy_schwarz_finSum (fun _ : Fin n => (1 : K)) (fun i => absVal (v i))
  have h1 : finSum (fun i => (1 : K) * absVal (v i)) = finSum (fun i => absVal (v i)) :=
    finSum_congr (fun i => OrderedField.one_mul _)
  have h2 : finSum (fun _ : Fin n => (1 : K) * 1) = natCast n := by
    rw [finSum_congr (fun _ => mul_one (1 : K)), finSum_const, mul_one]
  have h3 : finSum (fun i => absVal (v i) * absVal (v i)) = finSum (fun i => v i * v i) :=
    finSum_congr (fun i => absVal_sq (v i))
  rw [h1, h2, h3] at hcs
  exact hcs

end OrderedFieldLemmas

section ExpLogFieldLemmas

variable {K : Type u} [ExpLogField K]

theorem logK_one : ExpLogField.logK (1 : K) = 0 := by
  have h := (ExpLogField.logK_eq_sub_one_iff (1 : K) zero_lt_one).mpr rfl
  rw [sub_self] at h
  exact h

theorem logK_inv {x : K} (hx : 0 < x) : ExpLogField.logK (x⁻¹) = -ExpLogField.logK x := by
  have h := ExpLogField.logK_mul x x⁻¹ hx (inv_pos hx)
  rw [OrderedField.mul_inv_cancel x (Ne.symm (ne_of_lt hx)), logK_one] at h
  exact (neg_eq_of_add_eq_zero h.symm).symm

theorem logK_div {a b : K} (ha : 0 < a) (hb : 0 < b) :
    ExpLogField.logK (a / b) = ExpLogField.logK a - ExpLogField.logK b := by
  rw [OrderedField.div_eq_mul_inv, ExpLogField.logK_mul a b⁻¹ ha (inv_pos hb),
      logK_inv hb, ← OrderedField.sub_eq_add_neg]

theorem logK_strictMono {a b : K} (ha : 0 < a) (hab : a < b) :
    ExpLogField.logK a < ExpLogField.logK b := by
  have hb : 0 < b := lt_trans ha hab
  have hdiv : 0 < a / b := div_pos ha hb
  have hle : ExpLogField.logK (a / b) ≤ a / b - 1 := ExpLogField.logK_le_sub_one (a / b) hdiv
  have hlt1 : a / b < 1 := by
    have := mul_lt_mul_of_pos_right hab (inv_pos hb)
    rw [OrderedField.mul_inv_cancel b (Ne.symm (ne_of_lt hb)),
        ← OrderedField.div_eq_mul_inv] at this
    exact this
  have hneg : a / b - 1 < 0 := by
    have := add_lt_add_right hlt1 (-1)
    rw [OrderedField.add_neg_cancel, ← OrderedField.sub_eq_add_neg] at this
    exact this
  have hlogneg : ExpLogField.logK (a / b) < 0 := lt_of_le_of_lt hle hneg
  rw [logK_div ha hb] at hlogneg
  have := add_lt_add_right hlogneg (ExpLogField.logK b)
  rw [sub_add_cancel, OrderedField.zero_add] at this
  exact this

theorem logK_mono {a b : K} (ha : 0 < a) (hab : a ≤ b) :
    ExpLogField.logK a ≤ ExpLogField.logK b := by
  by_cases heq : a = b
  · rw [heq]; exact OrderedField.le_refl _
  · exact le_of_lt (logK_strictMono ha (lt_of_le_of_ne hab heq))

theorem logK_two_pos : (0 : K) < ExpLogField.logK (1 + 1) := by
  rw [← logK_one]
  apply logK_strictMono zero_lt_one
  have := add_lt_add_left zero_lt_one (1 : K)
  rw [add_zero] at this
  exact this

theorem logK_four_eq :
    ExpLogField.logK ((1 + 1 : K) * (1 + 1)) =
      ExpLogField.logK (1 + 1) + ExpLogField.logK (1 + 1) :=
  ExpLogField.logK_mul (1 + 1) (1 + 1) two_pos two_pos

end ExpLogFieldLemmas

end AmbientGAN
