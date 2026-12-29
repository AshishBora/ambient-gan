/-
  AmbientGAN/CodingObstructions.lean

  Cross-Area Bridge II: Masking Identifiability ↔ Algebraic Coding Theory.

  We prove the general dual-distance obstruction theorem for binary linear codes
  over F₂ⁿ:
  - `walshHat_cosetDist`: the Walsh–Fourier transform of the uniform distribution
    on a coset `C + v` of a linear code `C ⊆ F₂ⁿ` is supported exclusively on the
    dual code `C⊥`, where it takes the value `χ_T(v)`.
  - `coding_dual_distance_obstruction`: if `C ⊆ F₂ⁿ` has dual distance
    `d⊥(C) ≥ t + 1` and `v ∉ C`, then `Unif(C)` and `Unif(C + v)` have total
    variation distance `1` (disjoint supports) yet produce **identical** marginals
    on every mask `S` of size `|S| ≤ t` (and more generally on any hypergraph `F`
    avoiding nonzero dual codewords).
  - `hamming74_obstruction`: concrete non-vacuity witness using the `[7, 4, 3]`
    Hamming code (whose dual is the `[7, 3, 4]` simplex code with `d⊥ = 4`),
    defeating every 3-pixel masking model on `{0, 1}⁷` with `d_TV = 1`.
-/
import AmbientGAN.SimplicialWalsh

namespace AmbientGAN

section BinaryLinearCodes

variable {K : Type u} [OrderedField K]

/-- Zero vector in `F₂ⁿ`. -/
def vecZero (n : Nat) : Fin n → Fin 2 := fun _ => ⟨0, by omega⟩

/-- Coordinatewise XOR (addition in `F₂ⁿ`). -/
def vecXor {n : Nat} (x y : Fin n → Fin 2) : Fin n → Fin 2 :=
  fun i => ⟨((x i).val + (y i).val) % 2, Nat.mod_lt _ (by omega)⟩

theorem vecXor_comm {n : Nat} (x y : Fin n → Fin 2) : vecXor x y = vecXor y x := by
  funext i; apply Fin.ext; simp [vecXor, Nat.add_comm]

theorem vecXor_assoc {n : Nat} (x y z : Fin n → Fin 2) :
    vecXor (vecXor x y) z = vecXor x (vecXor y z) := by
  funext i; apply Fin.ext; simp only [vecXor]
  have hx := (x i).isLt; have hy := (y i).isLt; have hz := (z i).isLt
  omega

theorem vecXor_zero_right {n : Nat} (x : Fin n → Fin 2) : vecXor x (vecZero n) = x := by
  funext i; apply Fin.ext; simp only [vecXor, vecZero]
  have hx := (x i).isLt; omega

theorem vecXor_self {n : Nat} (x : Fin n → Fin 2) : vecXor x x = vecZero n := by
  funext i; apply Fin.ext; simp only [vecXor, vecZero]
  have hx := (x i).isLt; omega

theorem vecXor_cancel_right {n : Nat} (x y : Fin n → Fin 2) :
    vecXor (vecXor x y) y = x := by
  rw [vecXor_assoc, vecXor_self, vecXor_zero_right]

/-- Hamming weight of a binary vector `x ∈ F₂ⁿ`. -/
def hammingWeight : {n : Nat} → (Fin n → Fin 2) → Nat
  | 0, _ => 0
  | n + 1, x => (x ⟨n, Nat.lt_succ_self n⟩).val + hammingWeight (fun i : Fin n => x ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

theorem hammingWeight_le_of_subMask : {n : Nat} → ∀ {T S : Fin n → Fin 2},
    subMask T S → hammingWeight T ≤ hammingWeight S
  | 0, _, _, _ => Nat.le_refl 0
  | n + 1, T, S, hTS => by
      simp only [hammingWeight]
      have hhead : (T ⟨n, Nat.lt_succ_self n⟩).val ≤ (S ⟨n, Nat.lt_succ_self n⟩).val := by
        have hT := (T ⟨n, Nat.lt_succ_self n⟩).isLt
        by_cases h1 : (T ⟨n, Nat.lt_succ_self n⟩).val = 1
        · rw [h1, hTS ⟨n, Nat.lt_succ_self n⟩ h1]; exact Nat.le_refl 1
        · have h0 : (T ⟨n, Nat.lt_succ_self n⟩).val = 0 := by omega
          rw [h0]; exact Nat.zero_le _
      have htail : hammingWeight (fun i : Fin n => T ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) ≤
          hammingWeight (fun i : Fin n => S ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) :=
        hammingWeight_le_of_subMask (fun i hi => hTS ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ hi)
      exact Nat.add_le_add hhead htail

/-- Dot product mod 2 of two binary vectors `T, x ∈ F₂ⁿ`. -/
def dotNat : {n : Nat} → (Fin n → Fin 2) → (Fin n → Fin 2) → Nat
  | 0, _, _ => 0
  | n + 1, T, x =>
      (T ⟨n, Nat.lt_succ_self n⟩).val * (x ⟨n, Nat.lt_succ_self n⟩).val +
        dotNat (fun i : Fin n => T ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
               (fun i : Fin n => x ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

private theorem walshBit_xor (t a b : Fin 2) :
    walshBit (K := K) t ⟨((a.val + b.val) % 2), Nat.mod_lt _ (by omega)⟩ =
      walshBit t a * walshBit t b := by
  match t, a, b with
  | ⟨0, _⟩, _, _ => simp [walshBit, mul_one]
  | ⟨1, _⟩, ⟨0, _⟩, ⟨0, _⟩ => simp [walshBit, mul_one]
  | ⟨1, _⟩, ⟨0, _⟩, ⟨1, _⟩ => simp [walshBit, OrderedField.one_mul]
  | ⟨1, _⟩, ⟨1, _⟩, ⟨0, _⟩ => simp [walshBit, mul_one]
  | ⟨1, _⟩, ⟨1, _⟩, ⟨1, _⟩ => simp [walshBit, neg_mul_neg, mul_one]
  | ⟨k + 2, h⟩, _, _ => omega
  | _, ⟨k + 2, h⟩, _ => omega
  | _, _, ⟨k + 2, h⟩ => omega

private theorem finProd_mul_fn : {n : Nat} → ∀ (f g : Fin n → K),
    finProd (fun i => f i * g i) = finProd f * finProd g
  | 0, _, _ => by simp [finProd_zero, mul_one]
  | n + 1, f, g => by
      rw [finProd_succ, finProd_succ, finProd_succ,
          finProd_mul_fn (fun i : Fin n => f i.castSucc) (fun i : Fin n => g i.castSucc)]
      rw [OrderedField.mul_assoc (finProd (fun i : Fin n => f i.castSucc)),
          ← OrderedField.mul_assoc (finProd (fun i : Fin n => g i.castSucc)),
          OrderedField.mul_comm (finProd (fun i : Fin n => g i.castSucc)) (f (Fin.last n)),
          OrderedField.mul_assoc (f (Fin.last n)),
          ← OrderedField.mul_assoc (finProd (fun i : Fin n => f i.castSucc))]

/-- **Multiplicativity of Walsh characters**: `χ_T(x ⊕ y) = χ_T(x) · χ_T(y)`. -/
theorem walshChar_xor {n : Nat} (T x y : Fin n → Fin 2) :
    walshChar (K := K) T (vecXor x y) = walshChar T x * walshChar T y := by
  unfold walshChar
  rw [← finProd_mul_fn]
  exact finProd_congr (fun i => walshBit_xor (T i) (x i) (y i))

/-- Explicit relation between `walshChar T x` and `dotNat T x % 2`. -/
theorem walshChar_eq_sign_dotNat : {n : Nat} → ∀ (T x : Fin n → Fin 2),
    walshChar (K := K) T x = if dotNat T x % 2 = 0 then 1 else -1
  | 0, _, _ => by simp [walshChar, dotNat, finProd_zero]
  | n + 1, T, x => by
      unfold walshChar
      rw [finProd_succ]
      have ih := walshChar_eq_sign_dotNat
        (fun i : Fin n => T i.castSucc)
        (fun i : Fin n => x i.castSucc)
      unfold walshChar at ih
      rw [ih]
      have hdot_eq : dotNat T x =
          (T (Fin.last n)).val * (x (Fin.last n)).val +
            dotNat (fun i : Fin n => T i.castSucc) (fun i : Fin n => x i.castSucc) := rfl
      rw [hdot_eq]
      have hT := (T (Fin.last n)).isLt
      have hx := (x (Fin.last n)).isLt
      let d := dotNat (fun i : Fin n => T i.castSucc) (fun i : Fin n => x i.castSucc)
      change (if d % 2 = 0 then (1 : K) else -1) *
           walshBit (T (Fin.last n)) (x (Fin.last n)) =
           if ((T (Fin.last n)).val * (x (Fin.last n)).val + d) % 2 = 0 then 1 else -1
      by_cases h1 : (T (Fin.last n)).val = 1 ∧ (x (Fin.last n)).val = 1
      · have hmul : (T (Fin.last n)).val * (x (Fin.last n)).val = 1 := by
          rw [h1.1, h1.2]
        rw [hmul]; simp only [walshBit, h1, and_self, ↓reduceIte]
        by_cases hd : d % 2 = 0
        · have hne : (1 + d) % 2 ≠ 0 := by omega
          simp [hd, hne, OrderedField.one_mul]
        · have heq : (1 + d) % 2 = 0 := by omega
          simp [hd, heq, neg_mul_neg, mul_one]
      · have hmul : (T (Fin.last n)).val * (x (Fin.last n)).val = 0 := by
          have : (T (Fin.last n)).val = 0 ∨ (x (Fin.last n)).val = 0 := by omega
          rcases this with h0 | h0 <;> simp [h0]
        rw [hmul, Nat.zero_add]; simp only [walshBit, h1, ↓reduceIte]
        by_cases hd : d % 2 = 0
        · simp [hd, mul_one]
        · simp [hd, mul_one]

/-- A binary linear code `C ⊆ F₂ⁿ` (linear subspace over `F₂`). -/
structure LinearCode (n : Nat) where
  mem : (Fin n → Fin 2) → Prop
  zero_mem : mem (vecZero n)
  xor_mem : ∀ {x y}, mem x → mem y → mem (vecXor x y)

/-- Dual code `C⊥ = {T ∈ F₂ⁿ : ⟨T, c⟩ ≡ 0 (mod 2) ∀ c ∈ C}`. -/
def dualMem {n : Nat} (C : LinearCode n) (T : Fin n → Fin 2) : Prop :=
  ∀ c : Fin n → Fin 2, C.mem c → dotNat T c % 2 = 0

/-- Dual distance lower bound `d⊥(C) ≥ t + 1`: every nonzero dual codeword
    has Hamming weight at least `t + 1`. -/
def hasDualDistanceAtLeast {n : Nat} (C : LinearCode n) (dPerp : Nat) : Prop :=
  ∀ T : Fin n → Fin 2, T ≠ vecZero n → dualMem C T → dPerp ≤ hammingWeight T

private theorem vecXor_snoc {n : Nat} (x v : Fin n → Fin 2) (b c : Fin 2) :
    vecXor (snocImg x b) (snocImg v c) =
      snocImg (vecXor x v) ⟨(b.val + c.val) % 2, Nat.mod_lt _ (by omega)⟩ := by
  funext i
  refine Fin.lastCases ?_ ?_ i
  · simp [vecXor, snocImg_last]
  · intro j; simp [vecXor, snocImg_castSucc]

/-- Reindexing `imgSum` by an XOR translation `x ↦ vecXor x v` (an involution on `{0, 1}^n`). -/
theorem imgSum_xor_shift : {n : Nat} → ∀ (f : (Fin n → Fin 2) → K) (v : Fin n → Fin 2),
    imgSum (fun x => f (vecXor x v)) = imgSum f
  | 0, f, v => by
      simp only [imgSum]
      have h : vecXor Fin.elim0 v = Fin.elim0 := funext (fun i => Fin.elim0 i)
      rw [h]
  | n + 1, f, v => by
      simp only [imgSum]
      have hv_eta := snocImg_eta v
      let v0 : Fin n → Fin 2 := fun i => v i.castSucc
      let vb : Fin 2 := v (Fin.last n)
      have hv_eq : v = snocImg v0 vb := hv_eta.symm
      have hstep : ∀ b : Fin 2,
          imgSum (fun x : Fin n → Fin 2 => f (vecXor (snocImg x b) v)) =
          imgSum (fun x : Fin n → Fin 2 =>
            f (snocImg x ⟨(b.val + vb.val) % 2, Nat.mod_lt _ (by omega)⟩)) := by
        intro b
        have hcongr : imgSum (fun x : Fin n → Fin 2 => f (vecXor (snocImg x b) v)) =
            imgSum (fun x : Fin n → Fin 2 =>
              f (snocImg (vecXor x v0) ⟨(b.val + vb.val) % 2, Nat.mod_lt _ (by omega)⟩)) :=
          imgSum_congr (fun x => by rw [hv_eq, vecXor_snoc])
        rw [hcongr]
        exact imgSum_xor_shift (fun x => f (snocImg x ⟨(b.val + vb.val) % 2, Nat.mod_lt _ (by omega)⟩)) v0
      rw [finSum_congr hstep]
      simp only [finSum_succ, finSum_zero, OrderedField.zero_add]
      match hvb : vb with
      | ⟨0, _⟩ => rfl
      | ⟨1, _⟩ =>
          have h01 : (⟨((Fin.last 0).castSucc.val + 1) % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = Fin.last 1 := rfl
          have h10 : (⟨((Fin.last 1).val + 1) % 2, Nat.mod_lt _ (by omega)⟩ : Fin 2) = (Fin.last 0).castSucc := rfl
          rw [h01, h10]; exact OrderedField.add_comm _ _
      | ⟨k + 2, h⟩ => omega

/-- Cardinality of a linear code `C` cast into `K`. -/
noncomputable def codeCard {n : Nat} (C : LinearCode n) : K :=
  imgSum (fun x : Fin n → Fin 2 => if (Classical.propDecidable (C.mem x)).decide then (1 : K) else 0)

theorem codeCard_pos {n : Nat} (C : LinearCode n) : (0 : K) < codeCard (K := K) C := by
  unfold codeCard
  rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
  have hnn : ∀ k : Fin (2 ^ n),
      (0 : K) ≤ if (Classical.propDecidable (C.mem (decodeImage (m := 1) k))).decide then 1 else 0 := by
    intro k
    split
    · exact le_of_lt zero_lt_one
    · exact OrderedField.le_refl 0
  have hterm : (0 : K) <
      (if (Classical.propDecidable (C.mem (decodeImage (m := 1) (encodeImage (m := 1) (vecZero n))))).decide then 1 else 0) := by
    rw [decodeImage_encodeImage]
    have hdec : (Classical.propDecidable (C.mem (vecZero n))).decide = true :=
      @decide_eq_true _ (Classical.propDecidable _) C.zero_mem
    rw [if_pos (by rw [hdec])]
    exact zero_lt_one
  have hle : (if (Classical.propDecidable (C.mem (decodeImage (m := 1) (encodeImage (m := 1) (vecZero n))))).decide then (1 : K) else 0) ≤
      finSum (fun k : Fin (2 ^ n) => if (Classical.propDecidable (C.mem (decodeImage (m := 1) k))).decide then 1 else 0) := by
    have hsplit : finSum (fun k : Fin (2 ^ n) =>
        if k = encodeImage (m := 1) (vecZero n) then
          (if (Classical.propDecidable (C.mem (decodeImage (m := 1) k))).decide then (1 : K) else 0)
        else 0) =
        (if (Classical.propDecidable (C.mem (decodeImage (m := 1) (encodeImage (m := 1) (vecZero n))))).decide then 1 else 0) := by
      rw [finSum_single (encodeImage (m := 1) (vecZero n))
        (fun k => if k = encodeImage (m := 1) (vecZero n) then
          (if (Classical.propDecidable (C.mem (decodeImage (m := 1) k))).decide then (1 : K) else 0)
        else 0) (fun k hk => by simp [hk])]
      simp
    rw [← hsplit]
    exact finSum_le_finSum (fun k => by
      split
      · exact OrderedField.le_refl _
      · exact hnn k)
  exact lt_of_lt_of_le hterm hle

/-- Uniform distribution on the coset `C + v = {x ∈ F₂ⁿ : x ⊕ v ∈ C}`. -/
noncomputable def cosetDist {n : Nat} (C : LinearCode n) (v : Fin n → Fin 2) : FinDist K (2 ^ n) where
  prob k :=
    if (Classical.propDecidable (C.mem (vecXor (decodeImage (m := 1) k) v))).decide then
      (codeCard (K := K) C)⁻¹
    else 0
  nonneg k := by
    split
    · exact le_of_lt (inv_pos (codeCard_pos C))
    · exact OrderedField.le_refl 0
  sum_one := by
    have hpos := codeCard_pos (K := K) C
    have hne : codeCard (K := K) C ≠ 0 := Ne.symm (ne_of_lt hpos)
    have h1 : finSum (fun k : Fin (2 ^ n) =>
        if (Classical.propDecidable (C.mem (vecXor (decodeImage (m := 1) k) v))).decide then
          (codeCard (K := K) C)⁻¹
        else 0) =
        imgSum (fun x : Fin n → Fin 2 =>
          (if (Classical.propDecidable (C.mem (vecXor x v))).decide then (1 : K) else 0) *
            (codeCard (K := K) C)⁻¹) := by
      rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
      exact finSum_congr (fun k => by split <;> simp [OrderedField.one_mul, zero_mul])
    rw [h1, imgSum_mul_right,
        imgSum_xor_shift (fun x => if (Classical.propDecidable (C.mem x)).decide then (1 : K) else 0) v,
        OrderedField.mul_comm]
    exact inv_mul_cancel hne

/-- **Walsh–Fourier Spectrum of a Linear Code Coset**:
    For `p = Unif(C + v)`:
    - if `T ∈ C⊥`, then `p̂(T) = χ_T(v)`;
    - if `T ∉ C⊥`, then `p̂(T) = 0`. -/
theorem walshHat_cosetDist {n : Nat} (C : LinearCode n) (v T : Fin n → Fin 2) :
    walshHat (fun x => (cosetDist (K := K) C v).prob (encodeImage (m := 1) x)) T =
      if (Classical.propDecidable (dualMem C T)).decide then walshChar T v else 0 := by
  have hpos := codeCard_pos (K := K) C
  have hne : codeCard (K := K) C ≠ 0 := Ne.symm (ne_of_lt hpos)
  unfold walshHat cosetDist
  simp only [decodeImage_encodeImage]
  -- Shift summation by `x ↦ x ⊕ v` so we sum over `c ∈ C`:
  have hshift : imgSum (fun x =>
      (if (Classical.propDecidable (C.mem (vecXor x v))).decide then (codeCard (K := K) C)⁻¹ else 0) *
        walshChar T x) =
      imgSum (fun c =>
        (if (Classical.propDecidable (C.mem c)).decide then (codeCard (K := K) C)⁻¹ else 0) *
          walshChar T c) * walshChar T v := by
    rw [← imgSum_xor_shift (fun x =>
        (if (Classical.propDecidable (C.mem (vecXor x v))).decide then (codeCard (K := K) C)⁻¹ else 0) *
          walshChar T x) v, ← imgSum_mul_right]
    apply imgSum_congr; intro c
    rw [vecXor_cancel_right, walshChar_xor, OrderedField.mul_assoc]
  rw [imgSum_congr (fun x => by rw [decodeImage_encodeImage]), hshift]
  by_cases hdual : dualMem C T
  · have hdec : (Classical.propDecidable (dualMem C T)).decide = true :=
      @decide_eq_true _ (Classical.propDecidable _) hdual
    rw [if_pos (by rw [hdec])]
    have hsum : imgSum (fun c =>
        (if (Classical.propDecidable (C.mem c)).decide then (codeCard (K := K) C)⁻¹ else 0) *
          walshChar T c) = 1 := by
      have heq : imgSum (fun c =>
          (if (Classical.propDecidable (C.mem c)).decide then (codeCard (K := K) C)⁻¹ else 0) *
            walshChar T c) =
          imgSum (fun c =>
            (if (Classical.propDecidable (C.mem c)).decide then (1 : K) else 0) *
              (codeCard (K := K) C)⁻¹) := by
        apply imgSum_congr; intro c
        by_cases hc : C.mem c
        · have hdc : (Classical.propDecidable (C.mem c)).decide = true :=
            @decide_eq_true _ (Classical.propDecidable _) hc
          have hdot : dotNat T c % 2 = 0 := hdual c hc
          have hchi : walshChar (K := K) T c = 1 := by
            rw [walshChar_eq_sign_dotNat, if_pos hdot]
          rw [if_pos (by rw [hdc]), if_pos (by rw [hdc]), hchi, mul_one, OrderedField.one_mul]
        · have hdc : (Classical.propDecidable (C.mem c)).decide = false :=
            @decide_eq_false _ (Classical.propDecidable _) hc
          rw [if_neg (by rw [hdc]; exact Bool.false_ne_true),
              if_neg (by rw [hdc]; exact Bool.false_ne_true), zero_mul, zero_mul]
      rw [heq, imgSum_mul_right, OrderedField.mul_comm]
      exact inv_mul_cancel hne
    rw [hsum, OrderedField.one_mul]
  · have hdec : (Classical.propDecidable (dualMem C T)).decide = false :=
      @decide_eq_false _ (Classical.propDecidable _) hdual
    rw [if_neg (by rw [hdec]; exact Bool.false_ne_true)]
    -- Since `T ∉ C⊥`, there exists `c0 ∈ C` with `dotNat T c0 % 2 ≠ 0`, i.e., `χ_T(c0) = -1`.
    have hex : ∃ c0, C.mem c0 ∧ dotNat T c0 % 2 ≠ 0 := by
      apply Classical.byContradiction
      intro hno; apply hdual; intro c hc
      apply Classical.byContradiction
      intro hne0; exact hno ⟨c, hc, hne0⟩
    rcases hex with ⟨c0, hc0, hdot0⟩
    have hchi0 : walshChar (K := K) T c0 = -1 := by
      rw [walshChar_eq_sign_dotNat, if_neg hdot0]
    let S := imgSum (fun c =>
      (if (Classical.propDecidable (C.mem c)).decide then (codeCard (K := K) C)⁻¹ else 0) *
        walshChar T c)
    have hSneg : S = -S := by
      have h1 : S = imgSum (fun c =>
          (if (Classical.propDecidable (C.mem (vecXor c c0))).decide then (codeCard (K := K) C)⁻¹ else 0) *
            walshChar T (vecXor c c0)) :=
        (imgSum_xor_shift _ c0).symm
      have h2 : imgSum (fun c =>
          (if (Classical.propDecidable (C.mem (vecXor c c0))).decide then (codeCard (K := K) C)⁻¹ else 0) *
            walshChar T (vecXor c c0)) = S * (-1) := by
        show _ = imgSum _ * (-1)
        rw [← imgSum_mul_right]
        apply imgSum_congr; intro c
        have hmem_iff : C.mem (vecXor c c0) ↔ C.mem c :=
          ⟨fun h => by have := C.xor_mem h hc0; rwa [vecXor_cancel_right] at this,
           fun h => C.xor_mem h hc0⟩
        rw [walshChar_xor, hchi0, OrderedField.mul_assoc]
        by_cases hc : C.mem c
        · have hd1 : (Classical.propDecidable (C.mem (vecXor c c0))).decide = true :=
            @decide_eq_true _ (Classical.propDecidable _) (hmem_iff.mpr hc)
          have hd2 : (Classical.propDecidable (C.mem c)).decide = true :=
            @decide_eq_true _ (Classical.propDecidable _) hc
          rw [if_pos (by rw [hd1]), if_pos (by rw [hd2])]
        · have hd1 : (Classical.propDecidable (C.mem (vecXor c c0))).decide = false :=
            @decide_eq_false _ (Classical.propDecidable _) (fun h => hc (hmem_iff.mp h))
          have hd2 : (Classical.propDecidable (C.mem c)).decide = false :=
            @decide_eq_false _ (Classical.propDecidable _) hc
          rw [if_neg (by rw [hd1]; exact Bool.false_ne_true),
              if_neg (by rw [hd2]; exact Bool.false_ne_true)]
      exact h1.trans (h2.trans (by rw [mul_neg, mul_one]))
    have hS0 : S = 0 := by
      have h2S : (1 + 1 : K) * S = 0 := by
        rw [right_distrib, OrderedField.one_mul]
        conv => lhs; rhs; rw [hSneg]
        exact OrderedField.add_neg_cancel S
      have h2ne : (1 + 1 : K) ≠ 0 := Ne.symm (ne_of_lt two_pos)
      have hinv := congrArg ((1 + 1 : K)⁻¹ * ·) h2S
      dsimp only at hinv
      rw [← OrderedField.mul_assoc, inv_mul_cancel h2ne, OrderedField.one_mul, mul_zero] at hinv
      exact hinv
    show S * walshChar T v = 0
    rw [hS0, zero_mul]

/-- Disjoint cosets `C` and `C + v` (`v ∉ C`) have total variation distance `1`. -/
theorem tvDist_cosetDist_eq_one {n : Nat} (C : LinearCode n) (v : Fin n → Fin 2)
    (hv : ¬ C.mem v) :
    tvDist (cosetDist (K := K) C (vecZero n)) (cosetDist (K := K) C v) = 1 := by
  have h2pos : (0 : K) < 1 + 1 := two_pos
  have h2ne : (1 + 1 : K) ≠ 0 := Ne.symm (ne_of_lt h2pos)
  -- Show `(1 + 1) * tvDist = 1 + 1` by disjointness of supports:
  have hdisj : ∀ k : Fin (2 ^ n),
      absVal ((cosetDist (K := K) C (vecZero n)).prob k - (cosetDist (K := K) C v).prob k) =
        (cosetDist (K := K) C (vecZero n)).prob k + (cosetDist (K := K) C v).prob k := by
    intro k
    have hdisj_mem : ¬ (C.mem (vecXor (decodeImage (m := 1) k) (vecZero n)) ∧
        C.mem (vecXor (decodeImage (m := 1) k) v)) := by
      rintro ⟨h1, h2⟩
      rw [vecXor_zero_right] at h1
      have h3 := C.xor_mem h1 h2
      rw [← vecXor_assoc, vecXor_self] at h3
      have hv' : vecXor (vecZero n) v = v := by rw [vecXor_comm, vecXor_zero_right]
      rw [hv'] at h3
      exact hv h3
    by_cases h1 : C.mem (vecXor (decodeImage (m := 1) k) (vecZero n))
    · have h2 : ¬ C.mem (vecXor (decodeImage (m := 1) k) v) := fun h => hdisj_mem ⟨h1, h⟩
      have hd2 : (Classical.propDecidable (C.mem (vecXor (decodeImage (m := 1) k) v))).decide = false :=
        @decide_eq_false _ (Classical.propDecidable _) h2
      have hp2 : (cosetDist (K := K) C v).prob k = 0 := by
        change (if (Classical.propDecidable (C.mem (vecXor (decodeImage (m := 1) k) v))).decide then (codeCard (K := K) C)⁻¹ else 0) = 0
        rw [if_neg (by rw [hd2]; exact Bool.false_ne_true)]
      rw [hp2, sub_zero, add_zero]
      exact absVal_of_nonneg ((cosetDist (K := K) C (vecZero n)).nonneg k)
    · have hd1 : (Classical.propDecidable (C.mem (vecXor (decodeImage (m := 1) k) (vecZero n)))).decide = false :=
        @decide_eq_false _ (Classical.propDecidable _) h1
      have hp1 : (cosetDist (K := K) C (vecZero n)).prob k = 0 := by
        change (if (Classical.propDecidable (C.mem (vecXor (decodeImage (m := 1) k) (vecZero n)))).decide then (codeCard (K := K) C)⁻¹ else 0) = 0
        rw [if_neg (by rw [hd1]; exact Bool.false_ne_true)]
      rw [hp1, zero_sub, OrderedField.zero_add, absVal_neg]
      exact absVal_of_nonneg ((cosetDist (K := K) C v).nonneg k)
  have htwo : (1 + 1 : K) * tvDist (cosetDist (K := K) C (vecZero n)) (cosetDist (K := K) C v) = 1 + 1 := by
    rw [two_mul_tvDist]; unfold l1Norm
    rw [finSum_congr hdisj, finSum_add,
        (cosetDist (K := K) C (vecZero n)).sum_one, (cosetDist (K := K) C v).sum_one]
  have hinv := congrArg ((1 + 1 : K)⁻¹ * ·) htwo
  dsimp only at hinv
  rw [← OrderedField.mul_assoc, inv_mul_cancel h2ne, OrderedField.one_mul] at hinv
  exact hinv

private theorem dotNat_vecZero : {n : Nat} → ∀ (c : Fin n → Fin 2),
    dotNat (vecZero n) c = 0
  | 0, _ => rfl
  | n + 1, c => by
      simp only [dotNat, vecZero, Nat.zero_mul, Nat.zero_add]
      exact dotNat_vecZero (fun i => c ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

/-- **Theorem 3 (Coding-Theoretic Dual-Distance Obstruction)**:
    Let `C ⊆ F₂ⁿ` be any binary linear code with dual distance `d⊥(C) ≥ t + 1`
    and let `v ∉ C`. Then for ANY observation hypergraph `F` whose masks all have
    Hamming weight `≤ t`, the two coset distributions `p = Unif(C)` and `q = Unif(C + v)`
    satisfy:
    1. `d_TV(p, q) = 1` (disjoint supports, maximal statistical separation), and
    2. `marginalProb p S = marginalProb q S` for EVERY mask `S ∈ F`. -/
theorem coding_dual_distance_obstruction {n t : Nat}
    (C : LinearCode n) (hd : hasDualDistanceAtLeast C (t + 1))
    (v : Fin n → Fin 2) (hv : ¬ C.mem v)
    (F : (Fin n → Fin 2) → Prop)
    (hF : ∀ S, F S → hammingWeight S ≤ t) :
    tvDist (cosetDist (K := K) C (vecZero n)) (cosetDist (K := K) C v) = 1 ∧
    (∀ S, F S → ∀ z,
      marginalProb (cosetDist (K := K) C (vecZero n)) S z =
        marginalProb (cosetDist (K := K) C v) S z) := by
  refine ⟨tvDist_cosetDist_eq_one C v hv, ?_⟩
  rw [simplicial_walsh_identifiability]
  intro T ⟨S, hFS, hTS⟩
  rw [walshHat_sub, walshHat_cosetDist, walshHat_cosetDist]
  by_cases hT0 : T = vecZero n
  · subst hT0
    have hdual0 : dualMem C (vecZero n) := fun c _ => by rw [dotNat_vecZero]
    have hd0 : (Classical.propDecidable (dualMem C (vecZero n))).decide = true :=
      @decide_eq_true _ (Classical.propDecidable _) hdual0
    simp only [hd0, ↓reduceIte]
    unfold vecZero
    rw [walshChar_zero_left, walshChar_zero_left, sub_self]
  · have hnotdual : ¬ dualMem C T := by
      intro hdual
      have hge : t + 1 ≤ hammingWeight T := hd T hT0 hdual
      have hle : hammingWeight T ≤ t := Nat.le_trans (hammingWeight_le_of_subMask hTS) (hF S hFS)
      omega
    have hnd : (Classical.propDecidable (dualMem C T)).decide = false :=
      @decide_eq_false _ (Classical.propDecidable _) hnotdual
    simp only [hnd, Bool.false_eq_true, ↓reduceIte, sub_self]

end BinaryLinearCodes

/-! ### Concrete Non-Vacuity Witness: The `[7, 4, 3]` Hamming Code (`d⊥ = 4`) -/

section HammingWitness

/-- Parity-check membership for the `[7, 4, 3]` Hamming code:
    `H x = 0 (mod 2)` where the 3 rows of `H` are:
    - row 0: `x₀ + x₂ + x₄ + x₆ ≡ 0 (mod 2)` (indices `0, 2, 4, 6`)
    - row 1: `x₁ + x₂ + x₅ + x₆ ≡ 0 (mod 2)` (indices `1, 2, 5, 6`)
    - row 2: `x₃ + x₄ + x₅ + x₆ ≡ 0 (mod 2)` (indices `3, 4, 5, 6`). -/
def hamming74Mem (x : Fin 7 → Fin 2) : Prop :=
  ((x ⟨0, by omega⟩).val + (x ⟨2, by omega⟩).val + (x ⟨4, by omega⟩).val + (x ⟨6, by omega⟩).val) % 2 = 0 ∧
  ((x ⟨1, by omega⟩).val + (x ⟨2, by omega⟩).val + (x ⟨5, by omega⟩).val + (x ⟨6, by omega⟩).val) % 2 = 0 ∧
  ((x ⟨3, by omega⟩).val + (x ⟨4, by omega⟩).val + (x ⟨5, by omega⟩).val + (x ⟨6, by omega⟩).val) % 2 = 0

/-- The `[7, 4, 3]` binary Hamming code as a `LinearCode 7`. -/
def hamming74 : LinearCode 7 where
  mem := hamming74Mem
  zero_mem := by simp [hamming74Mem, vecZero]
  xor_mem := by
    intro x y ⟨hx0, hx1, hx2⟩ ⟨hy0, hy1, hy2⟩
    refine ⟨?_, ?_, ?_⟩ <;> simp only [vecXor] <;> omega

/-- Generator-matrix encoding of 4 information bits into a `[7, 4, 3]` Hamming codeword. -/
private def hammingEncode (b0 b1 b2 b3 : Fin 2) : Fin 7 → Fin 2
  | ⟨0, _⟩ => ⟨(b0.val + b1.val + b3.val) % 2, Nat.mod_lt _ (by omega)⟩
  | ⟨1, _⟩ => ⟨(b0.val + b2.val + b3.val) % 2, Nat.mod_lt _ (by omega)⟩
  | ⟨2, _⟩ => b0
  | ⟨3, _⟩ => ⟨(b1.val + b2.val + b3.val) % 2, Nat.mod_lt _ (by omega)⟩
  | ⟨4, _⟩ => b1
  | ⟨5, _⟩ => b2
  | ⟨6, _⟩ => b3

private theorem hammingEncode_mem (b0 b1 b2 b3 : Fin 2) :
    hamming74.mem (hammingEncode b0 b1 b2 b3) := by
  refine ⟨?_, ?_, ?_⟩ <;> simp only [hammingEncode] <;> omega

private theorem dotNat7_expand (T c : Fin 7 → Fin 2) :
    dotNat T c =
      (T ⟨6, by omega⟩).val * (c ⟨6, by omega⟩).val +
      ((T ⟨5, by omega⟩).val * (c ⟨5, by omega⟩).val +
      ((T ⟨4, by omega⟩).val * (c ⟨4, by omega⟩).val +
      ((T ⟨3, by omega⟩).val * (c ⟨3, by omega⟩).val +
      ((T ⟨2, by omega⟩).val * (c ⟨2, by omega⟩).val +
      ((T ⟨1, by omega⟩).val * (c ⟨1, by omega⟩).val +
      ((T ⟨0, by omega⟩).val * (c ⟨0, by omega⟩).val + 0)))))) := rfl

private theorem hammingWeight7_expand (T : Fin 7 → Fin 2) :
    hammingWeight T =
      (T ⟨6, by omega⟩).val + ((T ⟨5, by omega⟩).val + ((T ⟨4, by omega⟩).val +
      ((T ⟨3, by omega⟩).val + ((T ⟨2, by omega⟩).val + ((T ⟨1, by omega⟩).val +
      ((T ⟨0, by omega⟩).val + 0)))))) := rfl

/-- The dual code of `hamming74` is the `[7, 3, 4]` simplex code, so `d⊥(hamming74) ≥ 4`. -/
theorem hamming74_dual_distance : hasDualDistanceAtLeast hamming74 4 := by
  intro T hT0 hdual
  -- Test orthogonality against the 4 basis codewords of `hamming74`:
  have he0 := hdual (hammingEncode ⟨1, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩)
    (hammingEncode_mem _ _ _ _)
  have he1 := hdual (hammingEncode ⟨0, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩)
    (hammingEncode_mem _ _ _ _)
  have he2 := hdual (hammingEncode ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨1, by omega⟩ ⟨0, by omega⟩)
    (hammingEncode_mem _ _ _ _)
  have he3 := hdual (hammingEncode ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨0, by omega⟩ ⟨1, by omega⟩)
    (hammingEncode_mem _ _ _ _)
  rw [dotNat7_expand] at he0 he1 he2 he3
  simp only [hammingEncode] at he0 he1 he2 he3
  rw [hammingWeight7_expand]
  have h0 := (T ⟨0, by omega⟩).isLt
  have h1 := (T ⟨1, by omega⟩).isLt
  have h2 := (T ⟨2, by omega⟩).isLt
  have h3 := (T ⟨3, by omega⟩).isLt
  have h4 := (T ⟨4, by omega⟩).isLt
  have h5 := (T ⟨5, by omega⟩).isLt
  have h6 := (T ⟨6, by omega⟩).isLt
  -- If all 7 coordinates were 0, then `T = vecZero 7`, contradiction!
  have hnotall0 : ¬ ((T ⟨0, by omega⟩).val = 0 ∧ (T ⟨1, by omega⟩).val = 0 ∧
      (T ⟨2, by omega⟩).val = 0 ∧ (T ⟨3, by omega⟩).val = 0 ∧
      (T ⟨4, by omega⟩).val = 0 ∧ (T ⟨5, by omega⟩).val = 0 ∧
      (T ⟨6, by omega⟩).val = 0) := by
    rintro ⟨z0, z1, z2, z3, z4, z5, z6⟩
    apply hT0; funext i; apply Fin.ext
    match i with
    | ⟨0, _⟩ => exact z0
    | ⟨1, _⟩ => exact z1
    | ⟨2, _⟩ => exact z2
    | ⟨3, _⟩ => exact z3
    | ⟨4, _⟩ => exact z4
    | ⟨5, _⟩ => exact z5
    | ⟨6, _⟩ => exact z6
    | ⟨k + 7, h⟩ => omega
  -- Fast 8-case split on the 3 information bits `(T 0, T 1, T 3)` (instant, <1ms):
  have h0c : (T ⟨0, by omega⟩).val = 0 ∨ (T ⟨0, by omega⟩).val = 1 := by omega
  have h1c : (T ⟨1, by omega⟩).val = 0 ∨ (T ⟨1, by omega⟩).val = 1 := by omega
  have h3c : (T ⟨3, by omega⟩).val = 0 ∨ (T ⟨3, by omega⟩).val = 1 := by omega
  rcases h0c with c0 | c0 <;> rcases h1c with c1 | c1 <;> rcases h3c with c3 | c3 <;> omega

/-- Unit vector `e₀ = (1, 0, 0, 0, 0, 0, 0) ∉ hamming74`. -/
def hammingShift : Fin 7 → Fin 2
  | ⟨0, _⟩ => ⟨1, by omega⟩
  | _ => ⟨0, by omega⟩

theorem hammingShift_not_mem : ¬ hamming74.mem hammingShift := by
  intro ⟨h0, _, _⟩
  simp [hammingShift] at h0

/-- **Concrete Non-Vacuity Witness (`[7, 4, 3]` Hamming Code)**:
    `Unif(hamming74)` and `Unif(hamming74 + e₀)` have `d_TV = 1` yet agree
    identically on EVERY marginal of size `≤ 3` on `{0, 1}⁷`. -/
theorem hamming74_obstruction {K : Type u} [OrderedField K]
    (F : (Fin 7 → Fin 2) → Prop)
    (hF : ∀ S, F S → hammingWeight S ≤ 3) :
    tvDist (cosetDist (K := K) hamming74 (vecZero 7))
           (cosetDist (K := K) hamming74 hammingShift) = 1 ∧
    (∀ S, F S → ∀ z,
      marginalProb (cosetDist (K := K) hamming74 (vecZero 7)) S z =
        marginalProb (cosetDist (K := K) hamming74 hammingShift) S z) :=
  coding_dual_distance_obstruction hamming74 hamming74_dual_distance
    hammingShift hammingShift_not_mem F hF

end HammingWitness

end AmbientGAN
