/-
Copyright (c) 2026 AmbientGAN Lean 4 Formalization.
Cross-Area Bridge I: AmbientGAN Masking ↔ Simplicial Complexes & Boolean Harmonic Analysis.
1. Walsh–Fourier characters `walshChar`, orthogonality (`walsh_orthogonality`),
   inversion (`walsh_inversion`), and Parseval's identity (`walsh_parseval`) on `{0, 1}^n`.
2. Exact marginal–Walsh identity (`walshHat_eq_marginal`) and the **Simplicial Walsh–Fourier
   Identifiability Characterization** (`simplicial_walsh_identifiability`): two distributions
   agree on all marginals in an observation hypergraph `F` iff their Walsh difference is
   supported outside the simplicial closure `Δ(F)`.
3. **Simplicial `f`-Vector TV Stability Theorem** (`simplicial_fvector_tv_stability`):
   for distributions with Walsh support in `Δ(F)`, the `2^n` factors in Parseval and
   Cauchy–Schwarz cancel identically, yielding
   `d_TV(p, q)² ≤ (|Δ(F)| - 1) · (max_{S ∈ F} d_TV(p|_S, q|_S))²`.
-/
import AmbientGAN.PatchModels

namespace AmbientGAN

section WalshFourier

variable {K : Type u} [OrderedField K]

/-- Single-bit Walsh character `(-1)^{t · x}` in `K`. -/
def walshBit (t x : Fin 2) : K :=
  if t.val = 1 ∧ x.val = 1 then -(1 : K) else 1

/-- Walsh character `χ_T(x) = (-1)^{⟨T, x⟩}` on `{0, 1}^n` (`Fin n → Fin 2`). -/
def walshChar {n : Nat} (T x : Fin n → Fin 2) : K :=
  finProd (fun i => walshBit (T i) (x i))

theorem walshBit_sq (t x : Fin 2) : walshBit (K := K) t x * walshBit t x = 1 := by
  unfold walshBit
  by_cases h : t.val = 1 ∧ x.val = 1
  · simp [h, neg_mul_neg, mul_one]
  · simp [h, mul_one]

theorem walshBit_abs (t x : Fin 2) : absVal (walshBit (K := K) t x) = 1 := by
  unfold walshBit
  by_cases h : t.val = 1 ∧ x.val = 1
  · simp only [h, and_self, ↓reduceIte, absVal_neg]; exact absVal_of_nonneg zero_le_one
  · simp only [h, ↓reduceIte]; exact absVal_of_nonneg zero_le_one

theorem walshChar_abs {n : Nat} (T x : Fin n → Fin 2) : absVal (walshChar (K := K) T x) = 1 := by
  unfold walshChar
  rw [absVal_finProd]
  calc finProd (fun i : Fin n => absVal (walshBit (K := K) (T i) (x i)))
      = finProd (fun _ : Fin n => (1 : K)) := finProd_congr (fun i => walshBit_abs (T i) (x i))
    _ = powK 1 n := finProd_const n 1
    _ = 1 := by
        clear T x
        induction n with
        | zero => rfl
        | succ k ih => rw [powK_succ, ih, mul_one]

theorem walshChar_zero_left {n : Nat} (x : Fin n → Fin 2) :
    walshChar (K := K) (fun _ => ⟨0, by omega⟩) x = 1 := by
  unfold walshChar walshBit
  simp only [Nat.zero_ne_one, false_and, ↓reduceIte]
  rw [finProd_const]
  clear x
  induction n with
  | zero => rfl
  | succ k ih => rw [powK_succ, ih, mul_one]

theorem walshChar_comm {n : Nat} (T x : Fin n → Fin 2) :
    walshChar (K := K) T x = walshChar x T := by
  unfold walshChar walshBit
  apply finProd_congr; intro i
  by_cases h : (T i).val = 1 ∧ (x i).val = 1
  · have h' : (x i).val = 1 ∧ (T i).val = 1 := ⟨h.2, h.1⟩
    simp [h]
  · have h' : ¬ ((x i).val = 1 ∧ (T i).val = 1) := fun ⟨a, b⟩ => h ⟨b, a⟩
    simp [h, h']

private theorem walshBit_sum (t u : Fin 2) :
    finSum (fun x : Fin 2 => walshBit (K := K) t x * walshBit u x) =
      if t = u then (1 + 1 : K) else 0 := by
  simp only [finSum_succ, finSum_zero, OrderedField.zero_add]
  match t, u with
  | ⟨0, _⟩, ⟨0, _⟩ => simp [walshBit, mul_one]
  | ⟨0, _⟩, ⟨1, _⟩ => simp [walshBit, mul_one, OrderedField.one_mul, OrderedField.add_neg_cancel]
  | ⟨1, _⟩, ⟨0, _⟩ => simp [walshBit, mul_one, OrderedField.add_neg_cancel]
  | ⟨1, _⟩, ⟨1, _⟩ => simp [walshBit, mul_one, neg_mul_neg]
  | ⟨n + 2, h⟩, _ => omega
  | _, ⟨n + 2, h⟩ => omega

/-- **Walsh Character Orthogonality**:
    `∑_{x ∈ {0,1}^n} χ_T(x) χ_U(x) = 2^n` if `T = U`, and `0` otherwise. -/
theorem walsh_orthogonality {n : Nat} (T U : Fin n → Fin 2) :
    imgSum (fun x : Fin n → Fin 2 => walshChar (K := K) T x * walshChar U x) =
      if (Classical.propDecidable (T = U)).decide then natCast (2 ^ n) else 0 := by
  have hprod : ∀ x : Fin n → Fin 2,
      walshChar (K := K) T x * walshChar U x =
        finProd (fun i => walshBit (K := K) (T i) (x i) * walshBit (U i) (x i)) := by
    intro x
    unfold walshChar
    induction n with
    | zero => exact mul_one (1 : K)
    | succ k ih =>
      simp only [finProd_succ]
      rw [← ih (fun i => T i.castSucc) (fun i => U i.castSucc) (fun i => x i.castSucc)]
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (walshBit (T (Fin.last k)) _),
          OrderedField.mul_comm (walshBit (T (Fin.last k)) _) (finProd _),
          OrderedField.mul_assoc (finProd _), ← OrderedField.mul_assoc (finProd _)]
  rw [imgSum_congr hprod,
      imgSum_finProd (fun i v => walshBit (K := K) (T i) v * walshBit (U i) v),
      finProd_congr (fun i => walshBit_sum (T i) (U i))]
  by_cases hTU : T = U
  · subst hTU
    simp only [decide_true, ↓reduceIte]
    rw [finProd_const, natCast_pow_two]
  · simp only [hTU, decide_false, Bool.false_eq_true, ↓reduceIte]
    have hex : ∃ i : Fin n, T i ≠ U i := by
      by_cases h : ∃ i : Fin n, T i ≠ U i
      · exact h
      · exfalso; apply hTU; funext i
        by_cases hi : T i = U i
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

/-- Walsh–Fourier coefficient `f̂(T) = ∑_{x ∈ {0,1}^n} f(x) χ_T(x)`. -/
def walshHat {n : Nat} (f : (Fin n → Fin 2) → K) (T : Fin n → Fin 2) : K :=
  imgSum (fun x => f x * walshChar T x)

theorem walshHat_sub {n : Nat} (f g : (Fin n → Fin 2) → K) (T : Fin n → Fin 2) :
    walshHat (fun x => f x - g x) T = walshHat f T - walshHat g T := by
  unfold walshHat
  rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
      ← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
      ← finSum_decodeImage_eq_imgSum (m := 1) (n := n), ← finSum_sub]
  exact finSum_congr (fun k => sub_mul _ _ _)

/-- **Walsh–Fourier Inversion**:
    `f(x) = (1 / 2^n) ∑_{T ∈ {0,1}^n} f̂(T) χ_T(x)`. -/
theorem walsh_inversion {n : Nat} (f : (Fin n → Fin 2) → K) (x : Fin n → Fin 2) :
    f x = imgSum (fun T => walshHat f T * walshChar T x) / natCast (2 ^ n) := by
  have hpos : (0 : K) < natCast (2 ^ n) := natCast_pos (Nat.pow_pos (by omega))
  have hne : (natCast (2 ^ n) : K) ≠ 0 := Ne.symm (ne_of_lt hpos)
  symm
  rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n) (fun T => walshHat f T * walshChar T x)]
  have h1 : finSum (fun kT : Fin (2 ^ n) =>
      walshHat f (decodeImage (m := 1) kT) * walshChar (decodeImage (m := 1) kT) x) =
      finSum (fun ky : Fin (2 ^ n) =>
        f (decodeImage (m := 1) ky) *
          imgSum (fun T => walshChar T (decodeImage (m := 1) ky) * walshChar T x)) := by
    calc finSum (fun kT : Fin (2 ^ n) =>
            walshHat f (decodeImage (m := 1) kT) * walshChar (decodeImage (m := 1) kT) x)
        = finSum (fun kT : Fin (2 ^ n) =>
            finSum (fun ky : Fin (2 ^ n) =>
              f (decodeImage (m := 1) ky) *
                walshChar (decodeImage (m := 1) kT) (decodeImage (m := 1) ky)) *
              walshChar (decodeImage (m := 1) kT) x) :=
          finSum_congr (fun kT => by
            unfold walshHat
            rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)])
      _ = finSum (fun kT : Fin (2 ^ n) =>
            finSum (fun ky : Fin (2 ^ n) =>
              f (decodeImage (m := 1) ky) *
                (walshChar (decodeImage (m := 1) kT) (decodeImage (m := 1) ky) *
                  walshChar (decodeImage (m := 1) kT) x))) :=
          finSum_congr (fun kT => by
            rw [← finSum_mul_right]
            exact finSum_congr (fun ky => OrderedField.mul_assoc _ _ _))
      _ = finSum (fun ky : Fin (2 ^ n) =>
            finSum (fun kT : Fin (2 ^ n) =>
              f (decodeImage (m := 1) ky) *
                (walshChar (decodeImage (m := 1) kT) (decodeImage (m := 1) ky) *
                  walshChar (decodeImage (m := 1) kT) x))) := finSum_swap _
      _ = finSum (fun ky : Fin (2 ^ n) =>
            f (decodeImage (m := 1) ky) *
              imgSum (fun T => walshChar T (decodeImage (m := 1) ky) * walshChar T x)) :=
          finSum_congr (fun ky => by
            rw [finSum_mul_left]
            exact congrArg (f (decodeImage (m := 1) ky) * ·)
              (finSum_decodeImage_eq_imgSum (m := 1) (n := n)
                (fun T => walshChar T (decodeImage (m := 1) ky) * walshChar T x)))
  rw [h1]
  have horth : ∀ ky : Fin (2 ^ n),
      imgSum (fun T => walshChar (K := K) T (decodeImage (m := 1) ky) * walshChar T x) =
        if ky = encodeImage (m := 1) x then natCast (2 ^ n) else 0 := by
    intro ky
    have hcomm : imgSum (fun T => walshChar (K := K) T (decodeImage (m := 1) ky) * walshChar T x) =
        imgSum (fun T => walshChar (K := K) (decodeImage (m := 1) ky) T * walshChar x T) :=
      imgSum_congr (fun T => by rw [walshChar_comm T (decodeImage (m := 1) ky), walshChar_comm T x])
    rw [hcomm, walsh_orthogonality]
    by_cases hky : ky = encodeImage (m := 1) x
    · subst hky; rw [decodeImage_encodeImage]; simp
    · have hne' : decodeImage (m := 1) ky ≠ x := by
        intro h; apply hky; rw [← h, encodeImage_decodeImage]
      simp [hky, hne']
  rw [finSum_congr (fun ky => by rw [horth ky]), finSum_single (encodeImage (m := 1) x)]
  · rw [decodeImage_encodeImage]; simp only [↓reduceIte]; exact mul_div_cancel_right (f x) hne
  · intro ky hky; simp [hky, mul_zero]

/-- **Parseval's Identity on `{0, 1}^n`**:
    `∑_x f(x)² = (1 / 2^n) ∑_T f̂(T)²`. -/
theorem walsh_parseval {n : Nat} (f : (Fin n → Fin 2) → K) :
    imgSum (fun x => f x * f x) =
      imgSum (fun T => walshHat f T * walshHat f T) / natCast (2 ^ n) := by
  have h1 : imgSum (fun x => f x * f x) =
      imgSum (fun x => f x * (imgSum (fun T => walshHat f T * walshChar T x) / natCast (2 ^ n))) :=
    imgSum_congr (fun x => by rw [← walsh_inversion f x])
  rw [h1, ← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
      ← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
  have h2 : finSum (fun kx : Fin (2 ^ n) =>
      f (decodeImage (m := 1) kx) *
        (imgSum (fun T => walshHat f T * walshChar T (decodeImage (m := 1) kx)) / natCast (2 ^ n))) =
      finSum (fun kT : Fin (2 ^ n) =>
        walshHat f (decodeImage (m := 1) kT) * walshHat f (decodeImage (m := 1) kT)) / natCast (2 ^ n) := by
    rw [OrderedField.div_eq_mul_inv (finSum (fun kT => _)) (natCast (2 ^ n) : K), ← finSum_mul_right]
    have hpush : finSum (fun kx : Fin (2 ^ n) =>
        f (decodeImage (m := 1) kx) *
          (imgSum (fun T => walshHat f T * walshChar T (decodeImage (m := 1) kx)) / natCast (2 ^ n))) =
        finSum (fun kx : Fin (2 ^ n) =>
          f (decodeImage (m := 1) kx) *
            finSum (fun kT : Fin (2 ^ n) =>
              walshHat f (decodeImage (m := 1) kT) *
                walshChar (decodeImage (m := 1) kT) (decodeImage (m := 1) kx))) * (natCast (2 ^ n) : K)⁻¹ := by
      rw [← finSum_mul_right]
      apply finSum_congr; intro kx
      rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
          OrderedField.div_eq_mul_inv _ (natCast (2 ^ n) : K), OrderedField.mul_assoc]
    rw [hpush, finSum_mul_right]
    congr 1
    calc finSum (fun kx : Fin (2 ^ n) =>
            f (decodeImage (m := 1) kx) *
              finSum (fun kT : Fin (2 ^ n) =>
                walshHat f (decodeImage (m := 1) kT) *
                  walshChar (decodeImage (m := 1) kT) (decodeImage (m := 1) kx)))
        = finSum (fun kx : Fin (2 ^ n) =>
            finSum (fun kT : Fin (2 ^ n) =>
              walshHat f (decodeImage (m := 1) kT) *
                (f (decodeImage (m := 1) kx) *
                  walshChar (decodeImage (m := 1) kT) (decodeImage (m := 1) kx)))) :=
          finSum_congr (fun kx => by
            rw [← finSum_mul_left]
            exact finSum_congr (fun kT => by
              rw [← OrderedField.mul_assoc,
                  OrderedField.mul_comm (f (decodeImage (m := 1) kx)) (walshHat f _),
                  OrderedField.mul_assoc]))
      _ = finSum (fun kT : Fin (2 ^ n) =>
            finSum (fun kx : Fin (2 ^ n) =>
              walshHat f (decodeImage (m := 1) kT) *
                (f (decodeImage (m := 1) kx) *
                  walshChar (decodeImage (m := 1) kT) (decodeImage (m := 1) kx)))) := finSum_swap _
      _ = finSum (fun kT : Fin (2 ^ n) =>
            walshHat f (decodeImage (m := 1) kT) * walshHat f (decodeImage (m := 1) kT)) :=
          finSum_congr (fun kT => by
            rw [finSum_mul_left]
            exact congrArg (walshHat f (decodeImage (m := 1) kT) * ·)
              (finSum_decodeImage_eq_imgSum (m := 1) (n := n)
                (fun x => f x * walshChar (decodeImage (m := 1) kT) x)))
  exact h2

end WalshFourier

section SimplicialIdentifiability

variable {K : Type u} [OrderedField K]

/-- Subset inclusion `T ⊆ S` for binary mask indicators `T, S : Fin n → Fin 2`. -/
def subMask {n : Nat} (T S : Fin n → Fin 2) : Prop :=
  ∀ i : Fin n, (T i).val = 1 → (S i).val = 1

/-- Simplicial closure `Δ(F) = {T : ∃ S ∈ F, T ⊆ S}` of an observation hypergraph `F`. -/
def simplicialClosure {n : Nat} (F : (Fin n → Fin 2) → Prop) (T : Fin n → Fin 2) : Prop :=
  ∃ S, F S ∧ subMask T S

/-- Masking operator: zero out all coordinates outside `S`. -/
def restrictMask {n : Nat} (S x : Fin n → Fin 2) : Fin n → Fin 2 :=
  fun i => if (S i).val = 1 then x i else ⟨0, by omega⟩

/-- Observed marginal probability `p|_S(z) = ∑_{x : x|_S = z} p(x)`. -/
noncomputable def marginalProb {n : Nat} (p : FinDist K (2 ^ n)) (S z : Fin n → Fin 2) : K :=
  imgSum (fun x =>
    if (Classical.propDecidable (restrictMask S x = z)).decide then
      p.prob (encodeImage (m := 1) x)
    else 0)

theorem walshChar_restrictMask {n : Nat} {T S : Fin n → Fin 2} (hTS : subMask T S)
    (x : Fin n → Fin 2) :
    walshChar (K := K) T (restrictMask S x) = walshChar T x := by
  unfold walshChar walshBit restrictMask
  apply finProd_congr; intro i
  by_cases hT : (T i).val = 1
  · have hS : (S i).val = 1 := hTS i hT
    simp [hT, hS]
  · simp [hT]

/-- **Marginal–Walsh Identity**: if `T ⊆ S`, then the Walsh coefficient `p̂(T)` depends
    ONLY on the observed marginal `p|_S`: `p̂(T) = ∑_z p|_S(z) χ_T(z)`. -/
theorem walshHat_eq_marginal {n : Nat} (p : FinDist K (2 ^ n)) {T S : Fin n → Fin 2}
    (hTS : subMask T S) :
    walshHat (fun x => p.prob (encodeImage (m := 1) x)) T =
      imgSum (fun z => marginalProb p S z * walshChar T z) := by
  unfold walshHat marginalProb
  rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
      ← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
  symm
  calc finSum (fun kz : Fin (2 ^ n) =>
          imgSum (fun x =>
            if (Classical.propDecidable (restrictMask S x = decodeImage (m := 1) kz)).decide then
              p.prob (encodeImage (m := 1) x)
            else 0) * walshChar T (decodeImage (m := 1) kz))
      = finSum (fun kz : Fin (2 ^ n) =>
          finSum (fun kx : Fin (2 ^ n) =>
            (if (Classical.propDecidable (restrictMask S (decodeImage (m := 1) kx) = decodeImage (m := 1) kz)).decide then
              p.prob (encodeImage (m := 1) (decodeImage (m := 1) kx))
            else 0) * walshChar T (decodeImage (m := 1) kz))) :=
        finSum_congr (fun kz => by
          rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n), ← finSum_mul_right])
    _ = finSum (fun kx : Fin (2 ^ n) =>
          finSum (fun kz : Fin (2 ^ n) =>
            (if (Classical.propDecidable (restrictMask S (decodeImage (m := 1) kx) = decodeImage (m := 1) kz)).decide then
              p.prob (encodeImage (m := 1) (decodeImage (m := 1) kx))
            else 0) * walshChar T (decodeImage (m := 1) kz))) := finSum_swap _
    _ = finSum (fun kx : Fin (2 ^ n) =>
          p.prob (encodeImage (m := 1) (decodeImage (m := 1) kx)) *
            walshChar T (decodeImage (m := 1) kx)) :=
        finSum_congr (fun kx => by
          rw [finSum_single (encodeImage (m := 1) (restrictMask S (decodeImage (m := 1) kx)))]
          · rw [decodeImage_encodeImage, walshChar_restrictMask hTS]
            simp
          · intro kz hkz
            have hne : restrictMask S (decodeImage (m := 1) kx) ≠ decodeImage (m := 1) kz := by
              intro h; apply hkz; rw [h, encodeImage_decodeImage]
            simp [hne, zero_mul])

/-- **Theorem 1 (Simplicial Walsh–Fourier Identifiability Characterization)**:
    For ANY observation hypergraph `F` generating simplicial complex `Δ(F)`, two
    distributions `p, q` on `{0, 1}^n` have identical marginals on all `S ∈ F`
    **if and only if** `walshHat (p - q) T = 0` for every face `T ∈ Δ(F)`. -/
theorem simplicial_walsh_identifiability {n : Nat}
    (F : (Fin n → Fin 2) → Prop) (p q : FinDist K (2 ^ n)) :
    (∀ S, F S → ∀ z, marginalProb p S z = marginalProb q S z) ↔
    (∀ T, simplicialClosure F T →
      walshHat (fun x => p.prob (encodeImage (m := 1) x) - q.prob (encodeImage (m := 1) x)) T = 0) := by
  constructor
  · intro hmarg T ⟨S, hFS, hTS⟩
    rw [walshHat_sub, walshHat_eq_marginal p hTS, walshHat_eq_marginal q hTS]
    have hEq : imgSum (fun z => marginalProb p S z * walshChar T z) =
        imgSum (fun z => marginalProb q S z * walshChar T z) :=
      imgSum_congr (fun z => by rw [hmarg S hFS z])
    rw [hEq, sub_self]
  · intro hwalsh S hFS z
    -- Show marginalProb p S z - marginalProb q S z = 0 via Walsh inversion on d_S(z) := p|_S(z) - q|_S(z)!
    let dS : (Fin n → Fin 2) → K := fun w => marginalProb p S w - marginalProb q S w
    have hdS_zero : ∀ T, walshHat dS T = 0 := by
      intro T
      -- Note dS w = 0 whenever w ≠ restrictMask S w!
      -- Split T into T_in = restrictMask S T (⊆ S) and T_out:
      -- Actually, for ANY T, walshChar T w = walshChar (restrictMask S T) w whenever w = restrictMask S w!
      have hchar_eq : ∀ w, dS w * walshChar T w = dS w * walshChar (restrictMask S T) w := by
        intro w
        by_cases hw : restrictMask S w = w
        · congr 1
          rw [← hw, walshChar_comm T (restrictMask S w), walshChar_comm (restrictMask S T) (restrictMask S w)]
          unfold walshChar walshBit restrictMask
          apply finProd_congr; intro i
          by_cases hS : (S i).val = 1 <;> simp [hS]
        · -- Both marginalProb p S w and marginalProb q S w are 0!
          have h0 : ∀ r : FinDist K (2 ^ n), marginalProb r S w = 0 := by
            intro r
            unfold marginalProb
            rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
            calc finSum (fun kx : Fin (2 ^ n) =>
                    if (Classical.propDecidable (restrictMask S (decodeImage (m := 1) kx) = w)).decide then
                      r.prob (encodeImage (m := 1) (decodeImage (m := 1) kx))
                    else 0)
                = finSum (fun _ : Fin (2 ^ n) => (0 : K)) := finSum_congr (fun kx => by
                    have hne : restrictMask S (decodeImage (m := 1) kx) ≠ w := by
                      intro heq; apply hw
                      rw [← heq]
                      funext i; unfold restrictMask
                      by_cases hS : (S i).val = 1 <;> simp [hS]
                    simp [hne])
              _ = 0 := finSum_zero_fn _
          have hd0 : dS w = 0 := by show marginalProb p S w - marginalProb q S w = 0; rw [h0 p, h0 q, sub_self]
          rw [hd0, zero_mul, zero_mul]
      have hTsub : subMask (restrictMask S T) S := by
        intro i hi; unfold restrictMask at hi
        by_cases hS : (S i).val = 1
        · exact hS
        · simp [hS] at hi
      unfold walshHat
      rw [imgSum_congr hchar_eq]
      show imgSum (fun w => (marginalProb p S w - marginalProb q S w) * walshChar (restrictMask S T) w) = 0
      rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
      have hsplit : finSum (fun kw : Fin (2 ^ n) =>
            (marginalProb p S (decodeImage (m := 1) kw) - marginalProb q S (decodeImage (m := 1) kw)) *
              walshChar (restrictMask S T) (decodeImage (m := 1) kw)) =
          imgSum (fun w => marginalProb p S w * walshChar (restrictMask S T) w) -
          imgSum (fun w => marginalProb q S w * walshChar (restrictMask S T) w) := by
        rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
            ← finSum_decodeImage_eq_imgSum (m := 1) (n := n), ← finSum_sub]
        exact finSum_congr (fun kw => sub_mul _ _ _)
      rw [hsplit, ← walshHat_eq_marginal p hTsub, ← walshHat_eq_marginal q hTsub,
          ← walshHat_sub]
      exact hwalsh (restrictMask S T) ⟨S, hFS, hTsub⟩
    have hinv := walsh_inversion dS z
    have hsum0 : imgSum (fun T => walshHat dS T * walshChar T z) = 0 := by
      rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
      calc finSum (fun kT : Fin (2 ^ n) => walshHat dS (decodeImage (m := 1) kT) * walshChar (decodeImage (m := 1) kT) z)
          = finSum (fun _ : Fin (2 ^ n) => (0 : K)) :=
            finSum_congr (fun kT => by rw [hdS_zero, zero_mul])
        _ = 0 := finSum_zero_fn _
    rw [hsum0, zero_div] at hinv
    have hadd : (marginalProb p S z - marginalProb q S z) + marginalProb q S z = 0 + marginalProb q S z :=
      congrArg (· + marginalProb q S z) hinv
    rw [sub_add_cancel, OrderedField.zero_add] at hadd
    exact hadd

/-- Number of nonempty faces `T ≠ 0` in the simplicial closure `Δ(F)` (i.e. `|Δ(F)| - 1`). -/
noncomputable def nonemptyFaceCount {n : Nat} (F : (Fin n → Fin 2) → Prop) : K :=
  imgSum (fun T : Fin n → Fin 2 =>
    if (Classical.propDecidable (T ≠ (fun _ => ⟨0, by omega⟩) ∧ simplicialClosure F T)).decide then
      (1 : K)
    else 0)

/-- **Theorem 2 (Simplicial `f`-Vector Total-Variation Stability Bound)**:
    Let `F` be an observation hypergraph generating simplicial complex `Δ(F)` with
    `|Δ(F)| - 1 = nonemptyFaceCount F`. For ANY two distributions `p, q` on `{0, 1}^n`
    whose Walsh–Fourier difference is supported inside `Δ(F)`, if every observed marginal
    satisfies `d_TV(p|_S, q|_S) ≤ η` (i.e. `∑_z |p|_S(z) - q|_S(z)| ≤ 2η`), then
    `d_TV(p, q)² ≤ (|Δ(F)| - 1) · η²`.
    Notice that the `2^n` factors from Parseval and Cauchy–Schwarz cancel identically! -/
theorem simplicial_fvector_tv_stability {n : Nat}
    (F : (Fin n → Fin 2) → Prop) (p q : FinDist K (2 ^ n))
    (hsupp : ∀ T, ¬ simplicialClosure F T →
      walshHat (fun x => p.prob (encodeImage (m := 1) x) - q.prob (encodeImage (m := 1) x)) T = 0)
    {η : K} (hη : 0 ≤ η)
    (hmarg : ∀ S, F S →
      imgSum (fun z => absVal (marginalProb p S z - marginalProb q S z)) ≤ (1 + 1) * η) :
    tvDist p q * tvDist p q ≤ nonemptyFaceCount (K := K) F * (η * η) := by
  have h2n_pos : (0 : K) < natCast (2 ^ n) := natCast_pos (Nat.pow_pos (by omega))
  have h2n_ne : (natCast (2 ^ n) : K) ≠ 0 := Ne.symm (ne_of_lt h2n_pos)
  let diff : (Fin n → Fin 2) → K :=
    fun x => p.prob (encodeImage (m := 1) x) - q.prob (encodeImage (m := 1) x)
  -- Step 1: Bound (walshHat diff T)² for every T
  have hhat_sq : ∀ T : Fin n → Fin 2,
      walshHat diff T * walshHat diff T ≤
        (if (Classical.propDecidable (T ≠ (fun _ => ⟨0, by omega⟩) ∧ simplicialClosure F T)).decide
          then (1 : K) else 0) * (((1 + 1) * η) * ((1 + 1) * η)) := by
    intro T
    by_cases hT0 : T = fun _ => ⟨0, by omega⟩
    · -- T = 0: walshHat diff 0 = ∑ p - ∑ q = 1 - 1 = 0!
      have h0 : walshHat diff T = 0 := by
        subst hT0
        unfold walshHat diff
        rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
        have h1 : finSum (fun k : Fin (2 ^ n) =>
              (p.prob (encodeImage (m := 1) (decodeImage (m := 1) k)) -
               q.prob (encodeImage (m := 1) (decodeImage (m := 1) k))) *
              walshChar (fun _ => ⟨0, by omega⟩) (decodeImage (m := 1) k)) =
            finSum p.prob - finSum q.prob := by
          rw [← finSum_sub]
          apply finSum_congr; intro k
          rw [encodeImage_decodeImage, walshChar_zero_left, mul_one]
        rw [h1, p.sum_one, q.sum_one, sub_self]
      rw [h0, zero_mul]
      simp [hT0, zero_mul, OrderedField.le_refl]
    · by_cases hTD : simplicialClosure F T
      · have hcond : T ≠ (fun _ => ⟨0, by omega⟩) ∧ simplicialClosure F T := ⟨hT0, hTD⟩
        have hdec : (Classical.propDecidable (T ≠ (fun _ => ⟨0, by omega⟩) ∧ simplicialClosure F T)).decide = true :=
          @decide_eq_true _ (Classical.propDecidable _) hcond
        rw [if_pos hdec, OrderedField.one_mul]
        obtain ⟨S, hFS, hTS⟩ := hTD
        have habs : absVal (walshHat diff T) ≤ (1 + 1) * η := by
          have h1 : walshHat diff T =
              imgSum (fun z => (marginalProb p S z - marginalProb q S z) * walshChar T z) := by
            unfold diff
            rw [walshHat_sub, walshHat_eq_marginal p hTS, walshHat_eq_marginal q hTS]
            rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
                ← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
                ← finSum_decodeImage_eq_imgSum (m := 1) (n := n), ← finSum_sub]
            exact finSum_congr (fun k => (sub_mul _ _ _).symm)
          rw [h1, ← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
          have h2 : absVal (finSum (fun k : Fin (2 ^ n) =>
              (marginalProb p S (decodeImage (m := 1) k) -
               marginalProb q S (decodeImage (m := 1) k)) * walshChar T (decodeImage (m := 1) k))) ≤
              imgSum (fun z => absVal (marginalProb p S z - marginalProb q S z)) := by
            rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
            exact OrderedField.le_trans _ _ _ (absVal_finSum_le _)
              (finSum_le_finSum (fun k => by
                rw [absVal_mul, walshChar_abs, mul_one]; exact OrderedField.le_refl _))
          exact OrderedField.le_trans _ _ _ h2 (hmarg S hFS)
        rw [← absVal_sq (walshHat diff T)]
        exact mul_le_mul habs habs (absVal_nonneg _)
          (OrderedField.mul_nonneg _ _ (le_of_lt two_pos) hη)
      · rw [hsupp T hTD, zero_mul]
        have hnot : ¬ (T ≠ (fun _ => ⟨0, by omega⟩) ∧ simplicialClosure F T) := fun h => hTD h.2
        have hdec : (Classical.propDecidable (T ≠ (fun _ => ⟨0, by omega⟩) ∧ simplicialClosure F T)).decide = false :=
          @decide_eq_false _ (Classical.propDecidable _) hnot
        rw [if_neg (by rw [hdec]; exact Bool.false_ne_true), zero_mul]
        exact OrderedField.le_refl 0
  -- Step 2: Sum over T and apply Parseval + Cauchy-Schwarz!
  have hsum_hat : imgSum (fun T => walshHat diff T * walshHat diff T) ≤
      nonemptyFaceCount (K := K) F * (((1 + 1) * η) * ((1 + 1) * η)) := by
    unfold nonemptyFaceCount
    rw [← imgSum_mul_right, ← finSum_decodeImage_eq_imgSum (m := 1) (n := n),
        ← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
    exact finSum_le_finSum (fun kT => hhat_sq (decodeImage (m := 1) kT))
  have hl2 : l2NormSq (fun k : Fin (2 ^ n) => p.prob k - q.prob k) ≤
      (nonemptyFaceCount (K := K) F * (((1 + 1) * η) * ((1 + 1) * η))) / natCast (2 ^ n) := by
    unfold l2NormSq
    have hEq : finSum (fun k : Fin (2 ^ n) => (p.prob k - q.prob k) * (p.prob k - q.prob k)) =
        imgSum (fun x => diff x * diff x) := by
      rw [← finSum_decodeImage_eq_imgSum (m := 1) (n := n)]
      exact finSum_congr (fun k => by unfold diff; rw [encodeImage_decodeImage])
    rw [hEq, walsh_parseval diff]
    exact div_le_div_of_nonneg_right hsum_hat h2n_pos
  have hcs : ((1 + 1) * tvDist p q) * ((1 + 1) * tvDist p q) ≤
      nonemptyFaceCount (K := K) F * (((1 + 1) * η) * ((1 + 1) * η)) := by
    rw [two_mul_tvDist]
    have h1 := l1_sq_le_n_mul_l2_sq (fun k : Fin (2 ^ n) => p.prob k - q.prob k)
    have h2 := mul_le_mul_of_nonneg_left hl2 (le_of_lt h2n_pos)
    have hrhs : natCast (2 ^ n) *
        ((nonemptyFaceCount (K := K) F * (((1 + 1) * η) * ((1 + 1) * η))) / natCast (2 ^ n)) =
        nonemptyFaceCount (K := K) F * (((1 + 1) * η) * ((1 + 1) * η)) := by
      rw [OrderedField.mul_comm, div_mul_cancel _ h2n_ne]
    rw [hrhs] at h2
    exact OrderedField.le_trans _ _ _ h1 h2
  -- Cancel factor (1 + 1) * (1 + 1) > 0 from both sides!
  have h4pos : (0 : K) < (1 + 1) * (1 + 1) := mul_pos two_pos two_pos
  have h4ne : ((1 + 1 : K) * (1 + 1)) ≠ 0 := Ne.symm (ne_of_lt h4pos)
  have hlhs_f : ((1 + 1) * tvDist p q) * ((1 + 1) * tvDist p q) =
      ((1 + 1) * (1 + 1)) * (tvDist p q * tvDist p q) := by
    rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc (tvDist p q),
        OrderedField.mul_comm (tvDist p q) (1 + 1), OrderedField.mul_assoc (1 + 1),
        ← OrderedField.mul_assoc (1 + 1)]
  have hrhs_f : nonemptyFaceCount (K := K) F * (((1 + 1) * η) * ((1 + 1) * η)) =
      ((1 + 1) * (1 + 1)) * (nonemptyFaceCount (K := K) F * (η * η)) := by
    have hη2 : ((1 + 1) * η) * ((1 + 1) * η) = ((1 + 1) * (1 + 1)) * (η * η) := by
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc η,
          OrderedField.mul_comm η (1 + 1), OrderedField.mul_assoc (1 + 1),
          ← OrderedField.mul_assoc (1 + 1)]
    rw [hη2, ← OrderedField.mul_assoc,
        OrderedField.mul_comm (nonemptyFaceCount (K := K) F) ((1 + 1) * (1 + 1)),
        OrderedField.mul_assoc]
  rw [hlhs_f, hrhs_f] at hcs
  have hmul := mul_le_mul_of_nonneg_left hcs (le_of_lt (inv_pos h4pos))
  rw [← OrderedField.mul_assoc ((1 + 1) * (1 + 1))⁻¹ ((1 + 1) * (1 + 1)) (tvDist p q * tvDist p q),
      ← OrderedField.mul_assoc ((1 + 1) * (1 + 1))⁻¹ ((1 + 1) * (1 + 1)) (nonemptyFaceCount (K := K) F * (η * η)),
      inv_mul_cancel h4ne, OrderedField.one_mul, OrderedField.one_mul] at hmul
  exact hmul

end SimplicialIdentifiability

end AmbientGAN
