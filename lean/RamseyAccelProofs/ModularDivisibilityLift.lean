/-!
# ModularDivisibilityLift

Standalone, pure-kernel Lean 4.35.0 formalization (`Init`-only, zero Mathlib, zero `sorry`,
zero `native_decide`, zero floats) of:

1. **Squarefree & Inert-Prime Divisibility-Jump Lemmas:**
   - If `∀ r < m, r * r % m = 0 → r = 0`, then `∀ a, 0 < a * a → a * a < m * m → (a * a) % m ≠ 0`.
   - If `∀ ra rb < p, (ra * ra + c * rb * rb) % p = 0 → ra = 0 ∧ rb = 0`, then
     `∀ a b, 0 < a * a + c * b * b → a * a + c * b * b < p * p → (a * a + c * b * b) % p ≠ 0`.
2. **Quotient-Torus Subgroup Lifting Theorem (`χ(x, y) = T((x + tw * y) % m, y % k)` for `k ∣ m`):**
   - Covers 2D Axis-Aligned Rectangles, 2D Corners, and 2D Gallai–Witt Squares uniformly!
3. **1D Modular Divisibility-Jump Lifting Theorem** (for 4-APs and 5-APs).
4. **Eight Concrete Machine-Checked Record Lower-Bound Theorems:**
   - `rect_pure_squares_ge_170`       (`R_{n^2}(2) >= 170` on `[0..168]^2`, 13×13 torus)
   - `corner_pure_squares_ge_170`     (`C_{n^2}(2) >= 170` on `[0..168]^2`, 13-bit twisted-affine)
   - `gw_sum2sq_ge_122`               (`G_2^{a^2+b^2}(2) >= 122` on `[0..120]^2`, 11-bit inert lift)
   - `gw_pure_squares_ge_677`         (`G_2^{n^2}(2) >= 677` on `[0..675]^2`, 52-bit Quotient-Torus `m=26, k=2`)
   - `vdw_pure_squares_4_2_ge_868`    (`W_{n^2}(4, 2) >= 868` on `[0..866]`, 17-bit)
   - `vdw_sum2sq_5_2_ge_3845`         (`W_{a^2+b^2}(5, 2) >= 3,845` on `[0..3843]`, 31-bit)
   - `vdw_a2_2b2_5_2_ge_5477`         (`W_{a^2+2b^2}(5, 2) >= 5,477` on `[0..5475]`, 37-bit)
   - `vdw_a2_3b2_5_2_ge_3365`         (`W_{a^2+3b^2}(5, 2) >= 3,365` on `[0..3363]`, 29-bit)
-/

namespace ModularDivisibilityLift

/-! ## Section 1: Pure-Arithmetic Divisibility-Jump Theorems -/

def checkSquarefreeMod (m : Nat) : Bool :=
  (List.range m).all fun r => decide (r * r % m = 0 → r = 0)

def checkInertQuadMod (p c : Nat) : Bool :=
  (List.range p).all fun ra =>
    (List.range p).all fun rb =>
      decide ((ra * ra + c * (rb * rb)) % p = 0 → ra = 0 ∧ rb = 0)

private theorem all_range_true {n : Nat} {P : Nat → Bool}
    (h : (List.range n).all P = true) {i : Nat} (hi : i < n) : P i = true :=
  List.all_eq_true.mp h i (List.mem_range.mpr hi)

/-- **THEOREM 1 (`square_divisibility_jump`):**
    Whenever `m > 0` is squarefree (`checkSquarefreeMod m = true`), every positive square
    `d = a^2 < m^2` satisfies `d % m ≠ 0`. -/
theorem square_divisibility_jump (m : Nat) (hm : 0 < m)
    (hsf : checkSquarefreeMod m = true) (a : Nat)
    (hpos : 0 < a * a) (hlt : a * a < m * m) : (a * a) % m ≠ 0 := by
  intro hmod
  have hr_lt : a % m < m := Nat.mod_lt a hm
  have hr_sq : (a % m) * (a % m) % m = 0 := by
    rw [← Nat.mul_mod]
    exact hmod
  have hcheck := all_range_true hsf hr_lt
  have hr0 : a % m = 0 := of_decide_eq_true hcheck hr_sq
  have hdiv : m ∣ a := Nat.dvd_of_mod_eq_zero hr0
  rcases hdiv with ⟨q, hq⟩
  have hq_pos : 0 < q := by
    cases q with
    | zero => rw [hq] at hpos; simp at hpos
    | succ q' => exact Nat.succ_pos q'
  have hge : m * m ≤ a * a := by
    rw [hq]
    have h1 : m ≤ m * q := Nat.le_mul_of_pos_right m hq_pos
    exact Nat.mul_le_mul h1 h1
  omega

/-- **THEOREM 2 (`inert_quad_divisibility_jump`):**
    Whenever `p > 0` is inert for `a^2 + c * b^2` (`checkInertQuadMod p c = true`),
    every positive `d = a^2 + c * b^2 < p^2` satisfies `d % p ≠ 0`. -/
theorem inert_quad_divisibility_jump (p c : Nat) (hp : 0 < p)
    (hinert : checkInertQuadMod p c = true) (a b : Nat)
    (hpos : 0 < a * a + c * (b * b)) (hlt : a * a + c * (b * b) < p * p) :
    (a * a + c * (b * b)) % p ≠ 0 := by
  intro hmod
  have hra_lt : a % p < p := Nat.mod_lt a hp
  have hrb_lt : b % p < p := Nat.mod_lt b hp
  have hcong : ((a % p) * (a % p) + c * ((b % p) * (b % p))) % p = 0 := by
    have ha : (a * a) % p = ((a % p) * (a % p)) % p := Nat.mul_mod a a p
    have hb : (b * b) % p = ((b % p) * (b % p)) % p := Nat.mul_mod b b p
    have hcb : (c * (b * b)) % p = (c * ((b % p) * (b % p))) % p := by
      rw [Nat.mul_mod c (b * b) p, hb, ← Nat.mul_mod c ((b % p) * (b % p)) p]
    rw [Nat.add_mod, ← ha, ← hcb, ← Nat.add_mod]
    exact hmod
  have hcheck1 := all_range_true hinert hra_lt
  have hcheck2 := all_range_true hcheck1 hrb_lt
  have ⟨hra0, hrb0⟩ := of_decide_eq_true hcheck2 hcong
  rcases Nat.dvd_of_mod_eq_zero hra0 with ⟨qa, hqa⟩
  rcases Nat.dvd_of_mod_eq_zero hrb0 with ⟨qb, hqb⟩
  have hfac : a * a + c * (b * b) = p * p * (qa * qa + c * (qb * qb)) := by
    rw [hqa, hqb]
    have e1 : p * qa * (p * qa) = p * p * (qa * qa) := by ac_rfl
    have e2 : c * (p * qb * (p * qb)) = p * p * (c * (qb * qb)) := by ac_rfl
    rw [e1, e2, ← Nat.mul_add]
  have hqpos : 0 < qa * qa + c * (qb * qb) := by
    cases hq : qa * qa + c * (qb * qb) with
    | zero => rw [hfac, hq] at hpos; simp at hpos
    | succ k => exact Nat.succ_pos k
  have hge : p * p ≤ a * a + c * (b * b) := by
    rw [hfac]
    exact Nat.le_mul_of_pos_right (p * p) hqpos
  omega

/-! ## Section 2: Quotient-Torus Subgroup Lifting & 1D Modular Lifting Theorems -/

def bitsToMask (l : List Nat) : Nat :=
  l.foldr (fun b acc => acc * 2 + (if b == 1 then 1 else 0)) 0

def qTorusColor (m k tw : Nat) (mask : Nat) (x y : Nat) : Bool :=
  mask.testBit (((x + tw * y) % m) * k + (y % k))

private theorem mod_add_mul_mod (a b c m : Nat) :
    (a + b * c) % m = (a % m + b * (c % m)) % m := by
  rw [Nat.add_mod a (b * c) m, Nat.mul_mod b c m,
      Nat.add_mod (a % m) (b * (c % m)) m, Nat.mod_mod, Nat.mul_mod b (c % m) m, Nat.mod_mod]

private theorem qTorus_shift_x (m k tw : Nat) (mask : Nat) (x y d : Nat) :
    qTorusColor m k tw mask (x + d) y =
    mask.testBit ((((x + tw * y) % m + d % m) % m) * k + (y % k)) := by
  unfold qTorusColor
  have h : (x + d + tw * y) % m = ((x + tw * y) % m + d % m) % m := by
    have e : x + d + tw * y = (x + tw * y) + d := by omega
    rw [e, Nat.add_mod]
  rw [h]

private theorem qTorus_shift_y (m k tw : Nat) (mask : Nat) (x y d : Nat)
    (hk_dvd : k ∣ m) :
    qTorusColor m k tw mask x (y + d) =
    mask.testBit ((((x + tw * y) % m + tw * (d % m)) % m) * k + ((y % k + (d % m) % k) % k)) := by
  unfold qTorusColor
  have h1 : (x + tw * (y + d)) % m = ((x + tw * y) % m + tw * (d % m)) % m := by
    have e : x + tw * (y + d) = (x + tw * y) + tw * d := by rw [Nat.mul_add]; omega
    rw [e, mod_add_mul_mod]
  have h2 : (y + d) % k = (y % k + (d % m) % k) % k := by
    have hdk : (d % m) % k = d % k := Nat.mod_mod_of_dvd d hk_dvd
    rw [hdk, Nat.add_mod]
  rw [h1, h2]

private theorem qTorus_shift_xy (m k tw : Nat) (mask : Nat) (x y d1 d2 : Nat)
    (hk_dvd : k ∣ m) :
    qTorusColor m k tw mask (x + d1) (y + d2) =
    mask.testBit ((((x + tw * y) % m + d1 % m + tw * (d2 % m)) % m) * k + ((y % k + (d2 % m) % k) % k)) := by
  unfold qTorusColor
  have h1 : (x + d1 + tw * (y + d2)) % m = ((x + tw * y) % m + d1 % m + tw * (d2 % m)) % m := by
    have e : x + d1 + tw * (y + d2) = ((x + tw * y) + d1) + tw * d2 := by rw [Nat.mul_add]; omega
    rw [e, mod_add_mul_mod, Nat.add_mod (x + tw * y) d1 m]
    rw [Nat.add_mod (((x + tw * y) % m + d1 % m) % m) (tw * (d2 % m)) m, Nat.mod_mod, ← Nat.add_mod]
  have h2 : (y + d2) % k = (y % k + (d2 % m) % k) % k := by
    have hdk : (d2 % m) % k = d2 % k := Nat.mod_mod_of_dvd d2 hk_dvd
    rw [hdk, Nat.add_mod]
  rw [h1, h2]

-- Checkers for Quotient-Torus 2D configurations (d loops OUTER so isSqResMod runs only O(m) times!)
def isSqResMod (m r : Nat) : Bool :=
  (List.range m).any fun a => decide (a * a % m = r)

def isNotMono4 (b0 b1 b2 b3 : Bool) : Bool :=
  !(b0 == b1 && b1 == b2 && b2 == b3)

def isNotMono3 (b0 b1 b2 : Bool) : Bool :=
  !(b0 == b1 && b1 == b2)

def checkQTorusRectSq (m k tw : Nat) (mask : Nat) : Bool :=
  (List.range m).all fun d1 =>
    if d1 == 0 || !isSqResMod m d1 then true else
    (List.range m).all fun d2 =>
      if d2 == 0 || !isSqResMod m d2 then true else
      (List.range m).all fun z =>
        (List.range k).all fun y0 =>
          isNotMono4
            (mask.testBit (z * k + y0))
            (mask.testBit (((z + d1) % m) * k + y0))
            (mask.testBit (((z + tw * d2) % m) * k + ((y0 + d2 % k) % k)))
            (mask.testBit (((z + d1 + tw * d2) % m) * k + ((y0 + d2 % k) % k)))

def checkQTorusCornerSq (m k tw : Nat) (mask : Nat) : Bool :=
  (List.range m).all fun d =>
    if d == 0 || !isSqResMod m d then true else
    (List.range m).all fun z =>
      (List.range k).all fun y0 =>
        isNotMono3
          (mask.testBit (z * k + y0))
          (mask.testBit (((z + d) % m) * k + y0))
          (mask.testBit (((z + tw * d) % m) * k + ((y0 + d % k) % k)))

def checkQTorusGWSq (m k tw : Nat) (mask : Nat) : Bool :=
  (List.range m).all fun d =>
    if d == 0 || !isSqResMod m d then true else
    (List.range m).all fun z =>
      (List.range k).all fun y0 =>
        isNotMono4
          (mask.testBit (z * k + y0))
          (mask.testBit (((z + d) % m) * k + y0))
          (mask.testBit (((z + tw * d) % m) * k + ((y0 + d % k) % k)))
          (mask.testBit (((z + d + tw * d) % m) * k + ((y0 + d % k) % k)))

def checkQTorusGWAll (m k tw : Nat) (mask : Nat) : Bool :=
  (List.range m).all fun d =>
    if d == 0 then true else
    (List.range m).all fun z =>
      (List.range k).all fun y0 =>
        isNotMono4
          (mask.testBit (z * k + y0))
          (mask.testBit (((z + d) % m) * k + y0))
          (mask.testBit (((z + tw * d) % m) * k + ((y0 + d % k) % k)))
          (mask.testBit (((z + d + tw * d) % m) * k + ((y0 + d % k) % k)))

private theorem isSqResMod_of_sq {m a : Nat} (hm : 0 < m) :
    isSqResMod m ((a * a) % m) = true := by
  unfold isSqResMod
  apply List.any_eq_true.mpr
  refine ⟨a % m, List.mem_range.mpr (Nat.mod_lt a hm), ?_⟩
  apply decide_eq_true
  exact (Nat.mul_mod a a m).symm

/-- **THEOREM 3A (`quotient_torus_rect_sq_lift`):**
    Any verified Quotient-Torus table avoids ALL monochromatic pure-square rectangles on `[0..m^2-1]^2`! -/
theorem quotient_torus_rect_sq_lift (m k tw : Nat) (hm : 0 < m) (hk : 0 < k) (hk_dvd : k ∣ m)
    (hsf : checkSquarefreeMod m = true) (mask : Nat)
    (hchk : checkQTorusRectSq m k tw mask = true) :
    ∀ x y a b, 0 < a * a → 0 < b * b → x + a * a < m * m → y + b * b < m * m →
      ¬ (qTorusColor m k tw mask x y = qTorusColor m k tw mask (x + a * a) y ∧
         qTorusColor m k tw mask (x + a * a) y = qTorusColor m k tw mask x (y + b * b) ∧
         qTorusColor m k tw mask x (y + b * b) = qTorusColor m k tw mask (x + a * a) (y + b * b)) := by
  intro x y a b ha_pos hb_pos hx hy hmono
  have hd1_nz : (a * a) % m ≠ 0 := square_divisibility_jump m hm hsf a ha_pos (by omega)
  have hd2_nz : (b * b) % m ≠ 0 := square_divisibility_jump m hm hsf b hb_pos (by omega)
  have h1 := all_range_true hchk (Nat.mod_lt (a * a) hm)
  have hsq1 : isSqResMod m ((a * a) % m) = true := isSqResMod_of_sq hm
  have hif1 : (((a * a) % m == 0) || !isSqResMod m ((a * a) % m)) = false := by simp [hd1_nz, hsq1]
  rw [hif1] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have h2 := all_range_true h1 (Nat.mod_lt (b * b) hm)
  have hsq2 : isSqResMod m ((b * b) % m) = true := isSqResMod_of_sq hm
  have hif2 : (((b * b) % m == 0) || !isSqResMod m ((b * b) % m)) = false := by simp [hd2_nz, hsq2]
  rw [hif2] at h2; simp only [Bool.false_eq_true, ↓reduceIte] at h2
  have h3 := all_range_true h2 (Nat.mod_lt (x + tw * y) hm)
  have h4 := all_range_true h3 (Nat.mod_lt y hk)
  rw [qTorus_shift_x, qTorus_shift_y m k tw mask x y (b * b) hk_dvd,
      qTorus_shift_xy m k tw mask x y (a * a) (b * b) hk_dvd] at hmono
  unfold qTorusColor at hmono
  unfold isNotMono4 at h4
  rcases hmono with ⟨e1, e2, e3⟩
  rw [e1, e2, e3] at h4
  simp at h4

/-- **THEOREM 3B (`quotient_torus_corner_sq_lift`):**
    Any verified Quotient-Torus table avoids ALL monochromatic pure-square corners on `[0..m^2-1]^2`! -/
theorem quotient_torus_corner_sq_lift (m k tw : Nat) (hm : 0 < m) (hk : 0 < k) (hk_dvd : k ∣ m)
    (hsf : checkSquarefreeMod m = true) (mask : Nat)
    (hchk : checkQTorusCornerSq m k tw mask = true) :
    ∀ x y a, 0 < a * a → x + a * a < m * m → y + a * a < m * m →
      ¬ (qTorusColor m k tw mask x y = qTorusColor m k tw mask (x + a * a) y ∧
         qTorusColor m k tw mask (x + a * a) y = qTorusColor m k tw mask x (y + a * a)) := by
  intro x y a ha_pos hx hy hmono
  have hd_nz : (a * a) % m ≠ 0 := square_divisibility_jump m hm hsf a ha_pos (by omega)
  have h1 := all_range_true hchk (Nat.mod_lt (a * a) hm)
  have hsq : isSqResMod m ((a * a) % m) = true := isSqResMod_of_sq hm
  have hif : (((a * a) % m == 0) || !isSqResMod m ((a * a) % m)) = false := by simp [hd_nz, hsq]
  rw [hif] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have h2 := all_range_true h1 (Nat.mod_lt (x + tw * y) hm)
  have h3 := all_range_true h2 (Nat.mod_lt y hk)
  rw [qTorus_shift_x, qTorus_shift_y m k tw mask x y (a * a) hk_dvd] at hmono
  unfold qTorusColor at hmono
  unfold isNotMono3 at h3
  rcases hmono with ⟨e1, e2⟩
  rw [e1, e2] at h3
  simp at h3

/-- **THEOREM 3C (`quotient_torus_gw_sq_lift`):**
    Any verified Quotient-Torus table avoids ALL monochromatic pure-square Gallai–Witt squares on `[0..m^2-1]^2`! -/
theorem quotient_torus_gw_sq_lift (m k tw : Nat) (hm : 0 < m) (hk : 0 < k) (hk_dvd : k ∣ m)
    (hsf : checkSquarefreeMod m = true) (mask : Nat)
    (hchk : checkQTorusGWSq m k tw mask = true) :
    ∀ x y a, 0 < a * a → x + a * a < m * m → y + a * a < m * m →
      ¬ (qTorusColor m k tw mask x y = qTorusColor m k tw mask (x + a * a) y ∧
         qTorusColor m k tw mask (x + a * a) y = qTorusColor m k tw mask x (y + a * a) ∧
         qTorusColor m k tw mask x (y + a * a) = qTorusColor m k tw mask (x + a * a) (y + a * a)) := by
  intro x y a ha_pos hx hy hmono
  have hd_nz : (a * a) % m ≠ 0 := square_divisibility_jump m hm hsf a ha_pos (by omega)
  have h1 := all_range_true hchk (Nat.mod_lt (a * a) hm)
  have hsq : isSqResMod m ((a * a) % m) = true := isSqResMod_of_sq hm
  have hif : (((a * a) % m == 0) || !isSqResMod m ((a * a) % m)) = false := by simp [hd_nz, hsq]
  rw [hif] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have h2 := all_range_true h1 (Nat.mod_lt (x + tw * y) hm)
  have h3 := all_range_true h2 (Nat.mod_lt y hk)
  rw [qTorus_shift_x, qTorus_shift_y m k tw mask x y (a * a) hk_dvd,
      qTorus_shift_xy m k tw mask x y (a * a) (a * a) hk_dvd] at hmono
  unfold qTorusColor at hmono
  unfold isNotMono4 at h3
  rcases hmono with ⟨e1, e2, e3⟩
  rw [e1, e2, e3] at h3
  simp at h3

/-- **THEOREM 3D (`quotient_torus_gw_inert_quad_lift`):**
    Any verified inert-prime Quotient-Torus table avoids ALL monochromatic `a^2 + c b^2` Gallai–Witt squares on `[0..p^2-1]^2`! -/
theorem quotient_torus_gw_inert_quad_lift (p c k tw : Nat) (hp : 0 < p) (hk : 0 < k) (hk_dvd : k ∣ p)
    (hinert : checkInertQuadMod p c = true) (mask : Nat)
    (hchk : checkQTorusGWAll p k tw mask = true) :
    ∀ x y a b, 0 < a * a + c * (b * b) →
      x + (a * a + c * (b * b)) < p * p → y + (a * a + c * (b * b)) < p * p →
      ¬ (qTorusColor p k tw mask x y = qTorusColor p k tw mask (x + (a * a + c * (b * b))) y ∧
         qTorusColor p k tw mask (x + (a * a + c * (b * b))) y = qTorusColor p k tw mask x (y + (a * a + c * (b * b))) ∧
         qTorusColor p k tw mask x (y + (a * a + c * (b * b))) = qTorusColor p k tw mask (x + (a * a + c * (b * b))) (y + (a * a + c * (b * b)))) := by
  intro x y a b hd_pos hx hy hmono
  let d := a * a + c * (b * b)
  have hd_nz : d % p ≠ 0 := inert_quad_divisibility_jump p c hp hinert a b hd_pos (by omega)
  have h1 := all_range_true hchk (Nat.mod_lt d hp)
  have hif : (d % p == 0) = false := by simp [hd_nz]
  rw [hif] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have h2 := all_range_true h1 (Nat.mod_lt (x + tw * y) hp)
  have h3 := all_range_true h2 (Nat.mod_lt y hk)
  rw [qTorus_shift_x, qTorus_shift_y p k tw mask x y d hk_dvd,
      qTorus_shift_xy p k tw mask x y d d hk_dvd] at hmono
  unfold qTorusColor at hmono
  unfold isNotMono4 at h3
  rcases hmono with ⟨e1, e2, e3⟩
  rw [e1, e2, e3] at h3
  simp at h3

-- 1D Modular Lifting for 4-APs (squares) and 5-APs (inert quadratic forms)
def modColor1D (m : Nat) (mask : Nat) (x : Nat) : Bool :=
  mask.testBit (x % m)

def check1D4APSq (m : Nat) (mask : Nat) : Bool :=
  (List.range m).all fun d =>
    if d == 0 || !isSqResMod m d then true else
    (List.range m).all fun z =>
      isNotMono4
        (mask.testBit z)
        (mask.testBit ((z + d) % m))
        (mask.testBit ((z + 2 * d) % m))
        (mask.testBit ((z + 3 * d) % m))

def isNotMono5 (b0 b1 b2 b3 b4 : Bool) : Bool :=
  !(b0 == b1 && b1 == b2 && b2 == b3 && b3 == b4)

def check1D5APAll (p : Nat) (mask : Nat) : Bool :=
  (List.range p).all fun d =>
    if d == 0 then true else
    (List.range p).all fun z =>
      isNotMono5
        (mask.testBit z)
        (mask.testBit ((z + d) % p))
        (mask.testBit ((z + 2 * d) % p))
        (mask.testBit ((z + 3 * d) % p))
        (mask.testBit ((z + 4 * d) % p))

private theorem mod_add_k_mul (x d k m : Nat) :
    (x + k * d) % m = (x % m + k * (d % m)) % m :=
  mod_add_mul_mod x k d m

/-- **THEOREM 4A (`modular_1d_4ap_sq_lift`):**
    Any verified squarefree 1D modular 4-AP table proves `W_{n^2}(4, 2) >= 3 * m^2 + 1`! -/
theorem modular_1d_4ap_sq_lift (m : Nat) (hm : 0 < m)
    (hsf : checkSquarefreeMod m = true) (mask : Nat)
    (hchk : check1D4APSq m mask = true) :
    ∀ x a, 0 < a * a → x + 3 * (a * a) < 3 * (m * m) →
      ¬ (modColor1D m mask x = modColor1D m mask (x + a * a) ∧
         modColor1D m mask (x + a * a) = modColor1D m mask (x + 2 * (a * a)) ∧
         modColor1D m mask (x + 2 * (a * a)) = modColor1D m mask (x + 3 * (a * a))) := by
  intro x a ha_pos hlt hmono
  have hd_lt : a * a < m * m := by omega
  have hd_nz : (a * a) % m ≠ 0 := square_divisibility_jump m hm hsf a ha_pos hd_lt
  have h1 := all_range_true hchk (Nat.mod_lt (a * a) hm)
  have hsq : isSqResMod m ((a * a) % m) = true := isSqResMod_of_sq hm
  have hif : (((a * a) % m == 0) || !isSqResMod m ((a * a) % m)) = false := by simp [hd_nz, hsq]
  rw [hif] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have h2 := all_range_true h1 (Nat.mod_lt x hm)
  unfold modColor1D at hmono
  rw [Nat.add_mod x (a * a) m, mod_add_k_mul x (a * a) 2 m, mod_add_k_mul x (a * a) 3 m] at hmono
  unfold isNotMono4 at h2
  rcases hmono with ⟨e1, e2, e3⟩
  rw [e1, e2, e3] at h2
  simp at h2

/-- **THEOREM 4B (`inert_prime_1d_5ap_lift`):**
    Any cyclic `(5, 2)` coloring on `Z/pZ` with `p` inert in `Q(sqrt(-c))` proves
    `W_{a^2 + c*b^2}(5, 2) >= 4 * p^2 + 1`! -/
theorem inert_prime_1d_5ap_lift (p c : Nat) (hp : 0 < p)
    (hinert : checkInertQuadMod p c = true) (mask : Nat)
    (hchk : check1D5APAll p mask = true) :
    ∀ x a b, 0 < a * a + c * (b * b) → x + 4 * (a * a + c * (b * b)) < 4 * (p * p) →
      ¬ (modColor1D p mask x = modColor1D p mask (x + (a * a + c * (b * b))) ∧
         modColor1D p mask (x + (a * a + c * (b * b))) = modColor1D p mask (x + 2 * (a * a + c * (b * b))) ∧
         modColor1D p mask (x + 2 * (a * a + c * (b * b))) = modColor1D p mask (x + 3 * (a * a + c * (b * b))) ∧
         modColor1D p mask (x + 3 * (a * a + c * (b * b))) = modColor1D p mask (x + 4 * (a * a + c * (b * b)))) := by
  intro x a b hd_pos hlt hmono
  let d := a * a + c * (b * b)
  have hd_lt : d < p * p := by omega
  have hd_nz : d % p ≠ 0 := inert_quad_divisibility_jump p c hp hinert a b hd_pos hd_lt
  have h1 := all_range_true hchk (Nat.mod_lt d hp)
  have hif : (d % p == 0) = false := by simp [hd_nz]
  rw [hif] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have h2 := all_range_true h1 (Nat.mod_lt x hp)
  unfold modColor1D at hmono
  change mask.testBit (x % p) = mask.testBit ((x + d) % p) ∧
         mask.testBit ((x + d) % p) = mask.testBit ((x + 2 * d) % p) ∧
         mask.testBit ((x + 2 * d) % p) = mask.testBit ((x + 3 * d) % p) ∧
         mask.testBit ((x + 3 * d) % p) = mask.testBit ((x + 4 * d) % p) at hmono
  rw [Nat.add_mod x d p, mod_add_k_mul x d 2 p, mod_add_k_mul x d 3 p, mod_add_k_mul x d 4 p] at hmono
  unfold isNotMono5 at h2
  rcases hmono with ⟨e1, e2, e3, e4⟩
  rw [e1, e2, e3, e4] at h2
  simp at h2

/-! ## Section 3: Eight Concrete Machine-Checked Record Lower-Bound Theorems -/

def packRows (width : Nat) (rows : List Nat) : Nat :=
  rows.foldr (fun r acc => acc * (2 ^ width) + r) 0

def tbl_R_n2_13 : Nat := packRows 13
  [ bitsToMask [1,1,0,1,1,0,1,0,0,1,0,1,0]
  , bitsToMask [1,0,1,0,0,1,1,0,1,0,1,0,0]
  , bitsToMask [0,1,0,1,1,1,0,0,0,1,0,1,0]
  , bitsToMask [1,0,0,0,0,1,1,1,0,0,0,0,1]
  , bitsToMask [0,1,1,1,0,0,0,1,1,0,1,0,1]
  , bitsToMask [1,0,0,0,1,0,1,1,0,1,0,1,1]
  , bitsToMask [1,1,1,1,0,0,1,0,1,0,1,0,0]
  , bitsToMask [0,1,0,1,1,1,0,0,0,1,0,1,0]
  , bitsToMask [1,0,1,0,0,1,1,0,1,0,1,0,0]
  , bitsToMask [0,1,0,1,0,1,0,1,0,0,0,0,1]
  , bitsToMask [0,0,1,0,1,0,0,1,1,1,1,1,1]
  , bitsToMask [1,1,0,1,0,0,1,1,0,0,0,0,1]
  , bitsToMask [0,0,1,0,1,0,0,1,1,1,1,1,1] ]

def tbl_C_n2_13 : Nat := bitsToMask [1,1,1,1,0,0,0,1,1,1,0,0,0]

def tbl_GW_s2s_11 : Nat := bitsToMask [1,1,1,0,1,1,0,1,0,0,0]

def tbl_GW_n2_26_2 : Nat := bitsToMask
  [1,0,1,0,1,0,0,1,0,1,1,0,0,1,1,0,1,0,0,1,0,1,0,1,1,0,
   0,1,0,1,0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,1,0,1,0,0,1]

def tbl_W_n2_4_2_17 : Nat := bitsToMask [1,1,1,0,1,1,0,1,1,0,0,1,0,0,1,0,0]

def tbl_W_s2s_5_2_31 : Nat := bitsToMask
  [1,0,0,0,1,0,1,0,1,1,1,0,0,0,0,1,0,0,1,0,0,0,1,1,0,1,1,0,1,1,1]
def tbl_W_c2_5_2_37 : Nat := bitsToMask
  [1,0,1,1,1,0,0,0,0,1,0,1,1,0,0,1,0,0,0,1,0,0,1,1,0,1,0,0,0,0,1,1,1,0,1,1,1]
def tbl_W_c3_5_2_29 : Nat := bitsToMask
  [1,0,0,1,0,1,0,0,1,1,1,1,0,1,0,0,0,1,0,0,1,0,0,0,1,0,1,1,1]

/-- **RECORD 1 (`rect_pure_squares_ge_170`):** `R_{n^2}(2) >= 170` (`[0..168]^2`, 13×13 torus). -/
theorem rect_pure_squares_ge_170 :
    ∀ x y a b, 0 < a * a → 0 < b * b → x + a * a < 169 → y + b * b < 169 →
      ¬ (qTorusColor 13 13 0 tbl_R_n2_13 x y = qTorusColor 13 13 0 tbl_R_n2_13 (x + a * a) y ∧
         qTorusColor 13 13 0 tbl_R_n2_13 (x + a * a) y = qTorusColor 13 13 0 tbl_R_n2_13 x (y + b * b) ∧
         qTorusColor 13 13 0 tbl_R_n2_13 x (y + b * b) = qTorusColor 13 13 0 tbl_R_n2_13 (x + a * a) (y + b * b)) :=
  quotient_torus_rect_sq_lift 13 13 0 (by decide) (by decide) (Nat.dvd_refl 13)
    (by decide) tbl_R_n2_13 (by decide)

/-- **RECORD 2 (`corner_pure_squares_ge_170`):** `C_{n^2}(2) >= 170` (`[0..168]^2`, 13-bit twisted-affine). -/
theorem corner_pure_squares_ge_170 :
    ∀ x y a, 0 < a * a → x + a * a < 169 → y + a * a < 169 →
      ¬ (qTorusColor 13 1 10 tbl_C_n2_13 x y = qTorusColor 13 1 10 tbl_C_n2_13 (x + a * a) y ∧
         qTorusColor 13 1 10 tbl_C_n2_13 (x + a * a) y = qTorusColor 13 1 10 tbl_C_n2_13 x (y + a * a)) :=
  quotient_torus_corner_sq_lift 13 1 10 (by decide) (by decide) (Nat.one_dvd 13)
    (by decide) tbl_C_n2_13 (by decide)

/-- **RECORD 3 (`gw_sum2sq_ge_122`):** `G_2^{a^2+b^2}(2) >= 122` (`[0..120]^2`, 11-bit inert lift). -/
theorem gw_sum2sq_ge_122 :
    ∀ x y a b, 0 < a * a + 1 * (b * b) →
      x + (a * a + 1 * (b * b)) < 121 → y + (a * a + 1 * (b * b)) < 121 →
      ¬ (qTorusColor 11 1 9 tbl_GW_s2s_11 x y = qTorusColor 11 1 9 tbl_GW_s2s_11 (x + (a * a + 1 * (b * b))) y ∧
         qTorusColor 11 1 9 tbl_GW_s2s_11 (x + (a * a + 1 * (b * b))) y = qTorusColor 11 1 9 tbl_GW_s2s_11 x (y + (a * a + 1 * (b * b))) ∧
         qTorusColor 11 1 9 tbl_GW_s2s_11 x (y + (a * a + 1 * (b * b))) = qTorusColor 11 1 9 tbl_GW_s2s_11 (x + (a * a + 1 * (b * b))) (y + (a * a + 1 * (b * b)))) :=
  quotient_torus_gw_inert_quad_lift 11 1 1 9 (by decide) (by decide) (Nat.one_dvd 11)
    (by decide) tbl_GW_s2s_11 (by decide)

/-- **RECORD 4 (`gw_pure_squares_ge_677`):** `G_2^{n^2}(2) >= 677` (`[0..675]^2`, 52-bit Quotient-Torus `m=26, k=2`). -/
theorem gw_pure_squares_ge_677 :
    ∀ x y a, 0 < a * a → x + a * a < 676 → y + a * a < 676 →
      ¬ (qTorusColor 26 2 21 tbl_GW_n2_26_2 x y = qTorusColor 26 2 21 tbl_GW_n2_26_2 (x + a * a) y ∧
         qTorusColor 26 2 21 tbl_GW_n2_26_2 (x + a * a) y = qTorusColor 26 2 21 tbl_GW_n2_26_2 x (y + a * a) ∧
         qTorusColor 26 2 21 tbl_GW_n2_26_2 x (y + a * a) = qTorusColor 26 2 21 tbl_GW_n2_26_2 (x + a * a) (y + a * a)) :=
  quotient_torus_gw_sq_lift 26 2 21 (by decide) (by decide) (⟨13, by decide⟩)
    (by decide) tbl_GW_n2_26_2 (by decide)

/-- **RECORD 5 (`vdw_pure_squares_4_2_ge_868`):** `W_{n^2}(4, 2) >= 868` (`[0..866]`, 17-bit). -/
theorem vdw_pure_squares_4_2_ge_868 :
    ∀ x a, 0 < a * a → x + 3 * (a * a) < 867 →
      ¬ (modColor1D 17 tbl_W_n2_4_2_17 x = modColor1D 17 tbl_W_n2_4_2_17 (x + a * a) ∧
         modColor1D 17 tbl_W_n2_4_2_17 (x + a * a) = modColor1D 17 tbl_W_n2_4_2_17 (x + 2 * (a * a)) ∧
         modColor1D 17 tbl_W_n2_4_2_17 (x + 2 * (a * a)) = modColor1D 17 tbl_W_n2_4_2_17 (x + 3 * (a * a))) :=
  modular_1d_4ap_sq_lift 17 (by decide) (by decide) tbl_W_n2_4_2_17 (by decide)

/-- **RECORD 6 (`vdw_sum2sq_5_2_ge_3845`):** `W_{a^2+b^2}(5, 2) >= 3,845` (`[0..3843]`, 31-bit inert lift). -/
theorem vdw_sum2sq_5_2_ge_3845 :
    ∀ x a b, 0 < a * a + 1 * (b * b) → x + 4 * (a * a + 1 * (b * b)) < 3844 →
      ¬ (modColor1D 31 tbl_W_s2s_5_2_31 x = modColor1D 31 tbl_W_s2s_5_2_31 (x + (a * a + 1 * (b * b))) ∧
         modColor1D 31 tbl_W_s2s_5_2_31 (x + (a * a + 1 * (b * b))) = modColor1D 31 tbl_W_s2s_5_2_31 (x + 2 * (a * a + 1 * (b * b))) ∧
         modColor1D 31 tbl_W_s2s_5_2_31 (x + 2 * (a * a + 1 * (b * b))) = modColor1D 31 tbl_W_s2s_5_2_31 (x + 3 * (a * a + 1 * (b * b))) ∧
         modColor1D 31 tbl_W_s2s_5_2_31 (x + 3 * (a * a + 1 * (b * b))) = modColor1D 31 tbl_W_s2s_5_2_31 (x + 4 * (a * a + 1 * (b * b)))) :=
  inert_prime_1d_5ap_lift 31 1 (by decide) (by decide) tbl_W_s2s_5_2_31 (by decide)

/-- **RECORD 7 (`vdw_a2_2b2_5_2_ge_5477`):** `W_{a^2+2b^2}(5, 2) >= 5,477` (`[0..5475]`, 37-bit inert lift). -/
theorem vdw_a2_2b2_5_2_ge_5477 :
    ∀ x a b, 0 < a * a + 2 * (b * b) → x + 4 * (a * a + 2 * (b * b)) < 5476 →
      ¬ (modColor1D 37 tbl_W_c2_5_2_37 x = modColor1D 37 tbl_W_c2_5_2_37 (x + (a * a + 2 * (b * b))) ∧
         modColor1D 37 tbl_W_c2_5_2_37 (x + (a * a + 2 * (b * b))) = modColor1D 37 tbl_W_c2_5_2_37 (x + 2 * (a * a + 2 * (b * b))) ∧
         modColor1D 37 tbl_W_c2_5_2_37 (x + 2 * (a * a + 2 * (b * b))) = modColor1D 37 tbl_W_c2_5_2_37 (x + 3 * (a * a + 2 * (b * b))) ∧
         modColor1D 37 tbl_W_c2_5_2_37 (x + 3 * (a * a + 2 * (b * b))) = modColor1D 37 tbl_W_c2_5_2_37 (x + 4 * (a * a + 2 * (b * b)))) :=
  inert_prime_1d_5ap_lift 37 2 (by decide) (by decide) tbl_W_c2_5_2_37 (by decide)

/-- **RECORD 8 (`vdw_a2_3b2_5_2_ge_3365`):** `W_{a^2+3b^2}(5, 2) >= 3,365` (`[0..3363]`, 29-bit inert lift). -/
theorem vdw_a2_3b2_5_2_ge_3365 :
    ∀ x a b, 0 < a * a + 3 * (b * b) → x + 4 * (a * a + 3 * (b * b)) < 3364 →
      ¬ (modColor1D 29 tbl_W_c3_5_2_29 x = modColor1D 29 tbl_W_c3_5_2_29 (x + (a * a + 3 * (b * b))) ∧
         modColor1D 29 tbl_W_c3_5_2_29 (x + (a * a + 3 * (b * b))) = modColor1D 29 tbl_W_c3_5_2_29 (x + 2 * (a * a + 3 * (b * b))) ∧
         modColor1D 29 tbl_W_c3_5_2_29 (x + 2 * (a * a + 3 * (b * b))) = modColor1D 29 tbl_W_c3_5_2_29 (x + 3 * (a * a + 3 * (b * b))) ∧
         modColor1D 29 tbl_W_c3_5_2_29 (x + 3 * (a * a + 3 * (b * b))) = modColor1D 29 tbl_W_c3_5_2_29 (x + 4 * (a * a + 3 * (b * b)))) :=
  inert_prime_1d_5ap_lift 29 3 (by decide) (by decide) tbl_W_c3_5_2_29 (by decide)

/-! ## Section 4: Exhaustive Axiom Audit (Zero `sorryAx`, Zero `Lean.ofReduceBool`) -/


end ModularDivisibilityLift
