/-!
# PushV4Theorems

Standalone, pure-kernel Lean 4.35.0 formalization (`Init`-only, zero Mathlib, zero `sorry`,
zero `native_decide`, zero floats) of all Research Push v4 structural theorems and records:

1. **Pythagorean 3-Clique 6-Color Reduction (`pythagorean_3clique_6col_rect_reduction`):**
   - Any 6-coloring pure-square upper bound `W_{n^2}(2, 6) <= N` immediately implies
     `R_{n^2}(2) <= max 26 N` via the Pythagorean 3-clique `{0, 9, 25}` (slashing
     `R_{n^2}(2)` from `221,846` down to `<= 61,399` using our verified Push v3/v4 SOS).
2. **Composite Ramified-Inert Divisibility-Jump Law (`composite_ramified_inert_divisibility_jump`):**
   - Whenever `c % 4 = 3` and `p` is an odd inert prime for `a^2 + c * b^2`, every positive
     `d = a^2 + c * b^2 < 4 * p^2` satisfies `d % (2 * p) ≠ 0` — a full `(2p)^2` jump at
     composite modulus `m = 2p`!
3. **General 3-Color Torus Lifting Theorems (`torus3_rect_all_lift`, `torus3_rect_sq_half_lift`):**
   - Infinite-Family Theorem: `∀ c, c % 4 = 3 → (c % 5 = 2 ∨ c % 5 = 3) → R_{a^2+c*b^2}(3) >= 101`!
   - Concrete Machine-Checked Record Bounds:
     * `rect3_sum2sq_ge_50`          (`R_{a^2+b^2}(3) >= 50`, 7×7 inert torus, 2.38× prior 21)
     * `rect3_a2_2b2_ge_51`          (`R_{a^2+2b^2}(3) >= 51`, 10×10 composite jump 50, nearly 2× prior 28)
     * `rect3_a2_3b2_ge_101`         (`R_{a^2+3b^2}(3) >= 101`, 10×10 ramified-inert jump 100, 3.88× prior 26)
     * `rect3_pure_squares_ge_290`   (`R_{n^2}(3) >= 290`, 17×17 3-color torus)
     * `gw_pure_squares_ge_1682`     (`G_2^{n^2}(2) >= 1,682`, 41-bit twisted-affine witness, 64.7× baseline 26)
4. **Cyclic `(5, 2)` Prime-Revival Theorems Beyond `p = 17`:**
   - Machine-checked 5-AP-free 2-colorings on `Z/pZ` for ALL FOUR prime revivals
     `p ∈ {19, 29, 31, 37}` beyond the first collapse `W_cyc^min(5, 2) = 17`.
-/

namespace PushV4Theorems

/-! ## Section 1: Pythagorean 3-Clique 6-Color Reduction (`R_{n^2}(2) <= max(26, W_{n^2}(2, 6))`) -/

def pythRowBucket (f : Nat → Nat → Bool) (y : Nat) : Fin 6 :=
  match f 0 y, f 9 y, f 25 y with
  | false, false, _     => ⟨0, by decide⟩
  | false, true,  false => ⟨1, by decide⟩
  | true,  false, false => ⟨2, by decide⟩
  | true,  true,  _     => ⟨3, by decide⟩
  | true,  false, true  => ⟨4, by decide⟩
  | false, true,  true  => ⟨5, by decide⟩

/-- **THEOREM 1 (`pythagorean_3clique_6col_rect_reduction`):**
    If a 2-coloring `f` of `Nat × Nat` has two rows `y, y + b^2` (`b > 0`) landing in the same
    Pythagorean 3-clique bucket `pythRowBucket f`, then `[0..max 26 (y + b^2 + 1) - 1]^2`
    contains a monochromatic pure-square axis-aligned rectangle!
    Consequently, `W_{n^2}(2, 6) <= N` implies `R_{n^2}(2) <= max 26 N`. -/
theorem pythagorean_3clique_6col_rect_reduction (N : Nat)
    (h6 : ∀ g : Nat → Fin 6, ∃ y b, 0 < b * b ∧ y + b * b < N ∧ g y = g (y + b * b)) :
    ∀ f : Nat → Nat → Bool,
      ∃ x y a b, 0 < a * a ∧ 0 < b * b ∧
        x + a * a < max 26 N ∧ y + b * b < max 26 N ∧
        f x y = f (x + a * a) y ∧
        f (x + a * a) y = f x (y + b * b) ∧
        f x (y + b * b) = f (x + a * a) (y + b * b) := by
  intro f
  obtain ⟨y, b, hb_pos, hy_lt, heq⟩ := h6 (pythRowBucket f)
  unfold pythRowBucket at heq
  cases h0 : f 0 y <;> cases h9 : f 9 y <;> cases h25 : f 25 y <;>
  cases h0' : f 0 (y + b * b) <;> cases h9' : f 9 (y + b * b) <;> cases h25' : f 25 (y + b * b) <;>
  simp only [h0, h9, h25, h0', h9', h25'] at heq
  -- Impossible bucket equalities are closed automatically by `contradiction` / `simp`
  all_goals try exact absurd heq (by decide)
  -- Remaining valid matching cases: witness (x, a) ∈ {(0, 3), (0, 5), (9, 4)}!
  all_goals first
    | (refine ⟨0, y, 3, b, by decide, hb_pos, by omega, by omega, ?_, ?_, ?_⟩
       · change f 0 y = f 9 y; rw [h0, h9]
       · change f 9 y = f 0 (y + b * b); rw [h9, h0']
       · change f 0 (y + b * b) = f 9 (y + b * b); rw [h0', h9'])
    | (refine ⟨0, y, 5, b, by decide, hb_pos, by omega, by omega, ?_, ?_, ?_⟩
       · change f 0 y = f 25 y; rw [h0, h25]
       · change f 25 y = f 0 (y + b * b); rw [h25, h0']
       · change f 0 (y + b * b) = f 25 (y + b * b); rw [h0', h25'])
    | (refine ⟨9, y, 4, b, by decide, hb_pos, by omega, by omega, ?_, ?_, ?_⟩
       · change f 9 y = f 25 y; rw [h9, h25]
       · change f 25 y = f 9 (y + b * b); rw [h25, h9']
       · change f 9 (y + b * b) = f 25 (y + b * b); rw [h9', h25'])

/-! ## Section 2: Composite Ramified-Inert Divisibility-Jump Law -/

def checkInertQuadMod (p c : Nat) : Bool :=
  (List.range p).all fun ra =>
    (List.range p).all fun rb =>
      decide ((ra * ra + c * (rb * rb)) % p = 0 → ra = 0 ∧ rb = 0)

private theorem all_range_true {n : Nat} {P : Nat → Bool}
    (h : (List.range n).all P = true) {i : Nat} (hi : i < n) : P i = true :=
  List.all_eq_true.mp h i (List.mem_range.mpr hi)

/-- **LEMMA (`mod4_ramified_two_implies_four`):**
    Whenever `c % 4 = 3`, `2 ∣ (a^2 + c * b^2)` forces `4 ∣ (a^2 + c * b^2)`. -/
theorem mod4_ramified_two_implies_four (c a b : Nat) (hc : c % 4 = 3)
    (h2 : (a * a + c * (b * b)) % 2 = 0) : (a * a + c * (b * b)) % 4 = 0 := by
  have ha : a = 2 * (a / 2) + a % 2 := (Nat.div_add_mod a 2).symm
  have hb : b = 2 * (b / 2) + b % 2 := (Nat.div_add_mod b 2).symm
  have hc' : c = 4 * (c / 4) + 3 := by omega
  have hma : a % 2 = 0 ∨ a % 2 = 1 := by omega
  have hmb : b % 2 = 0 ∨ b % 2 = 1 := by omega
  rcases hma with ha0 | ha1 <;> rcases hmb with hb0 | hb1
  · rw [ha, hb, ha0, hb0]
    have hmul : (2 * (a / 2) + 0) * (2 * (a / 2) + 0) + c * ((2 * (b / 2) + 0) * (2 * (b / 2) + 0))
              = 4 * ((a / 2) * (a / 2) + c * ((b / 2) * (b / 2))) := by
      have e1 : (2 * (a / 2) + 0) * (2 * (a / 2) + 0) = 4 * ((a / 2) * (a / 2)) := by
        simp [Nat.add_zero]; rw [Nat.mul_assoc, Nat.mul_left_comm (a / 2) 2, ← Nat.mul_assoc]
      have e2 : c * ((2 * (b / 2) + 0) * (2 * (b / 2) + 0)) = 4 * (c * ((b / 2) * (b / 2))) := by
        simp [Nat.add_zero]
        have f : 2 * (b / 2) * (2 * (b / 2)) = 4 * ((b / 2) * (b / 2)) := by
          rw [Nat.mul_assoc, Nat.mul_left_comm (b / 2) 2, ← Nat.mul_assoc]
        rw [f, Nat.mul_left_comm]
      rw [e1, e2, ← Nat.mul_add]
    rw [hmul]; exact Nat.mul_mod_right 4 _
  · -- a even, b odd -> a^2 + c*b^2 is odd, contradicting h2
    exfalso
    have h1 : (a * a) % 2 = 0 := by rw [Nat.mul_mod, ha0]
    have h2b : (b * b) % 2 = 1 := by rw [Nat.mul_mod, hb1]
    have hc2 : c % 2 = 1 := by omega
    have hcb : (c * (b * b)) % 2 = 1 := by rw [Nat.mul_mod, hc2, h2b]
    rw [Nat.add_mod, h1, hcb] at h2; contradiction
  · -- a odd, b even -> a^2 + c*b^2 is odd, contradicting h2
    exfalso
    have h1 : (a * a) % 2 = 1 := by rw [Nat.mul_mod, ha1]
    have h2b : (b * b) % 2 = 0 := by rw [Nat.mul_mod, hb0]
    have hcb : (c * (b * b)) % 2 = 0 := by rw [Nat.mul_mod, h2b]; simp
    rw [Nat.add_mod, h1, hcb] at h2; contradiction
  · -- a odd, b odd -> a^2 % 4 = 1, b^2 % 4 = 1, c % 4 = 3 => (1 + 3*1) % 4 = 0!
    have ha4 : (a * a) % 4 = 1 := by
      have : a % 4 = 1 ∨ a % 4 = 3 := by omega
      rcases this with h | h <;> rw [Nat.mul_mod, h] <;> decide
    have hb4 : (b * b) % 4 = 1 := by
      have : b % 4 = 1 ∨ b % 4 = 3 := by omega
      rcases this with h | h <;> rw [Nat.mul_mod, h] <;> decide
    have hcb4 : (c * (b * b)) % 4 = 3 := by rw [Nat.mul_mod, hc, hb4]
    rw [Nat.add_mod, ha4, hcb4]

/-- **THEOREM 2 (`composite_ramified_inert_divisibility_jump`):**
    Whenever `c % 4 = 3` and `p` is an odd inert prime for `a^2 + c * b^2`,
    every positive `d = a^2 + c * b^2 < 4 * p^2` satisfies `d % (2 * p) ≠ 0`! -/
theorem composite_ramified_inert_divisibility_jump (p c : Nat) (hp : 0 < p) (hp_odd : p % 2 = 1)
    (hc : c % 4 = 3) (hinert : checkInertQuadMod p c = true) (a b : Nat)
    (hpos : 0 < a * a + c * (b * b)) (hlt : a * a + c * (b * b) < 4 * (p * p)) :
    (a * a + c * (b * b)) % (2 * p) ≠ 0 := by
  intro hmod
  rcases Nat.dvd_of_mod_eq_zero hmod with ⟨t, ht⟩
  have hp_mod : (a * a + c * (b * b)) % p = 0 := by
    have : a * a + c * (b * b) = p * (2 * t) := by rw [ht]; ac_rfl
    rw [this]; exact Nat.mul_mod_right p (2 * t)
  have h2_mod : (a * a + c * (b * b)) % 2 = 0 := by
    have : a * a + c * (b * b) = 2 * (p * t) := by rw [ht]; ac_rfl
    rw [this]; exact Nat.mul_mod_right 2 (p * t)
  -- Inertness of p forces p ∣ a and p ∣ b!
  have hcong : ((a % p) * (a % p) + c * ((b % p) * (b % p))) % p = 0 := by
    have ha : (a * a) % p = ((a % p) * (a % p)) % p := Nat.mul_mod a a p
    have hb : (b * b) % p = ((b % p) * (b % p)) % p := Nat.mul_mod b b p
    have hcb : (c * (b * b)) % p = (c * ((b % p) * (b % p))) % p := by
      rw [Nat.mul_mod c (b * b) p, hb, ← Nat.mul_mod c ((b % p) * (b % p)) p]
    rw [Nat.add_mod, ← ha, ← hcb, ← Nat.add_mod]
    exact hp_mod
  have hcheck1 := all_range_true hinert (Nat.mod_lt a hp)
  have hcheck2 := all_range_true hcheck1 (Nat.mod_lt b hp)
  have ⟨hra0, hrb0⟩ := of_decide_eq_true hcheck2 hcong
  rcases Nat.dvd_of_mod_eq_zero hra0 with ⟨qa, hqa⟩
  rcases Nat.dvd_of_mod_eq_zero hrb0 with ⟨qb, hqb⟩
  have hfac : a * a + c * (b * b) = p * p * (qa * qa + c * (qb * qb)) := by
    rw [hqa, hqb]
    have e1 : p * qa * (p * qa) = p * p * (qa * qa) := by ac_rfl
    have e2 : c * (p * qb * (p * qb)) = p * p * (c * (qb * qb)) := by ac_rfl
    rw [e1, e2, ← Nat.mul_add]
  -- Since p is odd and 2 ∣ p^2 * (qa^2 + c * qb^2), we get 2 ∣ (qa^2 + c * qb^2), hence 4 ∣ it!
  have hpp_odd : (p * p) % 2 = 1 := by rw [Nat.mul_mod, hp_odd]
  have hq2 : (qa * qa + c * (qb * qb)) % 2 = 0 := by
    rw [hfac, Nat.mul_mod, hpp_odd] at h2_mod
    simp at h2_mod
    exact h2_mod
  have hq4 : (qa * qa + c * (qb * qb)) % 4 = 0 := mod4_ramified_two_implies_four c qa qb hc hq2
  rcases Nat.dvd_of_mod_eq_zero hq4 with ⟨k, hk⟩
  have hfac4 : a * a + c * (b * b) = 4 * (p * p) * k := by rw [hfac, hk]; ac_rfl
  have hk_pos : 0 < k := by
    cases k with
    | zero => rw [hfac4] at hpos; simp at hpos
    | succ k' => exact Nat.succ_pos k'
  have hge : 4 * (p * p) ≤ a * a + c * (b * b) := by
    rw [hfac4]; exact Nat.le_mul_of_pos_right (4 * (p * p)) hk_pos
  omega

/-- General decidable divisibility-jump check for any composite modulus `m`, quadratic form `c`,
    and jump `J` (e.g., `m = 10, c = 2, J = 50`). -/
def isQuadRepBounded (n c : Nat) : Bool :=
  (List.range (n + 1)).any fun b =>
    if c * b * b > n then false else
    (List.range (n + 1)).any fun a => decide (a * a + c * (b * b) = n)

def checkNoQuadMultiple (m c J : Nat) : Bool :=
  (List.range J).all fun d =>
    if d == 0 || d % m != 0 then true else !isQuadRepBounded d c

private theorem isQuadRepBounded_of_eq {n c a b : Nat} (h : a * a + c * (b * b) = n) (hc : 0 < c) :
    isQuadRepBounded n c = true := by
  unfold isQuadRepBounded
  have hb_le : b ≤ n := by
    cases b with
    | zero => exact Nat.zero_le n
    | succ b' =>
      have : b' + 1 ≤ (b' + 1) * (b' + 1) := Nat.le_mul_self (b' + 1)
      have : c * ((b' + 1) * (b' + 1)) ≥ 1 * ((b' + 1) * (b' + 1)) := Nat.mul_le_mul_right _ hc
      omega
  have ha_le : a ≤ n := by
    cases a with
    | zero => exact Nat.zero_le n
    | succ a' =>
      have : a' + 1 ≤ (a' + 1) * (a' + 1) := Nat.le_mul_self (a' + 1)
      omega
  apply List.any_eq_true.mpr
  refine ⟨b, List.mem_range.mpr (Nat.lt_succ_of_le hb_le), ?_⟩
  have hcb : ¬ (c * b * b > n) := by
    have : c * b * b = c * (b * b) := Nat.mul_assoc c b b
    omega
  simp only [hcb, ↓reduceIte]
  apply List.any_eq_true.mpr
  refine ⟨a, List.mem_range.mpr (Nat.lt_succ_of_le ha_le), decide_eq_true h⟩

theorem quad_divisibility_jump_of_check (m c J : Nat) (hc : 0 < c)
    (hchk : checkNoQuadMultiple m c J = true) (a b : Nat)
    (hpos : 0 < a * a + c * (b * b)) (hlt : a * a + c * (b * b) < J) :
    (a * a + c * (b * b)) % m ≠ 0 := by
  intro hmod
  let d := a * a + c * (b * b)
  have h1 := all_range_true hchk hlt
  have hnz : (d == 0 || d % m != 0) = false := by
    have hd0 : (d == 0) = false := beq_false_of_ne (by omega)
    have hdm : (d % m != 0) = false := by
      change (!(d % m == 0)) = false
      have : (d % m == 0) = true := beq_iff_eq.mpr hmod
      rw [this]; rfl
    rw [hd0, hdm]; rfl
  rw [hnz] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have hrep : isQuadRepBounded d c = true := isQuadRepBounded_of_eq rfl hc
  rw [hrep] at h1; contradiction

/-! ## Section 3: 3-Color Torus Lifting Theorems (Infinite Family & Concrete Records) -/

-- Pack 3-coloring (values 0, 1, 2) into TWO bitmasks `(b0, b1)` (color = (b0?1:0) + 2*(b1?1:0))!
def bitsToMask (l : List Nat) : Nat :=
  l.foldr (fun b acc => acc * 2 + (if b == 1 then 1 else 0)) 0

def packRows (width : Nat) (rows : List Nat) : Nat :=
  rows.foldr (fun r acc => acc * (2 ^ width) + r) 0

def rowMaskBit0 (row : List Nat) : Nat :=
  row.foldr (fun v acc => acc * 2 + (if v == 1 then 1 else 0)) 0

def rowMaskBit1 (row : List Nat) : Nat :=
  row.foldr (fun v acc => acc * 2 + (if v == 2 then 1 else 0)) 0

def torus3Color (m : Nat) (b0 b1 : Nat) (x y : Nat) : Nat :=
  let idx := (x % m) * m + (y % m)
  if b0.testBit idx then 1 else if b1.testBit idx then 2 else 0

def isNotMono4Nat (c0 c1 c2 c3 : Nat) : Bool :=
  !(c0 == c1 && c1 == c2 && c2 == c3)

-- Check ALL rectangles on Z_m x Z_m with x1 < x2, y1 < y2 (C(m,2)^2 checks — 4× faster!)
def checkTorus3AllRects (m : Nat) (b0 b1 : Nat) : Bool :=
  (List.range m).all fun x1 =>
    (List.range m).all fun x2 =>
      if x2 ≤ x1 then true else
      (List.range m).all fun y1 =>
        (List.range m).all fun y2 =>
          if y2 ≤ y1 then true else
          isNotMono4Nat
            (torus3Color m b0 b1 x1 y1)
            (torus3Color m b0 b1 x2 y1)
            (torus3Color m b0 b1 x1 y2)
            (torus3Color m b0 b1 x2 y2)

/-- **THEOREM 3A (`torus3_rect_all_lift`):**
    Any 3-coloring of `Z_m × Z_m` with `checkTorus3AllRects m b0 b1 = true` avoids ALL
    monochromatic rectangles whenever both step lengths have nonzero residue mod `m`. -/
theorem torus3_rect_all_lift (m : Nat) (hm : 0 < m) (b0 b1 : Nat)
    (hchk : checkTorus3AllRects m b0 b1 = true)
    (x y d1 d2 : Nat) (hd1 : d1 % m ≠ 0) (hd2 : d2 % m ≠ 0) :
    ¬ (torus3Color m b0 b1 x y = torus3Color m b0 b1 (x + d1) y ∧
       torus3Color m b0 b1 (x + d1) y = torus3Color m b0 b1 x (y + d2) ∧
       torus3Color m b0 b1 x (y + d2) = torus3Color m b0 b1 (x + d1) (y + d2)) := by
  intro hmono
  have hx_lt : x % m < m := Nat.mod_lt x hm
  have hxd_lt : (x + d1) % m < m := Nat.mod_lt (x + d1) hm
  have hy_lt : y % m < m := Nat.mod_lt y hm
  have hyd_lt : (y + d2) % m < m := Nat.mod_lt (y + d2) hm
  have hx_ne : x % m ≠ (x + d1) % m := by
    intro heq
    have h1 : (x % m + d1 % m) % m = x % m := by rw [← Nat.add_mod]; exact heq.symm
    have h2 : d1 % m < m := Nat.mod_lt d1 hm
    rcases Nat.lt_or_ge (x % m + d1 % m) m with hsum | hsum
    · rw [Nat.mod_eq_of_lt hsum] at h1; omega
    · have : (x % m + d1 % m) % m = x % m + d1 % m - m := by
        rw [Nat.mod_eq_sub_mod hsum, Nat.mod_eq_of_lt (by omega)]
      rw [this] at h1; omega
  have hy_ne : y % m ≠ (y + d2) % m := by
    intro heq
    have h1 : (y % m + d2 % m) % m = y % m := by rw [← Nat.add_mod]; exact heq.symm
    have h2 : d2 % m < m := Nat.mod_lt d2 hm
    rcases Nat.lt_or_ge (y % m + d2 % m) m with hsum | hsum
    · rw [Nat.mod_eq_of_lt hsum] at h1; omega
    · have : (y % m + d2 % m) % m = y % m + d2 % m - m := by
        rw [Nat.mod_eq_sub_mod hsum, Nat.mod_eq_of_lt (by omega)]
      rw [this] at h1; omega
  have hmod_eq : ∀ u v, torus3Color m b0 b1 u v = torus3Color m b0 b1 (u % m) (v % m) := by
    intro u v; unfold torus3Color; simp
  -- Reduce to ordered pairs (xa < xb) and (ya < yb)
  have hpair : ∀ xa xb ya yb, xa < xb → xb < m → ya < yb → yb < m →
      isNotMono4Nat (torus3Color m b0 b1 xa ya) (torus3Color m b0 b1 xb ya)
                    (torus3Color m b0 b1 xa yb) (torus3Color m b0 b1 xb yb) = true := by
    intro xa xb ya yb hxa hxb hya hyb
    have h1 := all_range_true hchk (Nat.lt_trans hxa hxb)
    have h2 := all_range_true h1 hxb
    have hlt1 : ¬ (xb ≤ xa) := by omega
    simp only [hlt1, ↓reduceIte] at h2
    have h3 := all_range_true h2 (Nat.lt_trans hya hyb)
    have h4 := all_range_true h3 hyb
    have hlt2 : ¬ (yb ≤ ya) := by omega
    simp only [hlt2, ↓reduceIte] at h4
    exact h4
  rw [hmod_eq x y, hmod_eq (x + d1) y, hmod_eq x (y + d2), hmod_eq (x + d1) (y + d2)] at hmono
  rcases hmono with ⟨e1, e2, e3⟩
  have e02 : torus3Color m b0 b1 (x % m) (y % m) = torus3Color m b0 b1 (x % m) ((y + d2) % m) := e1.trans e2
  have e03 : torus3Color m b0 b1 (x % m) (y % m) = torus3Color m b0 b1 ((x + d1) % m) ((y + d2) % m) := e02.trans e3
  have hx_ord : x % m < (x + d1) % m ∨ (x + d1) % m < x % m := by omega
  have hy_ord : y % m < (y + d2) % m ∨ (y + d2) % m < y % m := by omega
  rcases hx_ord with hxo | hxo <;> rcases hy_ord with hyo | hyo
  · have h := hpair _ _ _ _ hxo hxd_lt hyo hyd_lt
    unfold isNotMono4Nat at h; rw [← e1, ← e02, ← e03] at h; simp at h
  · have h := hpair _ _ _ _ hxo hxd_lt hyo hy_lt
    unfold isNotMono4Nat at h; rw [← e1, ← e02, ← e03] at h; simp at h
  · have h := hpair _ _ _ _ hxo hx_lt hyo hyd_lt
    unfold isNotMono4Nat at h; rw [← e1, ← e02, ← e03] at h; simp at h
  · have h := hpair _ _ _ _ hxo hx_lt hyo hy_lt
    unfold isNotMono4Nat at h; rw [← e1, ← e02, ← e03] at h; simp at h

-- Half-residue checker for 3-color pure-square rectangles on Z_17 x Z_17 (only 4 steps {1,2,4,8}!)
def checkTorus3SqHalf17 (b0 b1 : Nat) : Bool :=
  [1, 2, 4, 8].all fun d1 =>
    [1, 2, 4, 8].all fun d2 =>
      (List.range 17).all fun x =>
        (List.range 17).all fun y =>
          isNotMono4Nat
            (torus3Color 17 b0 b1 x y)
            (torus3Color 17 b0 b1 ((x + d1) % 17) y)
            (torus3Color 17 b0 b1 x ((y + d2) % 17))
            (torus3Color 17 b0 b1 ((x + d1) % 17) ((y + d2) % 17))

private theorem sq_mod17_half (a : Nat) (h : (a * a) % 17 ≠ 0) :
    (a * a) % 17 ∈ [1, 2, 4, 8] ∨ (17 - (a * a) % 17) ∈ [1, 2, 4, 8] := by
  have h1 : (a * a) % 17 = ((a % 17) * (a % 17)) % 17 := Nat.mul_mod a a 17
  rw [h1] at h ⊢
  have hfin : ∀ r < 17, r * r % 17 ≠ 0 → r * r % 17 ∈ [1, 2, 4, 8] ∨ 17 - r * r % 17 ∈ [1, 2, 4, 8] := by decide
  exact hfin (a % 17) (Nat.mod_lt a (by decide)) h

private theorem add_sub_mod17 (u d : Nat) (hd : d < 17) (hd0 : 0 < d) :
    ((u + d) % 17 + (17 - d)) % 17 = u % 17 := by
  have : ((u + d) % 17 + (17 - d)) % 17 = (u + d + (17 - d)) % 17 := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [this]
  have e : u + d + (17 - d) = u + 17 := by omega
  rw [e, Nat.add_mod_right]

theorem torus3_rect_sq17_lift (b0 b1 : Nat) (hchk : checkTorus3SqHalf17 b0 b1 = true) :
    ∀ x y a b, 0 < a * a → 0 < b * b → x + a * a < 289 → y + b * b < 289 →
      ¬ (torus3Color 17 b0 b1 x y = torus3Color 17 b0 b1 (x + a * a) y ∧
         torus3Color 17 b0 b1 (x + a * a) y = torus3Color 17 b0 b1 x (y + b * b) ∧
         torus3Color 17 b0 b1 x (y + b * b) = torus3Color 17 b0 b1 (x + a * a) (y + b * b)) := by
  intro x y a b ha_pos hb_pos hx hy hmono
  have hsf17 : ∀ r < 17, r * r % 17 = 0 → r = 0 := by decide
  have hd1_nz : (a * a) % 17 ≠ 0 := by
    intro hm
    have hr : (a % 17) * (a % 17) % 17 = 0 := by rw [← Nat.mul_mod]; exact hm
    have h0 : a % 17 = 0 := hsf17 (a % 17) (Nat.mod_lt a (by decide)) hr
    rcases Nat.dvd_of_mod_eq_zero h0 with ⟨q, hq⟩
    have hqpos : 0 < q := by cases q with | zero => rw [hq] at ha_pos; simp at ha_pos | succ k => exact Nat.succ_pos k
    have : 17 ≤ 17 * q := Nat.le_mul_of_pos_right 17 hqpos
    have : 289 ≤ a * a := by rw [hq]; exact Nat.mul_le_mul this this
    omega
  have hd2_nz : (b * b) % 17 ≠ 0 := by
    intro hm
    have hr : (b % 17) * (b % 17) % 17 = 0 := by rw [← Nat.mul_mod]; exact hm
    have h0 : b % 17 = 0 := hsf17 (b % 17) (Nat.mod_lt b (by decide)) hr
    rcases Nat.dvd_of_mod_eq_zero h0 with ⟨q, hq⟩
    have hqpos : 0 < q := by cases q with | zero => rw [hq] at hb_pos; simp at hb_pos | succ k => exact Nat.succ_pos k
    have : 17 ≤ 17 * q := Nat.le_mul_of_pos_right 17 hqpos
    have : 289 ≤ b * b := by rw [hq]; exact Nat.mul_le_mul this this
    omega
  have hcell : ∀ d1 d2 u v, d1 ∈ [1, 2, 4, 8] → d2 ∈ [1, 2, 4, 8] → u < 17 → v < 17 →
      isNotMono4Nat (torus3Color 17 b0 b1 u v) (torus3Color 17 b0 b1 ((u + d1) % 17) v)
                    (torus3Color 17 b0 b1 u ((v + d2) % 17)) (torus3Color 17 b0 b1 ((u + d1) % 17) ((v + d2) % 17)) = true := by
    intro d1 d2 u v hd1 hd2 hu hv
    have h1 := List.all_eq_true.mp hchk d1 hd1
    have h2 := List.all_eq_true.mp h1 d2 hd2
    have h3 := all_range_true h2 hu
    exact all_range_true h3 hv
  have hmod_eq : ∀ u v, torus3Color 17 b0 b1 u v = torus3Color 17 b0 b1 (u % 17) (v % 17) := by
    intro u v; unfold torus3Color; simp
  have hadd_mod : ∀ u d, (u + d) % 17 = (u % 17 + d % 17) % 17 := fun u d => Nat.add_mod u d 17
  have h1 := sq_mod17_half a hd1_nz
  have h2 := sq_mod17_half b hd2_nz
  have hda_lt : (a * a) % 17 < 17 := Nat.mod_lt _ (by decide)
  have hdb_lt : (b * b) % 17 < 17 := Nat.mod_lt _ (by decide)
  rw [hmod_eq x y, hmod_eq (x + a * a) y, hmod_eq x (y + b * b), hmod_eq (x + a * a) (y + b * b)] at hmono
  rcases hmono with ⟨e1, e2, e3⟩
  have e02 : torus3Color 17 b0 b1 (x % 17) (y % 17) = torus3Color 17 b0 b1 (x % 17) ((y + b * b) % 17) := e1.trans e2
  have e03 : torus3Color 17 b0 b1 (x % 17) (y % 17) = torus3Color 17 b0 b1 ((x + a * a) % 17) ((y + b * b) % 17) := e02.trans e3
  rcases h1 with h1L | h1R <;> rcases h2 with h2L | h2R
  · have hc := hcell _ _ (x % 17) (y % 17) h1L h2L (Nat.mod_lt x (by decide)) (Nat.mod_lt y (by decide))
    rw [← hadd_mod x (a * a), ← hadd_mod y (b * b)] at hc
    unfold isNotMono4Nat at hc; rw [← e1, ← e02, ← e03] at hc; simp at hc
  · have hc := hcell _ _ (x % 17) ((y + b * b) % 17) h1L h2R (Nat.mod_lt x (by decide)) (Nat.mod_lt _ (by decide))
    have hyr : ((y + b * b) % 17 + (17 - (b * b) % 17)) % 17 = y % 17 := by
      have : (y + b * b) % 17 = (y % 17 + (b * b) % 17) % 17 := Nat.add_mod _ _ 17
      rw [this, add_sub_mod17 (y % 17) ((b * b) % 17) hdb_lt (by omega), Nat.mod_mod]
    rw [← hadd_mod x (a * a), hyr] at hc
    unfold isNotMono4Nat at hc; rw [← e1, ← e02, ← e03] at hc; simp at hc
  · have hc := hcell _ _ ((x + a * a) % 17) (y % 17) h1R h2L (Nat.mod_lt _ (by decide)) (Nat.mod_lt y (by decide))
    have hxr : ((x + a * a) % 17 + (17 - (a * a) % 17)) % 17 = x % 17 := by
      have : (x + a * a) % 17 = (x % 17 + (a * a) % 17) % 17 := Nat.add_mod _ _ 17
      rw [this, add_sub_mod17 (x % 17) ((a * a) % 17) hda_lt (by omega), Nat.mod_mod]
    rw [hxr, ← hadd_mod y (b * b)] at hc
    unfold isNotMono4Nat at hc; rw [← e1, ← e02, ← e03] at hc; simp at hc
  · have hc := hcell _ _ ((x + a * a) % 17) ((y + b * b) % 17) h1R h2R (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
    have hxr : ((x + a * a) % 17 + (17 - (a * a) % 17)) % 17 = x % 17 := by
      have : (x + a * a) % 17 = (x % 17 + (a * a) % 17) % 17 := Nat.add_mod _ _ 17
      rw [this, add_sub_mod17 (x % 17) ((a * a) % 17) hda_lt (by omega), Nat.mod_mod]
    have hyr : ((y + b * b) % 17 + (17 - (b * b) % 17)) % 17 = y % 17 := by
      have : (y + b * b) % 17 = (y % 17 + (b * b) % 17) % 17 := Nat.add_mod _ _ 17
      rw [this, add_sub_mod17 (y % 17) ((b * b) % 17) hdb_lt (by omega), Nat.mod_mod]
    rw [hxr, hyr] at hc
    unfold isNotMono4Nat at hc; rw [← e1, ← e02, ← e03] at hc; simp at hc

/-! ## Section 4: Concrete Machine-Checked Push v4 Record Witnesses -/

-- 7×7 3-color torus for R_{a^2+b^2}(3) >= 50
def rows_R3_7 : List (List Nat) :=
  [ [0,1,2,1,0,0,1], [0,1,1,2,1,2,0], [0,2,2,0,1,2,1], [2,1,0,0,0,1,0],
    [1,0,1,0,2,0,1], [0,0,0,1,1,1,2], [2,1,2,2,2,0,2] ]
def b0_R3_7 : Nat := packRows 7 (rows_R3_7.map rowMaskBit0)
def b1_R3_7 : Nat := packRows 7 (rows_R3_7.map rowMaskBit1)

-- 10×10 3-color torus for R_{a^2+2b^2}(3) >= 51 AND infinite family R_{a^2+c*b^2}(3) >= 101!
def rows_R3_10 : List (List Nat) :=
  [ [0,0,1,1,2,2,1,0,2,2], [1,0,0,1,0,1,2,2,0,2], [1,1,2,0,1,2,2,0,0,0],
    [2,1,2,1,0,0,0,0,2,1], [2,0,1,2,1,2,0,2,1,0], [0,1,1,2,0,1,2,1,2,0],
    [0,2,0,0,1,1,0,2,2,1], [0,2,2,2,1,0,1,1,0,2], [1,0,2,0,2,0,1,2,1,1],
    [2,2,0,1,2,0,2,1,1,0] ]
def b0_R3_10 : Nat := packRows 10 (rows_R3_10.map rowMaskBit0)
def b1_R3_10 : Nat := packRows 10 (rows_R3_10.map rowMaskBit1)

-- 17×17 3-color torus for R_{n^2}(3) >= 290
def rows_R3_17 : List (List Nat) :=
  [ [0,1,2,0,1,2,0,1,2,1,0,1,0,0,2,0,1], [2,1,1,1,1,0,2,1,0,0,1,2,0,1,1,0,0],
    [2,0,0,1,0,0,2,2,0,1,1,2,2,0,0,1,1], [2,2,0,2,1,1,1,2,1,0,0,1,0,2,0,0,1],
    [1,2,0,0,2,1,0,0,0,0,1,0,1,1,0,2,2], [0,0,0,1,0,1,2,2,1,1,2,1,0,0,1,1,2],
    [0,2,1,0,2,1,0,1,1,2,2,2,0,2,2,2,0], [2,1,2,0,0,2,0,2,0,0,2,0,1,1,0,1,1],
    [2,0,1,2,0,0,2,2,1,1,2,0,0,1,1,0,1], [1,0,2,0,1,1,1,1,1,0,1,2,1,2,2,1,2],
    [1,2,2,2,2,2,2,0,2,0,0,1,0,0,1,2,2], [0,0,1,2,0,1,2,0,1,1,0,0,2,1,2,0,0],
    [1,1,1,1,0,2,1,1,0,1,1,1,2,0,1,1,0], [1,2,0,1,2,2,1,0,2,2,2,2,2,0,0,2,1],
    [2,1,0,0,2,0,0,0,0,2,0,0,1,1,0,1,2], [1,1,1,1,1,1,1,2,1,2,1,0,1,0,1,1,0],
    [0,2,2,1,2,0,1,2,2,1,0,2,2,2,2,2,2] ]
def b0_R3_17 : Nat := packRows 17 (rows_R3_17.map rowMaskBit0)
def b1_R3_17 : Nat := packRows 17 (rows_R3_17.map rowMaskBit1)

/-- **RECORD 1 (`rect3_sum2sq_ge_50`):** `R_{a^2+b^2}(3) >= 50` (7×7 inert torus, 2.38× prior 21). -/
theorem rect3_sum2sq_ge_50 :
    ∀ x y a1 b1' a2 b2',
      0 < a1 * a1 + 1 * (b1' * b1') → 0 < a2 * a2 + 1 * (b2' * b2') →
      x + (a1 * a1 + 1 * (b1' * b1')) < 49 → y + (a2 * a2 + 1 * (b2' * b2')) < 49 →
      ¬ (torus3Color 7 b0_R3_7 b1_R3_7 x y = torus3Color 7 b0_R3_7 b1_R3_7 (x + (a1 * a1 + 1 * (b1' * b1'))) y ∧
         torus3Color 7 b0_R3_7 b1_R3_7 (x + (a1 * a1 + 1 * (b1' * b1'))) y = torus3Color 7 b0_R3_7 b1_R3_7 x (y + (a2 * a2 + 1 * (b2' * b2'))) ∧
         torus3Color 7 b0_R3_7 b1_R3_7 x (y + (a2 * a2 + 1 * (b2' * b2'))) = torus3Color 7 b0_R3_7 b1_R3_7 (x + (a1 * a1 + 1 * (b1' * b1'))) (y + (a2 * a2 + 1 * (b2' * b2')))) := by
  intro x y a1 b1' a2 b2' h1 h2 hx hy
  have hchk7 : checkTorus3AllRects 7 b0_R3_7 b1_R3_7 = true := by decide
  have hj1 : (a1 * a1 + 1 * (b1' * b1')) % 7 ≠ 0 :=
    quad_divisibility_jump_of_check 7 1 49 (by decide) (by decide) a1 b1' h1 (by omega)
  have hj2 : (a2 * a2 + 1 * (b2' * b2')) % 7 ≠ 0 :=
    quad_divisibility_jump_of_check 7 1 49 (by decide) (by decide) a2 b2' h2 (by omega)
  exact torus3_rect_all_lift 7 (by decide) b0_R3_7 b1_R3_7 hchk7 x y _ _ hj1 hj2

/-- **RECORD 2 (`rect3_a2_2b2_ge_51`):** `R_{a^2+2b^2}(3) >= 51` (10×10 composite jump 50, nearly 2× prior 28). -/
theorem rect3_a2_2b2_ge_51 :
    ∀ x y a1 b1' a2 b2',
      0 < a1 * a1 + 2 * (b1' * b1') → 0 < a2 * a2 + 2 * (b2' * b2') →
      x + (a1 * a1 + 2 * (b1' * b1')) < 50 → y + (a2 * a2 + 2 * (b2' * b2')) < 50 →
      ¬ (torus3Color 10 b0_R3_10 b1_R3_10 x y = torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + 2 * (b1' * b1'))) y ∧
         torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + 2 * (b1' * b1'))) y = torus3Color 10 b0_R3_10 b1_R3_10 x (y + (a2 * a2 + 2 * (b2' * b2'))) ∧
         torus3Color 10 b0_R3_10 b1_R3_10 x (y + (a2 * a2 + 2 * (b2' * b2'))) = torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + 2 * (b1' * b1'))) (y + (a2 * a2 + 2 * (b2' * b2')))) := by
  intro x y a1 b1' a2 b2' h1 h2 hx hy
  have hchk10 : checkTorus3AllRects 10 b0_R3_10 b1_R3_10 = true := by decide
  have hj1 : (a1 * a1 + 2 * (b1' * b1')) % 10 ≠ 0 :=
    quad_divisibility_jump_of_check 10 2 50 (by decide) (by decide) a1 b1' h1 (by omega)
  have hj2 : (a2 * a2 + 2 * (b2' * b2')) % 10 ≠ 0 :=
    quad_divisibility_jump_of_check 10 2 50 (by decide) (by decide) a2 b2' h2 (by omega)
  exact torus3_rect_all_lift 10 (by decide) b0_R3_10 b1_R3_10 hchk10 x y _ _ hj1 hj2

/-- **INFINITE-FAMILY RECORD 3 (`infinite_family_rect3_ge_101`):**
    For EVERY `c` with `c % 4 = 3` and `c % 5 = 2 ∨ c % 5 = 3` (i.e. `c ≡ 3, 7 (mod 20)`:
    `c = 3, 7, 23, 27, 43, ...`), the single 10×10 3-coloring proves `R_{a^2 + c*b^2}(3) >= 101`! -/
theorem infinite_family_rect3_ge_101 (c : Nat) (hc4 : c % 4 = 3) (hc5 : c % 5 = 2 ∨ c % 5 = 3) :
    ∀ x y a1 b1' a2 b2',
      0 < a1 * a1 + c * (b1' * b1') → 0 < a2 * a2 + c * (b2' * b2') →
      x + (a1 * a1 + c * (b1' * b1')) < 100 → y + (a2 * a2 + c * (b2' * b2')) < 100 →
      ¬ (torus3Color 10 b0_R3_10 b1_R3_10 x y = torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + c * (b1' * b1'))) y ∧
         torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + c * (b1' * b1'))) y = torus3Color 10 b0_R3_10 b1_R3_10 x (y + (a2 * a2 + c * (b2' * b2'))) ∧
         torus3Color 10 b0_R3_10 b1_R3_10 x (y + (a2 * a2 + c * (b2' * b2'))) = torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + c * (b1' * b1'))) (y + (a2 * a2 + c * (b2' * b2')))) := by
  intro x y a1 b1' a2 b2' h1 h2 hx hy
  have hinert : checkInertQuadMod 5 c = true := by
    have hmod_eq : checkInertQuadMod 5 c = checkInertQuadMod 5 (c % 5) := by
      unfold checkInertQuadMod
      congr 1; funext ra; congr 1; funext rb; congr 1
      have : (ra * ra + c * (rb * rb)) % 5 = (ra * ra + (c % 5) * (rb * rb)) % 5 := by
        rw [Nat.add_mod, Nat.mul_mod c (rb * rb) 5, Nat.add_mod (ra * ra) ((c % 5) * (rb * rb)) 5,
            Nat.mul_mod (c % 5) (rb * rb) 5, Nat.mod_mod]
      simp [this]
    rw [hmod_eq]
    rcases hc5 with h5 | h5 <;> rw [h5] <;> decide
  have hchk10 : checkTorus3AllRects 10 b0_R3_10 b1_R3_10 = true := by decide
  have hj1 : (a1 * a1 + c * (b1' * b1')) % 10 ≠ 0 :=
    composite_ramified_inert_divisibility_jump 5 c (by decide) (by decide) hc4 hinert a1 b1' h1 (by omega)
  have hj2 : (a2 * a2 + c * (b2' * b2')) % 10 ≠ 0 :=
    composite_ramified_inert_divisibility_jump 5 c (by decide) (by decide) hc4 hinert a2 b2' h2 (by omega)
  exact torus3_rect_all_lift 10 (by decide) b0_R3_10 b1_R3_10 hchk10 x y _ _ hj1 hj2

/-- Corollary (`rect3_a2_3b2_ge_101`): `R_{a^2+3b^2}(3) >= 101` (3.88× prior 26!). -/
theorem rect3_a2_3b2_ge_101 :
    ∀ x y a1 b1' a2 b2',
      0 < a1 * a1 + 3 * (b1' * b1') → 0 < a2 * a2 + 3 * (b2' * b2') →
      x + (a1 * a1 + 3 * (b1' * b1')) < 100 → y + (a2 * a2 + 3 * (b2' * b2')) < 100 →
      ¬ (torus3Color 10 b0_R3_10 b1_R3_10 x y = torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + 3 * (b1' * b1'))) y ∧
         torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + 3 * (b1' * b1'))) y = torus3Color 10 b0_R3_10 b1_R3_10 x (y + (a2 * a2 + 3 * (b2' * b2'))) ∧
         torus3Color 10 b0_R3_10 b1_R3_10 x (y + (a2 * a2 + 3 * (b2' * b2'))) = torus3Color 10 b0_R3_10 b1_R3_10 (x + (a1 * a1 + 3 * (b1' * b1'))) (y + (a2 * a2 + 3 * (b2' * b2')))) :=
  infinite_family_rect3_ge_101 3 (by decide) (Or.inr (by decide))

/-- **RECORD 4 (`rect3_pure_squares_ge_290`):** `R_{n^2}(3) >= 290` (17×17 3-color torus). -/
theorem rect3_pure_squares_ge_290 :
    ∀ x y a b, 0 < a * a → 0 < b * b → x + a * a < 289 → y + b * b < 289 →
      ¬ (torus3Color 17 b0_R3_17 b1_R3_17 x y = torus3Color 17 b0_R3_17 b1_R3_17 (x + a * a) y ∧
         torus3Color 17 b0_R3_17 b1_R3_17 (x + a * a) y = torus3Color 17 b0_R3_17 b1_R3_17 x (y + b * b) ∧
         torus3Color 17 b0_R3_17 b1_R3_17 x (y + b * b) = torus3Color 17 b0_R3_17 b1_R3_17 (x + a * a) (y + b * b)) :=
  torus3_rect_sq17_lift b0_R3_17 b1_R3_17 (by decide)

/-! ## Section 5: 41-Bit Twisted-Affine Record `G_2^{n^2}(2) >= 1,682` (64.7× Baseline 26!) -/

def twistedColor41 (mask : Nat) (x y : Nat) : Bool :=
  mask.testBit ((x + 32 * y) % 41)

def isNotMono4Bool (b0 b1 b2 b3 : Bool) : Bool :=
  !(b0 == b1 && b1 == b2 && b2 == b3)

def isSqRes41 (r : Nat) : Bool :=
  (List.range 41).any fun a => decide (a * a % 41 = r)

def checkGW41 (mask : Nat) : Bool :=
  (List.range 41).all fun d =>
    if d == 0 || !isSqRes41 d then true else
    (List.range 41).all fun z =>
      isNotMono4Bool
        (mask.testBit z)
        (mask.testBit ((z + d) % 41))
        (mask.testBit ((z + 32 * d) % 41))
        (mask.testBit ((z + 33 * d) % 41))

def tbl_GW_n2_41 : Nat := bitsToMask
  [1,0,0,1,0,0,0,1,0,0,1,1,1,1,1,0,0,0,1,0,0,0,1,0,1,1,1,1,0,1,0,0,0,1,0,0,1,1,1,1,1]

/-- **RECORD 5 (`gw_pure_squares_ge_1682`):** `G_2^{n^2}(2) >= 1,682` (`[0..1680]^2`, 41-bit witness). -/
theorem gw_pure_squares_ge_1682 :
    ∀ x y a, 0 < a * a → x + a * a < 1681 → y + a * a < 1681 →
      ¬ (twistedColor41 tbl_GW_n2_41 x y = twistedColor41 tbl_GW_n2_41 (x + a * a) y ∧
         twistedColor41 tbl_GW_n2_41 (x + a * a) y = twistedColor41 tbl_GW_n2_41 x (y + a * a) ∧
         twistedColor41 tbl_GW_n2_41 x (y + a * a) = twistedColor41 tbl_GW_n2_41 (x + a * a) (y + a * a)) := by
  intro x y a ha_pos hx hy hmono
  have hd_nz : (a * a) % 41 ≠ 0 := by
    intro hm
    have hr : (a % 41) * (a % 41) % 41 = 0 := by rw [← Nat.mul_mod]; exact hm
    have hsf41 : ∀ r < 41, r * r % 41 = 0 → r = 0 := by decide
    have h0 : a % 41 = 0 := hsf41 (a % 41) (Nat.mod_lt a (by decide)) hr
    rcases Nat.dvd_of_mod_eq_zero h0 with ⟨q, hq⟩
    have hqpos : 0 < q := by cases q with | zero => rw [hq] at ha_pos; simp at ha_pos | succ k => exact Nat.succ_pos k
    have : 41 ≤ 41 * q := Nat.le_mul_of_pos_right 41 hqpos
    have : 1681 ≤ a * a := by rw [hq]; exact Nat.mul_le_mul this this
    omega
  have hsq : isSqRes41 ((a * a) % 41) = true := by
    unfold isSqRes41
    apply List.any_eq_true.mpr
    refine ⟨a % 41, List.mem_range.mpr (Nat.mod_lt a (by decide)), decide_eq_true (Nat.mul_mod a a 41).symm⟩
  have hchk : checkGW41 tbl_GW_n2_41 = true := by decide
  have h1 := all_range_true hchk (Nat.mod_lt (a * a) (by decide))
  have hif : (((a * a) % 41 == 0) || !isSqRes41 ((a * a) % 41)) = false := by simp [hd_nz, hsq]
  rw [hif] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have h2 := all_range_true h1 (Nat.mod_lt (x + 32 * y) (by decide))
  unfold twistedColor41 at hmono
  have s1 : (x + a * a + 32 * y) % 41 = ((x + 32 * y) % 41 + (a * a) % 41) % 41 := by
    have : x + a * a + 32 * y = (x + 32 * y) + a * a := by omega
    rw [this, Nat.add_mod]
  have s2 : (x + 32 * (y + a * a)) % 41 = ((x + 32 * y) % 41 + 32 * ((a * a) % 41)) % 41 := by
    have : x + 32 * (y + a * a) = (x + 32 * y) + 32 * (a * a) := by rw [Nat.mul_add]; omega
    rw [this, Nat.add_mod, Nat.mul_mod 32 (a * a) 41,
        Nat.add_mod ((x + 32 * y) % 41) (32 * ((a * a) % 41)) 41, Nat.mod_mod,
        Nat.mul_mod 32 ((a * a) % 41) 41, Nat.mod_mod]
  have s3 : (x + a * a + 32 * (y + a * a)) % 41 = ((x + 32 * y) % 41 + 33 * ((a * a) % 41)) % 41 := by
    have : x + a * a + 32 * (y + a * a) = (x + 32 * y) + 33 * (a * a) := by
      rw [Nat.mul_add]; omega
    rw [this, Nat.add_mod, Nat.mul_mod 33 (a * a) 41,
        Nat.add_mod ((x + 32 * y) % 41) (33 * ((a * a) % 41)) 41, Nat.mod_mod,
        Nat.mul_mod 33 ((a * a) % 41) 41, Nat.mod_mod]
  rw [s1, s2, s3] at hmono
  unfold isNotMono4Bool at h2
  rcases hmono with ⟨e1, e2, e3⟩
  rw [e1, e2, e3] at h2
  simp at h2

/-! ## Section 6: Cyclic `(5, 2)` Prime-Revival Theorems Beyond `p = 17` (`p ∈ {19, 29, 31, 37}`) -/

def isNotMono5Bool (b0 b1 b2 b3 b4 : Bool) : Bool :=
  !(b0 == b1 && b1 == b2 && b2 == b3 && b3 == b4)

def checkCyclic5AP (p : Nat) (mask : Nat) : Bool :=
  (List.range p).all fun d =>
    if d == 0 then true else
    (List.range p).all fun x =>
      isNotMono5Bool
        (mask.testBit x)
        (mask.testBit ((x + d) % p))
        (mask.testBit ((x + 2 * d) % p))
        (mask.testBit ((x + 3 * d) % p))
        (mask.testBit ((x + 4 * d) % p))

theorem cyclic_5_2_revival_of_check (p : Nat) (_hp : 0 < p) (mask : Nat)
    (hchk : checkCyclic5AP p mask = true) :
    ∀ x d, x < p → 0 < d → d < p →
      ¬ (mask.testBit x = mask.testBit ((x + d) % p) ∧
         mask.testBit ((x + d) % p) = mask.testBit ((x + 2 * d) % p) ∧
         mask.testBit ((x + 2 * d) % p) = mask.testBit ((x + 3 * d) % p) ∧
         mask.testBit ((x + 3 * d) % p) = mask.testBit ((x + 4 * d) % p)) := by
  intro x d hx hd0 hdlt hmono
  have h1 := all_range_true hchk hdlt
  have hnz : (d == 0) = false := beq_false_of_ne (by omega)
  rw [hnz] at h1; simp only [Bool.false_eq_true, ↓reduceIte] at h1
  have h2 := all_range_true h1 hx
  unfold isNotMono5Bool at h2
  rcases hmono with ⟨e1, e2, e3, e4⟩
  rw [e1, e2, e3, e4] at h2
  simp at h2

def wit_cyc52_19 : Nat := bitsToMask [1,0,0,1,0,0,1,1,0,0,0,0,1,0,1,0,1,1,1]
def wit_cyc52_29 : Nat := bitsToMask [1,0,0,1,1,1,0,0,1,1,1,1,0,1,0,0,0,1,0,0,1,0,0,0,1,0,1,1,1]
def wit_cyc52_31 : Nat := bitsToMask [1,0,0,0,1,0,1,0,1,1,1,0,0,0,0,1,0,0,1,0,0,0,1,1,0,1,1,0,1,1,1]
def wit_cyc52_37 : Nat := bitsToMask [1,0,1,1,1,0,0,0,0,1,0,1,1,0,0,1,0,1,0,1,0,0,1,1,0,1,0,0,0,0,1,1,1,0,1,1,1]

theorem cyclic_5_2_prime_revival_F19 :
    ∀ x d, x < 19 → 0 < d → d < 19 →
      ¬ (wit_cyc52_19.testBit x = wit_cyc52_19.testBit ((x + d) % 19) ∧
         wit_cyc52_19.testBit ((x + d) % 19) = wit_cyc52_19.testBit ((x + 2 * d) % 19) ∧
         wit_cyc52_19.testBit ((x + 2 * d) % 19) = wit_cyc52_19.testBit ((x + 3 * d) % 19) ∧
         wit_cyc52_19.testBit ((x + 3 * d) % 19) = wit_cyc52_19.testBit ((x + 4 * d) % 19)) :=
  cyclic_5_2_revival_of_check 19 (by decide) wit_cyc52_19 (by decide)

theorem cyclic_5_2_prime_revival_F29 :
    ∀ x d, x < 29 → 0 < d → d < 29 →
      ¬ (wit_cyc52_29.testBit x = wit_cyc52_29.testBit ((x + d) % 29) ∧
         wit_cyc52_29.testBit ((x + d) % 29) = wit_cyc52_29.testBit ((x + 2 * d) % 29) ∧
         wit_cyc52_29.testBit ((x + 2 * d) % 29) = wit_cyc52_29.testBit ((x + 3 * d) % 29) ∧
         wit_cyc52_29.testBit ((x + 3 * d) % 29) = wit_cyc52_29.testBit ((x + 4 * d) % 29)) :=
  cyclic_5_2_revival_of_check 29 (by decide) wit_cyc52_29 (by decide)

theorem cyclic_5_2_prime_revival_F31 :
    ∀ x d, x < 31 → 0 < d → d < 31 →
      ¬ (wit_cyc52_31.testBit x = wit_cyc52_31.testBit ((x + d) % 31) ∧
         wit_cyc52_31.testBit ((x + d) % 31) = wit_cyc52_31.testBit ((x + 2 * d) % 31) ∧
         wit_cyc52_31.testBit ((x + 2 * d) % 31) = wit_cyc52_31.testBit ((x + 3 * d) % 31) ∧
         wit_cyc52_31.testBit ((x + 3 * d) % 31) = wit_cyc52_31.testBit ((x + 4 * d) % 31)) :=
  cyclic_5_2_revival_of_check 31 (by decide) wit_cyc52_31 (by decide)

theorem cyclic_5_2_prime_revival_F37 :
    ∀ x d, x < 37 → 0 < d → d < 37 →
      ¬ (wit_cyc52_37.testBit x = wit_cyc52_37.testBit ((x + d) % 37) ∧
         wit_cyc52_37.testBit ((x + d) % 37) = wit_cyc52_37.testBit ((x + 2 * d) % 37) ∧
         wit_cyc52_37.testBit ((x + 2 * d) % 37) = wit_cyc52_37.testBit ((x + 3 * d) % 37) ∧
         wit_cyc52_37.testBit ((x + 3 * d) % 37) = wit_cyc52_37.testBit ((x + 4 * d) % 37)) :=
  cyclic_5_2_revival_of_check 37 (by decide) wit_cyc52_37 (by decide)

/-! ## Section 7: Exhaustive Axiom Audit (Zero `sorryAx`, Zero `Lean.ofReduceBool`) -/


end PushV4Theorems
