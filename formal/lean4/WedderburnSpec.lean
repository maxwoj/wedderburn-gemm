/-
  wedderburn-gemm — Frozen Formal Specification (Phase 10 / P10-REQ-04)
  Zero external dependencies (pure Lean 4 kernel, no Mathlib).
  Defines exact integer structure-constant tensors for C (d=2), H (d=4), and
  non-associative Cayley-Dickson Octonions O (d=8), exact integer/dyadic bilinear
  factorizations (U, V, W), and Burgisser-Clausen-Shokrollahi cyclic-transpose duality.
-/

namespace WedderburnSpec

/-- Sum of `f i` for `i = 0, 1, ..., n - 1` over exact integers `Int`. -/
def sumFin : (n : Nat) → (Fin n → Int) → Int
  | 0, _     => 0
  | n + 1, f => sumFin n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

/-- Complex numbers C (dim = 2): basis {1, i} with i^2 = -1. -/
def T_C (i j k : Fin 2) : Int :=
  match i.val, j.val, k.val with
  | 0, 0, 0 =>  1
  | 0, 1, 1 =>  1
  | 1, 0, 1 =>  1
  | 1, 1, 0 => -1
  | _, _, _ =>  0

/-- Quaternions H (dim = 4): basis {1, i, j, k} matching `wb::make_quaternion()`. -/
def T_H (i j k : Fin 4) : Int :=
  let outIdx : Nat :=
    match i.val, j.val with
    | 0, x => x
    | x, 0 => x
    | 1, 1 => 0 | 1, 2 => 3 | 1, 3 => 2
    | 2, 1 => 3 | 2, 2 => 0 | 2, 3 => 1
    | 3, 1 => 2 | 3, 2 => 1 | 3, 3 => 0
    | _, _ => 0
  let sgn : Int :=
    match i.val, j.val with
    | 0, _ =>  1
    | _, 0 =>  1
    | 1, 1 => -1 | 1, 2 =>  1 | 1, 3 => -1
    | 2, 1 => -1 | 2, 2 => -1 | 2, 3 =>  1
    | 3, 1 =>  1 | 3, 2 => -1 | 3, 3 => -1
    | _, _ =>  0
  if k.val == outIdx then sgn else 0

/-- Quaternion conjugation sign on basis {1, i, j, k}: (+1, -1, -1, -1). -/
def conjSignH (i : Nat) : Int :=
  if i == 0 then 1 else -1

/-- Non-associative Octonions O = H (+) l*H (dim = 8) via Cayley-Dickson doubling:
    (a, b) * (c, d) = (a*c - conj(d)*b, d*a + b*conj(c)), matching `wb::make_octonion()`. -/
def T_O (i j k : Fin 8) : Int :=
  if h1 : i.val < 4 ∧ j.val < 4 ∧ k.val < 4 then
    T_H ⟨i.val, h1.1⟩ ⟨j.val, h1.2.1⟩ ⟨k.val, h1.2.2⟩
  else if h2 : i.val ≥ 4 ∧ j.val ≥ 4 ∧ k.val < 4 then
    -- (0, b) * (0, d) = (-conj(d)*b, 0): d = j-4 (left in H), b = i-4 (right in H)
    let dIdx := j.val - 4
    let bIdx := i.val - 4
    if hd : dIdx < 4 ∧ bIdx < 4 then
      -(conjSignH dIdx) * T_H ⟨dIdx, hd.1⟩ ⟨bIdx, hd.2⟩ ⟨k.val, h2.2.2⟩
    else 0
  else if h3 : i.val < 4 ∧ j.val ≥ 4 ∧ k.val ≥ 4 then
    -- (a, 0) * (0, d) = (0, d*a): d = j-4 (left), a = i (right), out = k-4
    let dIdx := j.val - 4
    let kIdx := k.val - 4
    if hd : dIdx < 4 ∧ kIdx < 4 then
      T_H ⟨dIdx, hd.1⟩ ⟨i.val, h3.1⟩ ⟨kIdx, hd.2⟩
    else 0
  else if h4 : i.val ≥ 4 ∧ j.val < 4 ∧ k.val ≥ 4 then
    -- (0, b) * (c, 0) = (0, b*conj(c)): b = i-4 (left), c = j (right), out = k-4
    let bIdx := i.val - 4
    let kIdx := k.val - 4
    if hd : bIdx < 4 ∧ kIdx < 4 then
      (conjSignH j.val) * T_H ⟨bIdx, hd.1⟩ ⟨j.val, h4.2.1⟩ ⟨kIdx, hd.2⟩
    else 0
  else 0

/-- Exact integer/dyadic bilinear tensor identity:
    For all i, j, k in Fin d: sum_{r=0}^{R-1} U(r,i) * V(r,j) * W(r,k) = scale * T(i,j,k). -/
def ExactBilinearFactor (d R : Nat) (scale : Int)
    (T : Fin d → Fin d → Fin d → Int)
    (U V W : Fin R → Fin d → Int) : Prop :=
  ∀ (i j k : Fin d),
    sumFin R (fun r => U r i * V r j * W r k) = scale * T i j k

/-- Exact associativity predicate for structure constants T_{ijk}. -/
def IsAssociative (d : Nat) (T : Fin d → Fin d → Fin d → Int) : Prop :=
  ∀ (i j k m : Fin d),
    sumFin d (fun p => T i j p * T p k m) = sumFin d (fun p => T j k p * T i p m)

/-- Exact basis alternativity predicate: (e_i e_i) e_j = e_i (e_i e_j) and (e_j e_i) e_i = e_j (e_i e_i). -/
def IsBasisAlternative (d : Nat) (T : Fin d → Fin d → Fin d → Int) : Prop :=
  ∀ (i j m : Fin d),
    sumFin d (fun p => T i i p * T p j m) = sumFin d (fun p => T i j p * T i p m) ∧
    sumFin d (fun p => T j i p * T p i m) = sumFin d (fun p => T i i p * T j p m)

/-- Forward, bwd_dA, and bwd_dB bilinear contractions for any (U, V, W) factor table. -/
def bilinearFwd {d R : Nat} (U V W : Fin R → Fin d → Int) (a b : Fin d → Int) (k : Fin d) : Int :=
  sumFin R (fun r => sumFin d (fun i => U r i * a i) * sumFin d (fun j => V r j * b j) * W r k)

def bilinearBwdA {d R : Nat} (U V W : Fin R → Fin d → Int) (dC b : Fin d → Int) (i : Fin d) : Int :=
  sumFin R (fun r => sumFin d (fun k => W r k * dC k) * sumFin d (fun j => V r j * b j) * U r i)

def bilinearBwdB {d R : Nat} (U V W : Fin R → Fin d → Int) (a dC : Fin d → Int) (j : Fin d) : Int :=
  sumFin R (fun r => sumFin d (fun i => U r i * a i) * sumFin d (fun k => W r k * dC k) * V r j)

/-- Inner product of two integer vectors of length d. -/
def dotFin {d : Nat} (x y : Fin d → Int) : Int :=
  sumFin d (fun i => x i * y i)

end WedderburnSpec
