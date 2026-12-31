/-
  wedderburn-gemm — Machine-Checked Zero-Axiom Bilinear Factor Certificates (Phase 10 / P10-REQ-04)
  Verified under Lean v4.34.1 pure kernel reduction (complete kernel proofs, zero external axioms).
  Tables below match `wb::detail::make_leaf_scheme` (Gauss 3M, Howell-Lafon 8M) and
  `wb::compile_cayley_dickson_octonion` (Cayley-Dickson 32M) entry-for-entry.
-/
import WedderburnSpec

open WedderburnSpec

namespace WedderburnCerts

-- ============================================================================
-- 1. Gauss / Karatsuba 3M Complex Multiplication (dim = 2, rank = 3, scale = 1)
-- ============================================================================
-- BEGIN_TABLE_GAUSS_3M
def U_C3 : Fin 3 → Fin 2 → Int
  | ⟨0, _⟩, ⟨0, _⟩ =>  1 | ⟨0, _⟩, ⟨1, _⟩ =>  0
  | ⟨1, _⟩, ⟨0, _⟩ =>  0 | ⟨1, _⟩, ⟨1, _⟩ =>  1
  | ⟨2, _⟩, ⟨0, _⟩ =>  1 | ⟨2, _⟩, ⟨1, _⟩ =>  1

def V_C3 : Fin 3 → Fin 2 → Int
  | ⟨0, _⟩, ⟨0, _⟩ =>  1 | ⟨0, _⟩, ⟨1, _⟩ =>  0
  | ⟨1, _⟩, ⟨0, _⟩ =>  0 | ⟨1, _⟩, ⟨1, _⟩ =>  1
  | ⟨2, _⟩, ⟨0, _⟩ =>  1 | ⟨2, _⟩, ⟨1, _⟩ =>  1

def W_C3 : Fin 3 → Fin 2 → Int
  | ⟨0, _⟩, ⟨0, _⟩ =>  1 | ⟨0, _⟩, ⟨1, _⟩ => -1
  | ⟨1, _⟩, ⟨0, _⟩ => -1 | ⟨1, _⟩, ⟨1, _⟩ => -1
  | ⟨2, _⟩, ⟨0, _⟩ =>  0 | ⟨2, _⟩, ⟨1, _⟩ =>  1
-- END_TABLE_GAUSS_3M

theorem gauss_3m_exact : ExactBilinearFactor 2 3 1 T_C U_C3 V_C3 W_C3 := by
  unfold ExactBilinearFactor
  decide

-- ============================================================================
-- 2. Howell-Lafon / de Groote 8M Quaternion Multiplication (dim = 4, rank = 8, scale = 2)
--    W2_H8 stores exact integer 2 * W so half-integers (+-0.5) are exact +-1 in Int!
-- ============================================================================
-- BEGIN_TABLE_HOWELL_LAFON_8M
def U_H8 (r : Fin 8) (i : Fin 4) : Int :=
  match r.val, i.val with
  | 0, 0 =>  1 | 0, 1 =>  1 | 0, 2 =>  0 | 0, 3 =>  0
  | 1, 0 =>  0 | 1, 1 =>  0 | 1, 2 => -1 | 1, 3 =>  1
  | 2, 0 => -1 | 2, 1 =>  1 | 2, 2 =>  0 | 2, 3 =>  0
  | 3, 0 =>  0 | 3, 1 =>  0 | 3, 2 =>  1 | 3, 3 =>  1
  | 4, 0 =>  0 | 4, 1 =>  1 | 4, 2 =>  0 | 4, 3 =>  1
  | 5, 0 =>  0 | 5, 1 =>  1 | 5, 2 =>  0 | 5, 3 => -1
  | 6, 0 =>  1 | 6, 1 =>  0 | 6, 2 =>  1 | 6, 3 =>  0
  | 7, 0 =>  1 | 7, 1 =>  0 | 7, 2 => -1 | 7, 3 =>  0
  | _, _ =>  0

def V_H8 (r : Fin 8) (j : Fin 4) : Int :=
  match r.val, j.val with
  | 0, 0 =>  1 | 0, 1 =>  1 | 0, 2 =>  0 | 0, 3 =>  0
  | 1, 0 =>  0 | 1, 1 =>  0 | 1, 2 =>  1 | 1, 3 => -1
  | 2, 0 =>  0 | 2, 1 =>  0 | 2, 2 =>  1 | 2, 3 =>  1
  | 3, 0 => -1 | 3, 1 =>  1 | 3, 2 =>  0 | 3, 3 =>  0
  | 4, 0 =>  0 | 4, 1 =>  1 | 4, 2 =>  1 | 4, 3 =>  0
  | 5, 0 =>  0 | 5, 1 =>  1 | 5, 2 => -1 | 5, 3 =>  0
  | 6, 0 =>  1 | 6, 1 =>  0 | 6, 2 =>  0 | 6, 3 => -1
  | 7, 0 =>  1 | 7, 1 =>  0 | 7, 2 =>  0 | 7, 3 =>  1
  | _, _ =>  0

def W2_H8 (r : Fin 8) (k : Fin 4) : Int :=
  match r.val, k.val with
  | 0, 0 =>  0 | 0, 1 =>  2 | 0, 2 =>  0 | 0, 3 =>  0
  | 1, 0 =>  2 | 1, 1 =>  0 | 1, 2 =>  0 | 1, 3 =>  0
  | 2, 0 =>  0 | 2, 1 =>  0 | 2, 2 => -2 | 2, 3 =>  0
  | 3, 0 =>  0 | 3, 1 =>  0 | 3, 2 =>  0 | 3, 3 => -2
  | 4, 0 => -1 | 4, 1 => -1 | 4, 2 =>  1 | 4, 3 =>  1
  | 5, 0 => -1 | 5, 1 => -1 | 5, 2 => -1 | 5, 3 => -1
  | 6, 0 =>  1 | 6, 1 => -1 | 6, 2 =>  1 | 6, 3 => -1
  | 7, 0 =>  1 | 7, 1 => -1 | 7, 2 => -1 | 7, 3 =>  1
  | _, _ =>  0
-- END_TABLE_HOWELL_LAFON_8M

theorem howell_lafon_8m_exact : ExactBilinearFactor 4 8 2 T_H U_H8 V_H8 W2_H8 := by
  unfold ExactBilinearFactor
  decide

theorem quaternion_associative_exact : IsAssociative 4 T_H := by
  unfold IsAssociative
  decide

-- ============================================================================
-- 3. Stage 1C Cayley-Dickson Octonion 32M Multiplication (dim = 8, rank = 32, scale = 2)
--    Exact construction matching `wb::compile_cayley_dickson_octonion` (4 x Howell-Lafon 8M)!
-- ============================================================================
def U_O32 (r : Fin 32) (i : Fin 8) : Int :=
  let blk := r.val / 8
  let lr : Fin 8 := ⟨r.val % 8, Nat.mod_lt r.val (by decide)⟩
  match blk with
  | 0 => if h : i.val < 4 then U_H8 lr ⟨i.val, h⟩ else 0
  | 1 => if h : i.val ≥ 4 then V_H8 lr ⟨i.val - 4, by omega⟩ else 0
  | 2 => if h : i.val < 4 then V_H8 lr ⟨i.val, h⟩ else 0
  | 3 => if h : i.val ≥ 4 then U_H8 lr ⟨i.val - 4, by omega⟩ else 0
  | _ => 0

def V_O32 (r : Fin 32) (j : Fin 8) : Int :=
  let blk := r.val / 8
  let lr : Fin 8 := ⟨r.val % 8, Nat.mod_lt r.val (by decide)⟩
  match blk with
  | 0 => if h : j.val < 4 then V_H8 lr ⟨j.val, h⟩ else 0
  | 1 => if h : j.val ≥ 4 then U_H8 lr ⟨j.val - 4, by omega⟩ * conjSignH (j.val - 4) else 0
  | 2 => if h : j.val ≥ 4 then U_H8 lr ⟨j.val - 4, by omega⟩ else 0
  | 3 => if h : j.val < 4 then V_H8 lr ⟨j.val, h⟩ * conjSignH j.val else 0
  | _ => 0

def W2_O32 (r : Fin 32) (k : Fin 8) : Int :=
  let blk := r.val / 8
  let lr : Fin 8 := ⟨r.val % 8, Nat.mod_lt r.val (by decide)⟩
  match blk with
  | 0 => if h : k.val < 4 then W2_H8 lr ⟨k.val, h⟩ else 0
  | 1 => if h : k.val < 4 then -(W2_H8 lr ⟨k.val, h⟩) else 0
  | 2 => if h : k.val ≥ 4 then W2_H8 lr ⟨k.val - 4, by omega⟩ else 0
  | 3 => if h : k.val ≥ 4 then W2_H8 lr ⟨k.val - 4, by omega⟩ else 0
  | _ => 0

theorem octonion_32m_exact : ExactBilinearFactor 8 32 2 T_O U_O32 V_O32 W2_O32 := by
  unfold ExactBilinearFactor
  decide

/-- Machine-checked non-associativity witness for O: (e_1 * e_2) * e_4 != e_1 * (e_2 * e_4).
    Formally justifies fail-closed rejection of Octonions from Maehara-Murota & C4-POLAR. -/
theorem octonion_non_associative_witness : ¬ IsAssociative 8 T_O := by
  intro h
  have h124 := h ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨4, by decide⟩ ⟨7, by decide⟩
  revert h124
  decide

/-- Machine-checked basis alternativity of Octonions O. -/
theorem octonion_basis_alternative_exact : IsBasisAlternative 8 T_O := by
  unfold IsBasisAlternative
  decide

-- ============================================================================
-- 4. Burgisser-Clausen-Shokrollahi (1997) Exact Cyclic-Transpose Adjoint Duality
--    Proved symbolically for ALL d, R, U, V, W, a, b, dC (associative OR non-associative!)
-- ============================================================================
private theorem sumFin_add (n : Nat) (f g : Fin n → Int) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin, ih]
    omega

private theorem sumFin_mul_left (n : Nat) (c : Int) (f : Fin n → Int) :
    sumFin n (fun i => c * f i) = c * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin, ih, Int.mul_add]

private theorem sumFin_mul_right (n : Nat) (f : Fin n → Int) (c : Int) :
    sumFin n (fun i => f i * c) = sumFin n f * c := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin, ih, Int.add_mul]

private theorem sumFin_zero (n : Nat) : sumFin n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [sumFin, ih]

private theorem sumFin_comm (m n : Nat) (f : Fin m → Fin n → Int) :
    sumFin m (fun i => sumFin n (fun j => f i j)) =
    sumFin n (fun j => sumFin m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp [sumFin, sumFin_zero]
  | succ p ihp =>
    simp only [sumFin, ihp, ← sumFin_add]

private theorem sumFin_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumFin, h]

theorem bcs_cyclic_transpose_dA {d R : Nat} (U V W : Fin R → Fin d → Int)
    (a b dC : Fin d → Int) :
    dotFin dC (bilinearFwd U V W a b) = dotFin a (bilinearBwdA U V W dC b) := by
  unfold dotFin bilinearFwd bilinearBwdA
  have hL :
      sumFin d (fun k => dC k * sumFin R (fun r =>
        sumFin d (fun i => U r i * a i) * sumFin d (fun j => V r j * b j) * W r k)) =
      sumFin R (fun r =>
        sumFin d (fun i => U r i * a i) * sumFin d (fun j => V r j * b j) *
        sumFin d (fun k => W r k * dC k)) := by
    rw [sumFin_congr (fun k => (sumFin_mul_left R (dC k) _).symm)]
    rw [sumFin_comm d R]
    apply sumFin_congr; intro r
    rw [sumFin_congr (fun k => by
      rw [Int.mul_comm (dC k), Int.mul_assoc])]
    rw [sumFin_mul_left d]
  have hR :
      sumFin d (fun i => a i * sumFin R (fun r =>
        sumFin d (fun k => W r k * dC k) * sumFin d (fun j => V r j * b j) * U r i)) =
      sumFin R (fun r =>
        sumFin d (fun k => W r k * dC k) * sumFin d (fun j => V r j * b j) *
        sumFin d (fun i => U r i * a i)) := by
    rw [sumFin_congr (fun i => (sumFin_mul_left R (a i) _).symm)]
    rw [sumFin_comm d R]
    apply sumFin_congr; intro r
    rw [sumFin_congr (fun i => by
      rw [Int.mul_comm (a i), Int.mul_assoc])]
    rw [sumFin_mul_left d]
  rw [hL, hR]
  apply sumFin_congr; intro r
  -- (A * B) * C = (C * B) * A
  rw [Int.mul_comm (sumFin d (fun i => U r i * a i) * sumFin d (fun j => V r j * b j)),
      Int.mul_comm (sumFin d (fun i => U r i * a i)) (sumFin d (fun j => V r j * b j)),
      ← Int.mul_assoc]

theorem bcs_cyclic_transpose_dB {d R : Nat} (U V W : Fin R → Fin d → Int)
    (a b dC : Fin d → Int) :
    dotFin dC (bilinearFwd U V W a b) = dotFin b (bilinearBwdB U V W a dC) := by
  unfold dotFin bilinearFwd bilinearBwdB
  have hL :
      sumFin d (fun k => dC k * sumFin R (fun r =>
        sumFin d (fun i => U r i * a i) * sumFin d (fun j => V r j * b j) * W r k)) =
      sumFin R (fun r =>
        sumFin d (fun i => U r i * a i) * sumFin d (fun j => V r j * b j) *
        sumFin d (fun k => W r k * dC k)) := by
    rw [sumFin_congr (fun k => (sumFin_mul_left R (dC k) _).symm)]
    rw [sumFin_comm d R]
    apply sumFin_congr; intro r
    rw [sumFin_congr (fun k => by
      rw [Int.mul_comm (dC k), Int.mul_assoc])]
    rw [sumFin_mul_left d]
  have hR :
      sumFin d (fun j => b j * sumFin R (fun r =>
        sumFin d (fun i => U r i * a i) * sumFin d (fun k => W r k * dC k) * V r j)) =
      sumFin R (fun r =>
        sumFin d (fun i => U r i * a i) * sumFin d (fun k => W r k * dC k) *
        sumFin d (fun j => V r j * b j)) := by
    rw [sumFin_congr (fun j => (sumFin_mul_left R (b j) _).symm)]
    rw [sumFin_comm d R]
    apply sumFin_congr; intro r
    rw [sumFin_congr (fun j => by
      rw [Int.mul_comm (b j), Int.mul_assoc])]
    rw [sumFin_mul_left d]
  rw [hL, hR]
  apply sumFin_congr; intro r
  -- (A * B) * C = (A * C) * B
  rw [Int.mul_assoc, Int.mul_comm (sumFin d (fun j => V r j * b j)), ← Int.mul_assoc]

end WedderburnCerts
