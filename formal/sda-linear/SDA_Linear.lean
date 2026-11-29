import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace SDALinear

variable {m b : ℕ}

-- m independent blocks of width b; total dimension d = m*b.
abbrev Vec (m b : ℕ) := Fin m → Fin b → ℝ
abbrev State (m b : ℕ) := Fin m → Fin b → Fin b → ℝ

noncomputable def read (S : State m b) (q : Vec m b)
    (a : Fin m) (j : Fin b) : ℝ :=
  ∑ i, q a i * S a i j

noncomputable def delta (S : State m b) (k v : Vec m b)
    (β : ℝ) : State m b :=
  fun a i j => S a i j + β * k a i * (v a j - read S k a j)

-- Independent block update: actual finite-dimensional residual identity.
theorem block_delta_error (S : State m b) (k v : Vec m b)
    (β : ℝ) (a : Fin m) (j : Fin b) :
    v a j - read (delta S k v β) k a j =
      (1 - β * (∑ i, k a i ^ 2)) * (v a j - read S k a j) := by
  let e := v a j - read S k a j
  have step : read (delta S k v β) k a j =
      read S k a j + (∑ i, k a i ^ 2) * (β * e) := by
    calc
      _ = ∑ i, (k a i * S a i j + k a i ^ 2 * (β * e)) := by
        change (∑ i, k a i * (S a i j + β * k a i * e)) = _
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by simp only [read, Finset.sum_add_distrib, Finset.sum_mul]
  rw [step]
  dsimp only [e]
  ring

-- Contraction, provided the effective write rate of this block is in [0,2].
theorem block_contraction (S : State m b) (k v : Vec m b)
    (β : ℝ) (a : Fin m) (j : Fin b)
    (h0 : 0 ≤ β * (∑ i, k a i ^ 2))
    (h2 : β * (∑ i, k a i ^ 2) ≤ 2) :
    |v a j - read (delta S k v β) k a j| ≤ |v a j - read S k a j| := by
  rw [block_delta_error, abs_mul]
  have h : |1 - β * (∑ i, k a i ^ 2)| ≤ 1 :=
    abs_le.mpr ⟨by linarith, by linarith⟩
  simpa using mul_le_mul_of_nonneg_right h (abs_nonneg (v a j - read S k a j))

-- Exact update recall needs per-block normalization, not merely global norm 1.
theorem block_unit_exact (S : State m b) (k v : Vec m b)
    (hk : ∀ a, (∑ i, k a i ^ 2) = 1) :
    read (delta S k v 1) k = v := by
  funext a j
  have eqn := block_delta_error S k v 1 a j
  rw [hk a] at eqn
  linarith

-- Fused hard read used in the benchmark. `some` means accepted selection;
-- `none` means rejection/miss. The selector itself is outside this model.
noncomputable def hardRead (S : State m b) (q : Vec m b)
    (selected : Option (Vec m b × Vec m b)) : Vec m b :=
  match selected with
  | none => read S q
  | some (k, v) => fun a j => read S (fun c i => q c i - k c i) a j + v a j

theorem hard_exact (S : State m b) (k v : Vec m b) :
    hardRead S k (some (k, v)) = v := by
  funext a j
  simp [hardRead, read]

theorem hard_miss (S : State m b) (q : Vec m b) :
    hardRead S q none = read S q := by rfl

-- Arbitrary aggregate archive key/value and scalar gate: exact fusion identity.
theorem fused_eq (S : State m b) (q k : Vec m b)
    (v g : ℝ) (a : Fin m) (j : Fin b) :
    read S (fun c i => q c i - g * k c i) a j + g*v =
      read S q a j + g*(v - read S k a j) := by
  unfold read
  have h : (∑ i, (q a i - g * k a i) * S a i j) =
      (∑ i, q a i * S a i j) - g * (∑ i, k a i * S a i j) := by
    calc
      _ = ∑ i, (q a i * S a i j - g * (k a i * S a i j)) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by rw [Finset.sum_sub_distrib, Finset.mul_sum]
  rw [h]
  ring

-- Two scalar blocks, global unit norm, zero initial state, beta=1, v=(1,1).
-- The first output is 9/25, not 1: global normalization does not imply exact recall.
theorem global_unit_counterexample :
    (3/5 : ℝ)^2 + (4/5 : ℝ)^2 = 1 ∧
    (3/5 : ℝ) * ((3/5 : ℝ) * 1) ≠ 1 := by norm_num

-- This is a count of leading pair visits in ONE state traversal plus
-- ONE dot-product pass over c candidates, NOT total operations or runtime.
def pairVisits (m b c : ℕ) : ℕ := m*b*b + c*(m*b)

theorem linear_pair_visits (m b c : ℕ) :
    pairVisits m b c = (m*b)*(b+c) := by
  unfold pairVisits
  ring

theorem concrete_pair_visits : pairVisits 16 4 4 = 512 := by decide

#print axioms block_delta_error
#print axioms block_contraction
#print axioms block_unit_exact
#print axioms hard_exact
#print axioms hard_miss
#print axioms fused_eq
#print axioms global_unit_counterexample
#print axioms linear_pair_visits
#print axioms concrete_pair_visits

end SDALinear
