# SDA-Linear formal verification

`SDA_Linear.lean` verifies nine finite-dimensional statements about
blockwise delta memory and residual archive reads over the reals.
The archive selector is modeled by an optional accepted key/value pair,
not verified as an algorithm. The supplement makes no claim about
floating-point accuracy or measured speed.

With Elan and Git installed, from the root of this repository:

```sh
proof="$PWD/formal/sda-linear/SDA_Linear.lean"
work="$(mktemp -d)"
git clone --depth 1 --branch v4.19.0 https://github.com/leanprover-community/mathlib4.git "$work/mathlib4"
cd "$work/mathlib4"
lake exe cache get Mathlib.Data.Real.Basic Mathlib.Algebra.BigOperators.Ring.Finset \
  Mathlib.Tactic.Ring Mathlib.Tactic.Linarith Mathlib.Tactic.NormNum
lake env lean -DwarningAsError=true "$proof"
```

Mathlib v4.19.0 resolves Lean 4.19.0 through its own `lean-toolchain`.
The file prints the axiom dependencies of all nine theorems.
Build the companion note with a standard TeX Live installation from
the repository root:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error papers/SDA_Linear.tex
```
