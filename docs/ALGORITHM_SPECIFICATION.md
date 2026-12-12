# Certification by a fixed Rayleigh separation

Given the positive semidefinite domain matrices and rank limit, pack the upper triangle of trace-one `X`. A PSD trace-one matrix obeys `0≤x_ii≤1` and `|x_ij|≤1/2` from its `2×2` principal minors. Use this box together with trace equality and all retained linear constraints `tr((H_d−H_e)X)≤0`. This polytope encloses the weak violation region of every admissible cap.

Search for a vector `v` and `k+1` columns of `W` such that everywhere on this outer polytope the following matrix is positive definite.

```text
D(X) = (vᵀXv) WᵀW − (vᵀv) WᵀXW
```

If positive definite, `v` is nonzero and `W` has full column rank. Every Rayleigh quotient on its span is strictly below that of `v`. Courant–Fischer yields `λ_{p−k}(X)<λ₁(X)`. This excludes a feasible normalized violation. Verify positive definiteness through strict row diagonal dominance by lower-bounding `D_ii + ∑_{j≠i} s_jD_ij` for all sign vectors.

An LP first proposes a point of the outer region. Try coordinate directions ordered by its diagonal entries, then a quantized eigenbasis of the proposed point. For each linear lower-bound LP with inequalities `Ax≤0`, trace `dᵀx=1`, and exact box bounds, the solver proposes multipliers `λ≥0` and `ν`. Verify the bound `ν+min_box (c+Aᵀλ−νd)ᵀx` independently by rational arithmetic. The verifier uses exact coefficient differences from the binary float matrices and exactly represented basis vectors. The LP need not return an optimal solution to supply a valid lower bound. It cannot justify deletion on the strength of its reported floating-point objective alone.

Return a positive rational margin only when all signed row inequalities pass. Otherwise return an undecided result and keep the domain. The fallback benchmark performs full chunked search. The certificate handles the supplied matrix values and does not enclose numerical errors in upstream fitting, whitening or Gram construction. Dependence on a common subspace and strict diagonal dominance makes the proof test sufficient. This implementation is an experimental module. The existing acquisition API retains its default behavior. [Implementation](../src/riva_cert/acquisition/collective_dominance.py)
