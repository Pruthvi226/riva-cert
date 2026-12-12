# Comparison with the independent domain envelope

Let `η=B²/(1+B²)`. For every relaxed feasible decrement `P`, `P≼K_B≼ηI`. Because `H_e≽0`, `tr((H_a−H_e)P) ≤ tr(H_aP) ≤ η Σ_{j≤k} λ_j(H_a)` with eigenvalues descending and padded by zeros. Maximizing the left side gives the joint spectral cap. Thus for any fixed anchor, a consistent rank and norm limit, and exact arithmetic, the joint test accepts every elimination certified by the independent cap. The implementation takes the union by applying the independent test before the joint refinement.

| Example | Outcome |
|---|---|
| `A=I, H_a=diag(2,1), H_e=diag(1.7,1.1), B=1, k=1` | Gap 0.20, independent cap 1.00, joint cap 0.15. The joint rule alone certifies a uniform margin of 0.05. |
| Same target covariance before training, `z=(0,1)ᵀ` | After conditioning the gap is 0.25. The independent cap stays at 1.00 and the joint cap stays at 0.15. Strict improvement survives a nonzero training update. |
| `A=I, H_a=diag(2,1), H_e=diag(.5,.5), B=1, k=1` | The gap is 2. Both tests certify redundancy. |
| `A=I, H_a=diag(2,0), H_e=diag(0,1.9), B=1, k=1` | Gap 0.10, joint and independent caps 1. Neither test discards the domain. Partner `(1,0)ᵀ` switches the worst domain from `a` to `e`. |
| Same switching model, finite pool contains only `(0,1)ᵀ` | The relaxation still fails the test even though the feasible candidate never switches the worst domain. A norm-ball witness need not belong to the pool. |
| `A=I, H_1=diag(2,0), H_2=diag(0,2), H_e=I, B=1, k=1` | Both pairwise caps are 0.5 at zero trace gap. The equal-weight mixture is identical to `H_e` and proves redundancy. Thus a fixed mixture can be strictly stronger. |

The theoretical gain concerns the certificate. It does not imply lower runtime, and a full calculation can skip neither domain if their worst-case residuals can swap. [Derivation](FINAL_MATHEMATICAL_THEOREMS.md) · [Executable witnesses](../tests/test_domain_dominance.py)
