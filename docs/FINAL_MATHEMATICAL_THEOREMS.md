# Joint spectral certificates for the RIVA-CPS objective

## Exact characterization of the relaxed update set

Fix positive definite precision and a finite training action. After prior whitening and conditioning on training, let `A = I − zzᵀ/(1+zᵀz)`, so `0 ≺ A ≼ I`. For each domain let `H_d = A^(1/2) S_dᵀ S_d A^(1/2)` and `r_d = tr(H_d)`. A prior-whitened update factor `U` has rank at most `k`, at least that many columns available for a witness, and finite operator norm bounded by `B`. Write `G = A^(1/2)UUᵀA^(1/2)` and `P = I − (I+G)⁻¹`. The domain residual is `R_d(U) = r_d − tr(H_d P)`.

Because `0 ≼ G ≼ B²A`, inversion reverses the positive-definite ordering and gives `0 ≼ P ≼ K_B = I − (I+B²A)⁻¹ ≺ I`. The scalar eigenvalue map `g ↦ g/(1+g)` preserves positive eigenvalues and rank. Conversely, for any `0 ≼ P ≼ K_B` of rank at most `k`, `G = (I−P)⁻¹−I` is positive semidefinite, has the same rank, and obeys `G ≼ B²A` by inverse monotonicity again. Then `A^(−1/2) G A^(−1/2)` is PSD, bounded above by `B²I`, and factors as `UUᵀ` with the required rank and norm. When `B=0` or `k=0` the set is the singleton zero. This characterization applies to the norm ball, which generally contains updates absent from the finite pool.

## Support and exact uniform pairwise dominance

For `B>0`, `K_B` is positive definite. Write `P = K_B^(1/2) Q K_B^(1/2)` with `0 ≼ Q ≼ I` and rank at most `k`. For `C = K_B^(1/2)(H_a−H_e)K_B^(1/2)`, diagonalize `C`. In its eigenbasis the diagonal of `Q` lies in [0,1] and sums to at most `k`. The maximum of `tr(CQ)` is the sum of its largest at most `k) positive eigenvalues, denoted `Ψ_k(C)`. In that eigenbasis the projector onto those eigenvectors attains the upper bound. This is a positive-part version of the Ky Fan variational principle. [Fan, 1951](https://pmc.ncbi.nlm.nih.gov/articles/PMC1063464/)

Hence `R_a(U) ≥ R_e(U)` for **every** update in the norm ball if and only if `r_a−r_e ≥ Ψ_k(C)`. Equality allows a worst-domain tie and still permits removal with no change to the maximum value. If the inequality fails, take the maximizing projector, form its `P`, and use the converse construction above. The resulting factor is a witness in the norm ball. It need not be a candidate in the finite pool. With one retained anchor, removing every domain that passes the rule preserves the entire pointwise objective, its minimizers and its ties in exact arithmetic.

## Low-rank reduction

Use the transformed row factors `F_d=S_d A^(1/2)K_B^(1/2)`. For `z ≠ 0`, the right transform scales the orthogonal complement of `z` by `B / sqrt(1+B²)` and its span by `B a / sqrt(1+B²a)`, where `a=1/(1+zᵀz)`. For `z=0`, use the first scale everywhere. Thus each row is transformed by a scale and a rank-one operation, without constructing a parameter-space matrix.

Factor `[F_aᵀ,F_eᵀ]=QR` with an orthonormal basis spanning the columns, allowing extra columns when dependent. Then the signed parameter-space difference is represented by `R_a R_aᵀ − R_e R_eᵀ` in that basis, with zeros on its orthogonal complement. If `p` is the parameter width and `m` is the sum of the two row counts, the reduced dimension is at most `s = min(p,m)`. The QR costs `O(p m s)` and the signed Gram and eigensolve cost `O(m s² + s³)`. Workspace is `O(pm+s²)` per comparison, plus storage for the transformed retained factors. The anchor-only policy makes at most `D−1` comparisons after the independent filter. Existing candidate caches and the affordable-pool scan still contribute to latency.

## Fixed mixtures

For convex weights on a retained set, replace `H_a,r_a` by their convex averages. The same support evaluation certifies pointwise dominance by the mixture, so the retained maximum dominates the removed domain. Optimizing the certificate is a convex problem because the spectral support is a supremum of linear functions. An SDP epigraph follows from `Ψ_k(C)=min_{t≥0,Z≽0,Z≽C−tI} kt+tr(Z)`. Optimize only against retained domains so removal cannot introduce a dependency cycle.

The convex hull of the admissible contractions is `0≼Q≼I, tr(Q)≤k` for integer `k`. Diagonalize a contraction and decompose its eigenvalue vector into convex combinations of the 0–1 vertices of the capped cube. For this convexified update set, the existence of a fixed mixture certificate is equivalent to pointwise redundancy relative to the retained maximum by minimax interchange of the linear payoff over the simplex and the convexified set. The implication from a valid mixture certificate also holds for the original nonconvex rank-limited set. The reverse implication there is not asserted. [Strict examples](STRICT_DOMINANCE_PROOF.md)
