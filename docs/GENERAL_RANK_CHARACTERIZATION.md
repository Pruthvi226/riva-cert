# General rank characterization and boundaries

For `0≤k<p` the trace-one normalized image is exactly the set of matrices with

```text
X ≻ 0,    tr X = 1,
mult(λ_max(X)) ≥ p−k,
I − X/λ_max(X) ≤ K.
```

Every admissible `P` has a zero eigenvalue, so `I−P` has top eigenvalue 1 and multiplicity at least `p−k`. Conversely, reconstruct `P=I−X/λ_max(X)`, which is positive semidefinite, has the required rank and obeys the cap. The normalized formulation preserves the sign of every individual target advantage. Redundancy becomes exclusion of a simultaneous strict violation of finitely many linear inequalities on this image.

**Saturation at `k≥p−1`.** Given a relaxed `P`, set `P'=I−(I−P)/λ_max(I−P)`. Then `0≤P'≤P≤K`, `rank(P')≤p−1` and the residual changes by a common positive scalar. This preserves every comparison sign, which suffices for fixed-mixture completeness and gap exclusion in the deletion decision. It does not imply equality of the unnormalized optimal margins. For `k=0` the only admissible decrement is zero.

**Small target support.** If all domain matrices are supported on the span of the columns of orthonormal `V` of width `m`, scores see only `P_S=VᵀPV`. The compressed cap is `K_S=VᵀKV`. For `K≻0`, every feasible compressed decrement lifts via `P=KVK_S⁻¹P_SK_S⁻¹VᵀK`. This preserves rank. The columns of `K^{1/2}VK_S⁻¹/²` are orthonormal, so `P≤K`. The compressed score avoids a relaxation gap in the deletion decision if `k≥m−1`. Conversely, for `m=k+2`, the signed-entry construction may be placed in that span. Its convex witness lifts as a convex average of rank-feasible matrices. This permits examples of domain matrices each supported on at most `k+2` coordinates. An invertible posterior congruence maps them to positive semidefinite target Gram matrices without increasing their rank.

**At most two retained domains.** Work in contraction coordinates `Q` and consider the affine image `C⊂ℝ²` of the relaxed set under the two target advantages. For any `y∈C`, maximize the sum of the coordinates subject to remaining coordinatewise above `y` to find an undominated `y*`. Separate `C` from `y*+(0,∞)²`. A supporting normal at `y*` has nonnegative coordinates and is nonzero. The exposed face of `C` is a point or segment. Its endpoints are attainable by projectors of rank at most `k`, since they are extreme points of the convex hull of the projector image.

In matrix space the scalar supporting objective is linear, with some symmetric coefficient `L`. If at least `k` eigenvalues of `L` are positive, all maximizing projectors fill the eigenspaces above the cutoff and choose the remaining dimensions in the tied eigenspace. Such projectors form a path-connected real Grassmannian (including a singleton). If fewer than `k` eigenvalues are positive, all positive eigenvectors are filled and only kernel directions can be added. Shrinking the kernel projector continuously to zero keeps the contraction feasible, of rank at most `k`, and on the exposed face. In both situations the endpoints are linked by rank-feasible maximizers. Their continuous image fills the line segment. Hence every relaxed payoff vector is weakly dominated coordinatewise by an attainable rank-feasible vector. In particular the relaxed and rank-constrained unnormalized max–min margins are equal. A single retained domain follows from the linear support formula. This argument uses a Pareto face and does not require convexity of the entire joint image.

Finite costs can remove potential witnesses. Neither boundary result implies that a fixed mixture is complete for an arbitrary finite pool whose own convex hull can fill in unavailable actions.
