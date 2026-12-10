# Strict gap between rank-constrained and fixed-mixture screening

**Three retained domains suffice at rank one.** Set `p=3`, `k=1`, `K=I/2`, and use normalized residuals `X=(I−P)/tr(I−P)`. Let

```text
h = x33 − (x11+x22)/2,   a = (x22−x11)/2,   b = −x12
D = x33 I₂ − X[1:2,1:2] = [[h+a,b],[b,h−a]]
```

Take `H_e=4I` and choose the three retained matrices so their normalized target advantages are `h−2a−δ`, `h+2a−4b−δ`, and `h+2a+4b−δ`, with `δ=1/100`. Each advantage is linear on the trace-one slice, with the constant represented by `δI`. All four domain matrices are positive definite. The operator norm of the symmetric coefficient of each advantage is bounded by its maximum absolute row sum, which is at most `3.51 < 4`.

If all advantages are at least `t` and `δ+t>0`, they imply `h≥δ+t`, `|a|≤(h−δ−t)/2`, and `|b|≤(h−δ−t)/2`. Thus each diagonal entry of `D` exceeds its off-diagonal absolute row sum by at least `δ+t`. Positive definiteness forces the first two coordinates to span a subspace with every Rayleigh quotient strictly below `x33`. Courant–Fischer gives `λ₂(X)<λ₁(X)`. Rank-one decrements require the top two eigenvalues to coincide. Therefore the normalized rank-one margin is at most `−δ`, and `P=0` attains `−δ`.

The relaxed point `P₀=diag(1/4,1/4,0)` averages two feasible rank-one decrements `diag(1/2,0,0)` and `diag(0,1/2,0)`. Its normalized residual is `diag(3/10,3/10,2/5)`, at which the target wins by `9/100` against all retained domains. The unnormalized margin is `9/40`. The weights `(1/2,1/4,1/4)` give the upper bound `h(I−P)−δ tr(I−P)≤1/4−(1/100)(5/2)=9/40` on the relaxed margin, so it is exact. No fixed convex mixture and hence no pairwise rule can establish the true deletion. The two-domain theorem proves three is minimal for this rank-one separation. [Completeness proof](GENERAL_RANK_CHARACTERIZATION.md)

**Entry-wise example from the brief.** With the same `P₀` and `X₀`, the closest matrix in operator norm with two equal largest eigenvalues is at least `1/20` away by Weyl's inequality. Thus some entry differs by at least `1/60`. For each independent entry, use two retained scores of the form `tr(X) ± (x_ij−(X₀)_ij tr(X))−(1/100)tr(X)` against target `tr(X)`. These matrices are positive definite by their diagonal coefficients and the `1/2` operator norm of a symmetrized off-diagonal entry form. At every rank-one point some retained score exceeds the target. At `P₀` every retained score is lower by `1/40`. The three-domain example above reduces the retained count from 12 to 3.

**Signed-entry extension.** For `1≤k≤p−2` and any `0≺K≺I`, choose `0<β≤λ_min(K)`. Average the `k+1` projectors of rank `k` that exclude one coordinate in the first `k+1` dimensions, scaled by `β`. The resulting `P₀` has diagonal `kβ/(k+1)` in those dimensions and zero elsewhere. The top eigenvalue of its normalized residual `X₀` has multiplicity `p−k−1`. The gap between its first and `(p−k)`-th eigenvalue is `g=kβ/[(k+1)(p−kβ)]`. Every rank-feasible `X` has those eigenvalues equal, so `||X−X₀||₂≥g/2` by Weyl and some entry differs by at least `g/(2p)`. Center signed coordinate forms at `X₀` as above with `0<δ<g/(2p)` and add a common scalar identity large enough for positive definite domains. The construction gives a relaxed witness of `δ tr(I−P₀)` and uses at most `p(p+1)` retained domains. These are the higher-rank stress cases in the benchmark.

## Exactly three retained domains for every rank below saturation

By compression and lifting it suffices to use `m=k+2` dimensions with the compressed cap, then embed the resulting target matrices in the full space. Diagonalize that cap and split its coordinates into `F` of dimension `k−1` and `V` of dimension 3. Denote the cap blocks by `K_F` and `K_V`. Use the three rank-one advantage forms on `V` from the first proof, with symmetric coefficients `G_i` and `δ=β/[4(3−β)]` for `0<β≤λ_min(K_V)`. In isolation the rank-one advantage is strictly negative for at least one `i` at every admissible `P_V`. At `P_V⁰=diag(β/2,β/2,0)`, all three advantages are `β/4`.

For `k>1`, let `j` run over the coordinates in `F` with cap eigenvalues `κ_j`. Extend each advantage by subtracting the common term `C E(P)`, where the index 3 represents the last coordinate in `V` and

```text
E(P) = Σ_{j∈F} [(I−P)_jj − (1−κ_j)(I−P)_{33}]
     = tr(K_F−P_F) + P_{33} Σ_{j∈F}(1−κ_j) ≥ 0.
```

This is linear in the residual, so it gives valid domain differences. Let `M=max_i ||G_i||₂`, `μ=λ_min(K_F)` and take `C=7M/μ`. Choose the target as a sufficiently large scalar identity and obtain each retained matrix by subtracting its extended advantage coefficient. All domain matrices are positive definite in the compressed coordinates.

If `E≥μ/2`, each unpenalized advantage is at most `3M` because `0≺I₃−P_V≤I₃`. Subtracting `CE≥3.5M` makes them all negative. If `E<μ/2`, then `P_F≽(μ−E)I≻(μ/2)I`, since `K_F−P_F≽0` and its trace is at most `E`. Write `B=P_{F,V}`. The positive semidefinite cap slack gives `|B_{ij}|²≤(K_F−P_F)_{ii}(K_V−P_V)_{jj}` entrywise, so `||B||_F²≤3E`. The Schur complement `S=P_V−BᵀP_F⁻¹B` is PSD with rank at most `k−(k−1)=1` and `S≤K_V`. The trace of `P_V−S` is at most `6E/μ`. Each unpenalized advantage at `P_V` therefore differs from its value at `S` by at most `6ME/μ`. The rank-one argument supplies an index with strictly negative advantage at `S`, and subtracting `CE` preserves that strict negative advantage at `P_V`.

At `P⁰=diag(K_F,P_V⁰)` the penalty vanishes and all three advantages are positive. This point is the average of two feasible rank-`k` decrements that both saturate `F` and fill one of the first two `V` coordinates by `β`. The case `k=1` uses only `V`. Thus three is necessary and sufficient for existence of strict separation at every `1≤k≤m−2` under every positive definite cap. The construction gives target matrices of rank at most `k+2` even in larger ambient dimension. [Compression and two-domain lower bound](GENERAL_RANK_CHARACTERIZATION.md)
