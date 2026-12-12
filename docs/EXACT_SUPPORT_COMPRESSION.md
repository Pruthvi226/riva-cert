# Exact target and contrast support

Let `V` be an orthonormal basis for a shared support and let `P` be a posterior decrement across all parameters. If `D_d=H_d−H_e=V G_d Vᵀ`, then

```text
tr(D_d(I−P)) = tr(G_d(I−Vᵀ P V)).
```

This applies even when every `H_d` has full rank. One common matrix cancels from every comparison. Comparing scores in the smaller space is sufficient for deletion. The absolute objective still includes the common contribution. The implementation scores the retained original domains to keep that contribution.

## Exact compressed cap, including the singular case

For `0≼P≼K`, compression gives `0≼P_S=VᵀPV≼K_S=VᵀKV`, with rank at most `rank(P)`. Conversely, given `0≼P_S≼K_S`, its range lies in the range of `K_S`. Define

```text
P = K V K_S^† P_S K_S^† Vᵀ K.
```

The dagger denotes the inverse on the range and zero on the kernel. Compressing this expression returns `P_S`. Write `F=K^{1/2}V K_S^{†/2}` and `Q=K_S^{†/2}P_S K_S^{†/2}`. Since `FᵀF` is an orthogonal projector and `0≼Q≼I`, `FQFᵀ≼I`, proving `P≼K`. The factorization gives `rank(P)≤rank(P_S)` and compression gives the reverse inequality. The formula is also the reduced Douglas factorization applied to `P_S^{1/2}` and `VᵀK^{1/2}`. In the positive definite case it reduces to the ordinary inverse. The code does not infer kernel dimensions from numerical eigenvalue cutoffs. The cap-free verifier needs neither a cap inverse nor a rank estimate for it. [Douglas](https://doi.org/10.1090/S0002-9939-1966-0203464-1) · [Earlier positive-cap result](GENERAL_RANK_CHARACTERIZATION.md)

## Checked implementation for coordinate support

Membership in the support is established by exact equality of stored binary entries, either to zero for target support or to the corresponding common entry for contrast support. A correlation or singular-value threshold would not certify equality. The implemented verifier handles structural coordinate supports with small ambient width. A general supplied orthonormal support has the theorem above, while numerical inference of arbitrary dense low-rank spans remains outside this implementation.

Support is detected before whitening, so precision coupling can mix physical coordinates. For the retained coordinate block, the marginal baseline precision `B` is the Schur complement of the omitted block. The covariance decrement compressed onto this block remains positive semidefinite of rank no greater than the original update, by compression of the Woodbury identity. The verifier computes `B` exactly as a rational matrix. It chooses a represented Cholesky factor `L`, checks `r=||L⁻¹BL⁻ᵀ−I||∞` exactly, and uses the symmetric inverse square root `R` of `L⁻¹BL⁻ᵀ` only in the proof. If `r≤1/2`, the eigenvalues give `||R||₂≤3/2` and `||R−I||₂≤2r`. For each transformed contrast `D`, `||RDR−D||₂≤5r||D||₂`. The symmetric row-sum bound for this quantity and the exact coefficient-rounding error are deducted from each signed LP lower bound. The result certifies the represented physical precision and targets. The candidate scorer continues to use floating-point arithmetic. [Implementation](../src/riva_cert/acquisition/support_compression.py) · [Transport bound](CERTIFICATE_LIFETIME_THEOREM.md)
