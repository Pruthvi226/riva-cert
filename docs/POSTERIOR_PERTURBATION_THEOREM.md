# Posterior drift under an additive information update

Let `M₀≻0`, `X≽0` and `C₀=(M₀+X)⁻¹`. For `0≤ε<1`, suppose `(1−ε)M₀≼M₁≼(1+ε)M₀`. The posterior covariance set under this uncertainty model is exactly

```text
L=((1+ε)M₀+X)⁻¹  ≼  C  ≼  U=((1−ε)M₀+X)⁻¹.
```

Adding the same `X` to the precision endpoints and applying inverse antitonicity yields inclusion. Conversely every `C` in this interval is positive definite, and inverting both inequalities gives the original bounds for `M₁=C⁻¹−X`. No additional reachability assumption is needed under the stated Loewner interval model. A particular model fitting algorithm can generate a smaller set.

Since `X≽0`, `(1−ε)(M₀+X)≼(1−ε)M₀+X` and `(1+ε)M₀+X≼(1+ε)(M₀+X)`. Thus `C₀/(1+ε)≼L≼U≼C₀/(1−ε)`. Direct support on `[L,U]` can certify more. At `M₀=I`, `X=diag(0,4)`, `D=diag(1,−2)` and `ε=1/2`, the exact worst margin is `2/9`. The larger interval gives `−2/15`. The exact minimizing precision is `diag(3/2,1/2)`. This example verifies a strict difference between the two bounds. The interval identity specializes inverse antitonicity, the same order fact used in the static posterior proof. [Support derivation](EXACT_MATRIX_INTERVAL_SUPPORT.md) · [Prior-art classification](SCIENTIFIC_PRIORITY_REVIEW.md)
