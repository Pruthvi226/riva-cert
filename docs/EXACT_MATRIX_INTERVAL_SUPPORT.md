# Linear support of a covariance interval

Let `E=U−L≽0`. Every covariance in `[L,U]` has the form `L+E^{1/2}YE^{1/2}` for `0≼Y≼I`. For singular `E`, any `0≼C−L≼E` vanishes on `ker(E)` by positive semidefiniteness. Congruence with the pseudoinverse square root gives a contraction on the image of `E`, extended by zero on its kernel.

For a symmetric contrast `D`, diagonalize `Z=E^{1/2}DE^{1/2}`. In that basis `tr(ZY)` is minimized by taking diagonal entries one on negative eigenvalues and zero on positive ones. The negative eigenspace projector achieves these values simultaneously. Therefore

```text
min_{L≼C≼U} tr(DC) = tr(DL)+Σ_{λ_i(Z)<0} λ_i(Z),
C_* = L+E^{1/2} Π_-(Z) E^{1/2}.
```

For the outer relative covariance interval this becomes `[tr(DC₀)−ε||C₀^{1/2}DC₀^{1/2}||_*]/(1−ε²)`. Use `tr(Z)=Σλ_i` and `||Z||_*=Σ|λ_i|` to obtain the formula. For the exact posterior interval, `C_*⁻¹−X` is an attainable precision. For the outer interval the same inverse map can leave the allowed precision set. The projector argument is the positive-part variational principle associated with trace-norm duality. [Watrous, §3.1 and Theorem 3.4](https://johnwatrous.com/wp-content/uploads/TQI.pdf)

The spectral reference code reconstructs endpoint and optimizer matrices in floating point and checks the negative-eigenvalue support. The analytic two-dimensional references use exact fractions. Only the separate rank-proof replay performs rational validation of every returned certificate. [Reference implementation](../src/riva_cert/acquisition/persistent_dominance.py)
