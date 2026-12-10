# Amortized cost across refits

Write `T` for rounds, `N_t` for affordable candidates, `D` for full domain count, `S_t` for retained domains, and `C_t` for shared model fitting, whitening and candidate preparation. With dense preformed decrements the full scoring term is `O(Σ_t N_t D p²)`. Chunking can reduce temporary score memory to `O(bD)` for block size `b`, while this implementation keeps `O(N_t p²)` updates. It does not change the number of domain–candidate products.

Let `L_t` be time for fresh proof attempts, `V_t` replay verification time and `F_t` fresh attempts required with the cache. Then

```text
Exhaustive    Σ_t [C_t + score(N_t,D)]
Fresh static  Σ_t [C_t + L_t + score(N_t,S_t^fresh)]
Cached only   Σ_t [C_t + score(N_t,S_t^stale)] + initial construction
Verified      Σ_t [C_t + V_t + F_t + score(N_t,S_t)]
```

Cached-only scoring lacks a validity guarantee if its proof assumptions change. Verified screening has a crossover only when its reduced scoring savings exceed `Σ_t(V_t+F_t)` against matched full scoring. Relative to fresh static discovery, a retained proof trades repeated solver calls for exact coefficient checks. For one proof with `d` core domains, `q=p(p+1)/2` coefficients and `b_k=(k+1)2^k` signed rows, the cheap path takes `O(dq+b_k d)` rational operations. The joint box path adds at most `O(b_k d q)` rational operations. A fresh discovery can attempt `1+2b_k` LPs and one dense eigendecomposition. Repeated invalidations can add both replay and fresh costs in one round. Storage per proof is `O(dq+b_k(q+d))` rational numbers. Bit operations depend on the represented input and the multipliers. This is a sufficient verification method, so classification coverage also affects crossover. [Frozen measurements](COMPETITIVE_SEQUENTIAL_RESULTS.md)
