# Noise-invariant risk contrasts

For fixed predictors let \(g=h_a-h_b\). Expanding squared loss gives
\[
\Delta_{ab}=E[h_a^2-h_b^2]-2\alpha E[qg]-2\beta E[g].
\]
Two LPs give the endpoints over the inverse region. The image is an interval by convexity. At every optimizer the inverse constructs an attaining channel. For example \(q\equiv .4\) and minimum gap .1 allow \(p=0\) at \((s,f)=(.6,.4)\) and \(p=1\) at \((.4,.1)\). For .20 versus .60, the sharp contrast interval is \([-.32,.48]\).

An affine contrast \(c_0+c^\top u\) is constant on \(U\) exactly when \(c\) is orthogonal to the span of all \(u-v\) for \(u,v\in U\). Subtracting the contrast at two feasible points proves both directions. For a full-dimensional shared binary channel both \(E[qg]\) and \(E[g]\) must vanish. A symmetric channel satisfies \(\beta=(1-\alpha)/2\), and when the inverse gap varies the condition is \(E[(q-.5)g]=0\).

The ordering is weakly invariant if the entire interval is nonnegative or nonpositive, and strictly invariant if the relevant endpoint has strict sign. A zero endpoint permits ties. Apply the criterion pairwise to a finite menu. Under a shared channel an average over domains can cancel via the weighted sum of coefficients. For independently varying blocks each active block must cancel. The worst-domain maximum requires its own regret program.

For finite binary loss replace \(h^2\) by \(L(h,0)\) and \(1-2h\) by \(L(h,1)-L(h,0)\). For multiclass probability columns and a known invertible column-stochastic matrix \(T\), \(q=Tp\) and \(R=E[\ell(h)^\top T^{-1}q]\). This is linear in the inverse for fixed \(q,h\). The inverse images of uncertain admissible stochastic matrices may be nonconvex. A certified outer approximation must enclose every admissible inverse. Singular channels require the latent simplex and forward constraints or separate identifying assumptions.
