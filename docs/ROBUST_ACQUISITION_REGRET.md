# Worst-domain regret for a finite menu

Let \(R_{ad}(u)\) be affine over \(U\) and \(F_a(u)=\max_d R_{ad}(u)\). Worst-case regret for \(a\) is the maximum over competitor \(b\) and candidate domain \(d\) of the LP
\[
\max_{u,t} t \qquad u\in U,\quad t\le R_{ad}(u)-R_{be}(u)\ \text{for every }e.
\]
Subtracting the competitor maximum gives the minimum of domain differences. Subtracting the best action gives the maximum over competitors. Finite maxima commute with the maximization over \(U\). With \(U=[0,1]\), candidate risk 1 and competitor risk \(\max(u,1-u)\), regret is .5 at \(u=.5\) and zero at the vertices. The implementation uses separate epigraph variables for the two risk terms to preserve input coefficients.

For an ex ante mixture \(w\) the objective is \(\sup_u[\sum_a w_aF_a(u)-\min_b F_b(u)]\). Partition \(U\) by one active domain per action. These closed cells cover \(U\), including ties. Every competitor contrast is affine in each cell, so constraints at its vertices suffice for a finite master LP over \(w\). The small-menu implementation performs numerical LP separation and the number of cells can grow exponentially.

For any nonnegative dual vector \(\lambda\), the upper bound
\[
\sup_{u\in U}c^\top u\le\lambda^\top b+\sup_{u\in B}(c-A^\top\lambda)^\top u
\]
holds if \(U=\{u\in B:Au\le b\}\). The implementation evaluates the right side with exact rational arithmetic on supplied binary floats and rounds outward. This certifies the encoded LP. Model representations and preprocessing of the risk coefficients have separate assumptions and numerical precision.

For a first-vote action with known \(q_a\), freeze all refits, including any channel re-estimation in each branch. With fixed response weights the objective \(\max_d E_z R_{ad,z}\) is a maximum of affine risks. The distinct objective \(E_z\max_d R_{ad,z}\) is another finite affine envelope, found by enumerating active-domain assignments across branches. A reference response has probability \(p_a(u)\) and produces a product of affine terms, generally quadratic. For conditionally independent repeat responses given \(Y\), \(\Pr(Z_2=1\mid Z_1=1)=\{s^2p+f^2(1-p)\}/q\) when \(q>0\). This weight usually depends nonlinearly on the uncertain channel. A conservative relaxation allows response probabilities throughout the unit interval. Product envelopes can tighten bounded affine factors. Multiround guarantees need the joint history law and a separate policy-tree argument.

The development bound treats unknown cohort labels as freely varying binary variables and enumerates both response branches for each action and competitor. Each branch/domain contrast is affine in the clean cohort labels. Maximize it by choosing each unknown label according to its coefficient's sign, then minimize over competitor domains. This upper-bounds the true objective by \(\max_y\min_e g_e(y)\le\min_e\max_y g_e(y)\). Branch enumeration bounds the difference of expected risks under any response law consistent with the frozen branches. This calculation uses ordinary floating point and was checked against realized scoring regret. Its scope is the scoring cohort and current menu.
