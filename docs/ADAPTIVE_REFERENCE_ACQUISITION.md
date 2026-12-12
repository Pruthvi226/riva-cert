# Scientific assessment of adaptive reference acquisition

The released paid Brier policy buys one scoring reference per domain at the start. Its subsequent action inventory contains first votes, repeats and training-pool references. A training-pool reference can change both the classifier and the estimated response rates. A scoring reference changes the score used to select a subsequent action and consumes budget. An adaptive decision about buying scoring labels is a new experiment. [Released implementation](../scripts/benchmark_final_development.py) · [Evidence audit](ANNOTATION_VALUE_DIAGNOSTIC.md)

## Compare consequences at equal expenditure

Let \(V(s,b)\) be the optimal expected terminal worst-domain loss given state \(s\) and budget \(b\). A scoring query with cost \(c\) is preferable to the best feasible acquisition that updates the model when

\[
\mathbb E_Y[V(s_Y,b-c)]
<
\min_{a\ \mathrm{model\ update}}\mathbb E_Z[V(s_{aZ},b-c_a)] .
\]

Both sides include their own remaining budget and feasible actions. Narrower confidence intervals alone do not imply this inequality. A rollout can inherit guarantees given a justified approximation error. Sequential Bayesian design supplies the recursion and knowledge-gradient methods already price information that informs later selection. Yu et al. also connect active training and active testing under a common label budget. [Sequential design](https://arxiv.org/abs/1604.08320) · [Correlated knowledge gradient](https://doi.org/10.1287/ijoc.1080.0314) · [Active testing while learning](https://papers.neurips.cc/paper_files/paper/2023/hash/63ef323523f3be8b58ed9277cc747485-Abstract-Conference.html)

## Exact binary reference check for a fixed continuation inventory

Suppose a scoring reference reveals a binary \(Y\) with probability \(q\) of one. After charging it, fix the feasible continuations. Let \(u_y(a)\) be the conditional expected terminal predictive utility of continuation \(a\) given result \(y\), with bigger values preferred. If \(a_y\) maximizes utility in branch \(y\), the value of seeing the reference is the difference between contingent and committed choices:

\[
\operatorname{EVSI}
=(1-q)u_0(a_0)+q u_1(a_1)
-\max_a\left[(1-q)u_0(a)+q u_1(a)\right] .
\]

For \(0<q<1\), this value is zero exactly when at least one continuation maximizes both branches. Each branch has nonnegative regret for the best pre-observation continuation. Its positively weighted regrets have sum zero only if both vanish. For two continuations whose strict order flips, let \(g_y>0\) be the gap in branch \(y\). Then \(\operatorname{EVSI}=\min\{(1-q)g_0,qg_1\}\), because committing to either continuation gives up the other branch's weighted gap. Compare this to \(C\), defined as the value of the best feasible no-query option minus the best commitment at the smaller budget. The query is strictly worthwhile in this calculation exactly when \(\operatorname{EVSI}>C\). This is a binary specialization of expected value of sample information. It supplies a consistency check for evaluating an implementation. A predictive benefit requires controlled evidence.

## Candidate one-step regret

If each fixed action utility \(U_a\) lies in \([\widehat U_a-e_a,\widehat U_a+e_a]\) simultaneously, the regret of a selected action \(s\) is at most \(\max\{0,\max_{a\ne s}(\widehat U_a+e_a)-(\widehat U_s-e_s)\}\). Compare the optimal action's upper bound with the selected action's lower bound. With a common width \(e\) and a plug-in maximizer the bound is at most \(2e\). Widths can incorporate the action-specific response-law term in the utility note. This is a fixed-inventory guarantee at the current state. An adaptive budget or trajectory guarantee would need additional assumptions. [Paired utility bounds](UTILITY_ESTIMATION_THEOREM.md)

## Empirical distinction still open

Compare three equal-total-budget variants of the same two-step planner with no scoring spend, paid but unused scoring references, and paid references used to correct utility. The last two need the same query rule, time of purchase, candidate generation and feasible training and calibration actions. A later comparison can allow scoring expenditures to depend on history and compare them to fixed or randomized schedules. The released experiments cannot isolate the information value from the change in downstream purchase mix. Independent pathology evaluation requires adequately sized groups and reliable reference provenance. [Ledger check](ANNOTATION_VALUE_DIAGNOSTIC.md) · [Evaluation lock](PROTOCOL_LOCK.md)
