# Indistinguishable worlds and acquisition regret

World A has \((p,s,f)=(.60,.60,.10)\) and World B has \((.20,.80,.30)\). Each fresh item has an independent recorded response with positive probability .40. Features have the same law in both worlds. For adaptive selection of fresh items, the transcript laws coincide by induction on the response kernel. Any procedure therefore selects the first candidate with a common probability \(w\).

For the fixed predictors .20 and .60, Brier risk is \(h^2+(1-2h)p\). The risk pairs are \((.40,.24)\) and \((.16,.32)\). The worst regret is \(\max\{.16w,.16(1-w)\}\). A pure decision has minimax regret .16. An even mixture achieves .08. A deterministic algorithm can use a random observed transcript to randomize its selection; the pure bound concerns a fixed decision under the common observable law.

For actual acquisitions let two fresh candidates have features \(x=+1,-1\), each with first-vote chance .40. An independent scoring item has feature \(+1\) and latent prevalence \(p\). On receiving response \(z\), fit \(h_\theta(x)=.5+\theta x\) by minimizing \((z-.5-\theta x)^2+\theta^2\). The exact refit is \(\theta=x(z-.5)/2\). On the scoring item the positive-feature acquisition gives forecasts \((.25,.75)\), and the negative-feature acquisition gives \((.75,.25)\), ordered by response. Their risk contrast \(2(q-.5)(.5-p)\) equals +.02 in A and −.06 in B. The best action reverses. Pure minimax regret is .02, and mixing with weight .75 on the positive-feature action attains .015 in both worlds.

A trusted reference has positive probability .60 in A and .20 in B. For conditionally independent repeats from the same channel, the probability of two positives is .22 in A and .20 in B. Both interventions distinguish these worlds. Identification of every channel from repeat observations needs further assumptions.

[Mathematical tests](../tests/test_decision_identification.py)
