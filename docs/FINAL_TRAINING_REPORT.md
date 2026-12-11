# Final training report

The final development study ran 344 logistic and 24 nonlinear adaptive trajectories. The 344 comprise 288 core, 16 paid-scoring, 32 price-sensitivity and eight ActiveLab trajectories. There are 960 logistic budget checkpoints and 24 nonlinear final checkpoints. The earlier 260 trajectories and 48 native diagnostic states remain separate. [Frozen protocol](../configs/final_development_replay.json) · [Run evidence](evidence/final_release/final_development_summary.json)

| Setting | Model | Fitting specification |
|---|---|---|
| Clean OfficeHome | Frozen ResNet-50 representation, 32 coordinates and intercept | Ridge 1.0, binary log loss, full-batch L-BFGS-B |
| Noisy CAMELYON17, CIFAR-10N and MIDOG | Verified archived features with fixed Gaussian projection, 32 coordinates and intercept | Ridge 0.5, item marginal likelihood with smoothed paid response rates, full-batch L-BFGS-B |
| Earlier native sensitivity | Same 33 classifier terms and two joint nuisance rates | Penalized joint binary-channel likelihood |
| Nonlinear sensitivity | 33 input coordinates including intercept, eight tanh units, 273 coefficients | Ridge 0.5, full-batch marginal likelihood and L-BFGS-B, seeded initialization |

The logistic solver uses at most 250 iterations, function tolerance 1e-13 and gradient tolerance 1e-7. The MLP uses 400, 1e-10 and 1e-6 respectively. Both use the complete current item evidence in a refit. There is no learning rate or stochastic minibatch. Feature checkpoint metadata and software versions are in the run sources. The models train only prediction heads and the declared response rates, with no encoder gradient updates. The MLP ledger stores actual iterations. Machine-level timing, peak resident memory and checkpoint hashes are recorded by the runners. The cohort jobs ran concurrently and each used one BLAS thread. Timing reflects both the machine and that workload. [Logistic replay](../scripts/benchmark_final_development.py) · [Nonlinear replay](evidence/final_release/final_mlp.json)
