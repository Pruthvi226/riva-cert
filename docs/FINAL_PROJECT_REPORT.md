# RIVA final project report

RIVA gives an exact characterization of posterior-domain redundancy for rank-constrained information updates. It also documents how an exact information design can fail to improve predictions. The release closes the authorized development study and supports author and supervisor review as a mathematical and empirical methods paper.

1. **Mathematical result.** After compressing target contrasts to effective support dimension \(m\), convex-mixture certificates are complete at ranks \(k\ge m-1\). For a positive definite cap strictly below identity, three retained domains can give a strict gap at every feasible unsaturated rank \(1\le k\le m-2\). At most two retained domains cannot give that strict gap. The theorem credits scenario deletion, goal-oriented traces, Fair-PCA and partial convexification for their antecedents. [Proofs and scope](FINAL_MATHEMATICAL_CONTRIBUTION.md)
2. **Computational result.** At 64 actions the common-objective compatible Frank–Wolfe solver took 3.06 ms median and RIVA tangent branch-and-bound took 10.96 ms. In the wider fitted 48-action study that includes complete setup, verification and refit, RIVA took 209 ms versus 409 ms. Contrast screening certifies extra deletions on constructed examples, and its gains depend on support dimension and verification cost. [Computational evidence](FINAL_COMPUTATIONAL_RESULTS.md)
3. **Predictive result.** More opening votes improved several fits without establishing an advantage over the strongest matched controls. The 256-trajectory study uses the same acquisition rules, roles and primary balanced-accuracy curve area. Earlier opportunity-cost, allocation, identifiability, representation, class-balancing, approximate refit and complementary pair studies provide measured evidence on the relevant failure modes. [Expanded training](EXPANDED_DEVELOPMENT_SUPERVISION.md) · [Predictive verdict](FINAL_PREDICTIVE_SUPERIORITY.md)

## Supervisor review package

| Review item | Release artifact |
|---|---|
| Research manuscript and complete proofs | [Manuscript](../paper/RIVA_Final_Manuscript.pdf) · [Supplement](../paper/RIVA_Final_Supplement.pdf) · [Overleaf ZIP](../paper/RIVA_Overleaf_Final.zip) |
| Viva and introductory explanation | [Institutional deck](../paper/RIVA_Final_Research_Presentation.pptx) · [Beginner's guide](../paper/RIVA_Research_Explained.pdf) |
| Numerical evidence and research history | [Experiment manifest](FINAL_EXPERIMENT_MANIFEST.json) · [Release manifest](FINAL_RELEASE_MANIFEST.json) · [Original ledger](EXPERIMENT_LEDGER.csv) |
| Literature, attribution and limitations | [Published-method comparison](FINAL_PUBLISHED_METHOD_COMPARISON.md) · [Priority review](SCIENTIFIC_PRIORITY_REVIEW.md) · [Scope](FINAL_RESEARCH_LIMITATIONS.md) |
| Readiness and verification | [Completion matrix](FINAL_COMPLETION_MATRIX.md) · [Reproduction and software verification](REPRODUCIBILITY_REPORT.md) |
| Independent study | [Locked package and approval requirements](FINAL_CONFIRMATORY_PACKAGE.md) |

The internal release is complete with the documented evidence limits. Submission requires author verification of contributions, ethics, funding, conflicts and AI assistance, plus an institutional similarity review and venue selection. Independent confirmation requires the approved outer protocol and supervisor authorization. Existing evidence does not establish general predictive superiority or annotation efficiency.
