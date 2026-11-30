# Inputs required from the research team

The original report and progress PPT are historical context. New code starts independently.

1. Record pwd, Python, GPU, RAM, storage, mounts and git status. See ENVIRONMENT.md.
2. Supply exact Kaggle identifiers, paths, directory trees and small metadata schemas for CAMELYON17-WILDS and NuCLS single-rater and multi-rater. Report missing mounts. Use the [WILDS](https://wilds.stanford.edu/datasets/) and [NuCLS](https://nucls.grand-challenge.org/) official sources.
3. Supply model weights and revisions (e.g. Phikon or ImageNet ResNet), permitted internet access, allowed storage and GPU/session quota.
4. Confirm the project location (default /kaggle/working/riva-cert), optional Git remote, deadline, supervisor requirements and target venue preference.

For multi-rater evidence supply rater identifiers/roles, shared nucleus IDs, reference label provenance, patient/FOV/site mapping, votes available for replay, consent and license restrictions, and measured annotation timing if available. Use explicitly simulated costs without measured timing. If multi-rater data is missing, use synthetic channels for the first experiment and omit claims of real annotator savings.

Optional historical evidence includes old code, raw predictions, split manifests and logs, license documents, supervisor feedback and allowed public release artifacts. Keep the old repository read-only. Exclude credentials and private patient data.

Execute Phase 0 only using the controlling protocol, draft plan and VS Code agent prompt. Return environment inventory, novelty matrix, decisions and blockers before training. With unavailable GPUs, wait for approval before a CPU toy run. Mathematical verification can proceed independently of hardware.
