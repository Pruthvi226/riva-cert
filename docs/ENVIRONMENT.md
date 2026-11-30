# Environment inventory

30 November 2026 UTC. Source checkout was /kaggle/working/Minor_Project. Git root matched that path and git status --short returned no output.

| Check | Observed | Exit |
|---|---|---|
| pwd | /kaggle/working/Minor_Project | 0 |
| python --version | Python 3.13.16 | 0 |
| nvidia-smi | Driver 580.178.04, CUDA 13.0, two Tesla T4 GPUs with 15,360 MiB each, 0 MiB used at snapshot | 0 |
| free -h | 31 GiB RAM, 29 GiB available, zero swap | 0 |
| df -h /kaggle/working /kaggle/input | Same /dev/loop2 filesystem, 20 G total, 12 G used, 8.2 G available, 59% used | 0 |
| ls -lah /kaggle/input | Only . and .. | 0 |
| find /kaggle/input -maxdepth 2 -type d | /kaggle/input only | 0 |
| git status --short | Empty output | 0 |
| ls -ld /kaggle/working/riva-cert before creation | Path absent | 2 |
| targeted rg --files for starter and AGENTS files | No matching files | 1 |

The initial sandboxed shell calls returned exit 1 because bwrap could not create a namespace. The read-only retry succeeded. PyTorch 2.11.0+cu130 imports and reports CUDA 13.0, CUDA available and two devices. Standard Hugging Face hub and Torch checkpoint cache directories were absent. Encoder checkpoint revisions, allowed Kaggle network access, persistence arrangements, storage and GPU/session quotas remain unconfirmed. Literature was accessed through the browser tool.

Observed Python packages are recorded in requirements-observed.txt. Dependency resolution and a portable installation lock are pending a runnable project and an approved package source.
