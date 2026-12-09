# Data environment

On 9 December 2026 UTC, Kaggle reported Python 3.13.16, four CPUs, two Tesla T4 GPUs with 15,360 MiB total memory each, 28 GiB available RAM and 20 G available on the shared working filesystem. `/kaggle/input` was empty. The workspace had no dataset, embedding, run or checkpoint directories. The 23 existing Python tests passed in this environment.

The 30 November 2026 remote Kaggle check found an empty /kaggle/input, Python 3.13.16, four CPUs, two Tesla T4 GPUs with 14,912 MiB free per GPU, 29 GiB available RAM and 8.2 G initially available on the shared 20 G filesystem. Kaggle CLI 2.0.2 successfully listed and downloaded public data. Official GitHub and Hugging Face endpoints and NuCLS Google Sites were reachable. See ENVIRONMENT.md for the previous weight-cache and CUDA checks. Encoder weights were not acquired in this pass.
