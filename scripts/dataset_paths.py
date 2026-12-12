"""Resolve the local or remote dataset archive directory."""

import os
from pathlib import Path


def dataset_root() -> Path:
    configured = os.environ.get("RIVA_DATASET_ROOT")
    if configured:
        return Path(configured).expanduser()
    kaggle_workspace = Path("/kaggle/working")
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and kaggle_workspace.is_dir():
        return kaggle_workspace / "datasets"
    return Path("datasets")
