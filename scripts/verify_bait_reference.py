"""Execute the pinned authors' BAIT selector in isolation and check the CPU adapter."""

import ast
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from time import perf_counter
import gc

import numpy as np
import torch


ROOT = Path("runs/scaled")
PIN = "a2d18acd372cf0f61d9e75bfb0c879c107fbf9f6"
DIGEST = "547c673cd110e85fab1a6dc885aefb32a35f65d42184981c643310912b86b8d9"


def main():
    target = ROOT/"assets/bait_official.py"
    data = target.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("The authors' selector source differs from the verified revision")
    tree = ast.parse(data)
    selector = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "select")
    env = dict(np=np, torch=torch, gc=gc)
    exec(compile(ast.Module(body=[selector], type_ignores=[]), str(target), "exec"), env)
    checks = []
    arrays = {}
    for j, K in enumerate((1, 4, 8, 16, 4, 8)):
        rng = np.random.default_rng(96501+j)
        factors = rng.normal(size=(128, 12))*.2
        matrix = rng.normal(size=(40, 12))
        fisher = matrix.T@matrix/40
        labeled = rng.normal(size=(60, 12))*.2
        initial = labeled.T@labeled/60
        start = perf_counter()
        with redirect_stdout(io.StringIO()):
            choice = env["select"](torch.tensor(factors[:, None], dtype=torch.float32), K,
                                   torch.tensor(fisher, dtype=torch.float32), torch.tensor(initial, dtype=torch.float32),
                                   nLabeled=60)
        checks.append(dict(case=j, size=K, official=list(map(int, choice)), official_gpu_wall=perf_counter()-start))
        arrays[f"input_{j}"] = factors
        arrays[f"target_{j}"] = fisher
        arrays[f"initial_{j}"] = initial
    np.savez(ROOT/"bait_reference_inputs.npz", **arrays)
    (ROOT/"bait_reference.json").write_text(json.dumps(dict(revision=PIN, source_sha256=DIGEST, cases=checks), indent=2),
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
