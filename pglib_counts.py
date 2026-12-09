"""Reconstruct the R1 register budget from the twelve pinned MATPOWER source cases."""

import argparse, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

H = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--cases", default=H / "inputs/pglib", type=Path)
p.add_argument("--output", required=True, type=Path)
a = p.parse_args()
rows = []
for case in pd.read_csv(H / "inputs/S3_SOURCE_CASE_AUDIT.csv").itertuples():
    path = a.cases / case.relative_path
    raw = path.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest() == case.sha256
        and hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        == case.expected_git_blob_sha1
    )
    code = re.sub(r"%[^\n]*", "", raw.decode())

    def matrix(name):
        data = re.search(r"mpc\." + name + r"\s*=\s*\[(.*?)\];", code, re.S).group(1)
        return np.array(
            [[float(v) for v in row.split()] for row in data.split(";") if row.strip()]
        )

    buses = matrix("bus")
    branches = matrix("branch")
    gens = matrix("gen")
    nodes = {int(x): i for i, x in enumerate(buses[:, 0])}
    active = branches[branches[:, 10] > 0]
    n = len(active)
    gen = int((gens[:, 7] > 0).sum())
    graph = coo_matrix(
        (
            np.ones(n),
            ([nodes[int(x)] for x in active[:, 0]], [nodes[int(x)] for x in active[:, 1]]),
        ),
        shape=(len(nodes), len(nodes)),
    )
    ncomp = connected_components(graph, directed=False, return_labels=False)
    for b in (8, 12, 16):
        logical = n + b * (gen + len(nodes) - ncomp + 5 * n)
        rows.append([case.instance_id, b, n, logical, logical / n])
df = pd.DataFrame(
    rows, columns=["instance_id", "precision_bits", "native", "computed_logical", "ratio"]
)
ref = pd.read_csv(H / "inputs/S3_MONOLITHIC_QUBO_AUDIT.csv")
r = df.merge(ref, validate="one_to_one", on=["instance_id", "precision_bits"])
assert (r.computed_logical == r.total_logical_qubits).all() and np.allclose(
    r.ratio, r.logical_native_ratio
)
df.to_csv(a.output, index=False)
print(len(df), "source-derived counts matched")
