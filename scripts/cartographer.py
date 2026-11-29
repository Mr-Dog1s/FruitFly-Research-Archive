import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0,
    str(ROOT / "password_classifier/scripts/core")
)

from test_connectome_input import load_connectome

DATA = ROOT / "data"
OUT = ROOT / "password_classifier/data/hippie_cartography"

OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "olfactory",
    "ALPN",
    "ALLN",
    "Kenyon_Cell",
    "MBON",
    "DAN",
    "MBIN",
    "ALIN",
    "ALON",
]

print("Loading annotations...", flush=True)

df = pd.read_csv(
    DATA / "annotations/flywire783_annotations.tsv",
    sep="\t",
    dtype=str,
    low_memory=False
).fillna("")

print("Loading connectome...", flush=True)

flyid2i, weights, n = load_connectome()

# Normalize IDs without converting them through floats.
mapping = {
    int(k): int(v)
    for k, v in flyid2i.items()
}

print("Connectome neurons:", n)
print("Mapped IDs:", len(mapping))

df["sim_index"] = df["root_id"].map(
    lambda x: mapping.get(int(x), -1)
    if x.isdigit() else -1
)

matched = df[df.sim_index >= 0].copy()
matched = matched.drop_duplicates("sim_index")

print("Matched annotated neurons:", len(matched))
print("Unmatched annotation rows:",
      int((df.sim_index < 0).sum()))

print("\n========== POPULATION OVERLAP ==========")

rows = []

for cls in CLASSES:
    original = df[df.cell_class == cls]
    selected = matched[matched.cell_class == cls]

    rows.append({
        "population": cls,
        "annotated": len(original),
        "matched": len(selected),
        "left": int((selected.side == "left").sum()),
        "right": int((selected.side == "right").sum()),
        "other_side": int(
            (~selected.side.isin(["left", "right"])).sum()
        ),
    })

summary = pd.DataFrame(rows)

print(summary.to_string(index=False))
summary.to_csv(OUT / "population_summary.csv", index=False)

circuit = matched[
    matched.cell_class.isin(CLASSES)
].copy()

circuit.to_csv(
    OUT / "biological_neurons.csv",
    index=False
)

print("\n========== CONVERTING WEIGHTS ==========")

if sp.issparse(weights):
    W = weights.tocsr()

elif isinstance(weights, torch.Tensor):

    if weights.layout == torch.sparse_csr:
        w = weights.detach().cpu()

        W = sp.csr_matrix(
            (
                w.values().numpy(),
                w.col_indices().numpy(),
                w.crow_indices().numpy(),
            ),
            shape=tuple(w.shape)
        )

    elif weights.layout == torch.sparse_coo:
        w = weights.detach().cpu().coalesce()

        indices = w.indices().numpy()

        W = sp.coo_matrix(
            (
                w.values().numpy(),
                (indices[0], indices[1])
            ),
            shape=tuple(w.shape)
        ).tocsr()

    else:
        raise RuntimeError(
            f"Unsupported tensor layout: {weights.layout}"
        )

else:
    raise TypeError(type(weights))

W.sum_duplicates()
W.eliminate_zeros()

assert W.shape == (n, n)

del weights

populations = {
    cls: circuit.loc[
        circuit.cell_class == cls,
        "sim_index"
    ].to_numpy(dtype=np.int64)
    for cls in CLASSES
}

print("\n========== POPULATION CONNECTIVITY ==========")

connections = []

# Matrix orientation: W[postsynaptic, presynaptic]

for source, pre in populations.items():

    if len(pre) == 0:
        continue

    for target, post in populations.items():

        if len(post) == 0:
            continue

        block = W[post, :][:, pre].tocoo()

        connections.append({
            "source": source,
            "target": target,
            "connections": block.nnz,
            "connected_pre": len(np.unique(block.col)),
            "connected_post": len(np.unique(block.row)),
            "positive_mass": float(
                block.data[block.data > 0].sum()
            ),
            "negative_mass": float(
                -block.data[block.data < 0].sum()
            ),
        })

connections = pd.DataFrame(connections)

connections.to_csv(
    OUT / "population_connectivity.csv",
    index=False
)

print(
    connections.pivot(
        index="source",
        columns="target",
        values="connections"
    ).fillna(0).astype(int).to_string()
)

print("\n========== CELL TYPE INVENTORY ==========")

for cls in ["olfactory", "ALPN", "Kenyon_Cell", "MBON"]:

    subset = circuit[circuit.cell_class == cls]

    inventory = (
        subset.groupby([
            "cell_type",
            "hemibrain_type",
            "cell_sub_class",
            "side",
            "top_nt"
        ]).size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )

    inventory.to_csv(
        OUT / f"{cls}_types.csv",
        index=False
    )

    print(f"\n--- {cls} ---")
    print(inventory.head(30).to_string(index=False))

print("\n========== CARTOGRAPHY COMPLETE ==========")
print("Results:", OUT)
