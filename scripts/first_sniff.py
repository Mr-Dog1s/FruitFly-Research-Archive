import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0, str(ROOT / "password_classifier/scripts/core")
)

from test_connectome_input import load_connectome

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CARTOGRAPHY = (
    ROOT / "password_classifier/data/hippie_cartography"
)

OUT = (
    ROOT / "password_classifier/data"
    / time.strftime("hippie_first_sniff_%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

SEED = 20261117

DT = 0.1
EXPOSURE_MS = 100
STEPS = int(EXPOSURE_MS / DT)

TAU_MEM = 20.0
TAU_SYN = 5.0

DELAY_STEPS = 18
REFRACTORY_STEPS = 22

V_REST = -52.0
V_RESET = -52.0
V_THRESHOLD = -45.0

WEIGHT_SCALE = 0.275
POISSON_SCALE = 250.0

REPEATS = 4
INTENSITIES = [25, 50, 100]

CHANNELS = [
    "DA1",
    "VA1d",
    "VM5d",
    "DL1",
]

STAGES = [
    "olfactory",
    "ALPN",
    "ALLN",
    "Kenyon_Cell",
    "MBON",
    "MBIN",
    "DAN",
]


def to_csr(weights):

    if sp.issparse(weights):
        return weights.tocsr()

    w = weights.detach().cpu()

    if w.layout == torch.sparse_csr:

        return sp.csr_matrix(
            (
                w.values().numpy(),
                w.col_indices().numpy(),
                w.crow_indices().numpy(),
            ),
            shape=tuple(w.shape)
        )

    if w.layout == torch.sparse_coo:

        w = w.coalesce()
        idx = w.indices().numpy()

        return sp.coo_matrix(
            (w.values().numpy(), (idx[0], idx[1])),
            shape=tuple(w.shape)
        ).tocsr()

    raise RuntimeError(
        f"Unsupported layout: {w.layout}"
    )


print("========== HIPPIELAKE ==========")
print("Device:", DEVICE)
print("Loading biological populations...")

df = pd.read_csv(
    CARTOGRAPHY / "biological_neurons.csv",
    low_memory=False,
    dtype={"root_id": str}
).fillna("")

df = (
    df.drop_duplicates("sim_index")
    .sort_values("sim_index")
    .reset_index(drop=True)
)

retained = df.sim_index.to_numpy(
    dtype=np.int64
)

df["local_index"] = np.arange(len(df))

N = len(df)

print("Retained neurons:", N)

print("Loading connectome...")

_, weights, _ = load_connectome()

W_full = to_csr(weights)
del weights

W = W_full[retained, :][:, retained].tocsr()

W.sum_duplicates()
W.eliminate_zeros()

del W_full

print("Retained connections:", W.nnz)

np.savez_compressed(
    OUT / "subgraph.npz",
    original_neuron_indices=retained,
    indptr=W.indptr,
    indices=W.indices,
    weights=W.data,
    shape=np.asarray(W.shape)
)

df.to_csv(
    OUT / "neuron_inventory.csv",
    index=False
)

W_gpu = torch.sparse_csr_tensor(
    torch.tensor(W.indptr, dtype=torch.int64),
    torch.tensor(W.indices, dtype=torch.int64),
    torch.tensor(W.data, dtype=torch.float32),
    size=W.shape,
).to(DEVICE)

populations = {
    stage: df.loc[
        df.cell_class == stage,
        "local_index"
    ].to_numpy(dtype=np.int64)

    for stage in STAGES
}

print("\n========== STIMULUS CHANNELS ==========")

odor_groups = {}

for channel in CHANNELS:

    name = "ORN_" + channel

    mask = (
        (df.cell_class == "olfactory")
        & (
            (df.cell_type == name)
            | (df.hemibrain_type == name)
        )
    )

    group = df.loc[
        mask, "local_index"
    ].to_numpy(dtype=np.int64)

    if len(group) == 0:
        raise RuntimeError(
            f"Empty channel: {channel}"
        )

    odor_groups[channel] = group

    print(channel, len(group), "neurons")

min_population = min(
    len(g) for g in odor_groups.values()
)

inputs = np.unique(
    np.concatenate(list(odor_groups.values()))
)

inputs_gpu = torch.tensor(
    inputs,
    dtype=torch.long,
    device=DEVICE
)

input_lookup = {
    int(idx): i
    for i, idx in enumerate(inputs)
}

refractory = torch.full(
    (N,),
    REFRACTORY_STEPS,
    device=DEVICE,
    dtype=torch.float32
)

# Keep the previous simulator's direct-input convention.
all_orn = populations["olfactory"]
refractory[all_orn] = 0


def make_rates(intensity):

    rates = np.zeros(
        (len(CHANNELS) * REPEATS, len(inputs)),
        dtype=np.float32
    )

    total_rate = intensity * min_population

    for odor_i, channel in enumerate(CHANNELS):

        group = odor_groups[channel]

        positions = [
            input_lookup[int(i)]
            for i in group
        ]

        start = odor_i * REPEATS
        stop = start + REPEATS

        rates[start:stop, positions] = (
            total_rate / len(group)
        )

    return torch.tensor(
        rates,
        device=DEVICE
    )


@torch.no_grad()
def simulate(rates, seed):

    batch = rates.shape[0]

    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(seed)

    probabilities = rates * DT / 1000.0

    assert float(probabilities.max()) < 1.0

    external_spikes = (
        torch.rand(
            STEPS,
            batch,
            len(inputs),
            device=DEVICE,
            generator=rng
        ) < probabilities.unsqueeze(0)
    ).float()

    voltage = torch.full(
        (batch, N),
        V_REST,
        device=DEVICE
    )

    conductance = torch.zeros_like(voltage)
    spikes = torch.zeros_like(voltage)
    counts = torch.zeros_like(voltage)

    refrac = (
        refractory.unsqueeze(0)
        .expand(batch, -1)
        .clone()
    )

    delay_queue = [
        torch.zeros_like(voltage)
        for _ in range(DELAY_STEPS + 1)
    ]

    for step in range(STEPS):

        recurrent = torch.sparse.mm(
            W_gpu,
            spikes.T.contiguous()
        ).T * WEIGHT_SCALE

        delayed = delay_queue.pop(0)
        delay_queue.append(recurrent)

        refrac = torch.where(
            spikes > 0,
            torch.zeros_like(refrac),
            refrac + 1.0
        )

        gate = (refrac >= refractory).float()

        new_conductance = (
            conductance * (1.0 - DT / TAU_SYN)
            + delayed * gate
        )

        external = torch.zeros_like(voltage)

        external[:, inputs_gpu] = (
            external_spikes[step]
            * POISSON_SCALE
            * WEIGHT_SCALE
        )

        voltage = voltage + external

        voltage = voltage + (
            DT / TAU_MEM
        ) * (
            conductance - (voltage - V_REST)
        )

        spikes = (
            voltage > V_THRESHOLD
        ).float()

        voltage = (
            voltage * (1.0 - spikes)
            + V_RESET * spikes
        )

        conductance = (
            new_conductance * (1.0 - spikes)
        )

        counts += spikes

    return counts.cpu().numpy()


def cosine_distance(a, b):

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)

    if na == 0 and nb == 0:
        return 0.0

    if na == 0 or nb == 0:
        return 1.0

    return float(np.clip(
        1.0 - np.dot(a, b) / (na * nb),
        0.0, 2.0
    ))


def analyze_stage(counts, indices):

    x = counts[:, indices].reshape(
        len(CHANNELS), REPEATS, -1
    )

    within = []
    between = []
    correct = []

    for odor in range(len(CHANNELS)):

        for r in range(REPEATS):

            sample = x[odor, r]

            # Exclude the held-out repeat from ALL
            # class centroids.
            centroids = np.delete(
                x, r, axis=1
            ).mean(axis=1)

            distances = np.asarray([
                cosine_distance(sample, c)
                for c in centroids
            ])

            within.append(distances[odor])

            between.extend(
                distances[
                    np.arange(len(CHANNELS)) != odor
                ]
            )

            # Chance credit for tied predictions.
            winners = np.flatnonzero(
                np.isclose(
                    distances, distances.min(),
                    atol=1e-8, rtol=0
                )
            )

            correct.append(
                float(odor in winners) / len(winners)
            )

    return {
        "mean_spikes_per_neuron": float(x.mean()),
        "active_fraction": float((x > 0).mean()),
        "silent_fraction": float(
            (x.sum(axis=2) == 0).mean()
        ),
        "within_distance": float(np.mean(within)),
        "between_distance": float(np.mean(between)),
        "discrimination_gap": float(
            np.mean(between) - np.mean(within)
        ),
        "probe_accuracy": float(np.mean(correct))
    }


history = []

print("\n========== BLANK CONTROL ==========")

blank = simulate(
    torch.zeros(
        1, len(inputs), device=DEVICE
    ),
    SEED
)

print("Blank total spikes:", blank.sum())

np.save(OUT / "blank_control.npy", blank)

for intensity in INTENSITIES:

    print(
        f"\n========== INTENSITY {intensity} ==========",
        flush=True
    )

    start = time.time()

    rates = make_rates(intensity)

    print(
        "Total stimulus rate:",
        float(rates[0].sum()),
        "Hz"
    )

    counts = simulate(
        rates,
        SEED + intensity
    )

    np.savez_compressed(
        OUT / f"responses_{intensity}.npz",
        counts=counts.reshape(
            len(CHANNELS), REPEATS, N
        ),
        channels=np.asarray(CHANNELS),
        rates=rates.cpu().numpy()
    )

    rows = []

    for stage, indices in populations.items():

        metrics = analyze_stage(counts, indices)

        metrics.update({
            "intensity": intensity,
            "population": stage,
            "neurons": len(indices)
        })

        rows.append(metrics)
        history.append(metrics)

    print(
        pd.DataFrame(rows)
        .round(5)
        .to_string(index=False)
    )

    pd.DataFrame(history).to_csv(
        OUT / "diagnostics.csv",
        index=False
    )

    print("Runtime:", time.time() - start)

with open(OUT / "configuration.json", "w") as f:

    json.dump({
        "generation": "9.1_hippieLake",
        "experiment": "First Sniff",
        "neurons": N,
        "connections": int(W.nnz),
        "channels": CHANNELS,
        "channel_sizes": {
            c: len(g)
            for c, g in odor_groups.items()
        },
        "intensities": INTENSITIES,
        "repeats": REPEATS,
        "exposure_ms": EXPOSURE_MS,
        "dt": DT,
        "seed": SEED,
        "training": False,
        "hemispheres": "bilateral",
        "weight_scale": WEIGHT_SCALE,
        "poisson_scale": POISSON_SCALE,
        "tau_mem": TAU_MEM,
        "tau_syn": TAU_SYN,
        "delay_steps": DELAY_STEPS,
        "refractory_steps": REFRACTORY_STEPS,
    }, f, indent=4)

print("\n========== FIRST SNIFF COMPLETE ==========")
print("Results:", OUT)
