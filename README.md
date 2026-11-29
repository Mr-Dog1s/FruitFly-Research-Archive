# Notorious F.L.Y.

**Label poisoning in a connectome-derived spiking neural network**

This repository contains the code, experimental records, and supporting materials for a study of how corrupted training labels affect a spiking neural network derived from the *Drosophila melanogaster* (fruit fly) connectome.

## Experiment at a glance

A bilateral olfactory subnetwork was extracted from the FlyWire adult fruit fly connectome (**9,037 neurons; 812,753 weighted directed connections**). Four synthetic olfactory stimuli were assigned binary labels (DA1 and VM5d → 1; VA1d and DL1 → 0). Training modified **62,261 existing Kenyon-cell-to-MBON connections**, while upstream activity was replayed from the unmodified network.

Six training runs compared three label-poisoning conditions across two independent training blocks. Each run used 256 training examples, 512 optimisation updates, and the same independent clean test set of 512 examples. The 10.16% and 25% conditions flipped 26 and 64 training labels, respectively; flips were class-balanced and nested within each block.

| Corrupted training labels | Mean clean-test accuracy | Change from control |
|---|---:|---:|
| 0/256 (0%) | **69.29%** | — |
| 26/256 (10.16%) | **66.50%** | −2.78 percentage points |
| 64/256 (25%) | **59.13%** | −10.16 percentage points |

Greater label corruption was also associated with increased binary cross-entropy and decreased relative synaptic weight displacement. These observations apply to this particular model and synthetic task; they do not establish comparative robustness against conventional neural networks.

## Repository contents

- **`scripts/`** — connectome extraction and diagnostics (`cartographer.py`, `first_sniff.py`), clean pilot training (`hippie_pavlov.py`), and the controlled poisoning study (`hippie_bad_trip.py`).
- **`data/`** — experiment configuration files, training-label records, test predictions, results and summaries. For full retraining, also include the original `subgraph.npz` and `readout.npz` files.
- **`environments/`** — recorded Conda and Python dependency snapshots.
- **`AUDIT_REPORT.md`** — independent consistency checks against the saved experimental predictions.
- **`paper/`** — manuscript, if included in this repository.

## Reproduction notes

The formal experiment is implemented in **`hippie_bad_trip.py`**, which imports **`hippie_pavlov.py`** from the same directory. It expects a completed pilot directory containing `configuration.json` and `readout.npz`, plus the source subgraph's `subgraph.npz`, `neuron_inventory.csv`, and `configuration.json`.

The original configuration files contain absolute paths from the author's Linux/WSL environment; **update those paths for your own installation before rerunning**. The saved `conda.yml` and `requirements.txt` document the original environment, but contain platform-specific packages or local build paths and are **not guaranteed to install unchanged** on another machine. The recorded experiments used PyTorch with CUDA on an NVIDIA RTX 3070 Ti.

For verification **without rerunning training**, examine the six `test_predictions.csv` files, the corresponding `metrics.json` files, `results.csv`, and `summary.csv`. The audit report documents recalculation of the reported accuracy and loss metrics from the saved predictions; it is **not** a claim of independent retraining. Final model checkpoints are optional additional evidence if published.

## Limitations

The experiment uses only **two independent training blocks**, four artificial stimuli, simplified neuronal dynamics, frozen upstream replay, and gradient-based rather than physiological synaptic plasticity. Results should not be generalised beyond these conditions without additional experiments.

## Attribution

Connectome-derived network data and the underlying computational framework originate from the FlyWire reconstruction and the upstream `fly-brain` project. See the accompanying manuscript for scientific references. Generative AI (ChatGPT) assisted with experimental design, implementation troubleshooting, manuscript preparation, and documentation; the author is responsible for the reported work and verification.
