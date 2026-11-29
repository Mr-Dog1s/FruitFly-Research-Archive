# Notorious F.L.Y. — frozen-evidence audit
**Date:** 29 November 2026  
**Source:** User-supplied `notorious_fly_evidence.zip` (82 entries; six formal runs, individual predictions and experiment scripts).

## Verdict
The core quantitative results printed in the manuscript are **consistent with the archived individual predictions**. An independent Python check recomputed six runs' accuracy, binary cross-entropy, signed classification margin, silent fraction, mean spike count per MBON (total spikes divided by 96), active-only accuracy, and tie fraction. It also checked the published train/test labels, label-flip counts, per-class balance, nested flip masks, per-odor/intensity results, and stored results table. **272 checks passed; 0 failed.** This is a retrospective output audit, **not an independent rerun** of model training.

## Recomputed results
| Label flips | Block 1 accuracy | Block 2 accuracy | Mean accuracy | Loss vs. control |
|---|---:|---:|---:|---:|
| 0/256 (0%) | 69.921875% | 68.652344% | **69.287109%** | — |
| 26/256 (10.15625%) | 68.164063% | 64.843750% | **66.503906%** | **2.783203 pp** |
| 64/256 (25%) | 59.570313% | 58.691406% | **59.130859%** | **10.156250 pp** |

| Metric (mean across two blocks) | 0% | 10.15625% | 25% |
|---|---:|---:|---:|
| BCE | 0.617712 | 0.627654 | 0.666658 |
| Signed logit margin | 0.185791 | 0.160563 | 0.073324 |
| RMS relative synaptic displacement (stored model metric) | 0.231433 | 0.209912 | 0.167543 |
| Saturated-weight fraction (stored model metric) | 0.080524 | 0.055508 | 0.020751 |
| Mean spikes **per MBON** | 4.304596 | 4.301463 | 4.315786 |
| Silent presentations | 20.117188% | 20.117188% | 20.117188% |
| Active-only accuracy | 74.144254% | 70.660147% | 61.430318% |

The **factory, untrained** test accuracy recomputed from `factory_test_predictions.csv` is **37.988281%**, consistent with the manuscript's 37.99%. The separate *Pavlov* validation CSV reports 42.1875% at step 0 and 76.171875% at step 512; note that this pilot validation set differs from the shared formal test dataset.

## Protocol and provenance verified
- Both formal scripts exactly match their SHA-256 values recorded in the experiment's `configuration.json`.
- Two independent training banks, 256 records each (16 per stimulus–intensity stratum); balanced targets 128/128.
- Test bank: 512 records (32 per stimulus–intensity stratum), shared across all conditions.
- Label-flip masks: 0, 26, 64 per block; **13 class-0 + 13 class-1** at 10%; **32 + 32** at 25%; the 10% mask is a subset of the 25% mask in each block.
- Source code confirms matched minibatch orders within a block, 512 optimisation updates, batch size 8, Adam learning rate .003, fixed final checkpoints, surrogate gradient, log-scale weight clamp [0.5, 1.5], and 0.5 tie credit.
- Cartographic CSV sums to **9,037 neurons** and **812,753 directed weighted connections**; its Kenyon-cell → MBON count is **62,261**.
- Recorded factory-versus-replay check reports spike-count MAE 0 and logit MAE approximately 7.33e-7. The underlying full input/weight arrays are omitted from this lightweight archive, so this diagnostic cannot independently be reproduced from the supplied CSVs alone.

## Remaining reproducibility gap
The evidence archive intentionally excluded binary files such as:
- `data/hippie_first_sniff_20261117_152743/subgraph.npz` (the essential extracted weighted adjacency graph);
- `data/hippie_pavlov_20261117_153736_896259/readout.npz` (the fixed 48+48 MBON readout grouping);
- optional recorded upstream `.npy` spike/background caches and trained `.pt` checkpoints.

**Consequences:** Raw prediction CSVs support verification of the **reported numeric outcomes**, but the archive by itself cannot rerun training or recompute synaptic displacement/saturation from final weight tensors. Include the graph and fixed readout, or a tested deterministic reconstruction method, in the public reproducibility release; supplying the final six `.pt` checkpoints would enable an even stronger independent audit. A README and path-portable execution instructions are also needed. The experiment configs contain absolute `/home/scher/...` paths that must be documented or made configurable for other users.

The archive contains no README. `git_status.txt` shows the experimental `password_classifier/` directory was **untracked** in the saved upstream working tree, so the recorded upstream commit alone does **not** version the user's experimental implementation. The GitHub archive should include these experiment scripts and outputs explicitly, with a new project commit.

## Interpretation safeguards
- Differences across two training blocks are descriptive; no population-level significance claim is supported.
- The 512 test stimuli are shared observations, not 512 independent training replicates.
- “Spikes” means **mean number of spikes per MBON**, not summed output-population spike count.
- The output files support a link between corruption level and reduced synaptic adaptation, but do not by themselves establish a biological mechanism or robustness relative to a conventional ANN.

## Manuscript readiness
**Main result numbers: verified.** Publication references and compilation were handled in the preceding manuscript review. **Final submission remains blocked by the real public repository URL and missing graph/readout or tested reproduction procedure.** No additional training experiments are required to resolve the current evidence gap.
