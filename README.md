# HiFLARE development benchmark

For the PASP manuscript, start with the [PASP score-replay protocol](evidence/pasp-20261202/README.md). It gives the checkpoint-selected comparisons, new-onset outcomes, and trained DLinear and PatchTST controls. The earlier fixed-duration study is documented below.

This snapshot supports the MNRAS study of stellar flare activity, new onsets and decay tails. It contains derived Kepler development scores, catalogue-aligned endpoint labels, model and training specifications, evaluation source and tables. The frozen archive reproduces the reported development comparisons without running training or reading a separate evaluation partition.

## Replay the reported measurements

Run the following from the repository root with Python 3.10 or later.

```sh
python -m pip install -r requirements-replay.txt
python -B verification/recount_reference_scores.py > reference-scores.json
python -B verification/operating_diagnostics.py --figure activity-pr.pdf > operating-diagnostics.json
python -B verification/recount_matched_controls.py > matched-input-results.json
```

The first command after installation checks the frozen score hashes and phase labels, compares the activity references and reproduces the three history ablations. The second independently applies the archived calibration rule to group B and reports the metrics on group A, redraws the activity precision–recall figure and recomputes the tail errors. The third verifies matched examples, labels and update counts for the one-epoch DLinear, PatchTST and HiFLARE comparison. Expected JSON is in `evidence/`. Any tiny numerical variation from a different dependency build can be checked against the displayed precision of the paper.

## Protocol

- The main comparison fixes seed 42, four nested train sizes, batch size 64 and the epoch-40 endpoint. The main alert evaluation uses model-specific thresholds fixed on one development star group, then applied to another group. Both event and quiet control windows have complete future coverage at 48 cadences.
- The history ablations compare full training size for three epochs under seeds 42, 43 and 44. The activity baselines are the positive prevalence, the catalogue-known active state at the forecast origin and the log event rate through that origin.
- The DLinear and PatchTST controls use the same frozen 25% sample at epoch one, seed 42 and 6,838 updates. They share the four photometric channels, eight history values and two label horizons with HiFLARE. The full score files for this comparison are under `evidence/matched-input-epoch1/`.
- The analysis archive contains predicted scores and measured evaluation targets. Retraining additionally requires the processed time series, compatible accelerator environments and model dependencies. The trainer and selected model source files are included as provenance for the recorded runs. Replaying the manuscript's scores requires CPU and the dependencies above.

## Data and source versions

- The Kepler benchmark starts with the [pinned upstream data revision](https://huggingface.co/datasets/Maxwell-Jia/kepler_flare/tree/ee4cb4adc3e9dc7ea2b51e1c27e502c17808d0f1) and the [Yang and Liu flare catalogue](https://cdsarc.cds.unistra.fr/viz-bin/cat/J/ApJS/241/29). Public mission photometry is distributed through [MAST Kepler](https://archive.stsci.edu/missions-and-data/kepler) and [MAST TESS](https://archive.stsci.edu/missions-and-data/tess).
- The FLARE source is pinned to [commit bc41607105799bf9d0cf4a0396d0badd9fbd4c79](https://github.com/CASIA-LMC-Lab/FLARE/commit/bc41607105799bf9d0cf4a0396d0badd9fbd4c79). Its licence is in `training/upstream-FLARE-MIT.txt`. The DLinear and PatchTST components use the included classification adapters derived from [Time-Series-Library](https://github.com/thuml/Time-Series-Library), with the upstream notice in `StellarFcast-main/TS-LibProejct/LICENSE`.
- The frozen row lists in `training/frozen-rows/` match the validation contracts. `evidence/` contains the digest-verified analysis summaries. `B/incoming/PASP-scale-v1/` and `PASP-HiFALRE/证据/` retain the original relative paths used in the archival records.

Cite the exact commit of this repository when using these results. The commit identifies the version of both the software and the accompanying data.
