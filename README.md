# HiFLARE development benchmark

HiFLARE forecasts stellar flare activity from Kepler long-cadence light curves and flare history. This repository provides the models, frozen evaluation protocol, and archived validation scores for the PASP development benchmark. It includes the matched FLARE baseline and its original stellar-property and within-window flare-history inputs.

## Start here

- **Check the paper results on a CPU.** The [PASP score replay](evidence/pasp-20261202/README.md) recomputes the four checkpoint-selected comparisons, including AP48, AP480, and threshold-transfer event counts. It also covers the archived DLinear and PatchTST controls.
- **Train both models from public data.** The [reproduction guide](docs/reproduction.md) gives copyable commands for downloads, checksum-verified preprocessing, environment setup, training, checkpoint selection, and evaluation. It includes a short CPU or GPU check and the expected main results.
- **Find data and software terms.** See the [original Kepler and TESS data links](#data-and-source-versions), the [input manifest](training/input-sources.json), and the [source and licence notices](LICENSE.md). Cite the paper and the exact Git commit used for the benchmark.

## Earlier fixed-duration study

The material below documents the earlier epoch-40 development comparisons, history ablations, and decay-tail analysis. The PASP primary comparison selects each model from the first 34 completed epochs on earlier development quarters.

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
- The analysis archive contains predicted scores and measured evaluation targets. Use the [public training commands](docs/reproduction.md#3-train-hiflare-and-flare) for a new run. The earlier launchers and run records remain available for provenance.

## Data and source versions

- Original optical light curves are available from the [MAST Kepler archive](https://archive.stsci.edu/missions-and-data/kepler) and the [MAST TESS archive](https://archive.stsci.edu/missions-and-data/tess). The upstream StellarFcast distribution also provides [packaged Kepler and TESS datasets](https://drive.google.com/drive/folders/1IRCrJeVgdFk8QV48NjXEIcRnBVeqtUgq?usp=sharing).
- The [additional Google Drive folder supplied by the HiFLARE authors](https://drive.google.com/drive/folders/1rDFYRoEruB8_pVxlfOcS5OnsHleIhITz?usp=sharing) returned HTTP 404 during anonymous access checks.
- The Kepler benchmark uses the [pinned upstream data revision](https://huggingface.co/datasets/Maxwell-Jia/kepler_flare/tree/ee4cb4adc3e9dc7ea2b51e1c27e502c17808d0f1) and the [Yang and Liu flare catalogue](https://cdsarc.cds.unistra.fr/viz-bin/cat/J/ApJS/241/29).
- The FLARE source is pinned to [commit bc41607105799bf9d0cf4a0396d0badd9fbd4c79](https://github.com/CASIA-LMC-Lab/FLARE/commit/bc41607105799bf9d0cf4a0396d0badd9fbd4c79). Its licence is in `training/upstream-FLARE-MIT.txt`. The DLinear and PatchTST components use the included classification adapters derived from [Time-Series-Library](https://github.com/thuml/Time-Series-Library), with the upstream notice in `StellarFcast-main/TS-LibProejct/LICENSE`.
- The frozen row lists in `training/frozen-rows/` match the validation contracts. `evidence/` contains the digest-verified analysis summaries. `B/incoming/PASP-scale-v1/` and `PASP-HiFALRE/证据/` retain the original relative paths used in the archival records.

Cite the exact commit of this repository when using these results. The commit identifies the version of both the software and the accompanying data.
