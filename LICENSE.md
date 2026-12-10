# Source and licence notices

## HiFLARE and the benchmark outputs

The first-party HiFLARE source and the derived benchmark outputs are publicly viewable in this repository. A redistribution licence for these materials is pending confirmation by the rights holders. Cite the manuscript and the exact repository revision when reporting results from the archive.

## Third-party software and weights

- FLARE by CASIA-LMC-Lab is available under the MIT License. The public workflow fetches the original source at the revision recorded in `training/input-sources.json`. See the [upstream project](https://github.com/CASIA-LMC-Lab/FLARE) and [MIT licence text](training/upstream-FLARE-MIT.txt).
- The bundled Time-Series-Library components for DLinear and PatchTST retain the original [MIT licence](StellarFcast-main/TS-LibProejct/LICENSE). See the [upstream project](https://github.com/thuml/Time-Series-Library).
- FLARE initializes its two BERT components from the pinned `google-bert/bert-base-uncased` distribution. The model card lists the Apache License 2.0. See the [pinned BERT model card](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594).

## Data sources

- The preprocessing workflow fetches normalized Kepler light curves and cadence labels from the [pinned Kepler flare dataset](https://huggingface.co/datasets/Maxwell-Jia/kepler_flare/tree/ee4cb4adc3e9dc7ea2b51e1c27e502c17808d0f1). Cite the [Yang and Liu flare catalogue](https://doi.org/10.26093/cds/vizier.22410029) and the [MAST Kepler archive](https://archive.stsci.edu/missions-and-data/kepler).
- The 35 stellar properties and corresponding KIC list come from the [FLARE authors' public data directory](https://drive.google.com/drive/folders/1vzjyoLW8UjiaUQAj9UegtCU9p_Jf6GWm). The input manifest identifies the exact two files used here. The source distribution governs the terms of those files.
- The legacy tail-fitting replay includes derived values from [MAST TESS photometry](https://archive.stsci.edu/missions-and-data/tess).
