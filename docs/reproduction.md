# Reproduce the HiFLARE and FLARE development benchmark

The matched FLARE arm uses the authors' model with its stellar-property prompt, in-window flare record, decomposition and LoRA. Both systems use the same star split, training fractions, row order and 48-cadence labels. HiFLARE also trains a 480-cadence head. The development comparison chooses a checkpoint separately for each model on earlier quarters and measures performance on later quarters of different stars.

## 1. Replay the published scores

Use Git and Node.js 18 or newer. The score replay uses the Node.js standard library and runs on a CPU.

```bash
git clone https://github.com/s1ty0/HiFLARE.git
cd HiFLARE
git rev-parse HEAD
mkdir -p work
node evidence/pasp-20261202/assess.cjs primary . evidence/pasp-20261202/scores work/pasp-primary.json
node evidence/pasp-20261202/assess.cjs final . evidence/pasp-20261202/scores work/pasp-controls.json
```

The first report should match `evidence/pasp-20261202/selected-full.json`. The second uses the archived predictions and the published patience rule for the DLinear and PatchTST controls. Verify their files with `sha256sum -c scores.sha256` from `evidence/pasp-20261202/`. The archived predictions provide an exact reference for the reported development evaluation. Sections 2–4 generate predictions by training the two systems.

## 2. Fetch inputs and rebuild the data

Use 64-bit Python 3.10, Git and approximately 12 GB of free disk space for the downloads and processed data. The command takes its work path as an argument. The raw data and FLARE/BERT assets use public links and verified SHA-256 hashes.

```bash
HIFLARE_WORK="$PWD/work"
python3.10 -m venv .venv-data
.venv-data/bin/python -m pip install -r training/requirements-data.txt
.venv-data/bin/python training/fetch_inputs.py --work "$HIFLARE_WORK" --assets all
.venv-data/bin/python training/prepare_kepler.py --input "$HIFLARE_WORK/input" --output "$HIFLARE_WORK/kepler"
.venv-data/bin/python training/prepare_kepler.py --output "$HIFLARE_WORK/kepler" --verify-only
```

The downloader accepts an existing file when its byte count and SHA-256 agree with the [input manifest](../training/input-sources.json). If a host rate-limits a download, fetch the same file using the manifest link. Save the Kepler shards and FLARE stellar tables in `work/input/`, or the BERT files in `work/bert-base-uncased/`, then repeat the command. `--assets data` fetches the light curves and stellar tables. FLARE also needs the model files and upstream checkout fetched by `--assets flare`.

The publisher's three Parquet shard names describe its original distribution. We concatenate them in `test`, `train`, `validation` order to reconstruct the original row order and assign stars to the paper's distinct splits. We sort KIC strings and shuffle with NumPy `RandomState(42)`. This yields 2,736 training stars and 342 development stars. Preprocessing uses the light curves and labels for those two splits. The third group of 342 stars is excluded from these benchmark runs.

- A segment is a single Kepler star–quarter observation. The pinned source supplies the flux already divided by its segment median, with missing cadences preserved. It also supplies the per-cadence flare activity labels.
- Each window uses 512 input cadences and a future span of 480 cadences in the same segment. The stride is 48 and the cap is 500 windows per segment. At least 240 future cadences must have observed flux. Future activity labels indicate whether the corresponding 48- or 480-cadence span contains at least one catalogued active cadence.
- The HiFLARE loader uses zero-filled flux, linearly interpolated flux, a missingness mask and the gap-length channel computed in `training/hiflare/vendor/gf/gf_data.py`. It receives five within-segment measures of activity through the input and three transforms of the star's past flare count and elapsed observing span. The long-history export uses the original 29.42-minute grid to place the segments and counts a run of active cadences as one event.
- FLARE gets its 512-cadence flux with missing values filled by one, segment-relative elapsed time, missingness, in-window activity labels and 35 stellar properties. The baseline uses the original common-ID mode and a zero placeholder for the unused future-label argument. Its nominal time grid uses 29.4244 minutes.

Check `work/kepler/data-summary.json` for the prepared input fingerprints. Expected row counts are 1,750,297 training windows and 210,506 development windows. The ordered training subsets contain 437,574, 875,148, 1,312,722, and 1,750,297 windows. Preprocessing compares 12 arrays per split against full-array hashes from the original training inputs. It also checks the development star IDs, quarters, window offsets and labels against the archived row manifest. The frozen development coverage masks and event IDs are versioned in the repository and aligned to these rows.

## 3. Train HiFLARE and FLARE

The full reproduction uses Linux with one visible NVIDIA GPU per process. The original runs used A100 40 GB devices. Allow at least 50 GB of storage for the input data, environments, scores and checkpoints if you run all four fractions. Plan separate GPU allocations for the two arms or run them sequentially. The two environments pin the model and numerical-library versions used for their respective runs.

```bash
python3.10 -m venv .venv-hi
.venv-hi/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
.venv-hi/bin/python -m pip install -r training/requirements-hiflare.txt

python3.10 -m venv .venv-flare
.venv-flare/bin/python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
.venv-flare/bin/python -m pip install -r training/requirements-flare.txt
```

For a small integration check, run one update and score 128 development windows per arm. To do this on a CPU-only host, use `https://download.pytorch.org/whl/cpu` for both PyTorch installations. The check writes to folders with a `-smoke` suffix.

```bash
.venv-hi/bin/python training/train.py --work "$HIFLARE_WORK" --output "$HIFLARE_WORK/runs" --arm hiflare --device cpu --smoke
.venv-flare/bin/python training/train.py --work "$HIFLARE_WORK" --output "$HIFLARE_WORK/runs" --arm flare_matched --device cpu --smoke
```

For the full comparison, run each model on the same training fraction. These commands use the full training data and finish the 34 candidate epochs used for PASP checkpoint selection. Use `--fraction 25`, `50`, or `75` on both commands to reproduce a smaller-data comparison. Specify an available GPU index for each process.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-hi/bin/python -u training/train.py --work "$HIFLARE_WORK" --output "$HIFLARE_WORK/runs" --arm hiflare --fraction 100 --seed 42 --epochs 34
CUDA_VISIBLE_DEVICES=0 .venv-flare/bin/python -u training/train.py --work "$HIFLARE_WORK" --output "$HIFLARE_WORK/runs" --arm flare_matched --fraction 100 --seed 42 --epochs 34
```

HiFLARE's two-layer encoder starts from the seeded random initialization in `training/hiflare/model-config.json`. The matched FLARE arm starts from the pinned BERT weights and seeds its adaptation layers. The launcher records parameter counts, the initial state hash, and the runtime versions. Both use batch size 64, AdamW with weight decay 0.01, learning rate `1e-4`, 15 warm-up updates, unit gradient clipping and FP32. It permutes the frozen subset with `RandomState(seed + 1009 * (epoch - 1))` each epoch. FLARE uses class cross-entropy with 0.1 label smoothing. HiFLARE sums the two unsmoothed cross-entropies. The FP32 launcher settings govern the matched-system run.

Each run records `run.json` and a validation score file with row IDs, labels and probabilities after every epoch. Full training has 27,349 optimizer updates per epoch. The initial parameter counts should be 13,397,894 total and 13,299,333 trainable for HiFLARE, and 173,501,570 total and 82,079,618 trainable for FLARE. `selected_epoch_*.pt` contains model states that set a new early-selection best. The chosen state for each early fold appears in `run.json`. `last.pt` holds the state needed to resume at a completed epoch boundary. Repeat the original command with `--resume` to continue an interrupted run. The repository distributes the original trained scores. The commands in this section generate new fitted weights.

## 4. Select checkpoints and evaluate

The evaluator selects from the first 34 completed epochs. In each direction it maximizes all-origin AP48 on 86 early-quarter stars, choosing the earliest epoch on a tie. It fits a score threshold there under a 1% false-alarm-rate cap, then transfers that fixed score to the opposite 171 stars in Q7–Q12 and Q13–Q17. Quiet-origin alerts require measured coverage at the origin and all 48 future cadences. The development archive supplies 7,062 unique confirmed first onsets under that rule. The equal-false-alarm-count diagnostic matches realized false alarms within the evaluation cell and rematches them in each star-bootstrap resample.

```bash
.venv-hi/bin/python training/evaluate.py --fraction 100 --out "$HIFLARE_WORK/pasp-archived-metrics.json"
.venv-hi/bin/python training/evaluate.py --runs "$HIFLARE_WORK/runs" --fraction 100 --seed 42 --out "$HIFLARE_WORK/pasp-retrained-metrics.json"
```

The first command checks the selected archived scores and recomputes the main metrics and paired intervals. The second repeats the same analysis for newly trained model scores. With the archived full-training scores, both directions select FLARE epoch 4 and HiFLARE epoch 15. The following numbers are rounded as in the manuscript.

| Development group | FLARE AP48 | HiFLARE AP48 | HiFLARE AP480 | Transferred FLARE events / false alarms | Transferred HiFLARE events / false alarms |
|---|---:|---:|---:|---:|---:|
| A, Q7–Q12 | 0.196 | 0.228 | 0.677 | 44 / 217 | 36 / 131 |
| A, Q13–Q17 | 0.193 | 0.229 | 0.681 | 22 / 82 | 14 / 57 |
| B, Q7–Q12 | 0.235 | 0.275 | 0.739 | 123 / 471 | 147 / 421 |
| B, Q13–Q17 | 0.218 | 0.258 | 0.736 | 75 / 312 | 98 / 262 |

The evaluation JSON also contains AP after excluding known active origins, prevalence, the history-rate baseline, alert precision and recall, and 95% paired intervals. The reference scores support an exact metric replay. Fresh optimization can vary with accelerator hardware and numerical-library builds. Compare a new run to the selected epoch, split, input, update count and reported operating points together.

The archived four-fraction comparison also includes scores adjusted using the same eight history measurements for both models. Replay the fitted adjustments and outcomes with the following command.

```bash
.venv-hi/bin/python B/code/pasp-scale-v1/recount_common_epoch_choices.py B/incoming/PASP-scale-v1/nov26-best-common34-v1 --out "$HIFLARE_WORK/pasp-matched-history.json"
```

## Verification status

The public Kepler rebuild matched all 24 training and development array fingerprints. Clean Python environments passed the one-update CPU check for both models using the rebuilt arrays. The pinned architectures and initialization assets reproduced both seed-42 initial state hashes on the original Linux/A100 stack. The release checks replayed the archived main tables and paired intervals. Completing a new 34-epoch fit for both models requires a separate full-budget GPU run.
