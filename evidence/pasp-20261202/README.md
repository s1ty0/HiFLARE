# PASP development benchmark replay

The two primary comparisons are activity ranking and 48-cadence new-onset threshold transfer on the Kepler development stars. The test-partition scores are outside this archive. The experimental choices and the epoch-40 sensitivity use separate protocols. The baseline controls use seed 42 and the frozen 25% training rows.

For a new run starting from public photometry, follow the [data and training guide](../../docs/reproduction.md). The commands below work directly on the distributed score files.

## Reproduce the reported measurements

Run these commands from the repository root with Node.js 18 or newer. The scripts use the standard library.

```sh
cd "$(git rev-parse --show-toplevel)"
node evidence/pasp-20261202/assess.cjs primary . evidence/pasp-20261202/scores pasp-primary-check.json
node evidence/pasp-20261202/assess.cjs final . evidence/pasp-20261202/scores pasp-controls-check.json
```

The first command checks the original full-training checkpoint-selected AP and alert counts against the archived recount, then recomputes the origin-stratified scores, long-horizon values and lead times used in the paper. For other training fractions and the same-history score adjustment, see `B/incoming/PASP-scale-v1/nov26-best-common34-v1/recount.json` and its accompanying checkpoint-selection records.

The second command independently computes the early stopping points and selects each model's epoch on Q1–Q6 data. It then evaluates the early thresholds unchanged on the opposite stars in Q7–Q12 and Q13–Q17. The archive includes every full prediction array through the larger patience endpoint for each model, 57 arrays in total. It records both original public metrics and the PASP model choices. Compare the JSON results to `selected-full.json` and `matched-controls.json` in this directory. Field `withoutActive` excludes origins known to be active and can still include origins with uncertain observing status. Alert counts use only measured quiet origins whose complete future 48 cadences can be assessed. Check the prediction bytes against `scores.sha256`.

The checkpoint cap, 25% rows, protected partition, and decision rule are in `protocol.txt`. The three training records report all stored epochs. The physical DLinear and PatchTST runs generated all 34 candidates. Earlier validation-only selection stops determine which epochs are eligible, and validation scores from later epochs do not affect the results. `training-budget.diff` records the execution change to the one-epoch training adapter. All derived predictions, labels and metrics are from the astronomical archive and its public catalog. The upstream data sources and code revisions are recorded in the [repository README](../../README.md).
