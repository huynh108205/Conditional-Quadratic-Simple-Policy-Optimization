# Compact paper results

All nine CSVs here are byte-identical copies of the completed paper's exported
scalar tables. Scientific arm names remain unchanged. The main cohort is six
tasks x six paired seeds x three arms (`F`, `BC`, `N2_BC`) = 108 cells. The
three-seed `F_N2` comparison adds 18 unique cells; no extra control run is
counted for the reused factorial comparisons.

| File | Contents | Data rows |
| --- | --- | ---: |
| `cells126-input.csv` | Unique task/arm/seed endpoints | 126 |
| `endpoints-per-seed.csv` | Main-cohort endpoints and diagnostics | 108 |
| `main-table.csv` | Mean, SD and ratio diagnostics per main task/arm | 18 |
| `effects.csv` | Descriptive contrasts against F and BC | 6 |
| `factorial.csv` | Three-seed backbone/estimator comparisons | 6 |
| `learning-curves-deciles.csv` | Decile-level curve summaries | 180 |
| `paired-sensitivity.csv` | Paired-seed differences and bootstrap summaries | 12 |
| `seed-blocks.csv` | Sensitivity across the two three-seed blocks | 6 |
| `compute.csv` | Archived compute accounting | 4 |

The endpoint averages raw training episode returns for episodes ending in the
last 10% of realized steps; independent training seeds receive equal weight.
It is not a separate checkpoint-evaluation score. Seeds, not individual
episodes, are the independent units for the reported comparisons.

These are exposed development data with six seeds and task-dependent effects.
Bootstrap intervals do not turn them into independent confirmation. Training
wall-clock comparisons are not a matched-hardware speed benchmark.

The workspace-only ratio trace index, whose fields point into internal raw
archives, is omitted. Its main-cohort scalar aggregates remain in
`main-table.csv`; full traces and raw archives are not part of this folder.

