# CQ-SPO

**Conditioned Quadratic Simple Policy Optimization**

Research snapshot for *Conditioning the Quadratic SPO Surrogate on Executed
Actions*. The selected reporting variant is **CQ-SPO-BC**. The archived code,
paper and CSV files retain the scientific labels `N2` and `N2_BC`; these labels
refer to the same conditional quadratic estimator, not additional experiments.

Based on [Simple Policy Optimization](https://github.com/MyRepositories-hub/Simple-Policy-Optimization),
commit `9fdeda315b00cee82d1dc4e10c01db200c97e909`.

## Layout

```text
cq-spo/
├── README.md
├── NOTICE.md
├── mujoco/          # Archived implementation and dependency list
├── configs/         # Paper configuration view, method aliases, environment lock
├── results/         # Compact scalar tables used in the paper
├── paper/           # PDF, LaTeX, tables, figures and Vietnamese summary
├── docs/            # Method, reproducibility and upstream layout notes
├── provenance/      # Original paths and SHA-256 checksums
└── scripts/         # Static bundle verification; no training
```

The upstream repository separates MuJoCo and Atari. This snapshot retains the
`mujoco/` organization for the six MuJoCo tasks studied here. See
[upstream mapping](docs/UPSTREAM.md) for the preserved filenames and attribution.

## Read first

- [Paper PDF](paper/paper.pdf) and [LaTeX source](paper/paper.tex).
- [Vietnamese summary](paper/TOM_TAT_VI.md).
- [Method](docs/METHOD.md), [results](results/README.md), and
  [reproducibility scope](docs/REPRODUCIBILITY.md).
- [Code map](mujoco/README.md) and [configuration](configs/paper_3layer.json).

## Evidence and scope

The main comparison contains 108 completed cells: six tasks, six paired seeds,
and three arms (`F`, `BC`, `N2_BC`). A three-seed factorial comparison adds
18 `F_N2` cells, for 126 unique training cells. The actor has two hidden layers
of width 64 and one output layer, called **three layers** in this study.

CQ-SPO-BC has a higher observed task mean than F on 4/6 tasks and than BC on
5/6 tasks. These are descriptive, exposed development results with substantial
seed sensitivity; they do not establish universal or statistically significant
superiority. The endpoint is late **training episode return**, not independent
evaluation of the final checkpoint. Seven-layer follow-up results are outside
this snapshot.

This folder packages existing research artifacts. It does not introduce a new
training CLI or claim that a fresh standalone benchmark was executed. Historical
runtime helpers are preserved as archived; read their entrypoint distinctions
before attempting reproduction.

## Verify the prepared files

From this directory, using Python 3:

```bash
python3 scripts/verify_bundle.py
```

Verification checks file integrity, Python syntax, local dependencies, paper
assets and cohort structure. It does not import the training stack or execute
training. [Reproducibility notes](docs/REPRODUCIBILITY.md) distinguish this check
from experimental reproduction.

## Attribution and licensing

Please retain the original SPO citation and upstream attribution in
[NOTICE.md](NOTICE.md). The inspected upstream commit contains no LICENSE file;
this preparation does not assign a new license to upstream-derived code.

