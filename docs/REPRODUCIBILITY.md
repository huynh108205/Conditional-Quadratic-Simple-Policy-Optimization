# Reproducibility scope

This is a local preparation of the completed paper's source and compact scalar
evidence. The existing source, paper and selected CSVs are copied without byte
changes. The configuration view and documentation are newly prepared packaging
files; archived registrations and raw results are unchanged.

## Environment

The archived study used Python 3.11.17, NumPy 2.1.3, PyTorch 2.5.1+cu121,
Gymnasium 0.29.1 and MuJoCo 3.15.0, with CPU execution and two Torch CPU threads.
The CUDA build identifier records the installed Torch wheel, not GPU execution.

[`configs/environment.lock.txt`](../configs/environment.lock.txt) is the exact
archived 54-package environment listing, including CUDA libraries and packages
not directly used in training. It is an environment record, not a newly tested
cross-platform installation lock.

[`mujoco/requirements.txt`](../mujoco/requirements.txt) retains the original SPO
MuJoCo dependency pins and adds the study's simulator pin. PyTorch is separate:
the archived wheel is `torch==2.5.1+cu121` from the PyTorch cu121 wheel index.
No dependencies were installed or upgraded during this preparation.

## Protocol

The paper uses six MuJoCo-v4 tasks, eight environments, 256 steps per rollout,
2048-sample batches, ten epochs, four minibatches, gamma 0.99 and GAE lambda 0.95.
The nominal ten-million-step budget yields 4,882 rollouts and 9,998,336 actual
environment steps per complete cell, with 195,280 optimizer steps. The actor
uses two 64-unit hidden layers plus its output layer. Canonical optimizer and
preprocessing behavior remain in the copied implementation.

[`paper_3layer.json`](../configs/paper_3layer.json) combines the six-seed paper
scope into a portable descriptive view. It does not pretend that the original
three-seed protocol alone registered the later seed block. `F_N2` exists only
for the first three seeds; the main three arms cover all six.

## What the bundle verifies

`python3 scripts/verify_bundle.py` uses only the standard library. It verifies
SHA-256 integrity, Python syntax, local import availability, LaTeX assets,
relative Markdown links, the seed/task/arm grid and agreement of the exported
main endpoints with the 126-cell input table. It does not import Torch, create
an environment, execute a worker or reproduce learning curves.

The bundle omits raw logs, checkpoints, full trace archives, platform workers,
queue state and workspace-only paper generators/review records. The paper PDF
is the original report, whose artifact references describe the full workspace
delivery. This compact subset alone is not a claim of complete raw-data
archival reproduction or a newly validated standalone training release.

## Paper assets

The PDF is included. Its LaTeX source has a self-contained bibliography; all
referenced table inputs and figure PDFs are included. Building it requires a
LaTeX installation, for example two `pdflatex paper.tex` passes from `paper/`.
No paper rebuild or experiment was needed for this folder preparation.

