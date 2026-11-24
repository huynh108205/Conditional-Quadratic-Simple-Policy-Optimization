<h1 align="center">
  Conditional Quadratic Simple Policy Optimization<br>
  <sub>CQ-SPO</sub>
</h1>

CQ-SPO combines **N2**, a conditional-quadratic actor estimator, with a
supporting **BC** training backbone. N2 conditions the complete quadratic SPO
surrogate on executed-action information using first and second moments of the
importance ratio. BC supplies time-limit bootstrap correction and a half-MSE
critic loss; BC does not mean behavior cloning. The integrated method was
previously labelled `N2_BC` or CQ-SPO-BC. The implementation builds on
[Simple Policy Optimization](https://github.com/MyRepositories-hub/Simple-Policy-Optimization).

<div align="center">
  <img src="result.png" width="100%" alt="CQ-SPO versus F-SPO on six MuJoCo tasks with three-layer and seven-layer networks">
</div>

**Complete-method comparison:** CQ-SPO versus the original F-SPO reference on
six MuJoCo tasks. Differences include both BC and N2.

<div align="center">
  <img src="attribution.png" width="95%" alt="CQ-SPO versus BC-SPO on six MuJoCo tasks with three-layer and seven-layer networks">
</div>

**Estimator comparison:** CQ-SPO versus BC-SPO, which shares the BC backbone,
measures the incremental effect of N2 on that backbone. N2 is the methodological
core and does not mathematically require BC; the BC ingredients are established
techniques.

In both figures, red denotes CQ-SPO and cyan the control. Solid lines show
seven-layer networks with five seeds; dashed lines show three-layer networks
with six seeds. Bands are sample standard deviations. Both figures use the
original SPO-style two-row, three-column layout, with matched task-specific
axes across the comparisons.

The [latest paper](paper.pdf) (24 November 2026; 20 pages) is a working
manuscript prepared for the *International Journal of Machine Learning and
Cybernetics*. It presents the conditional quadratic estimator, characterizes
its raw-gradient variance domain and limits, and reports CQ-SPO versus SPO,
component ablations and both learning-curve comparisons. The revised abstract
and introduction foreground the method and contributions; Section 4.4 states
the uses of AI tools and author responsibility.

[Online Resource 1](OnlineResource1.pdf) (11 pages) provides supporting tables
and protocols. Compile-ready LaTeX sources are available for the
[paper](CQ_SPO_IJMLC_LaTeX.zip) and
[Online Resource 1](OnlineResource1_LaTeX.zip); each archive includes its build
instructions and the required class/style files.

The main return comparison contains 198 task-method-seed endpoints; a further
36 component runs, a small density-aligned N1/N2 follow-up, oracle checks,
multi-epoch replay and OLD-policy critic-risk analyses retain their distinct
evidence units. The learning-curve update preserves the plotted values and
seed counts.

Performance varies across tasks and seeds, including losses against controls.
The architecture cohorts differ in depth, width and seeds. Both N1 and N2 remove
latent overshoot dependence; N2 additionally preserves the expected quadratic
SPO penalty. Fixed-candidate variance results do not guarantee better return.
The N1/N2 follow-up aligns density precision but retains a downstream penalty-
coefficient precision mismatch, and OLD-policy risk is not updated-policy utility.
The reference critic loss already includes a factor of one half; C removes its
clipped/max branch. Prospective checkpoint-evaluator tests use initial models
and establish technical readiness, not learned-policy return improvements.

This is a working journal-format manuscript, not a submitted or accepted paper.
Author names/affiliations/contact details, funding and competing interests are
deliberately deferred at the authors' request. Other declarations and the
public data/code archive also require confirmation before submission.
See the paper for complete results, assumptions and limitations.

## Installation

Create a Python 3.11 environment:

```bash
conda create -n cq_spo python=3.11 --yes
conda activate cq_spo
```

Install the dependencies, including the paper's PyTorch version:

```bash
cd mujoco
pip install -r requirements.txt
```

## Run CQ-SPO

From `mujoco/`:

```bash
python main.py --env-id Ant-v4 --seed 1010270201
```

Available tasks: `Ant-v4`, `HalfCheetah-v4`, `Hopper-v4`, `Humanoid-v4`,
`HumanoidStandup-v4` and `Walker2d-v4`.

Defaults use the paper's three-layer actor, CPU with two Torch threads,
8 environments, 256 steps per rollout, 10 epochs, 4 minibatches and fixed
epsilon 0.20. The nominal 10-million-step budget executes 9,998,336 steps.
The paper's three-layer cohort uses seeds `1010270201` through `1010270206`
for each task; its seven-layer cohort uses five seeds per task. This standalone
implementation provides the three-layer training configuration.

For a short installation check, use one rollout:

```bash
python main.py --env-id Hopper-v4 --total-timesteps 2048
```

Each run creates a new folder under `mujoco/runs/` containing TensorBoard logs,
`episodes.csv`, `config.json`, `result.json` and `checkpoint.pt` (network and
optimizer state). `result.json` reports the mean raw training episode return
in the final 10% of executed steps, or `null` if that window has no completed
episodes. Use `--output-dir` for a custom destination and `--help` for options.
The short command checks execution; its output is not a full-budget paper result.

## Implementation

```text
mujoco/
├── main.py           # Environment, rollout, bootstrap, GAE and training entrypoint
├── agent.py          # Three-layer Gaussian actor and critic
├── trainer.py        # CQ-SPO actor update and critic half-MSE
├── moments.py        # Conditional first/second ratio moments
└── requirements.txt
```

The release directly runs CQ-SPO (historically CQ-SPO-BC). Its network,
preprocessing, objective and optimizer settings follow the archived paper implementation; historical
experiment adapters are not required.

## Acknowledgements

Based on SPO by Zhengpeng Xie, Qiang Zhang, Fan Yang, Marco Hutter and Renjing Xu.
The upstream implementation also acknowledges CleanRL. Attribution, the original
SPO citation and license information are in [NOTICE.md](NOTICE.md).
