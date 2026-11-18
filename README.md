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
with six seeds. Bands are sample standard deviations. Architectures are shown
separately, with matched task-specific axes across the two figures.

The [latest paper](paper.pdf) (18 November 2026, r2; seven pages) reports
198 task-method-seed endpoints across the two architecture cohorts. Performance
varies across tasks and seeds, including losses against controls. The cohorts
differ in depth, width and seeds, so their comparison does not isolate a causal
effect of depth. The fixed-policy variance result does not guarantee higher
training return. See the paper for the protocol, complete results and limitations.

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
