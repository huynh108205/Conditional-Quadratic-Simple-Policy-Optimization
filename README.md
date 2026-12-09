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

## Paper and evidence

The [current manuscript](paper/paper.pdf) (20 pages) is prepared for the
*International Journal of Machine Learning and Cybernetics*. It presents the
full two-moment conditional estimator, its objective-preservation and
fixed-state gradient analysis, and experiments on six public MuJoCo tasks
with three-layer and seven-layer networks.

[Paper LaTeX](paper/CQ_SPO_IJMLC_LaTeX.zip) ·
[Build instructions and archive notes](paper/README.md)

<div align="center">
  <img src="paper/figures/result.png" width="100%" alt="CQ-SPO versus reference SPO on six MuJoCo tasks, with separate three-layer and seven-layer cohorts">
</div>

**Complete-method comparison:** CQ-SPO versus reference SPO changes B, C and
N2. CQ-SPO has higher mean late-training return in nine of twelve
task–configuration comparisons; component effects depend on the task.

<div align="center">
  <img src="paper/figures/attribution.png" width="95%" alt="CQ-SPO versus BC-SPO on the same bootstrap and critic backbone">
</div>

**Estimator comparison:** CQ-SPO versus BC-SPO adds N2 on the same BC
backbone. Circles identify CQ-SPO and triangles the control; solid/dashed
lines identify seven-/three-layer networks (five/six seeds). Bands are sample
standard deviations, not confidence intervals. Architectures are evaluated
separately.

The five-arm ablation compares SPO, B-SPO, C-SPO, N2-SPO and CQ-SPO using
330 task–method–seed endpoints: 180 for three-layer networks (six seeds per
task and method) and 150 for seven-layer networks (five seeds). The
common-backbone comparison uses the separate BC-SPO control.

N2 preserves the expected quadratic SPO objective while integrating out
latent overshoot. A matched-target FULL/MC1 comparison at 24 fixed candidates
from three seeds per task on two tasks removes 18.78–78.27% of whole-Actor
gradient trace variance before norm clipping and optimizer transformations.
These are local measurements on saved rollouts near two million environment
steps, not training-wide variance averages or guarantees of higher return.

The current manuscript is self-contained. The older
[Online Resource 1](paper/OnlineResource1.pdf) and
[supplement source](paper/OnlineResource1_LaTeX.zip) are retained at their
existing paths as archived material from the 29 November 2026 revision;
they are not a supplement to the current paper.

## Repository layout

```text
paper/          # Current manuscript, LaTeX ZIP, overview figures and archived supplement
mujoco/         # Standalone CQ-SPO training implementation
```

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
