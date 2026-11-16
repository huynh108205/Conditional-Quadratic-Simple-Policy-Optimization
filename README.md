<h1 align="center">
  Conditioned Quadratic Simple Policy Optimization<br>
  <sub>CQ-SPO</sub>
</h1>

CQ-SPO conditions the quadratic SPO surrogate on executed actions, using
conditional first and second moments of the importance ratio. **CQ-SPO-BC**
combines this actor estimator with time-limit bootstrapping and a critic MSE
loss. The implementation builds on
[Simple Policy Optimization](https://github.com/MyRepositories-hub/Simple-Policy-Optimization).

<div align="center">
  <img src="result.png" width="100%" alt="Learning curves for the six MuJoCo tasks">
</div>

Learning curves on six MuJoCo tasks. `N2_BC` is the archived label for
CQ-SPO-BC; `F` and `BC` are the reference and backbone controls.

<div align="center">
  <img src="attribution.png" width="95%" alt="Backbone and actor-estimator comparisons">
</div>

Performance varies across tasks and random seeds. See the
[paper](paper.pdf) for the experimental protocol, complete results and
limitations.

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

## Run CQ-SPO-BC

From `mujoco/`:

```bash
python main.py --env-id Ant-v4 --seed 1010270201
```

Available tasks: `Ant-v4`, `HalfCheetah-v4`, `Hopper-v4`, `Humanoid-v4`,
`HumanoidStandup-v4` and `Walker2d-v4`.

Defaults use the paper's three-layer actor, CPU with two Torch threads,
8 environments, 256 steps per rollout, 10 epochs, 4 minibatches and fixed
epsilon 0.20. The nominal 10-million-step budget executes 9,998,336 steps.
The main paper uses seeds `1010270201` through `1010270206` for each task.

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

The release directly runs CQ-SPO-BC. Its network, preprocessing, objective and
optimizer settings follow the archived paper implementation; historical
experiment adapters are not required.

## Acknowledgements

Based on SPO by Zhengpeng Xie, Qiang Zhang, Fan Yang, Marco Hutter and Renjing Xu.
The upstream implementation also acknowledges CleanRL. Attribution, the original
SPO citation and license information are in [NOTICE.md](NOTICE.md).
