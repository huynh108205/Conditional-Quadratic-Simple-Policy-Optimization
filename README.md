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
[paper](paper/paper.pdf) for the experimental protocol, complete results and
limitations.

## Installation

Create a Python 3.11 environment:

```bash
conda create -n cq_spo python=3.11 --yes
conda activate cq_spo
```

Install the MuJoCo dependencies and the archived PyTorch version:

```bash
cd mujoco
pip install -r requirements.txt
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

## Code and paper

- `mujoco/`: policy, trainer, conditional moments and experiment configuration.
- `paper/`: report, LaTeX source, result tables and supporting material.
- [Implementation guide](paper/notes/IMPLEMENTATION.md) and
  [reproducibility notes](paper/notes/REPRODUCIBILITY.md).
- [Vietnamese summary](paper/TOM_TAT_VI.md).

To verify the packaged files, run from the repository root:

```bash
python3 paper/verify.py
```

## Acknowledgements

Based on SPO by Zhengpeng Xie, Qiang Zhang, Fan Yang, Marco Hutter and Renjing Xu.
The upstream implementation also acknowledges CleanRL. Attribution, the original
SPO citation and license information are in [NOTICE.md](NOTICE.md).
