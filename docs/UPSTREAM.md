# Relationship to original SPO

The reference tree is the local snapshot of
https://github.com/MyRepositories-hub/Simple-Policy-Optimization at commit
`9fdeda315b00cee82d1dc4e10c01db200c97e909`.

```text
Original SPO                  Prepared CQ-SPO snapshot
README.md                     README.md
mujoco/agent.py               mujoco/agent.py
mujoco/main.py                mujoco/canonical_main.py
mujoco/trainer.py             mujoco/canonical_trainer.py
mujoco/requirements.txt       mujoco/requirements.txt (documented study additions)
atari/                        Outside the scope of this study
root illustrative PNGs        Paper-specific figures under paper/figures/
```

The `mujoco/` organization follows upstream. Additional actor-estimator and
runtime modules remain beside the baseline modules to preserve their existing
imports. The additional `trainer.py` is a compatibility import, not a replacement
name for the canonical implementation.

`configs/`, `results/`, `paper/`, `docs/`, `provenance/` and `scripts/` separate
scientific material from generated runtime output. No raw rollout, model
checkpoint, dependency tree, account configuration, execution log or queue state
is included. Original workspace artifacts remain at their existing locations.

The upstream tree has no LICENSE file. See [NOTICE.md](../NOTICE.md).

