# Archived MuJoCo implementation

The Python files here are byte-identical copies of the source snapshot bundled
with the completed three-layer paper. Scientific names and legacy comments are
preserved. No algorithm refactor or new launcher is introduced in this package.

| File | Role |
| --- | --- |
| `agent.py` | Upstream actor and critic network definitions |
| `canonical_main.py` | Archived upstream main program |
| `canonical_trainer.py` | Archived upstream SPO trainer |
| `trainer.py` | Compatibility import of the canonical trainer |
| `legacy_runtime.py` | Instrumented runtime and three-layer argument handling |
| `runtime.py` | Explicit critic-loss selection on the inherited runtime |
| `n2_runtime.py` | Conditional-estimator dispatch context and validation helper |
| `n2_trainer.py` | Conditional quadratic actor loss |
| `n2_moments.py` | Conditional Gaussian first and second moments |
| `time_limit_bootstrap.py` | Time-limit handling for the BC backbone |
| `target_oracle.py` | Target consistency checks |
| `parity_view.py` | Compatibility/parity helpers |
| `metrics.py` | Archived endpoint and diagnostic utilities |

`canonical_main.py` keeps its original filename because internal imports rely on
it. Its defaults are **not the paper configuration**: in particular, the
inherited default is seven layers, while the paper runtime selects three.

`n2_runtime.run_case` is a short **validation-prefix helper**. Full reporting
historically combines `n2_runtime.selected_estimator` with
`runtime.run_case(..., phase='reporting', ...)`. `BC` in this API denotes the
backbone; the actor estimator is selected separately. Calling an upstream
entrypoint alone does not select CQ-SPO-BC.

All implementation files listed above are in `mujoco/` at the repository root.
The platform-specific historical worker and account/queue orchestration are not
included. The descriptive [paper configuration](../../mujoco/paper_3layer.json)
and [method aliases](../../mujoco/methods.json) document the completed cohort;
they are not a new launch/admission protocol.

