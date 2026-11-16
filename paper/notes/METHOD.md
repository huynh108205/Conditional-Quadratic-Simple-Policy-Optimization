# Method and naming

CQ-SPO conditions the **entire quadratic SPO surrogate** on the executed
(clipped) action. With importance ratio r, advantage A and fixed epsilon:

```text
j(r, A) = A*r - |A|*(r - 1)^2 / (2*epsilon)
m1 = E[r | I]
m2 = E[r^2 | I]
j_CQ = A*m1 - |A|*(m2 - 2*m1 + 1) / (2*epsilon)
```

The second moment must be retained. Replacing every r with m1 discards the
conditional variance penalty and changes the objective. The information I
retains the actual continuous action values in the interior of the action box,
not just the clipping-region label. See the paper for measurability, finite
moment, differentiation and minibatch-normalization assumptions.

At a fixed policy under those assumptions, conditioning preserves the expected
surrogate and reduces raw-gradient covariance. This does not establish better
return after Adam, joint gradient clipping or repeated epochs.

| Public name / role | Archived arm | Backbone | Conditional actor |
| --- | --- | --- | --- |
| SPO reference | `F` | Original SPO | No |
| BC control | `BC` | Time-limit bootstrap + critic half-MSE | No |
| CQ-SPO-BC, selected variant | `N2_BC` | Same BC backbone | Yes |
| CQ-SPO on F, factorial comparison | `F_N2` | Original SPO | Yes |

BC does **not** mean behavior cloning. The `N2_BC` minus `BC` contrast changes
the actor estimator on a shared backbone; the contrast with `F` includes both
backbone and estimator differences. The generic clipping-conditioning principle
has prior work in CAPG and MPG; the paper's narrower contribution concerns the
quadratic SPO estimator, its moments, theoretical scope and controlled evidence.

The archive uses fixed epsilon 0.20. No renamed source file or edited result is
needed to apply the public CQ-SPO naming.

