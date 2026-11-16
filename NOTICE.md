# Attribution and license status

This implementation contains code derived from **Simple Policy Optimization**
by Zhengpeng Xie, Qiang Zhang, Fan Yang, Marco Hutter and Renjing Xu.

- Upstream repository: https://github.com/MyRepositories-hub/Simple-Policy-Optimization
- Inspected commit: `9fdeda315b00cee82d1dc4e10c01db200c97e909`
- Paper: https://proceedings.mlr.press/v267/xie25m.html
- The upstream README also acknowledges CleanRL.

The CQ-SPO extensions implement conditional first and second ratio moments for
the quadratic SPO surrogate, time-limit bootstrapping and a critic half-MSE loss.
The standalone release integrates the archived three-layer CQ-SPO-BC method
into `main.py`, `agent.py`, `trainer.py` and `moments.py`, removing historical
experiment orchestration and diagnostic adapters. The upstream actor/critic
initialization order, preprocessing and default optimizer settings are retained.

No LICENSE file is present in the inspected upstream Git tree. No MIT, Apache
or other license is inferred from repository visibility. This folder does not
grant new rights over upstream-derived code. The redistribution license remains
unresolved.

Original SPO citation:

```bibtex
@inproceedings{xie2025simple,
  title={Simple Policy Optimization},
  author={Zhengpeng Xie and Qiang Zhang and Fan Yang and Marco Hutter and Renjing Xu},
  booktitle={Forty-second International Conference on Machine Learning},
  year={2025},
  url={https://openreview.net/forum?id=SG8Yx1FyeU}
}
```

The paper is preserved with its existing title and generic author designation;
this preparation does not invent authorship, affiliation or publication status.

