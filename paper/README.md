# CQ-SPO manuscript — updated 9 December 2026

[Current paper, 20 pages](paper.pdf) · [Main LaTeX package](CQ_SPO_IJMLC_LaTeX.zip)

The current manuscript is self-contained. It includes the full two-moment
conditional estimator, objective-preservation and fixed-state gradient
analysis, six-task return comparisons, five-arm component ablations for
three-layer and seven-layer networks, and matched-target penalty-noise
measurements. Fig.1 uses the approved lavender/teal palette.

## Compile the current manuscript

Extract `CQ_SPO_IJMLC_LaTeX.zip` into a folder and compile `main.tex` with
pdfLaTeX. Retain the relative paths: figures are in `figures/`, and the
bibliography style is `bst/sn-basic.bst`. The archive includes `references.bib`,
`main.bbl`, `sn-jnl.cls`, the `bst/` directory and four figure PDFs. Additional
template styles and the user manual are retained in the package.

From the extracted folder:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

`main.pdf` in the archive is already compiled and matches `paper.pdf`.
Keep the source hierarchy when importing or updating an online LaTeX project.

## Read the comparisons

The five-arm ablation contains 330 endpoints: 180 with three-layer networks
(six seeds per task and method) and 150 with seven-layer networks (five seeds).
Return comparisons and matched-target gradient-noise measurements answer
different questions. The FULL/MC1 control in Table 4 holds the expected
objective fixed and measures the penalty-sampling gradient variance removed
before norm clipping and optimizer transformations. It covers 24 fixed
candidates from three seeds per task on two tasks, near two million
environment steps. The measured reduction is 18.78–78.27%; it is not a
training-wide average or a return-improvement guarantee.

## Archived Online Resource 1

[Online Resource 1, 15 pages](OnlineResource1.pdf) and its
[LaTeX package](OnlineResource1_LaTeX.zip) belong to the **29 November 2026**
manuscript revision. They are retained unchanged to preserve existing paths
and are not a supplement to the current self-contained paper. Consult the
current manuscript for current protocols, tables and conclusions.

Historical correction for that archive: OR1 Table 9's “Batch-512” caption
describes numerical rows based on gradients averaged over batch size **5**;
**512** is the number of repeated empirical batches. This note does not alter
other batch-512 oracle or native-minibatch measurements.

## Files and checksums

`SHA256SUMS.txt` covers the public paper artifacts and figure exports.
The two overview PNGs correspond to the current paper's Fig.2 (complete-method
comparison) and Fig.3 (common-backbone estimator comparison). Build logs,
internal audit reports, queue state and private experiment data are not part
of the release.
