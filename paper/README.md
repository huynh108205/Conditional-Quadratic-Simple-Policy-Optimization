# CQ-SPO manuscript — 29 November 2026

[Paper, 23 pages](paper.pdf) · [Online Resource 1, 15 pages](OnlineResource1.pdf)

[Main LaTeX package](CQ_SPO_IJMLC_LaTeX.zip) · [Supplement LaTeX package](OnlineResource1_LaTeX.zip)

The manuscript includes Related Work, the conditional quadratic estimator,
variance-domain analysis, component ablations, same-target noise measurements
and post-Adam diagnostics. Adverse results and attribution limits are retained.
This is a working manuscript; author metadata/declarations remain pending.

## Compile or update Prism

The archives are flat and self-contained. For the main paper, place these seven
files together: `main.tex`, `references.bib`, `main.bbl`, `Fig1.pdf`, `Fig2.pdf`,
`sn-jnl.cls`, `sn-basic.bst`. Select `main.tex` and pdfLaTeX. A local build uses:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The separate supplement package uses `OnlineResource1.tex` and pdfLaTeX;
repeat compilation until references stabilize. It also includes supporting
aggregate CSVs. Caption text and CSVs are not compilation dependencies.

## Interpretation and correction note

Main Table 3 measures a defined pre-clipping/pre-Adam variance budget, not
return gain or runtime savings. OR1 Tables 14–15 distinguish post-Adam score
components from the separate registered short-block return check, whose
improvement criterion fails.

**OR1 Table 9, page 7:** the caption currently says “Batch-512”; its numerical
rows describe gradients averaged over batch size **5**. **512** is the number
of repeated empirical batches. This correction note does not change other
batch-512 measurements in the oracle or native minibatch studies.

## Source packages

Both PDFs and all manuscript, bibliography, figure, class/style and published
aggregate-data content retain their release bytes. The ZIPs are packaged for
publication: local audit manifests and source-tracking JSON are omitted, and
build instructions are reduced to compilation steps. The main ZIP also omits
aggregate CSVs already supplied by the supplement package. Checksums cover
these public artifacts and the two figure exports. Prior versions remain in
Git history; unpublished research logs and internal reports are not included.
