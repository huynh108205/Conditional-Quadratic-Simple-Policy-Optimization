# Provenance

- `copied-files.json` records the upstream commit, workspace-relative origin
  labels and SHA-256 digests of the 38 copied source/data/paper files.
- `bundle-sha256.json` covers every prepared file except itself. This also covers
  the new documentation, configuration views and static verifier.

Origin labels describe where copies came from; they are not required runtime
paths or promises that external workspace directories are included here.
No account-specific absolute path is needed to verify the bundle.

The copied source and result bytes remain unchanged. In particular, the legacy
`N2` labels and original source line endings are preserved. `.gitattributes`
disables automatic text normalization so a future Git operation can retain
those bytes. These checksums establish artifact identity, not scientific
correctness or a new benchmark run.

