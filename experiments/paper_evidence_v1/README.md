# Verify the optimization study tables

Run from the repository root with Python 3.11. The verifier reads the separate anonymous data supplement in place and uses only the standard library.

```bash
python -m unittest experiments.paper_evidence_v1.test_verify
python -m experiments.paper_evidence_v1.verify /path/to/pbit_evidence.zip
```

An extracted table directory is also accepted. Check the published ZIP digest separately before use. The internal manifest detects changes to individual CSV files. No model files, network, GPU or server results are read.

The command pairs questions and seeds for the four main ablations, checks training summaries, reproduces selection bounds and late wins, and compares charged and uncharged analyses. It also verifies the direct-solver and token totals. In the paired semantic experiment it recovers the chosen label from the two supplied logits, reconstructs each decision's cardinality, and compares reported feasibility and objective to the reference optimum.

These are arithmetic and alignment checks on the supplied tables. To inspect candidate-level coverage, use the original archived trajectories with `experiments.semantic_check_v1.audit` for E005-1.125 and E005-1.127. The experiment-specific scoring commands reproduce resampling and multiplicity corrections. Consult the [record](../../docs/experiments/E005_posttraining/E005-1.127_record.md) for the frozen versions and commands.

With NumPy from the shared environment, recompute paired intervals and adjusted tests without rerunning a solver. This covers seven families of four effects apiece. Each family uses the original pairing and treatment of failed parses.

```bash
python -m unittest experiments.paper_evidence_v1.test_intervals
python -m experiments.paper_evidence_v1.intervals /path/to/pbit_evidence.zip
```

The primary ablations and the selectors use questions in their stored order. The four-request and two-request studies use sorted graph identifiers, while a separate sensitivity check groups by wording pair. Named questions and paid transitions use sorted identifiers. Each effect uses 5,000 paired bootstrap draws and 5,000 two-sided sign flips with seed 17. A cluster retains all of its questions and seeds. For four answer baselines and three fixed-text controls, the tool also bootstraps the ratio of totals using the same pairs. These seven cost intervals have no sign-flip tests.

When the four attainable-score tables are present, the verifier also checks membership in the supplied optimum sets, the order of each returned score relative to the best score over all optima, and the counts in each comparison. The [E005-1.131 record](../../docs/experiments/E005_posttraining/E005-1.131_record.md) describes the independent server analysis, which has access to the complete candidate archives.
