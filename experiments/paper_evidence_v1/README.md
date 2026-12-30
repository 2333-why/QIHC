# Verify the optimization study tables

Run from the repository root with Python 3.11. The verifier reads the separate anonymous data supplement in place and uses only the standard library.

```bash
python -m unittest experiments.paper_evidence_v1.test_verify
python -m experiments.paper_evidence_v1.verify /path/to/pbit_evidence.zip
```

An extracted table directory is also accepted. Check the published ZIP digest separately before use. The internal manifest detects changes to individual CSV files. No model files, network, GPU or server results are read.

The command pairs questions and seeds for the four main ablations, checks training summaries, reproduces selection bounds and late wins, and compares charged and uncharged analyses. It also verifies the direct-solver and token totals. When the feasibility columns are present, it reconstructs all 26 cost and outcome rows. It checks each call's position and charge, pairs terminal answers with the corresponding programs and distinguishes successful parsing, feasibility under the original constraints and optimality. In the notes conditions, the input for the second turn includes the preceding exchange. In the paired semantic experiment it recovers the chosen label from the two supplied logits, reconstructs each decision's cardinality, and compares reported feasibility and objective to the reference optimum.

These are arithmetic and alignment checks on the supplied tables. To inspect candidate-level coverage, use the original archived trajectories with `experiments.semantic_check_v1.audit` for E005-1.125 and E005-1.127. The experiment-specific scoring commands reproduce resampling and multiplicity corrections. Consult the [record](../../docs/experiments/E005_posttraining/E005-1.127_record.md) for the frozen versions and commands.

With NumPy from the shared environment, recompute paired intervals and adjusted tests without rerunning a solver. There are seven families of four effects in the initial tables. The two fixed-trajectory studies add four tests each. The optional label-order tables add two families of six. Each family uses the original pairing and treatment of failed parses.

```bash
python -m unittest experiments.paper_evidence_v1.test_intervals experiments.paper_evidence_v1.test_order
python -m experiments.paper_evidence_v1.intervals /path/to/pbit_evidence.zip
```

The primary ablations and the selectors use questions in their stored order. The four-request and two-request studies use sorted graph identifiers, while a separate sensitivity check groups by wording pair. Named questions and paid transitions use sorted identifiers. Each effect uses 5,000 paired bootstrap draws and 5,000 two-sided sign flips with seed 17. A cluster retains all of its questions and seeds. For four answer baselines and three fixed-text controls, the tool also bootstraps the ratio of totals using the same pairs. These seven cost intervals have no sign-flip tests.

When the four attainable-score tables are present, the verifier also checks membership in the supplied optimum sets, the order of each returned score relative to the best score over all optima, and the counts in each comparison. The [E005-1.131 record](../../docs/experiments/E005_posttraining/E005-1.131_record.md) describes the independent server analysis, which has access to the complete candidate archives.

The verifier recognizes the additional studies by the file names in the supplement.

- With `cut_example.csv` it enumerates all 32,768 assignments to the graph in Figure 1, checks the three vectors and verifies the optimal sets against the exact-solver tables.
- For [E005-1.132](../../docs/experiments/E005_posttraining/E005-1.132_record.md), it cross-checks the three original seeds against the charged trajectories. The planned comparisons use 16 additional search seeds per graph. Each graph contributes one paired observation.
- For [E005-1.133](../../docs/experiments/E005_posttraining/E005-1.133_record.md), it checks the nesting of the observed, reorderable and conditionally attainable sets of solutions. For every win over the strongest reordering, it reconstructs the cut values of the example block from the supplied fixed neighbors. The server audit additionally checks all 592 boundaries and every optimum for each parsed run. The raw chain stays fixed.
- For [E005-1.130](../../docs/experiments/E005_posttraining/E005-1.130_record.md), it recomputes both single-order decisions, the difference of logit margins and all route costs. Each of the two six-test families keeps the four requests per graph together and includes all failed parses.

### Recreate the question and decision evidence on the archive host

The optional archive export needs the original sealed predictions for E005-1.71, 102, 106, 116 and 117 and the shared environment. It runs on CPU and reads the local tokenizer. It neither loads weights nor generates answers. The exported data contain the synthetic New questions, the user messages, normalized programs and final decisions. The text of working notes stays in the source archive.

```bash
export QIHC_BASE="${QIHC_BASE:-/inspire/hdd/global_user/czxs25210022/why}"
export QIHC_ENV="${QIHC_ENV:-$QIHC_BASE/envs/qihc-cu128}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$QIHC_ENV/bin/python" -m experiments.paper_evidence_v1.export
```

The same command verifies an existing export. The [E005-1.116 record](../../docs/experiments/E005_posttraining/E005-1.116_record.md) gives the source versions and locations. The public arithmetic and interval checks above do not need archive access.

### From the question to a verified hit

When `new_requests.csv`, `new_programs.csv` and `new_returns.csv` are included, the standard-library verifier can start at the synthetic questions. It optimizes over every original assignment using variable elimination for graph tasks and remaining-capacity dynamic programming for knapsack. It keeps ties in both procedures. It compares all 10,987 masks to the submitted optimum sets without using their targets during optimization.

The checker also recomputes the actual program correction for each of the 1,728 drafts from its text and fields. For unit rows it computes row distances with binary sets and verifies primal and dual assignment costs. The checks cover 39,744 program outcomes, 2,592 final direct answers, the 449 pairs with two feasible decisions and 10,368 return scores across the continued and SFT rank tables. Rejected drafts count as failures. These are the same runs as the original reports.

```bash
python -m unittest experiments.paper_evidence_v1.test_questions
```

The paired interval command checks the additional twelve tests from [E005-1.111](../../docs/experiments/E005_posttraining/E005-1.111_record.md) when `joint_effects.csv` is available. The effect is the advantage of guided over local search after correction minus that advantage on the draft. Every row of `joint_questions.csv` retains paired questions across training stages.

## Check reachability directly from the coefficients

[The fixed-chain diagnostic](../../docs/experiments/E005_posttraining/E005-1.133_analysis.md)
and [the fresh cut panel](../../docs/experiments/E005_posttraining/E005-1.134_record.md)
use both sides of a sampled move. The code below needs NumPy and the released
data. It imports neither the production runtime nor neural model packages.

```bash
python -m experiments.paper_evidence_v1.cut_replay /path/to/pbit_evidence.zip
```

For New, the command reconstructs the chains of the continued checkpoint, the two
records, the final rescoring of paid points, the true optimum sets and the oracle
over all within-block schedules. It optimizes each visited boundary in the original
graph, even if a draft omission made two adjacent vertices eligible to move together.
It checks the cut loss against the interaction error on every active run and
reproduces the two sharp one-edge cases. When the prospective panel is present,
the command also checks both writers against all three fingerprints of each
trajectory and verifies the hit and order indicators. The statistics command
repeats the three paired comparisons as a single family.

The standalone export runs on the CPU side only after both writers' tracks are
sealed. Pass the verified SHA-256 of the complete scoring report. It re-tokenizes
the questions with the shared tokenizer, keeps model coefficients and token counts
and releases no checkpoint weights or free-form generations.

```bash
"$QIHC_ENV/bin/python" -m experiments.paper_evidence_v1.cut_export "$report_sha256"
"$QIHC_ENV/bin/python" -m unittest experiments.paper_evidence_v1.test_cuts
```
