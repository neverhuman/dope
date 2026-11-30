# v4c official-test actuarial KPI harness

Implements the scoring panel of `prereg/PREREG_v4c_actuarial_official_kpi.md` (frozen at 06ec4d44). The prereg text is not changed.

| Step | Script | Needs model weights |
|---|---|---|
| Build the panel views, arenas and schedules, with the leakage gate | `build_harness.py` | no |
| Real-row auditor references and the signed v3.0.0 control (auto-v8 control, v8-analytic diagnostic) | `run_v3_control.sh` | no |
| Score a 3-seed candidate vs v3 (decision_rule_v1.2 stats, `--actuarial`) and optionally vs a comparator | `score_candidate.sh` | yes |
| Armed: v4b2-k10000 comparator once its final EMA weights are hashed | `watch_v4b2.sh` | yes |
| Armed: v4c-k10000 (the one confirmatory look) once all three replicas stop at 10k | `watch_v4c.sh` | yes |

## Panel
- **Decision:** the v1.2 decision panel, 19 families / 42 views (28 CASdatasets views with `in_v1_2_decision_panel`, plus 14 v1.1 decision views). **Descriptive:** the 3 v1.1 descriptive views, reported and not gated.
- `fam_ausprivauto` / `fam_usprivauto` (CONFIRM-protected) are refused at build time.
- **Registries:** `cas_official_splits.json` / `v11_official_splits.json` are checked against the prereg hashes, and the disjoint receipts against theirs. Each official-test CSV is checked against its registry hash and row count. Each official-train CSV is checked against the post-disjoint row count in `family_disjoint_receipt.json`.

## Rows
- **Encoding:** train.csv and test.csv of a view are encoded **jointly**, with the v1.1/v1.2 panel encoder rules (`encode_corpus`: per-file 8,192-row cap with the file-seeded draw, numeric/code columns, `decode_task`, rule A-1 duplicate groups). A category code or class index therefore means the same thing in both blocks. Rows with a non-finite target are dropped. Each table is laid out as official-train rows followed by official-test rows.
- **Roles A/B/C:** `dope_kpi plan` (tier full, data seeds 33–36, default sample seeds) runs on a TRAIN-ONLY arena that has the same dataset hashes. A (generator FIT), B (real twin) and C therefore come from official-train only, under the standard role rule.
- **Role T:** official-test rows replace T. T is the test-block duplicate groups that never occur in the train block, capped at 2,000 groups (the standard T cap). The cap is drawn with the seed `sha256("dope.v4c-official-T/v1", panel sha, dataset hash, data seed)`. A cell is supported when A and T have at least 16 rows each. It is headline when A, B and T each have at least 200 groups.
- **Leakage gate**, asserted per cell (the build fails otherwise):
  - A/B/C rows are official-train rows and T rows are official-test rows.
  - No T duplicate group occurs in A, B or C.
  - No exact (X, y) T row occurs in A, B or C.
- `HARNESS_RECEIPT.json` pins every input and output hash.

## Statistics
`score_candidate.sh` uses the same `dope_kpi` commands as the earlier v4 actuarial looks:
- `compare` of the candidate's 3-seed group vs `dope-v3.0.0-auto-v8`;
- the sign-flip `null` (2,000 replicates, seed 20261124);
- `check_decision_rule.py --actuarial`.

The v4c-vs-v4b2 diagnostic is `compare` of the v4c seed group against each v4b2 seed in turn. `compare` takes one baseline arm.
