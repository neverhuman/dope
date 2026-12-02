# DOPE v4.0.0 scoreboard (DEV only)

Engine release `dope-engine-v4.0.0` against the signed `dope-engine-v3.0.0` engine, both run as
`dope fit --format auto-v8 --budget 2048`. v4.0.0 adds R1 (raw-unit fold scoring + FIT-only realism guard),
R1b (no realism veto when Format 1 has no inner-fold rows), R2 (data-free prior for omitted multiclass levels),
R3 (`TAG_FAMILY` mean-preserving regression target family), evidence layout v2, and ships the learned
`SingleEncV8` v4c weights (`models/single-enc-v8/`, sha256 `d28ee2361f2ce3d07800ee5cac38d540aeec2c2a804693cb64871b190058b79e`).
Router: the margin rule (default); the opt-in `--v8-router analytic-if-real[-binary]` rules were refuted on DEV and are not the default.

![TS per panel, v3 vs v4](ts_v3_vs_v4.png)

| Panel | v3 TS | v4 TS | shipped seed TS | ΔTRG [95% CI] | Holm p (m) | null FP rate | dope_kpi | failed checks | Δ reg / bin / mc |
|---|---:|---:|---:|---|---|---|---|---|---|
| DEV v250, seeds 29-32 | 70.40 | 72.37 | 72.46 | +0.0197 [+0.0000, +0.0529] | 0.002 (1) | 0.062 | PROMOTE | none | +0.0042 / +0.0033 / +0.0515 |
| DEV v250, seeds 45-48 | 84.04 | 84.58 | 84.63 | +0.0054 [+0.0000, +0.0118] | 0.028 (1) | 0.000 | HOLD | ci_low, min_delta | +0.0096 / +0.0000 / +0.0065 |
| DEV v250, seeds 49-52 (prereg v3) | 80.56 | 81.66 | 81.68 | +0.0110 [+0.0020, +0.0212] | 0.011 (3) | 0.066 | PROMOTE | none | +0.0127 / +0.0126 / +0.0078 |
| Actuarial DEV (official-train rows), seeds 41-44 | 64.59 | 67.98 | 68.08 | +0.0339 [-0.0088, +0.0852] | 0.063 (1) | 0.000 | HOLD | ci_low, holm_p, task_ci_low | +0.0861 / +0.0288 / -0.0132 |
| Actuarial DEV (official-train rows), seeds 53-56 (prereg v3) | 61.22 | 64.33 | 64.77 | +0.0311 [-0.0116, +0.1080] | 0.643 (3) | 0.117 | HOLD | ci_low, holm_p, task_ci_low, mlp_delta | -0.0011 / +0.1097 / -0.0153 |
| Official actuarial split, 19 families (diagnostic; pre-R1b engine) | 70.46 | 73.25 | 73.24 | +0.0278 [+0.0036, +0.0552] | 0.021 (1) | 0.000 | HOLD | mlp_delta | +0.0229 / -0.0061 / +0.0667 |

- **v4 TS** pools the three v4c weight seeds (the `fg-v4c` seed group); **shipped seed TS** is the seed whose file ships.
- **ΔTRG** is v4 − v3 with a 95 % family-bootstrap interval; Holm is over the `m` candidates scored on that panel;
  **null FP rate** is the sign-flip false-promote rate (2,000 replicates). TS = 100·(1 + TRG@4x).
- `dope_kpi` is the scoreboard's own PROMOTE rule (CI low > 0, Holm < 0.05, ΔTRG ≥ 0.01, guards).
- Panels: `dev_*` are fresh row splits of the v250 development tables; `act_train_*` are random splits of the
  **official-train** rows of the actuarial tables (never the official test); `official_decision_v1_2` is the official
  actuarial split, which was already exposed, so it is a diagnostic only and was scored with the pre-R1b engine
  (`afix3-v4c`). `ausprivauto`/`usprivauto` are excluded everywhere.
- `dev_s49_52` and `act_train_s53_56` are the pre-registered wave-3 looks (`docs/evidence/auto-v8-fixed-dev-v1/PREREG_v3.md`).
  `dev_s29_32`, `dev_s45_48` and `act_train_s41_44` were used in earlier waves; their v4.0.0 rows are descriptive
  re-looks scored for this release, not new pre-registered tests.

## Outcome: HOLD under the frozen v4 bar

The pre-registered v4 bar was ΔTRG ≥ +0.020 with CI low ≥ +0.005, a null false-promote rate ≤ 0.05 and all guards.
**No panel meets it.** What v4.0.0 does show:

- **It is at or above v3 on all six panels** (+0.5 to +3.4 TS).
- **Two DEV panels pass `dope_kpi` PROMOTE.**
  - `dev_s49_52`, pre-registered: ΔTRG +0.0110 [+0.0020, +0.0212], Holm 0.011, all guards pass, 3/3 seed signs.
    It misses the frozen bar on effect size and on its null rate (0.066).
  - `dev_s29_32`, a re-look: ΔTRG +0.0197, but its interval touches 0 and its null rate is 0.062.
- **The actuarial gains are large but uncertain.** They are +0.031 to +0.034 on random splits, with intervals that include 0,
  and +0.028 [+0.004, +0.055] on the exposed official split.

## Where v4 lost

- **Multiclass on both actuarial DEV panels:** −0.013 and −0.015.
- **Regression on `act_train_s53_56`:** −0.001.
- **Binary on the official split:** −0.006.
- **Held-out MLP guard:** −0.046 on `act_train_s53_56` and −0.055 on the official split. No weight set avoids it on
  `act_train_s53_56`: v3 weights give −0.007 and v4b2 weights give −0.014.
- **Null calibration:** the null false-promote rate is above 0.05 on the two PROMOTE panels.

## Receipts

- **Comparison receipts:** `evidence/<panel>/compare*.json` are the `dope_kpi compare` outputs. Each carries the contract,
  schedule and real-reference hashes and the per-task deltas.
- **Machine-readable rows:** `results.json` holds every number in the table above, with the sha256 of each receipt.
- **Generator:** a receipt reader (kept with the private run tree) writes `results.json`, `table.md`, `ts_v3_vs_v4.png` and the paper table
  `docs/whitepaper-v3/v4/v4-results-table.tex` from the receipts. No number above is hand-typed.
- **Packet reproduction:** the release-profile `dope 4.0.0` built from this tree produced packets byte-identical to the engine
  that scored these panels (`01528b4c` lineage). The check used `auto-v8` with the shipped weights on regression,
  binary, multiclass and count fixtures, with 2 seeds each (8/8 identical).

DEV only. No CONFIRM, HOLDOUT, SEALED or FMGAP panel was opened. Empirical privacy and realism guards are DEV estimates;
no formal privacy or certification claim is made.
