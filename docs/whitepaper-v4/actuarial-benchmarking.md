# DOPE v4: Actuarial data, benchmarking and testing

*Draft section for the DOPE v4 paper. Every v4 number below is a placeholder until it is filled from scored `dope_kpi` output. No number may be typed in by hand.*

## Why actuarial data matters

Insurance pricing is a core segment for DOPE. Pricing tables look different from typical benchmark tables:

- **Frequency targets** are claim counts. They are zero-inflated, live on an integer lattice, and are usually modelled with Poisson or negative-binomial GLMs.
- **Severity targets** are claim amounts. They are positive and heavy-tailed (gamma, log-normal or Pareto-like), and a few large losses carry much of the total.
- **Exposure** (policy-years at risk) scales the expected count. It has to be kept as a separate column, not mixed into the features.
- **Rating factors** are mostly categorical and ordinal: territory, vehicle class, driver age bands, bonus-malus. Many levels are sparse.

A model that only matches means and correlations can look fine on generic panels and still fail here. Two common failures are losing the excess of zero claims in a frequency column and losing the tail of a severity column. Both change a priced premium directly. We therefore report actuarial data as its own section and gate v4 on it, not only on the fleet average.

## Data added for v4

The source is the Actuarial Tabular Benchmark (colinpriest/actuarial-tabular-benchmark-data, commit e463a68b), ingested into the JopeDime dataset bucket on 2026-11-28:

- S3 collection `actuarial-benchmark-all-v1`: 40 members, members_sha256 f681effc…
- Per-task collections: `actuarial-benchmark-{binary,multiclass,regression}-v1`.
- Splits: `benchmarks/ActuarialBenchmark/e463a68b…/splits/`.

The 40 views are 27 regression, 7 binary and 6 multiclass. They come from 28 dataset keys and 20 independent families:

- **Motor:** French MTPL, Australian private auto, US private auto, Norwegian auto, Singapore auto, Swedish motor, Belgian MTPL 1997 and 2016, French motor severity.
- **Liability and bodily injury:** Australian BI, NSW injury, CTP.
- **Property and fire:** Danish fire, French commercial fire.
- **Workers' compensation:** Washington.
- **Claims development and reserving:** French claim development, French claim sets, French BI loss.
- **Commercial risk:** Asia-Pacific.

One dataset (soa_lapse) was left out because its licence is not cleared. Every member carries an SPDX licence (GPL-2.0-or-later or CC-BY-4.0).

Leakage-safe de-duplicated re-splits (`actuarial_dedup_v2`) were built as a new artifact. The original S3 views are unchanged.

## Held-out evaluation protocol (pre-registered)

**Family split.** The split is frozen before any v4 score, in `prereg/actuarial_families_v1.1.json` (sha 877fb969):

- **Training (10 families).** Every view of these families is in the v4 training corpus. v4b upweights them in the sampler (see below).
- **Held-out decision panel (5 families, 14 views).** bemtpl16, bemtpl97, danish_fire, fr_claimdev9207 and norauto. None of these tables, and none of their evolved-target derivatives, are in training. The exclusion receipt shows zero leaks.
- **Descriptive only (3 families).** aus_nsw_injury, ctp and fremotor2sev. They are held out of training and reported, but they do not gate.
- **CONFIRM-protected (2 families).** ausprivauto and usprivauto duplicate tables in the DOPE CONFIRM panel. They are never trained on and never scored in v4.

**Scoring.**
- Native `dope_kpi` (contract dope-kpi/v2) on the decision panel with 4 data seeds per table. Each seed draws a fresh random train/test split, so 14 tables give 4 distinct test splits each.
- Each DOPE arm is trained with 3 model seeds.
- The primary statistic is TRG at a fixed 2,048-byte budget, with Holm correction and a sign-flip null.
- Descriptive retention is reported per view: robust retention is the minimum of linear and GBDT retention, over 40 views × 3 seeds.

**Decision rule** (decision_rule_v1.2):
- v4 is promoted on the fresh 22-family DEV panel.
- The actuarial panel is a non-regression gate: no held-out actuarial family may lose against v3.
- For v4 we also aim for a clear actuarial lift, meaning a positive mean ΔTRG whose confidence interval excludes zero.
- Five families cannot certify a promotion on their own: the sign-flip null false-promote rate is 12.5%. So the actuarial result is reported as lift plus non-inferiority, not as a stand-alone promotion test.

## Baseline: DOPE v3.0.0

These are descriptive robust retention numbers, auto-v8 at 2,048 B, 3 seeds:

| Task | Views scored | v3.0.0 mean robust retention | v3.0.0 median |
|---|---|---|---|
| Binary | 7 | 0.871 | 0.900 |
| Multiclass | 6 | 0.820 | 0.901 |
| Regression | 25 (2 not informative) | 0.727 | 0.892 |
| All | 38 | 0.768 | 0.896 |

v3's weakest views are frequency and heavy-tailed targets: french_tpl_freq, norauto_freq, sgauto (regression), wa_workers_comp, and freclaimset under the linear witness. These are the targets v4 is built to improve.

## v4 results (v4 candidate v4b2 (k10000); AUTO-FILLED from real eval output)

*Auto-filled by `fill_paper_v4.py v4b2-k10000` at 2026-12-01 01:22 UTC from the scored files listed below. No number in this table was typed by hand; "pending" means that output does not exist yet. Candidate: **v4 candidate v4b2 (k10000)**, 3 model seeds; control: signed DOPE v3.0.0 auto-v8.*

| Panel | Metric | v3.0.0 | v4 candidate v4b2 (k10000) | Δ [95% CI] | Panel rule |
|---|---|---|---|---|---|
| Actuarial decision v1.1 (14 views × 4 data seeds) | TRG | -0.7532 | -0.7532 | +0.0000 [+0.0000, +0.0000], Holm p 1, dope_kpi HOLD | PASS |
| Actuarial, descriptive (40 views × 3 seeds) | robust retention, all | 0.768 | 0.767 | -0.001 (wins 2 / losses 2 of 38 views) | descriptive |
| Actuarial, descriptive | binary / multiclass / regression | 0.871 / 0.820 / 0.727 | 0.871 / 0.811 / 0.727 | +0.000 (wins 0 / losses 0 of 7 views); -0.009 (wins 2 / losses 2 of 6 views); +0.000 (wins 0 / losses 0 of 25 views) | descriptive |
| DEV, 22 families (fresh seeds 17–20) | TRG | -0.1329 | -0.1262 | +0.0067 [-0.0021, +0.0158], Holm p 0.0894, dope_kpi HOLD | FAIL (c1_point_ge_0.020, c2_lb_ge_0.005, c3_holm_p_lt_0.05, c5a_frac_fam_pos_ge_0.30, c5b_max_fam_share_le_0.30) |
| DEV, contamination check | Δ TRG point estimate | n/a | n/a | +0.0067 → +0.0103 without the 4 contaminated families (seeds +0.0104, +0.0102, +0.0103) | read alongside the DEV row |
| Held-out actuarial families | families with loss vs v3 | n/a | 0 / 5 | n/a | non-inferiority |

Evidence:
- DEV 22-family s17–20: `/home/ubuntu/dope_v4/eval/dev_s17_20/compare_v4b2-k10000_vs_v3.json` sha256 696b77640cc8…
- DEV 22-family s17–20 decision: `/home/ubuntu/dope_v4/eval/dev_s17_20/decision_v4b2-k10000.json` sha256 77e9be6eb7e5…
- DEV contamination-adjusted: `/home/ubuntu/dope_v4/eval/dev_s17_20/contam_adjust_v4b2-k10000.json` sha256 38eb332df755…
- Actuarial v1.1 s1–4: `/home/ubuntu/dope_v4/eval/actuarial_decision_v1_1_s1_4/compare_v4b2-k10000_vs_v3.json` sha256 4cfb29667150…
- Actuarial v1.1 s1–4 decision: `/home/ubuntu/dope_v4/eval/actuarial_decision_v1_1_s1_4/decision_v4b2-k10000.json` sha256 2fbd27bab428…
- Descriptive: `xbabe0:~/dope_v4/out/v4b2-k10000_summary.json` sha256 e89d567b3d6b… vs `v3_summary.json` sha256 4ec1b6b473dd…

Notes: a full-arena near-copy screen (v4b2 build) found 4 v4 training tables that are 100% row copies of 4 of the 22 DEV s17–20 tables (uci_student_performance_por, robot_failures_lp, women_clothing_review, football_player_position) plus 5 derived views with partial overlap; v4-A trained on them, v4b2 excludes them. The DEV row above is the pre-registered all-family result; the contamination row recomputes the same paired delta without those 4 families. The descriptive 40-view table includes the 10 training families (in-distribution) and the held-out ones; only the v1.1 decision panel is held out. Multiclass descriptive retention is non-deterministic in `dope eval` (v3 replicate ±0.1 per view), so multiclass deltas there are noise-level.

## Actuarial selector test, leak history and the expanded panel

*Written 2026-11-30 from scored receipts. Every number is copied from the receipt named next to it; none is estimated. This section reports results that did not pass.*

### Leak history

The v4 training store had to be rebuilt twice before an actuarial or DEV number could be trusted.

1. **v4-A (base v4 store) is contaminated.** A full-arena near-copy screen found 4 training tables that are 100% row copies of 4 of the 22 DEV tables, plus 5 derived views with partial overlap. v4-A trained on them. It was retired at k5000 and is labelled CONTAMINATED. Its DEV result is used only as a contamination check: descriptive robust retention 0.767 for v4-A against 0.768 for v3.0.0 (`out/cmp_v3_v4A-k5000-CONTAM.txt`).
2. **A column-only screen was not enough.** The first screen of the v4b2 store flagged 94 tables by column signature. The hard content gate (commit 11a177b5, row-hash overlap against the DEV, CONFIRM and held-out pools) then flagged 229 more tables in `arena-v4b2-r32k`, 39 of them near-full copies.
3. **Training now refuses an ungated store.** `s3_v8_feed` will not train all-real on an arena without a passing gate receipt. The gated store `arena-v4b2g-r32k` drops 165 families (233 tables) and keeps 22,092 tables and 64,317,279 rows (index sha 1855faf0c595…). Every v4b2 seed trains on it, and the queued v4c seeds will too.
4. **The gate also runs in reverse.** Commit 85864a31 adds a symmetric mode, which measures overlap against the smaller table so that an evaluation table inside a larger training table is caught. Panel v1.2 below was screened this way against every training store.

### Pre-registered selector test (rsel-v1): HOLD

v3's actuarial losses sit in regression views, where the auto router chooses the Format1 path (its inner score puts V8 at −1.0 on those views). rsel-v1 is an eval-time rule. On the fit rows only, it validates the target encodings (count-aware, log1p, fmt2, analytic V8) against auto and keeps auto unless one of them wins by at least 0.02. Classification stays on v3's path. The rule was designed on the 18 training actuarial views only, then frozen (`optc/PREREG_rsel_v1.json`, sha 20e7500d) before any held-out look.

| Test (frozen rule, fresh seeds) | Panel | Δ TRG vs v3.0.0 auto-v8 [95% CI] | One-sided p | Outcome |
|---|---|---|---|---|
| Design check, 18 training views (descriptive) | training actuarial | +0.149 robust retention [+0.029, +0.309] | n/a | design data only |
| R-P2, seeds 25–28 | held-out v1.1, 5 families | +0.0206 [0.000, +0.062] | 0.30 | **HOLD** |
| R-P1, seeds 41–44 | DEV, 22 families | +0.0022 [−0.058, +0.068] | n/a | no-loss met |
| R-P3, seeds 33–36 (one look) | held-out v1.2, 19 families | +0.0616 [−0.0083, +0.1524] | 0.055 | **HOLD** |

Receipts: compare-rp2 sha 30fd1395…, compare-rp1 sha 0d14d17d…, compare-rp3 sha 1f996266… (R-P3 pre-registration `optc/PREREG_rsel_v1_RP3.json`, sha 5626ffd5…).

What the numbers say:
- **The direction held, but significance did not.** Both held-out panels give a positive point estimate. On v1.2, R-P3 fails two promotion conditions: the CI lower bound is −0.0083 (it must be > 0) and p = 0.055 (it must be < 0.05). It also fails the per-task guard, because the binary task's CI lower bound is −0.053 (the floor is −0.02). The min-delta (+0.062 > 0.01), MLP, privacy, realism, exact-copy and byte guards pass.
- **Regression carries the effect:** +0.089 [−0.017, +0.232] over 10 families. Binary shows +0.095 [−0.053, +0.339] even though rsel-v1 leaves classification on v3's path (only a 1-byte mode header differs). That binary swing is run-to-run noise, at the same scale as the effect being tested.
- **Descriptive splits of R-P3** (not part of the decision):
  - The 14 new families alone: +0.063 [−0.026, +0.183].
  - The 5 families carried from v1.1: +0.051 [0.000, +0.151].
  - Pooling the three pricing-game years (pg15/16/17) as one cluster: +0.066 [−0.008, +0.158].
- **The design data overstated the lift by about 7×** (+0.149 retention on the training views against +0.021 TRG on v1.1).
- **No variant follows.** As pre-registered, rsel-v1 stays HOLD and no further rsel variant is tested on an actuarial panel in v4. v4 does not claim an actuarial lift from it.

### Why five families could not decide, and panel v1.2

With 5 families, the sign-flip null alone promotes 12.5% of the time, so v1.1 could not certify an actuarial lift whatever the model did. Panel v1.2 (`prereg/actuarial_families_v1.2.json`, freeze sha **aa7b7751f872f5d9…**) was frozen before any further actuarial test:

- **Contents.** The 5 v1.1 decision families (14 views, unchanged) plus 14 public CASdatasets families never ingested anywhere in DOPE training, 28 views in all. The new families are freMPL1, the 2015, 2016 and 2017 French pricing games, freMotor1 (2003–04), Brazilian vehicle insurance 2011, EU direct-motor lapse, US life-agent lapse, synthetic Canadian telematics, Italian MTPL (euMTPL), EU health claims, Swedish third-party motor 1977, US auto bodily injury (Frees AutoBi) and French telematics. AutoBi comes from the same textbook as the CONFIRM-protected AutoClaims, but it is a different table, and the gate found no row overlap.
- **Size.** 19 families, 42 views, 176 cells. Every scheduled cell has at least 353 test rows.
- **Excluded for shared lineage:** freMotor2/3/4 and freclaimset2motor, freMTPL v1 and OpenML freMTPL2, and ausprivautolong.
- **Gate.** All 28 new views passed the reverse near-copy gate with 0 flags. They were checked against `arena-v4b2-r32k` (a superset of the training store), the base v4 store, `arena-v4b-r32k`, `s3-v250` (all splits) and the v1.1 held-out arena.
- **What did not change.** Nothing was added to or removed from the training store, and v1.1 is kept and reported as it is. The CONFIRM-protected families (dataCar, AutoClaims) are never packed or scored.

### What v4c tests next

The selector cannot move the V8 path itself. The owner encoder sees FIT evidence, but had no direct view of the target's distribution. v4c (branch `grok/v4c-targetdist`, commit 417b23ef) adds 13 FIT-only inputs to a versioned evidence layout v2:

- **Target distribution:** zero (floor) mass, count-lattice flag, dispersion index, skew, excess kurtosis, Hill tail index, number of modes, exposure-column flag, log1p-versus-raw scale ratio and target cardinality.
- **Landmarkers:** 1-NN, a depth-1 stump and a leave-one-out ridge R², all on up to 512 context rows.

Older weights see these slots zeroed, so v3 and v4b2 results are unchanged. The Rust extractor is pinned to a NumPy reference by golden tests.

**CPU prototype** (74 training-only views: 18 training actuarial views and 56 s3-v250 TRAIN regression views; `out/v4c_harness.json`, sha 79a3bee4…):

- **The inputs carry signal.** The gain from log1p tracks the log1p/raw scale ratio (r = 0.46) and the Hill index (0.29). The gain from the analytic V8 path falls with target skew (−0.48) and kurtosis (−0.52), and rises with the 1-NN (0.35) and linear (0.30) landmarks.
- **They do not beat validated selection as a hand-built router.**
  - A leave-one-view-out ridge router on the new inputs gives +0.065 [−0.004, +0.199] on the actuarial training views, against −0.021 without them.
  - rsel's inner validation gives +0.149 there, and the oracle gives +0.176.
  - On the s3 regression views, rsel gives +0.027 [−0.003, +0.066] and the oracle +0.072.
- **Where the value has to come from.** The value of these inputs has to come from training the encoder on them. That is the v4c retrain, queued on the RTX 4090 after the v4b2 k10000 evaluation, now on arena-v4c-r32k (official-train insurance rows included). No v4c KPI number exists yet.

### Training on official-train rows, scoring on official-test (v4c)

From v4c, the insurance sets that were held out of training for the v1.1 / v1.2 looks are trained on. The protocol (Jepson, 2026-11-30) is:

- **Train only on official-train rows.** Every episode still draws a fresh random FIT/query split, but only from that official-train portion, with the same sampler as the rest of the store.
- **Score only on official-test rows.** FIT/context at evaluation time comes from official-train; official-test is the query set. Official-test rows never enter the training store. Official-train CSVs are raw-disjointed and family-disjointed from official-test before packing. A sidecar row near-copy gate (`dope.official-test-rowgate/v1`, same 20% / min-10 thresholds as the standard near-copy gate, on (X, y) hashes) fails the store if a training table is a near-copy of an official-test table. The DEV/CONFIRM near-copy gate is unchanged and must still pass. Both passed for `arena-v4c-r32k` (22,137 tables, 65,284,844 rows, index `0dc34714722ab61aca25905fd7a0859f796dda5c17049755d7b375af93a2ca38`).

Official splits are taken in this order: a labeled CASdatasets split where one exists (`euMTPL` and `euhealthinsurance` ship a `group` column at a 70/10/20 train/valid/test ratio; valid is unused); otherwise the already-frozen `actuarial_dedup_v2` train/test split for the v1.1 families (seed 20261129); otherwise a frozen seeded 80/20 split (`dope-v4c-official-split-v1`, seed 20261130), duplicate-group aware and stratified. The pricing-game files `pg15pricing`, `pg16test` and `pg17testyear1–4` have no claim outcomes, so they cannot be a supervised official test and those families use the frozen seeded split of the labeled training tables.

The v4c actuarial KPI (pre-registered before the v4c run, `prereg/PREREG_v4c_actuarial_official_kpi.md`) is official-test TRG on the 19-family v1.2 panel versus v3 and versus v4b2, with the same robust mean delta, 95% CI and p-value as the earlier looks. CONFIRM-protected families remain untrained and unscored. Numbers in the table below are filled from scored `dope_kpi` output only.

## What v4 changes for actuarial data

- **Coverage.** Every non-held-out actuarial table is in training, together with its evolved-target views (for example the French MTPL evolved targets). v4b upweights the 10 actuarial training families 6× in the family sampler. From v4c, the previously held-out insurance sets are also trained on, but only via their official-train rows; official-test rows stay out of the store and are the score set (see the v4c official-split section).
- **Rows.** v3-era corpora kept at most 8,192 rows per table. Actuarial tables are large: French MTPL has about 680k policies. v4b keeps up to 32,768 rows per table, so each episode's random split draws from a wider pool of policies and of rare large claims.
- **Random splits every time.** Every training episode re-draws its FIT/query split, column view and row subsample from a per-episode seed. The split is duplicate-group aware, so duplicate rows never straddle FIT and query.
- **FIT-only evidence.** The encoder already sees FIT-only distribution evidence for the columns: zero and atom mass, lattice and heaping, L-moment skew and kurtosis, Pickands tail indices, 1-NN noise floor, OOF linear and GBDT gains. v4c adds a target-distribution and landmark block in evidence layout v2 (see the section above). Training and serving share one Rust extractor, and weights without the v2 marker see the new slots zeroed.
