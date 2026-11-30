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

*Auto-filled by `fill_paper_v4.py v4b2-k10000` at 2026-11-30 09:20 UTC from the scored files listed below. No number in this table was typed by hand; "pending" means that output does not exist yet. Candidate: **v4 candidate v4b2 (k10000)**, 3 model seeds; control: signed DOPE v3.0.0 auto-v8.*

| Panel | Metric | v3.0.0 | v4 candidate v4b2 (k10000) | Δ [95% CI] | Panel rule |
|---|---|---|---|---|---|
| Actuarial decision v1.1 (14 views × 4 data seeds) | TRG | *pending* | *pending* | *pending* | *pending* |
| Actuarial, descriptive (40 views × 3 seeds) | robust retention, all | 0.768 | *pending* | *pending* | descriptive |
| Actuarial, descriptive | binary / multiclass / regression | 0.871 / 0.820 / 0.727 | *pending* / *pending* / *pending* | *pending*; *pending*; *pending* | descriptive |
| DEV, 22 families (fresh seeds 17–20) | TRG | *pending* | *pending* | *pending* | *pending* |
| DEV, contamination check | Δ TRG point estimate | n/a | n/a | *pending* | read alongside the DEV row |
| Held-out actuarial families | families with loss vs v3 | n/a | *pending* | n/a | non-inferiority |

Evidence:
- none yet

Notes: a full-arena near-copy screen (v4b2 build) found 4 v4 training tables that are 100% row copies of 4 of the 22 DEV s17–20 tables (uci_student_performance_por, robot_failures_lp, women_clothing_review, football_player_position) plus 5 derived views with partial overlap; v4-A trained on them, v4b2 excludes them. The DEV row above is the pre-registered all-family result; the contamination row recomputes the same paired delta without those 4 families. The descriptive 40-view table includes the 10 training families (in-distribution) and the held-out ones; only the v1.1 decision panel is held out. Multiclass descriptive retention is non-deterministic in `dope eval` (v3 replicate ±0.1 per view), so multiclass deltas there are noise-level.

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
- **FIT-only evidence.** The encoder already sees FIT-only distribution evidence: zero and atom mass, lattice and heaping, L-moment skew and kurtosis, Pickands tail indices, 1-NN noise floor, OOF linear and GBDT gains. A follow-up adds a FIT-only target-distribution block (zero mass, dispersion index, Hill tail index, count-lattice flag) aimed at frequency and severity targets. It needs a versioned evidence layout so training and serving stay identical.
