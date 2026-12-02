//! 3-way grouped acceptance guard for DOPE v3 (`Format 1` vs `DSE8 P0` analytic vs `DSE8 P1/P2` neural).
//!
//! Strictly additive alongside `auto::fit_auto` (`DPA1` V7 compatibility untouched):
//! fits all 3 candidates inside `budget` bytes on FIT rows, scores via stratified 2-fold grouped
//! 50/50 cross-fitting (`MIN_CHECK_GROUPS = 80`) with a single-fold drop veto (`<= 0.05`) and
//! `SELECTION_MARGIN = 0.02`, never leaking raw cell values, headers, or extrema.

mod folds;

use super::check::{duplicate_groups, MIN_CHECK_GROUPS};
use super::v7_schema::V7Schema;
use super::v8_dpa::format_cell;
use super::SELECTION_MARGIN;
use crate::compile::{fit as fit_f1, FitOptions};
use crate::error::{DopeError, Result};
use crate::rng::Rng;
use crate::schema::{infer, IntakeOptions, Kind, Schema, Task};
use crate::single_encoding::v8::{
    fit_dse8_packet, fit_dse8_packet_with_encoder, fit_unit_meta, unpack_dse8_packet,
    Dse8FitOptions, Dse8Packet, SingleEncV8Weights,
};
use crate::table::{is_missing, parse_number, RawTable};
use serde::Serialize;

const TRAIN_CAP: usize = 8192;
const TEST_CAP: usize = 4096;
const MIN_GAIN: f64 = 1e-9;
/// FIT-only realism guard: a `DSE8` candidate may replace Format 1 only if its inner-fold C2ST
/// AUC (synthetic vs held-out FIT half) is at most this much above Format 1's.
pub const REALISM_C2ST_MARGIN: f64 = 0.08;
// The r2 recipe only trained on views up to this active width.
const VALIDATED_NEURAL_WIDTH: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum V8Choice {
    Format1,
    Dse8Analytic,
    Dse8Neural,
}

/// Opt-in auto-v8 routing rules for DEV studies. `Margin` (the default) is the shipped rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum AutoV8Router {
    /// DSE8 must beat Format 1 by `SELECTION_MARGIN` in inner CV (no-drop + realism guards).
    #[default]
    Margin,
    /// Prefer DSE8 analytic over Format 1 whenever it fit, was scored and passes the FIT-only
    /// realism guard (the inner-CV TRG margin and no-drop veto are not required).
    AnalyticIfReal,
    /// `AnalyticIfReal` for binary targets only; `Margin` otherwise.
    AnalyticIfRealBinary,
}

/// Apply an opt-in router on top of the margin rule's pick. Neural picks are never changed.
pub fn apply_router(
    router: AutoV8Router,
    task_id: u8,
    pick: V8Choice,
    p0_scored_real: bool,
) -> V8Choice {
    let prefer = match router {
        AutoV8Router::Margin => false,
        AutoV8Router::AnalyticIfReal => true,
        AutoV8Router::AnalyticIfRealBinary => task_id == 1,
    };
    if prefer && pick == V8Choice::Format1 && p0_scored_real {
        V8Choice::Dse8Analytic
    } else {
        pick
    }
}

#[derive(Clone, Debug)]
pub struct AutoV8Options {
    pub budget: usize,
    pub format1: FitOptions,
    pub normalized_only: bool,
    pub enable_trees: bool,
    pub enable_regimes: bool,
    pub enable_effects: bool,
    pub enable_residual_model: bool,
    pub enable_skew_t: bool,
    pub code_tier: u8,
    pub router: AutoV8Router,
}

impl Default for AutoV8Options {
    fn default() -> Self {
        Self {
            budget: 2048,
            format1: FitOptions::default(),
            normalized_only: false,
            enable_trees: true,
            enable_regimes: true,
            enable_effects: true,
            enable_residual_model: true,
            enable_skew_t: false,
            code_tier: 0,
            router: AutoV8Router::Margin,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct AutoV8Report {
    pub choice: V8Choice,
    pub bytes: usize,
    pub budget: usize,
    pub groups: usize,
    pub score_format1: Option<f64>,
    pub score_dse8_analytic: Option<f64>,
    pub score_dse8_neural: Option<f64>,
    pub note: String,
}

pub struct AutoV8Fitted {
    pub choice: V8Choice,
    pub bytes: Vec<u8>,
    pub report: AutoV8Report,
}

/// Pure 3-way preference rule:
/// - `Dse8Neural` wins only if it beats BOTH `Format1` and `Dse8Analytic` by `> SELECTION_MARGIN`.
/// - Else `Dse8Analytic` wins only if it beats `Format1` by `> SELECTION_MARGIN`.
/// - Otherwise keep `Format1`.
pub fn select_v8_candidate(
    score_f1: Option<f64>,
    score_p0: Option<f64>,
    score_neural: Option<f64>,
) -> V8Choice {
    let Some(f1) = score_f1 else {
        return V8Choice::Format1;
    };
    let best_non_neural = match score_p0 {
        Some(p0) => f1.max(p0),
        None => f1,
    };
    if let Some(nn) = score_neural {
        if nn > best_non_neural + SELECTION_MARGIN {
            return V8Choice::Dse8Neural;
        }
    }
    if let Some(p0) = score_p0 {
        if p0 > f1 + SELECTION_MARGIN {
            return V8Choice::Dse8Analytic;
        }
    }
    V8Choice::Format1
}

type NumericInputs = (Vec<Vec<f64>>, Vec<f64>, u8, Vec<u64>);

fn raw_to_numeric_inputs(raw: &RawTable, target: usize, schema: &Schema) -> Result<NumericInputs> {
    let task_id: u8 = match (&schema.task, &schema.target.kind) {
        (Task::Regression, _) => 0,
        (Task::Classification, Kind::Categorical(spec)) if spec.levels.len() > 2 => 2,
        (Task::Classification, _) => 1,
    };
    let mut rows = Vec::with_capacity(raw.rows());
    let mut y = Vec::with_capacity(raw.rows());
    for (r, cell) in raw.columns[target].iter().enumerate() {
        if is_missing(cell) {
            continue;
        }
        let val = match &schema.target.kind {
            Kind::Numeric(_) => parse_number(cell),
            Kind::Categorical(spec) => spec.levels.iter().position(|l| l == cell).map(|k| k as f64),
        };
        if let Some(v) = val {
            rows.push(r);
            y.push(v);
        }
    }
    let row_ids: Vec<u64> = rows.iter().map(|&r| r as u64).collect();
    let mut x = Vec::with_capacity(schema.features.len());
    for f in &schema.features {
        let c = raw
            .headers
            .iter()
            .position(|h| *h == f.name)
            .ok_or_else(|| DopeError::Input("feature column missing".into()))?;
        let col = &raw.columns[c];
        x.push(
            rows.iter()
                .map(|&r| match &f.kind {
                    Kind::Numeric(_) => parse_number(&col[r]).unwrap_or(f64::NAN),
                    Kind::Categorical(spec) if !is_missing(&col[r]) => {
                        spec.level_of(&col[r]).map_or(f64::NAN, |k| k as f64)
                    }
                    Kind::Categorical(_) => f64::NAN,
                })
                .collect(),
        );
    }
    Ok((x, y, task_id, row_ids))
}

/// Format 1 `sample` output (model space: numerics in `[0, 1]`, categorical codes `k / (L - 1)`,
/// class index targets) -> raw table. Only for Format 1: `DSE8` rows are already in raw units.
fn decoded_v8_to_raw(schema: &Schema, x: &[Vec<f64>], y: &[f64]) -> RawTable {
    let mut columns: Vec<Vec<String>> = schema
        .features
        .iter()
        .enumerate()
        .map(|(j, f)| {
            (0..y.len())
                .map(|r| {
                    let v = x[j][r];
                    if v.is_finite() {
                        f.to_raw(v)
                    } else {
                        String::new()
                    }
                })
                .collect()
        })
        .collect();
    columns.push(y.iter().map(|&v| schema.target_to_raw(v)).collect());
    let mut headers: Vec<String> = schema.features.iter().map(|f| f.name.clone()).collect();
    headers.push(schema.target.name.clone());
    RawTable { headers, columns }
}

/// `decode_dse8_rows` output (raw numeric units, categorical level indices `0..L-1`, raw class
/// values) -> raw table, formatted cell by cell exactly like the served `V8Decoder::write_csv`.
fn dse8_rows_to_raw(schema: &Schema, x: &[Vec<f64>], y: &[f64]) -> RawTable {
    let v7 = V7Schema::from_schema(schema);
    let mut columns: Vec<Vec<String>> = v7
        .features
        .iter()
        .enumerate()
        .map(|(j, col)| {
            (0..y.len())
                .map(|r| format_cell(&col.kind, x[j][r]))
                .collect()
        })
        .collect();
    columns.push(y.iter().map(|&v| format_cell(&v7.target.kind, v)).collect());
    RawTable {
        headers: v7.headers(),
        columns,
    }
}

/// Fit Format 1, `DSE8` analytic P0, and optional `DSE8` neural P1/P2 inside `opts.budget`
/// and choose via the 3-way grouped internal acceptance guard (`SELECTION_MARGIN = 0.02`).
pub fn fit_auto_v8(
    raw: &RawTable,
    target: usize,
    opts: &AutoV8Options,
    weights: Option<&SingleEncV8Weights>,
) -> Result<AutoV8Fitted> {
    fit_auto_v8_with_payload_room(raw, target, opts, weights, None)
}

pub(super) fn fit_auto_v8_with_payload_room(
    raw: &RawTable,
    target: usize,
    opts: &AutoV8Options,
    weights: Option<&SingleEncV8Weights>,
    dpa_payload_room: Option<usize>,
) -> Result<AutoV8Fitted> {
    let intake = IntakeOptions {
        task: opts.format1.task,
        ..Default::default()
    };
    let schema = infer(raw, target, &intake)?;
    let (x_full, y_full, task_id, full_row_ids) = raw_to_numeric_inputs(raw, target, &schema)?;
    let mut f1_opts = opts.format1.clone();
    f1_opts.budget = Some(opts.format1.budget.unwrap_or(opts.budget));
    f1_opts.task = Some(schema.task);

    let full_meta = fit_unit_meta(&x_full, &y_full, task_id, opts.normalized_only).ok();
    let dse8_opts = Dse8FitOptions {
        task_id,
        budget_bytes: opts.budget,
        normalized_only: opts.normalized_only,
        enable_trees: opts.enable_trees,
        enable_regimes: opts.enable_regimes,
        enable_effects: opts.enable_effects,
        enable_residual_model: opts.enable_residual_model,
        enable_skew_t: opts.enable_skew_t,
        code_tier: opts.code_tier,
        reserve_neural_code: false,
        col_meta: full_meta.as_deref(),
        fit_row_ids: weights
            .filter(|w| w.active_rank_v1)
            .map(|_| full_row_ids.as_slice()),
        seed: opts.format1.seed,
    };

    let cand_f1 = super::guarded("format1", || fit_f1(raw, target, &f1_opts).map(|f| f.bytes));
    let cand_p0 = super::guarded("dse8_analytic", || {
        fit_dse8_packet(&x_full, &y_full, &dse8_opts)
    });
    let cand_nn = weights.and_then(|w| {
        super::guarded("dse8_neural", || {
            let bytes = fit_dse8_packet_with_encoder(&x_full, &y_full, &dse8_opts, w)?;
            admit_neural_packet(&bytes, w.fingerprint())?;
            Ok(bytes)
        })
        .ok()
    });

    let f1_ok = cand_f1.as_ref().ok();
    let p0_ok = cand_p0.as_ref().ok();
    let nn_ok = cand_nn.as_ref();
    let fold_weights = weights.filter(|_| nn_ok.is_some());

    if f1_ok.is_none() && p0_ok.is_none() {
        return Err(cand_p0.unwrap_err());
    }

    let data = schema.to_model(raw)?;
    let valid_rows: Vec<usize> = (0..data.rows())
        .filter(|&r| data.y[r].is_finite())
        .collect();
    let mut cols: Vec<usize> = schema
        .features
        .iter()
        .filter_map(|f| raw.headers.iter().position(|h| *h == f.name))
        .collect();
    cols.push(target);
    let groups = duplicate_groups(raw, &cols, &valid_rows);
    let n_groups = groups.len();

    let (choice, sf1, sp0, snn, note) = if n_groups >= MIN_CHECK_GROUPS
        && f1_ok.is_some()
        && (p0_ok.is_some() || nn_ok.is_some())
    {
        // Stratified 2-fold grouped 50/50 cross-fitting tests 100% of FIT rows (4x held-out rows
        // vs 75/25) and blocks noisy single-fold regressions > 0.05 below Format 1 on either fold.
        let strat = schema.task == Task::Classification;
        let (half_a, half_b) =
            grouped_two_fold_split(raw, target, strat, groups, opts.format1.seed);
        let run_fold = |tr: &[usize], te: &[usize], sd: u64| {
            folds::score_three_way(
                raw,
                target,
                &schema,
                tr,
                te,
                &f1_opts,
                &dse8_opts,
                fold_weights,
                dpa_payload_room,
                sd,
            )
            .unwrap_or_default()
        };
        let f0 = run_fold(&half_a, &half_b, opts.format1.seed);
        let f1_cv = run_fold(&half_b, &half_a, opts.format1.seed ^ 0x2F01_D5E8);
        let avg_opt = |a: Option<f64>, b: Option<f64>| a.zip(b).map(|(x, y)| 0.5 * (x + y));
        let (s1, s0, sn) = (
            avg_opt(f0.f1, f1_cv.f1),
            avg_opt(f0.p0, f1_cv.p0),
            avg_opt(f0.nn, f1_cv.nn),
        );
        let no_drop = |c0: Option<f64>, c1: Option<f64>| matches!((f0.f1, f1_cv.f1, c0, c1), (Some(a), Some(b), Some(x), Some(y)) if x >= a - 0.05 && y >= b - 0.05);
        let c2st_f1 = avg_opt(f0.c2st_f1, f1_cv.c2st_f1);
        // When Format 1 itself produced no inner-fold rows there is nothing to compare realism
        // against, so the guard does not apply and the margin rule decides (as before R1).
        let f1_rows = f0.f1_rows && f1_cv.f1_rows;
        let realism_ok = |c: Option<f64>| realism_gate(f1_rows, c2st_f1, c);
        let p0_real = realism_ok(avg_opt(f0.c2st_p0, f1_cv.c2st_p0));
        let nn_real = realism_ok(avg_opt(f0.c2st_nn, f1_cv.c2st_nn));
        let pick = select_v8_candidate(
            s1,
            s0.filter(|_| no_drop(f0.p0, f1_cv.p0) && p0_real),
            sn.filter(|_| no_drop(f0.nn, f1_cv.nn) && nn_real),
        );
        let margin_pick = pick;
        let pick = apply_router(
            opts.router,
            task_id,
            pick,
            p0_ok.is_some() && s0.is_some() && p0_real,
        );
        let (veto_p0, veto_nn) = (s0.is_some() && !p0_real, sn.is_some() && !nn_real);
        let base = if veto_p0 || veto_nn {
            format!("scored_3way_2fold realism_veto(p0={veto_p0}, nn={veto_nn})")
        } else {
            "scored_3way_2fold".to_string()
        };
        let f = |v: Option<f64>| v.map_or("na".to_string(), |x| format!("{x:.4}"));
        let note = format!(
            "{base} c2st(f1={}, p0={}, nn={}) nodrop(p0={}, nn={}) router={:?} margin_pick={:?}",
            f(c2st_f1),
            f(avg_opt(f0.c2st_p0, f1_cv.c2st_p0)),
            f(avg_opt(f0.c2st_nn, f1_cv.c2st_nn)),
            no_drop(f0.p0, f1_cv.p0),
            no_drop(f0.nn, f1_cv.nn),
            opts.router,
            margin_pick
        );
        (pick, s1, s0, sn, note)
    } else if f1_ok.is_some() {
        (
            V8Choice::Format1,
            None,
            None,
            None,
            format!("skipped: groups={n_groups} < {MIN_CHECK_GROUPS}"),
        )
    } else {
        (
            V8Choice::Dse8Analytic,
            None,
            None,
            None,
            "only_dse8_analytic_fit".to_string(),
        )
    };

    let (final_choice, bytes) = match (choice, f1_ok, p0_ok, nn_ok) {
        (V8Choice::Dse8Neural, _, _, Some(b)) => (V8Choice::Dse8Neural, b.clone()),
        (V8Choice::Dse8Analytic, _, Some(b), _) => (V8Choice::Dse8Analytic, b.clone()),
        (_, Some(b), _, _) => (V8Choice::Format1, b.clone()),
        (_, _, Some(b), _) => (V8Choice::Dse8Analytic, b.clone()),
        _ => return Err(DopeError::Budget("no_candidate_fit".into())),
    };

    let len = bytes.len();
    Ok(AutoV8Fitted {
        choice: final_choice,
        bytes,
        report: AutoV8Report {
            choice: final_choice,
            bytes: len,
            budget: opts.budget,
            groups: n_groups,
            score_format1: sf1,
            score_dse8_analytic: sp0,
            score_dse8_neural: snn,
            note,
        },
    })
}

/// FIT-only realism guard for switching away from Format 1. A `DSE8` candidate is admissible
/// only when both inner C2ST AUCs exist and the candidate's is at most `REALISM_C2ST_MARGIN`
/// above Format 1's. Missing realism evidence keeps Format 1 (fail closed).
fn realism_gate(
    format1_has_rows: bool,
    c2st_format1: Option<f64>,
    c2st_candidate: Option<f64>,
) -> bool {
    !format1_has_rows || realism_admits(c2st_format1, c2st_candidate)
}

fn realism_admits(c2st_format1: Option<f64>, c2st_candidate: Option<f64>) -> bool {
    matches!((c2st_format1, c2st_candidate), (Some(f), Some(c)) if c <= f + REALISM_C2ST_MARGIN)
}

fn admit_neural_packet(bytes: &[u8], fingerprint: [u8; 8]) -> Result<Dse8Packet> {
    let packet = unpack_dse8_packet(bytes)?;
    if usize::from(packet.header.p_eff) > VALIDATED_NEURAL_WIDTH
        || packet.code.tier == 0
        || packet.weights_fp != Some(fingerprint)
    {
        return Err(DopeError::Artifact(
            "auto_v8_neural_packet_outside_support".into(),
        ));
    }
    Ok(packet)
}

fn grouped_two_fold_split(
    raw: &RawTable,
    target: usize,
    stratify: bool,
    mut groups: Vec<Vec<usize>>,
    seed: u64,
) -> (Vec<usize>, Vec<usize>) {
    let mut rng = Rng::new(seed ^ 0xA070_5E1E_C7ED_2F01);
    for i in (1..groups.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        groups.swap(i, j);
    }
    if stratify {
        let tcol = &raw.columns[target];
        groups.sort_by(|a, b| tcol[a[0]].cmp(&tcol[b[0]]));
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for (idx, g) in groups.into_iter().enumerate() {
        if idx % 2 == 0 {
            a.extend(g);
        } else {
            b.extend(g);
        }
    }
    a.sort_unstable();
    b.sort_unstable();
    (a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::single_encoding::v8::{decode_dse8_rows, pack_dse8_packet, CodeSectionV8};

    /// Raw-scale table: an integer feature far outside `[0, 1]`, a 4-level categorical
    /// feature, and a large-valued numeric target that depends on both.
    fn raw_scale_table(n: usize) -> RawTable {
        let (mut c0, mut c1, mut cy) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..n {
            let a = 100.0 + ((r * 37) % 9900) as f64;
            let k = (r * 7 + r / 13) % 4;
            c0.push(format!("{a}"));
            c1.push(["a", "b", "c", "d"][k].to_string());
            let noise = ((r * 2_654_435_761) % 1000) as f64 - 500.0;
            cy.push(format!("{}", 1000.0 + 3.0 * a + 4000.0 * k as f64 + noise));
        }
        RawTable {
            headers: vec!["x0".into(), "x1".into(), "y".into()],
            columns: vec![c0, c1, cy],
        }
    }

    fn numeric_range(col: &[String]) -> (f64, f64) {
        col.iter()
            .filter_map(|c| c.parse::<f64>().ok())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            })
    }

    #[test]
    fn dse8_fold_rows_keep_raw_units_and_match_served_csv() {
        let raw = raw_scale_table(600);
        let opts = AutoV8Options::default();
        let fitted = crate::auto::v8_dpa::fit_dpa1_v8(
            &raw,
            2,
            &opts,
            None,
            crate::auto::V8DpaMode::V8Analytic,
        )
        .unwrap();
        let dpa = crate::auto::container::parse_dpa1(&fitted.bytes).unwrap();
        let decoder = crate::auto::V8Decoder::open(&dpa, None, false).unwrap();
        let mut served = Vec::new();
        decoder
            .write_csv(None, false, 400, 11, &mut served)
            .unwrap();
        let served: Vec<Vec<String>> = csv::Reader::from_reader(served.as_slice())
            .records()
            .map(|r| r.unwrap().iter().map(str::to_string).collect())
            .collect();

        let schema = infer(&raw, 2, &IntakeOptions::default()).unwrap();
        let dec = decode_dse8_rows(decoder.packet(), None, 400, 11).unwrap();
        let fold = dse8_rows_to_raw(&schema, &dec.x, &dec.y);
        assert_eq!(fold.headers, decoder.headers());
        for (r, row) in served.iter().enumerate() {
            for (c, cell) in row.iter().enumerate() {
                assert_eq!(&fold.columns[c][r], cell, "row {r} col {c}");
            }
        }
        // Raw units survive: no second inverse transform inflating values.
        let (lo0, hi0) = numeric_range(&fold.columns[0]);
        assert!(lo0 > -5_000.0 && hi0 < 20_000.0, "x0 range {lo0}..{hi0}");
        let (loy, hiy) = numeric_range(&fold.columns[2]);
        assert!(loy > -50_000.0 && hiy < 100_000.0, "y range {loy}..{hiy}");
        // Every level of the L = 4 categorical survives (level_from_code collapsed it to 2).
        let mut levels = fold.columns[1].clone();
        levels.sort();
        levels.dedup();
        assert_eq!(levels, vec!["a", "b", "c", "d"]);
        // The Format 1 model-space path must not be used on DSE8 rows: it inflates them.
        let wrong = decoded_v8_to_raw(&schema, &dec.x, &dec.y);
        assert!(numeric_range(&wrong.columns[0]).1 > 1e5);
    }

    #[test]
    fn score_three_way_scores_dse8_above_the_floor_on_raw_scale_tables() {
        let raw = raw_scale_table(600);
        let schema = infer(&raw, 2, &IntakeOptions::default()).unwrap();
        let (_, _, tid, _) = raw_to_numeric_inputs(&raw, 2, &schema).unwrap();
        let dse8_opts = Dse8FitOptions {
            task_id: tid,
            budget_bytes: 2048,
            ..Default::default()
        };
        let f1_opts = FitOptions {
            budget: Some(2048),
            task: Some(schema.task),
            ..Default::default()
        };
        let a: Vec<usize> = (0..600).filter(|r| r % 2 == 0).collect();
        let b: Vec<usize> = (0..600).filter(|r| r % 2 == 1).collect();
        let s = folds::score_three_way(
            &raw, 2, &schema, &a, &b, &f1_opts, &dse8_opts, None, None, 5,
        )
        .unwrap();
        let p0 = s.p0.expect("analytic scored");
        assert!(
            p0 > 0.5,
            "analytic retention {p0} (the double inverse pinned it at -1)"
        );
        assert!(s.c2st_f1.is_some() && s.c2st_p0.is_some());
        assert!(s.nn.is_none() && s.c2st_nn.is_none());
    }

    /// Imbalanced 4-class count target `[900, 100, 8, 2]`; features carry the supported
    /// classes and do not depend on how the 10 tail rows split between classes 2 and 3.
    fn count_table(swap_tail: bool) -> RawTable {
        let (c2, _) = if swap_tail { (2, 8) } else { (8, 2) };
        let (mut x0, mut x1, mut y) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..1010usize {
            let cls = match r {
                0..=899 => 0,
                900..=999 => 1,
                _ if r < 1000 + c2 => 2,
                _ => 3,
            };
            x0.push(format!(
                "{}",
                ((r * 37) % 101) as f64 / 10.0 + cls.min(2) as f64
            ));
            x1.push(format!("{}", (r * 53) % 89));
            y.push(format!("{cls}"));
        }
        RawTable {
            headers: vec!["x0".into(), "x1".into(), "claims".into()],
            columns: vec![x0, x1, y],
        }
    }

    fn analytic_csv(
        raw: &RawTable,
        rows: usize,
        task: Option<Task>,
    ) -> (Vec<u8>, Vec<u8>, Vec<i32>) {
        let mut opts = AutoV8Options::default();
        opts.format1.task = task;
        let fitted = crate::auto::v8_dpa::fit_dpa1_v8(
            raw,
            2,
            &opts,
            None,
            crate::auto::V8DpaMode::V8Analytic,
        )
        .unwrap();
        let dpa = crate::auto::container::parse_dpa1(&fitted.bytes).unwrap();
        let decoder = crate::auto::V8Decoder::open(&dpa, None, false).unwrap();
        let mut out = Vec::new();
        decoder.write_csv(None, false, rows, 3, &mut out).unwrap();
        let classes = decoder.packet().card.classes.clone();
        (fitted.bytes, out, classes)
    }

    #[test]
    fn rare_multiclass_levels_get_data_free_support_and_the_packet_floor_holds() {
        let (_, csv_out, classes) =
            analytic_csv(&count_table(false), 20_000, Some(Task::Classification));
        // The packet keeps the k >= 10 floor: rare classes never enter its class table.
        assert_eq!(classes, vec![0, 1]);
        let mut cnt = [0usize; 4];
        for rec in csv::Reader::from_reader(csv_out.as_slice()).records() {
            let rec = rec.unwrap();
            cnt[rec[2].parse::<usize>().unwrap()] += 1;
        }
        assert!(
            cnt.iter().all(|&c| c > 0),
            "every schema level needs support: {cnt:?}"
        );
        for &c in &cnt[2..] {
            let share = c as f64 / 20_000.0;
            assert!(share > 0.0005 && share < 0.01, "tail share {share}");
        }
    }

    #[test]
    fn tail_level_counts_never_reach_the_artifact_or_the_rows() {
        // Same features and supported rows; only the 8/2 vs 2/8 split of the tail differs.
        let (a_bytes, a_csv, _) =
            analytic_csv(&count_table(false), 4_000, Some(Task::Classification));
        let (b_bytes, b_csv, _) =
            analytic_csv(&count_table(true), 4_000, Some(Task::Classification));
        assert_eq!(a_bytes, b_bytes);
        assert_eq!(a_csv, b_csv);
    }

    #[test]
    fn tail_levels_are_off_for_regression_binary_and_complete_class_tables() {
        let raw = raw_scale_table(300);
        let (_, csv_reg, _) = analytic_csv(&raw, 50, None);
        let fitted = crate::auto::v8_dpa::fit_dpa1_v8(
            &raw,
            2,
            &AutoV8Options::default(),
            None,
            crate::auto::V8DpaMode::V8Analytic,
        )
        .unwrap();
        let dpa = crate::auto::container::parse_dpa1(&fitted.bytes).unwrap();
        let dec = crate::auto::V8Decoder::open(&dpa, None, false).unwrap();
        assert!(crate::auto::v8_dpa::TailLevels::new(0, dec.packet()).is_none());
        assert!(!csv_reg.is_empty());
        let mut pkt = dec.packet().clone();
        pkt.header.task_id = 2;
        pkt.card.classes = vec![0, 1, 2];
        assert!(crate::auto::v8_dpa::TailLevels::new(3, &pkt).is_none());
        assert!(crate::auto::v8_dpa::TailLevels::new(2, &pkt).is_none());
        assert!(crate::auto::v8_dpa::TailLevels::new(4, &pkt).is_some());
    }

    #[test]
    fn realism_guard_fails_closed_and_respects_the_margin() {
        assert!(realism_admits(
            Some(0.70),
            Some(0.70 + REALISM_C2ST_MARGIN - 1e-9)
        ));
        assert!(!realism_admits(
            Some(0.70),
            Some(0.70 + REALISM_C2ST_MARGIN + 1e-3)
        ));
        assert!(realism_admits(Some(0.90), Some(0.55)));
        // No Format 1 fold rows: no comparator, the guard does not apply.
        assert!(super::realism_gate(false, None, Some(0.97)));
        assert!(super::realism_gate(false, None, None));
        // Format 1 rows exist but its C2ST is missing: still fail closed.
        assert!(!super::realism_gate(true, None, Some(0.5)));
        assert!(!super::realism_gate(true, Some(0.5), Some(0.7)));
        // Opt-in routers only ever move Format 1 to DSE8 analytic, and only when realism passed.
        use super::{apply_router, AutoV8Router as R};
        let (f1, p0, nn) = (
            V8Choice::Format1,
            V8Choice::Dse8Analytic,
            V8Choice::Dse8Neural,
        );
        for t in 0..3u8 {
            assert_eq!(apply_router(R::Margin, t, f1, true), f1);
            assert_eq!(apply_router(R::AnalyticIfReal, t, f1, true), p0);
            assert_eq!(apply_router(R::AnalyticIfReal, t, f1, false), f1);
            assert_eq!(apply_router(R::AnalyticIfReal, t, nn, true), nn);
        }
        assert_eq!(apply_router(R::AnalyticIfRealBinary, 1, f1, true), p0);
        assert_eq!(apply_router(R::AnalyticIfRealBinary, 0, f1, true), f1);
        assert_eq!(apply_router(R::AnalyticIfRealBinary, 2, f1, true), f1);
        assert!(!realism_admits(None, Some(0.5)));
        assert!(!realism_admits(Some(0.5), None));
    }

    #[test]
    fn verified_width_and_code_are_read_from_the_wire() {
        for width in [48, 49, 64] {
            let x: Vec<Vec<f64>> = (0..width)
                .map(|j| (0..24).map(|r| ((r + j) % 13) as f64 / 13.0).collect())
                .collect();
            let y: Vec<_> = (0..24).map(|r| r as f64 / 24.0).collect();
            let opts = Dse8FitOptions {
                normalized_only: true,
                budget_bytes: 4096,
                ..Default::default()
            };
            let mut packet = unpack_dse8_packet(&fit_dse8_packet(&x, &y, &opts).unwrap()).unwrap();
            let fingerprint = [7; 8];
            packet.weights_fp = Some(fingerprint);
            assert_eq!(usize::from(packet.header.p_eff), width);
            let code_free = pack_dse8_packet(&packet, 4096).unwrap();
            assert!(admit_neural_packet(&code_free, fingerprint).is_err());

            packet.code = CodeSectionV8::from_unit_vec(&[0.0; 64], 1);
            let coded = pack_dse8_packet(&packet, 4096).unwrap();
            assert_eq!(unpack_dse8_packet(&coded).unwrap().code.tier, 1);
            assert_eq!(
                admit_neural_packet(&coded, fingerprint).is_ok(),
                width == 48
            );
            assert!(admit_neural_packet(&coded, [8; 8]).is_err());
        }
    }
}
