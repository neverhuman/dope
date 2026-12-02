//! Unit tests for the auto-v8 3-way router.
use super::router::realism_admits;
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
    let fitted =
        crate::auto::v8_dpa::fit_dpa1_v8(&raw, 2, &opts, None, crate::auto::V8DpaMode::V8Analytic)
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

fn analytic_csv(raw: &RawTable, rows: usize, task: Option<Task>) -> (Vec<u8>, Vec<u8>, Vec<i32>) {
    let mut opts = AutoV8Options::default();
    opts.format1.task = task;
    let fitted =
        crate::auto::v8_dpa::fit_dpa1_v8(raw, 2, &opts, None, crate::auto::V8DpaMode::V8Analytic)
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
    let (a_bytes, a_csv, _) = analytic_csv(&count_table(false), 4_000, Some(Task::Classification));
    let (b_bytes, b_csv, _) = analytic_csv(&count_table(true), 4_000, Some(Task::Classification));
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
