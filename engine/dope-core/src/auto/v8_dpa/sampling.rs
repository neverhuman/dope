use super::NO_FINGERPRINT;
use super::{V8Decoder, V8Model};
use crate::auto::v7_schema::V7Kind;
use crate::error::{DopeError, Result};
use crate::evidence::primitives::SUPPORT_FLOOR_K;
use crate::single_encoding::v8::rng_v8::counter_uniform;
use crate::single_encoding::v8::{
    build_decode_plan_v8, decode_dse8_row_at, DecodedV8Row, Dse8Packet,
};
use std::io::Write;

impl V8Decoder {
    /// Decode `rows` synthetic rows strictly from the artifact and write target-last CSV.
    pub fn write_csv<W: Write>(
        &self,
        model: Option<&V8Model>,
        zero_init: bool,
        rows: usize,
        seed: u64,
        w: W,
    ) -> Result<()> {
        let use_weights = if zero_init || self.header_fp == NO_FINGERPRINT {
            None
        } else {
            model.map(|m| m.weights())
        };
        let plan = build_decode_plan_v8(&self.packet, use_weights)?;
        let tail = TailLevels::new(self.schema.classes(), &self.packet);
        self.write_decoded_csv(
            (0..rows).map(|r| {
                let mut row = decode_dse8_row_at(&plan, seed, r as u64);
                if let Some(t) = &tail {
                    row.y_raw = t.apply(seed, r as u64, row.y_raw);
                }
                row
            }),
            w,
        )
    }

    pub fn packet(&self) -> &Dse8Packet {
        &self.packet
    }

    /// Write decoded V8 rows in the same target-last format as the served decoder.
    pub fn write_decoded_csv<W: Write>(
        &self,
        rows: impl IntoIterator<Item = DecodedV8Row>,
        w: W,
    ) -> Result<()> {
        let mut csv = csv::Writer::from_writer(w);
        csv.write_record(self.headers())?;
        let p = self.schema.features.len();
        let mut row_cells = Vec::with_capacity(p + 1);
        for row in rows {
            if row.x_raw.len() != p {
                return Err(DopeError::Artifact("dse8_decoded_width_mismatch".into()));
            }
            row_cells.clear();
            for (feature, value) in self.schema.features.iter().zip(row.x_raw) {
                row_cells.push(format_cell(&feature.kind, value));
            }
            row_cells.push(format_cell(&self.schema.target.kind, row.y_raw));
            csv.write_record(&row_cells)?;
        }
        csv.flush()?;
        Ok(())
    }
}

/// Pseudo-count of each multiclass tail level: the midpoint of the unobservable
/// `1..SUPPORT_FLOOR_K - 1` support of a level the packet's class table omits.
pub(crate) const TAIL_LEVEL_PSEUDO_COUNT: f64 = SUPPORT_FLOOR_K as f64 / 2.0;
/// Counter-RNG stream of the tail draw (disjoint from the DSE8 decode streams `0..=6`).
const STREAM_TAIL_LEVEL: u64 = 0x7A11;

/// Data-free multiclass tail at decode time.
///
/// The `DSE8` packet never lists a target class below the `k >= 10` support floor, so on
/// its own it can never emit one, and a test row of such a class gets zero synthetic support.
/// The schema section of the same artifact already names every target level, so the decoder
/// may give the omitted levels a small prior that depends only on public quantities: the level
/// list and the packet header's coarse `n_fit`. No row of a tail level is ever read; the packet
/// and its class table are unchanged.
pub(crate) struct TailLevels {
    levels: Vec<usize>,
    p_tail: f64,
}

impl TailLevels {
    /// `None` unless the packet is multiclass and the schema has levels its class table omits.
    pub(crate) fn new(schema_classes: usize, pkt: &Dse8Packet) -> Option<Self> {
        if pkt.header.task_id != 2 || schema_classes < 3 {
            return None;
        }
        let levels: Vec<usize> = (0..schema_classes)
            .filter(|&k| !pkt.card.classes.contains(&(k as i32)))
            .collect();
        if levels.is_empty() {
            return None;
        }
        // `log2_nfit_norm = log2(n_fit) / 12` (saturates at 4,096 rows).
        let n_fit = 2f64
            .powf(12.0 * f64::from(pkt.header.log2_nfit_norm))
            .max(2.0);
        let mass = TAIL_LEVEL_PSEUDO_COUNT * levels.len() as f64;
        Some(Self {
            levels,
            p_tail: mass / (n_fit + mass),
        })
    }

    /// Replace the decoded class by a uniformly drawn tail level with probability `p_tail`.
    pub(crate) fn apply(&self, seed: u64, row: u64, y: f64) -> f64 {
        let u = counter_uniform(seed, row, STREAM_TAIL_LEVEL, 0);
        if u >= self.p_tail {
            return y;
        }
        let k = ((u / self.p_tail) * self.levels.len() as f64) as usize;
        self.levels[k.min(self.levels.len() - 1)] as f64
    }
}

/// Format one raw-unit decoded value (numeric raw value or categorical level index) as a CSV
/// cell, exactly as the served decoder writes it.
pub(crate) fn format_cell(kind: &V7Kind, value: f64) -> String {
    if !value.is_finite() {
        return String::new();
    }
    match kind {
        V7Kind::Real => {
            let v = if value == 0.0 { 0.0 } else { value };
            format!("{v}")
        }
        V7Kind::Integer => {
            let r = value.round();
            format!("{}", if r == 0.0 { 0 } else { r as i64 })
        }
        V7Kind::Categorical(labels) => {
            if labels.is_empty() {
                return String::new();
            }
            let idx = (value.round() as isize).clamp(0, labels.len() as isize - 1) as usize;
            labels[idx].clone()
        }
    }
}
