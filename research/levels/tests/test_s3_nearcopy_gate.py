"""Near-copy gate: content copies of evaluation tables are caught under any id, and all-real runs need a PASS receipt."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from research.levels import s3_nearcopy_gate as g


def _arena(root: Path, tables: list[tuple[str, np.ndarray, str]]) -> Path:
    root.mkdir(parents=True)
    x_parts, rows, off, roff = [], [], 0, 0
    for i, (h, x, split) in enumerate(tables):
        x = np.asarray(x, dtype=np.float32)
        rows.append({"dataset_hash": h, "family_stem": h, "table_id": i, "n_rows": x.shape[0], "n_cols": x.shape[1],
                     "x_off": off, "row_off": roff, "split": split, "task": "regression", "n_classes": 0})
        x_parts.append(x.ravel()); off += x.size; roff += x.shape[0]
    np.concatenate(x_parts).astype(np.float32).tofile(root / "X.f32")
    (root / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (root / "META.json").write_text(json.dumps({"index_sha256": f"idx-{root.name}"}), encoding="utf-8")
    return root


def test_copies_are_flagged_under_new_ids_and_clean_tables_pass(tmp_path):
    rng = np.random.default_rng(0)
    dev = rng.normal(size=(200, 6))
    pool = _arena(tmp_path / "pool", [("dev1", dev, "val"), ("trainonly", rng.normal(size=(50, 3)), "train")])
    sub = dev[rng.permutation(200)[:120]]  # 60% of the DEV rows, shuffled, new id
    arena = _arena(tmp_path / "arena", [("copy_new_id", dev[::-1].copy(), "train"), ("rows_subset", sub, "train"),
                                        ("clean", rng.normal(loc=5, size=(80, 6)), "train")])
    rec = g.screen(arena, [(str(pool), "nontrain")])
    flagged = {f["dataset_hash"] for f in rec["flagged"]}
    assert flagged == {"copy_new_id", "rows_subset"} and rec["status"] == "FAIL"
    assert rec["forbidden"][0]["tables"] == 1  # the train-split pool table is not forbidden


def test_require_binds_to_index_and_status(tmp_path):
    rng = np.random.default_rng(1)
    pool = _arena(tmp_path / "pool", [("dev1", rng.normal(size=(60, 4)), "val")])
    arena = _arena(tmp_path / "arena", [("clean", rng.normal(loc=9, size=(60, 4)), "train")])
    with pytest.raises(g.GateError, match="missing"):
        g.require(arena, {"index_sha256": "idx-arena"})
    assert g.main(["check", "--arena", str(arena), "--forbidden", f"{pool}:nontrain"]) == 0
    assert g.require(arena, {"index_sha256": "idx-arena"})["receipt_sha256"]
    with pytest.raises(g.GateError, match="stale"):
        g.require(arena, {"index_sha256": "other"})
    rec = json.loads((arena / g.RECEIPT).read_text())
    rec["status"] = "FAIL"; (arena / g.RECEIPT).write_text(json.dumps(rec))
    with pytest.raises(g.GateError, match="not_pass"):
        g.require(arena, {"index_sha256": "idx-arena"})
    with pytest.raises(g.GateError, match="no_forbidden"):
        g.screen(arena, [(str(pool), "all")][:0])


def test_symmetric_catches_a_panel_table_inside_a_larger_training_table(tmp_path):
    rng = np.random.default_rng(2)
    big = rng.normal(size=(1000, 5))
    train = _arena(tmp_path / "train", [("big", big, "train")])
    panel = _arena(tmp_path / "panel", [("inside", big[:100].copy(), "val"), ("fresh", rng.normal(loc=7, size=(100, 5)), "val")])
    # 100 of the 1,000 training rows = 10% of the larger table: the training-direction rule does not fire ...
    assert g.screen(panel, [(str(train), "all")])["status"] == "PASS"
    # ... the reverse (panel) check counts against the smaller table and does.
    rec = g.screen(panel, [(str(train), "all")], symmetric=True)
    assert {f["dataset_hash"] for f in rec["flagged"]} == {"inside"} and rec["row_rule"] == "share_of_smaller_table"
