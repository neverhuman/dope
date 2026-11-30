"""Content-level near-copy gate between a training arena and the evaluation pools (DEV/CONFIRM, held-out).

Ids and names are not enough: the v4 manifest admitted 4 catalog tables that are 100% row copies of DEV
panel tables under different dataset ids. This gate compares content. A training table is a near-copy of a
forbidden table when either
  * column signatures: >= max(3, 60%) of its fingerprinted columns (>= 8 distinct values; quantiles
    5/25/50/75/95 + mean at 3 significant digits) equal columns of that one forbidden table, or
  * rows: with the same column count, >= 20% (and >= 10) of the forbidden table's rows (rounded to 5
    decimals) occur verbatim in the training table.

``--symmetric`` (for screening an evaluation panel against the training stores, i.e. the gate in reverse)
counts the row rule against the smaller of the two tables, so a panel table that sits inside a larger
training table is caught too. ``check`` writes ``<arena>/NEARCOPY_GATE.json``. All-real training (``s3_v8_feed --all-real``) refuses an
arena without a PASS receipt bound to the arena's index checksum (see ``require``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np

SCHEMA = "dope.nearcopy-gate/v1"
RECEIPT = "NEARCOPY_GATE.json"
COL_SHARE, COL_MIN, ROW_SHARE, ROW_MIN, MIN_DISTINCT = 0.6, 3, 0.2, 10, 8


class GateError(ValueError):
    pass


def _tables(arena: Path, mode: str) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
    """(index row, X) for each table; ``mode`` 'nontrain' keeps split != train, 'all' keeps everything."""
    rows = [json.loads(line) for line in (arena / "index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    x = np.memmap(arena / "X.f32", dtype=np.float32, mode="r")
    for r in rows:
        if mode == "nontrain" and r.get("split", "train") == "train":
            continue
        n, p, off = int(r["n_rows"]), int(r["n_cols"]), int(r["x_off"])
        yield r, np.asarray(x[off: off + n * p]).reshape(n, p)


def column_signatures(x: np.ndarray) -> set[tuple[float, ...]]:
    out = set()
    for j in range(x.shape[1]):
        c = x[:, j].astype(np.float64)
        c = c[np.isfinite(c)]
        if c.size < MIN_DISTINCT or np.unique(c[:4096]).size < MIN_DISTINCT:
            continue
        q = np.quantile(c, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() + [float(c.mean())]
        out.add(tuple(float(f"{v:.3g}") for v in q))
    return out


def row_hashes(x: np.ndarray) -> set[bytes]:
    r = np.round(x.astype(np.float64), 5)
    r[~np.isfinite(r)] = np.nan
    return {hashlib.blake2b(row.tobytes(), digest_size=12).digest() for row in r}


def screen(arena: str | Path, forbidden: list[tuple[str, str]], symmetric: bool = False) -> dict[str, Any]:
    """Screen every table of ``arena`` against the forbidden arenas; returns the receipt (not written)."""
    root = Path(arena)
    shapes = {int(json.loads(line)["n_cols"]) for line in (root / "index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    by_sig: dict[tuple[float, ...], set[str]] = {}
    by_shape: dict[int, list[tuple[str, set[bytes]]]] = {}
    sources = []
    for path, mode in forbidden:
        if mode not in ("all", "nontrain"):
            raise GateError(f"nearcopy_mode:{mode}")
        meta = json.loads((Path(path) / "META.json").read_text(encoding="utf-8"))
        n = 0
        for r, x in _tables(Path(path), mode):
            name = f"{Path(path).name}:{r['dataset_hash']}"
            for s in column_signatures(x):
                by_sig.setdefault(s, set()).add(name)
            if x.shape[1] in shapes:  # the row rule only compares tables with the same column count
                by_shape.setdefault(x.shape[1], []).append((name, row_hashes(x)))
            n += 1
        sources.append({"arena": str(path), "mode": mode, "index_sha256": meta["index_sha256"], "tables": n})
    if not sources or not any(s["tables"] for s in sources):
        raise GateError("nearcopy_no_forbidden_tables")
    flagged, screened = [], 0
    for r, x in _tables(root, "all"):
        screened += 1
        sig = column_signatures(x)
        hits: dict[str, int] = {}
        for s in sig:
            for name in by_sig.get(s, ()):
                hits[name] = hits.get(name, 0) + 1
        why = None
        if hits:
            name, k = max(hits.items(), key=lambda t: (t[1], t[0]))
            if k >= max(COL_MIN, COL_SHARE * len(sig)):
                why = {"rule": "columns", "match": name, "cols_matched": k, "cols": len(sig)}
        if why is None and x.shape[1] in by_shape:
            mine = row_hashes(x)
            for name, theirs in by_shape[x.shape[1]]:
                k = len(mine & theirs)
                base = min(len(theirs), len(mine)) if symmetric else len(theirs)
                if k >= ROW_MIN and k >= ROW_SHARE * base:
                    why = {"rule": "rows", "match": name, "rows_matched": k, "rows": len(theirs)}
                    break
        if why:
            flagged.append({"table_id": r["table_id"], "dataset_hash": r["dataset_hash"], "family_stem": r["family_stem"], **why})
    meta = json.loads((root / "META.json").read_text(encoding="utf-8"))
    return {"schema": SCHEMA, "arena_index_sha256": meta["index_sha256"], "tables_screened": screened,
            "forbidden": sources, "rules": {"col_share": COL_SHARE, "col_min": COL_MIN, "row_share": ROW_SHARE,
                                            "row_min": ROW_MIN, "min_distinct": MIN_DISTINCT},
            "row_rule": "share_of_smaller_table" if symmetric else "share_of_forbidden_table",
            "flagged": flagged, "status": "PASS" if not flagged else "FAIL"}


def require(arena: str | Path, meta: dict[str, Any]) -> dict[str, Any]:
    """The arena's PASS receipt, bound to ``meta['index_sha256']``; raises GateError otherwise."""
    p = Path(arena) / RECEIPT
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GateError("nearcopy_gate_missing") from exc
    if rec.get("schema") != SCHEMA or rec.get("status") != "PASS" or not rec.get("forbidden"):
        raise GateError("nearcopy_gate_not_pass")
    if rec.get("arena_index_sha256") != meta.get("index_sha256"):
        raise GateError("nearcopy_gate_stale")
    if rec.get("rules") != {"col_share": COL_SHARE, "col_min": COL_MIN, "row_share": ROW_SHARE,
                            "row_min": ROW_MIN, "min_distinct": MIN_DISTINCT}:
        raise GateError("nearcopy_gate_rules")
    return {"receipt_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "forbidden": [(s["arena"], s["mode"], s["index_sha256"]) for s in rec["forbidden"]]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="screen an arena and write NEARCOPY_GATE.json into it")
    c.add_argument("--arena", required=True)
    c.add_argument("--forbidden", action="append", required=True, metavar="ARENA[:all|:nontrain]",
                   help="evaluation pool arena; ':nontrain' keeps only split != train tables (default 'all')")
    c.add_argument("--symmetric", action="store_true",
                   help="row rule against the smaller table (screen an evaluation panel against training stores)")
    a = ap.parse_args(argv)
    forb = []
    for item in a.forbidden:
        path, _, mode = item.partition(":")
        forb.append((path, mode or "all"))
    rec = screen(a.arena, forb, symmetric=a.symmetric)
    (Path(a.arena) / RECEIPT).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: (len(v) if k == "flagged" else v) for k, v in rec.items() if k != "rules"}))
    return 0 if rec["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
