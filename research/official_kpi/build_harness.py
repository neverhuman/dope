#!/usr/bin/env python3
"""Build the v4c official-test actuarial KPI harness (prereg/PREREG_v4c_actuarial_official_kpi.md, 06ec4d44).

Panel: the v1.2 decision panel (19 families / 42 views) plus the 3 v1.1 descriptive views, each
scored on its OFFICIAL-TEST split. Generator FIT rows (role A), the real twin (B) and the spare
real role (C) come only from OFFICIAL-TRAIN rows of the same view; the auditor test role (T)
comes only from OFFICIAL-TEST rows. CONFIRM-protected fam_ausprivauto / fam_usprivauto are
refused.

Steps (no scoring here, no model weights needed):
  1. Verify the frozen split registries against the prereg hashes and every CSV against its
     registry hash.
  2. Encode train.csv + test.csv of each view JOINTLY with the v1.1/v1.2 panel encoder rules
     (encode_corpus.parse_csv_to_arrays / decode_task / compute_dup_groups, 8,192-row cap per
     file with the file-seeded draw), so a category code or class index means the same thing in
     the train and test blocks. Table layout: official-train rows first, official-test rows after.
  3. Pack two flat-corpus arenas with identical dataset hashes: TRAIN-ONLY (planning) and
     TRAIN+TEST (scoring).
  4. `dope_kpi plan` (tier full, data seeds 33-36, the v1.2 decision seeds the prereg replaces)
     on the TRAIN-ONLY arena gives A/B/C and the column views by the standard role rule.
  5. T is replaced by official-test rows: the test-block duplicate groups that do not occur
     anywhere in the train block, up to T_MAX_GROUPS=2000 groups drawn by a seed derived from
     (panel sha, dataset hash, data seed) -- the same group cap as the standard role rule.
  6. Leakage gate (asserted, the build fails otherwise): A/B/C rows are official-train rows,
     T rows are official-test rows, no T duplicate group (feature-identical row) occurs in A, B
     or C, and no exact (X, y) T row occurs in A, B or C.
"""
from __future__ import annotations

import csv, hashlib, io, json, shutil, subprocess, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ubuntu/dope-data/public-suite-v1/reports/scripts")
import encode_corpus as ec  # noqa: E402  (v1.1/v1.2 panel encoder)

OFF = Path("/mnt/jope-archive/dope_v4/v4c_official")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/jope-archive/dope_v4/eval/v4c_official_kpi")
KPI = "/home/ubuntu/dope/.agent/reports/v3-train/kpi-stage/v3-bin/dope_kpi"
DOPE_CWD = str(Path(__file__).resolve().parents[2])
REG_SHA = {"cas_official_splits.json": "b4e586574eea9c6a9705e579320a0b9e11d3e46dc7d087f94a7b63cc39dea12f",
           "v11_official_splits.json": "0e54a73edb2c4ac38625cf8495d4d37991b66452bfd637823574e6cb95c51760"}
DISJOINT_SHA = {"disjoint_receipt.json": "2dc373fa5052556f11cd3090928b7834d7dc026d409db9609327ab65457e0b25",
                "family_disjoint_receipt.json": "da98205effe521eac4b29fa080a222659bb44f84346f11b59a2d3be8ca576dc9"}
FORBID = {"fam_ausprivauto", "fam_usprivauto"}
SEEDS = "33,34,35,36"
T_MAX_GROUPS = 2000
HEADLINE_MIN = 200
MIN_ROLE_ROWS = 16
CAP = ec.MAX_STORE_ROWS  # 8192, as the v1.1/v1.2 panels
NA = ("", "nan", "na", "null", "none", "?")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fsha(p) -> str:
    return sha(Path(p).read_bytes())


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def wjl(p, rows):
    Path(p).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def read_rows(raw: bytes):
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8", errors="replace"))))
    return rows[0], [r for r in rows[1:] if r and len(r) >= 2]


def cap_rows(rows, raw: bytes):
    """encode_corpus.parse_csv_to_arrays row filter + file-seeded 8,192 cap, applied per file."""
    ncols = len(rows[0])
    rows = [r for r in rows if len(r) == ncols]
    if len(rows) > CAP:
        rng = np.random.default_rng(int(hashlib.sha256(raw[:4096]).hexdigest()[:8], 16))
        idx = np.sort(rng.choice(len(rows), size=CAP, replace=False))
        rows = [rows[i] for i in idx]
    return rows


def encode_rows(rows):
    """encode_corpus.parse_csv_to_arrays encoding (fast numeric path, else per-column numeric/code),
    run once over train+test rows so codes are shared. Returns X, y, keep-mask (valid y)."""
    n = len(rows)
    ncols = len(rows[0])
    try:
        arr = np.asarray(rows, dtype=np.float32)
        X, y = arr[:, :-1], arr[:, -1]
        if X.shape[1] > ec.MAX_STORE_COLS:
            X = X[:, :ec.MAX_STORE_COLS]
    except (ValueError, TypeError):
        p_raw = min(ncols - 1, ec.MAX_STORE_COLS)
        X = np.empty((n, p_raw), dtype=np.float32)
        for j in range(p_raw):
            col = [rows[i][j].strip() for i in range(n)]
            vals = np.full(n, np.nan, dtype=np.float32)
            num_ok = non_empty = 0
            for i, v in enumerate(col):
                if v.lower() in NA:
                    continue
                non_empty += 1
                try:
                    f = float(v)
                    if np.isfinite(f):
                        vals[i] = f
                        num_ok += 1
                except ValueError:
                    pass
            if non_empty > 0 and num_ok >= 0.8 * non_empty:
                X[:, j] = vals
            else:
                vocab: dict[str, int] = {}
                for i, v in enumerate(col):
                    if v.lower() in NA:
                        vals[i] = np.nan
                    else:
                        vals[i] = float(vocab.setdefault(v, len(vocab)))
                X[:, j] = vals
        y_col = [rows[i][-1].strip() for i in range(n)]
        y = np.full(n, np.nan, dtype=np.float32)
        num_ok = 0
        for i, v in enumerate(y_col):
            try:
                f = float(v)
                if np.isfinite(f):
                    y[i] = f
                    num_ok += 1
            except ValueError:
                pass
        if num_ok < 0.8 * n:
            vocab_y: dict[str, int] = {}
            for i, v in enumerate(y_col):
                y[i] = float(vocab_y.setdefault(v, len(vocab_y)))
    keep = np.isfinite(y)
    return X, y, keep


def row_keys(X, y=None):
    q = np.nan_to_num(np.round(X.astype(np.float32), 5), nan=-99999.0)
    if y is not None:
        q = np.concatenate([q, np.round(y.astype(np.float32), 5)[:, None]], axis=1)
    return [r.tobytes() for r in q]


def load_views():
    views = []
    reg = {}
    for name, want in REG_SHA.items():
        p = OFF / name
        got = fsha(p)
        assert got == want, f"registry {name} sha {got} != prereg {want}"
        reg[name] = got
        for v in json.loads(p.read_text())["views"]:
            v = dict(v)
            v["registry"] = name
            if name == "cas_official_splits.json":
                v["panel_role"] = "decision" if v.get("in_v1_2_decision_panel") else "excluded"
            else:
                v["panel_role"] = "descriptive" if v.get("role") == "descriptive" else "decision"
            views.append(v)
    assert not ({v["family_id"] for v in views} & FORBID), "CONFIRM-protected family in a registry"
    return views, reg


def train_after():
    """Official-train CSVs were disjointed after the registries were frozen (prereg 1); the receipts
    (hash-pinned in the prereg) give the final official-train row count per view."""
    for name, want in DISJOINT_SHA.items():
        assert fsha(OFF / name) == want, f"{name} does not match the prereg hash"
    fam = json.loads((OFF / "family_disjoint_receipt.json").read_text())
    return {r["view_id"]: r["n_train_after"] for r in fam["views"]}


def encode_view(v, n_after):
    d = OFF / "csv" / v["view_id"]
    tr_raw, te_raw = (d / "train.csv").read_bytes(), (d / "test.csv").read_bytes()
    if v.get("test_sha256"):  # official-test CSVs are never modified (prereg 1)
        assert sha(te_raw) == v["test_sha256"], f"{v['view_id']} official-test sha mismatch"
    h_tr, r_tr = read_rows(tr_raw)
    h_te, r_te = read_rows(te_raw)
    assert len(r_tr) == n_after[v["view_id"]], f"{v['view_id']} official-train rows {len(r_tr)} != receipt {n_after[v['view_id']]}"
    if v.get("n_test"):
        assert len(r_te) == v["n_test"], f"{v['view_id']} official-test rows {len(r_te)} != registry {v['n_test']}"
    assert h_tr == h_te, f"{v['view_id']} train/test headers differ"
    if v.get("target_col"):
        assert h_tr[-1] in (v["target_col"], "__target__"), f"{v['view_id']} target is not the last column"
    if v["family_id"] == "fam_euhealth":
        assert "group" not in h_tr[:-1], "euhealth split label must not be a feature (prereg 2)"
    r_tr, r_te = cap_rows(r_tr, tr_raw), cap_rows(r_te, te_raw)
    assert len(r_tr[0]) == len(r_te[0])
    X, y, keep = encode_rows(r_tr + r_te)
    origin = np.array([0] * len(r_tr) + [1] * len(r_te), dtype=np.int8)
    X, y, origin = X[keep], y[keep], origin[keep]
    dec = ec.decode_task(v["task"], y, {})
    assert dec is not None, f"{v['view_id']} decode failed"
    task, k, y = dec
    order = np.argsort(origin, kind="stable")  # train first (already, kept for safety)
    X, y, origin = X[order], y[order], origin[order]
    n_tr = int((origin == 0).sum())
    return dict(X=X, y=y.astype(np.float32), n_train=n_tr, n_test=int(len(y) - n_tr), task=task, k=int(k),
                tr_sha=sha(tr_raw), te_sha=sha(te_raw), header=h_tr)


def pack(corpus, arena):
    if (arena / "META.json").is_file():
        shutil.rmtree(arena)  # rebuilt from the corpus each time (derived, not evidence)
    subprocess.run([sys.executable, "-m", "research.levels.s3_flat_corpus", "pack", "--corpus", str(corpus), "--out", str(arena)],
                   cwd=DOPE_CWD, check=True)
    subprocess.run([sys.executable, "-m", "research.levels.s3_flat_corpus", "verify", "--arena", str(arena)], cwd=DOPE_CWD, check=True)


def tseed(panel_sha, dh, data_seed):
    return int(sha(f"dope.v4c-official-T/v1\0{panel_sha}\0{dh}\0{data_seed}".encode())[:16], 16)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    views, reg = load_views()
    use = [v for v in views if v["panel_role"] in ("decision", "descriptive")]
    dec_v = [v for v in use if v["panel_role"] == "decision"]
    des_v = [v for v in use if v["panel_role"] == "descriptive"]
    assert len(dec_v) == 42 and len({v["family_id"] for v in dec_v}) == 19, (len(dec_v), len({v["family_id"] for v in dec_v}))
    assert len(des_v) == 3, len(des_v)
    c_tr, c_all = OUT / "corpus_train_only", OUT / "corpus_train_test"
    for c in (c_tr, c_all):
        (c / "tables").mkdir(parents=True, exist_ok=True)
    man_tr, man_all, fams, info = [], [], [], {}
    n_after = train_after()
    for v in use:
        e = encode_view(v, n_after)
        if v["panel_role"] == "decision":  # v1.2 decision-panel floor; descriptive views are reported as they are
            assert e["X"].shape[1] >= 3, f"{v['view_id']} below the 3-feature floor"
        dh = sha(f"v4c-official:{v['view_id']}:{e['tr_sha']}:{e['te_sha']}".encode())[:16]
        X, y, n_tr = e["X"], e["y"], e["n_train"]
        dup_all = ec.compute_dup_groups(X).astype(np.int32)
        dup_tr = ec.compute_dup_groups(X[:n_tr]).astype(np.int32)
        npz = f"tables/{dh}.npz"
        np.savez_compressed(c_tr / npz, X=X[:n_tr], y=y[:n_tr], dup_groups=dup_tr)
        np.savez_compressed(c_all / npz, X=X, y=y, dup_groups=dup_all)
        base = {"canonical_sha256": sha((e["tr_sha"] + e["te_sha"]).encode()), "dataset_hash": dh, "family_stem": v["view_id"],
                "n_classes": e["k"], "n_features": int(X.shape[1]), "npz_relpath": npz, "raw_task": v["task"], "split": "val", "task": e["task"]}
        man_tr.append({**base, "n_rows": n_tr})
        man_all.append({**base, "n_rows": int(len(y))})
        fams.append({"canon_stem": v["view_id"], "dataset_hash": dh, "evidence": "prereg_v4c_actuarial_official_kpi_06ec4d44",
                     "family_id": "lf-" + v["family_id"], "split": "val", "task": e["task"]})
        info[dh] = {"view_id": v["view_id"], "family_id": v["family_id"], "panel_role": v["panel_role"], "registry": v["registry"],
                    "split_kind": v.get("split_kind"), "task": e["task"], "n_classes": e["k"], "features": int(X.shape[1]),
                    "n_train_rows": n_tr, "n_test_rows": e["n_test"], "train_csv_sha256": e["tr_sha"], "test_csv_sha256": e["te_sha"],
                    "_dup_all": dup_all, "_X": X, "_y": y}
        print("encoded", v["view_id"], e["task"], X.shape, "train", n_tr, "test", e["n_test"], flush=True)
    wjl(c_tr / "manifest.jsonl", man_tr)
    wjl(c_all / "manifest.jsonl", man_all)
    fam_p = OUT / "families.jsonl"
    wjl(fam_p, fams)
    a_tr, a_all = OUT / "arena_train_only", OUT / "arena_train_test"
    pack(c_tr, a_tr)
    pack(c_all, a_all)

    receipt = {"schema": "dope.v4c-official-kpi-harness/v1", "prereg": "prereg/PREREG_v4c_actuarial_official_kpi.md@06ec4d44",
               "registries": reg, "disjoint_receipts": DISJOINT_SHA, "data_seeds": SEEDS, "t_max_groups": T_MAX_GROUPS, "encoder": "encode_corpus (v1.1/v1.2 panel rules), joint train+test vocab, 8192-row cap per file",
               "arena_train_only": str(a_tr), "arena_train_only_meta_sha256": fsha(a_tr / "META.json"),
               "arena_train_test": str(a_all), "arena_train_test_meta_sha256": fsha(a_all / "META.json"),
               "families_jsonl_sha256": fsha(fam_p), "panels": {}}
    for pname, pv in (("official_decision_v1_2", dec_v), ("official_descriptive_v1_1", des_v)):
        rd = OUT / pname
        rd.mkdir(exist_ok=True)
        dsets = []
        for m in man_tr:
            i = info[m["dataset_hash"]]
            if i["panel_role"] != ("decision" if pname.startswith("official_decision") else "descriptive"):
                continue
            dsets.append({"dataset_id": m["dataset_hash"], "family_id": "lf-" + i["family_id"], "features": m["n_features"], "group_column": None,
                          "rows": m["n_rows"], "source_sha256": m["canonical_sha256"], "target_column": "__target__", "task": m["task"], "time_column": None})
        panel = {"panel_id": pname, "protocol": "dope-fidelity/v3", "role": "development", "datasets": dsets}
        pp = rd / f"{pname}.panel.json"
        pp.write_text(json.dumps(panel, indent=2, sort_keys=True) + "\n")
        fam_sub = rd / "families.jsonl"
        wjl(fam_sub, [f for f in fams if f["dataset_hash"] in {d["dataset_id"] for d in dsets}])
        plan_p = rd / "plan_train_only.jsonl.txt"  # not named schedule*.jsonl: the run dir holds exactly one schedule
        subprocess.run([KPI, "plan", "--arena", str(a_tr), "--panel", str(pp), "--families", str(fam_p), "--tier", "full",
                        "--data-seeds", SEEDS, "--out", str(plan_p), "--threads", "8"], check=True)
        cells, stats = [], {"cells": 0, "supported": 0, "headline": 0, "t_rows": 0, "test_groups_shared_with_train_excluded": {}}
        for c in jl(plan_p):
            dh = c["dataset_hash"]
            i = info[dh]
            n_tr, dup = i["n_train_rows"], i["_dup_all"]
            train_groups = set(dup[:n_tr].tolist())
            test_rows = np.arange(n_tr, len(dup))
            shared = {g for g in set(dup[n_tr:].tolist()) if g in train_groups}
            stats["test_groups_shared_with_train_excluded"][i["view_id"]] = len(shared)
            if c["status"] == "ok":
                groups = sorted({int(g) for g in dup[n_tr:].tolist()} - shared)
                if len(groups) > T_MAX_GROUPS:
                    rng = np.random.default_rng(tseed(c["panel_sha256"], dh, c["data_seed"]))
                    groups = sorted(rng.choice(groups, size=T_MAX_GROUPS, replace=False).tolist())
                gset = set(groups)
                t = [int(r) for r in test_rows if int(dup[r]) in gset]
                a, b, cc = c["a_idx"], c["b_idx"], c["c_idx"]
                # ---- leakage gate ------------------------------------------------------------
                assert all(r < n_tr for r in a + b + cc), f"{dh}: a fit/real role row is not official-train"
                assert all(r >= n_tr for r in t), f"{dh}: a T row is not official-test"
                fit_groups = {int(dup[r]) for r in a + b + cc}
                assert not (fit_groups & gset), f"{dh}: a T duplicate group occurs in A/B/C"
                Xf, yf = i["_X"], i["_y"]
                fit_keys = set(row_keys(Xf[a + b + cc], yf[a + b + cc]))
                assert not (fit_keys & set(row_keys(Xf[t], yf[t]))), f"{dh}: an exact official-test row occurs in A/B/C"
                ab_groups = min(len({int(dup[r]) for r in a}), len({int(dup[r]) for r in b}))
                ok = len(a) >= MIN_ROLE_ROWS and len(t) >= MIN_ROLE_ROWS
                c["t_idx"] = t if ok else []
                if not ok:
                    c["a_idx"], c["b_idx"], c["c_idx"], c["status"] = [], [], [], "unsupported"
                c["stratum"] = "headline" if ok and ab_groups >= HEADLINE_MIN and len(groups) >= HEADLINE_MIN else "small_n"
            cells.append(c)
            stats["cells"] += 1
            stats["supported"] += c["status"] == "ok"
            stats["headline"] += c["stratum"] == "headline"
            stats["t_rows"] += len(c["t_idx"])
        assert not ({c["family_id"] for c in cells} & {"lf-" + f for f in FORBID})
        sp = rd / f"schedule-{pname}.jsonl"
        wjl(sp, cells)
        receipt["panels"][pname] = {"run_dir": str(rd), "panel_sha256": fsha(pp), "plan_train_only_sha256": fsha(plan_p),
                                    "schedule": str(sp), "schedule_sha256": fsha(sp), "views": len(dsets),
                                    "families": sorted({d["family_id"] for d in dsets}), **stats,
                                    "views_detail": [{k: v for k, v in info[d["dataset_id"]].items() if not k.startswith("_")} | {"dataset_hash": d["dataset_id"]} for d in dsets]}
        print(pname, json.dumps({k: v for k, v in stats.items() if k != "test_groups_shared_with_train_excluded"}), flush=True)
    receipt["leakage_gate"] = "PASS (asserted per cell: A/B/C official-train only, T official-test only, no shared duplicate group, no exact (X,y) row)"
    (OUT / "HARNESS_RECEIPT.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print("HARNESS_OK", fsha(OUT / "HARNESS_RECEIPT.json"))


if __name__ == "__main__":
    main()
