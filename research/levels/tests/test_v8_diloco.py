"""DiLoCo sync for SingleEncV8 replicas (s3_v8_diloco): averaging, resume, dead replica.

Same checks as the W04 smoke (w04_diloco_smoke.py): exact uniform average (outer lr 1, mu 0), Nesterov
outer step against an fp64 reference, overlap merge keeps post-post steps, coordinator restart is
bit-identical, replica restart never double counts, a dead replica cannot hang a round.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from research.levels.s3_v8_diloco import Coordinator, DiLoCoReplica, float_state

torch.manual_seed(0)



def mk_model(seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    return m


def local_steps(m, opt, n, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        x = torch.randn(32, 16, generator=g)
        y = (x[:, :1] * 2 - x[:, 1:2]).sin()
        loss = torch.nn.functional.mse_loss(m(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return float(loss)


def coord_args(state_dir, reps, lr, mu, timeout=30.0, init=""):
    return argparse.Namespace(state_dir=str(state_dir), replica=reps, init_global=init, outer_lr=lr,
                              outer_momentum=mu, nesterov=True, round_timeout=timeout, poll_s=0.2, max_rounds=0,
                              backoff_rise=0.0, min_outer_lr=0.1,
                              init_from_replica="", init_wait_s=5.0)


def maxdiff(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def setup(root, lr, mu, timeout=30.0):
    root.mkdir(parents=True, exist_ok=True)
    m0 = mk_model(0)
    g0 = root / "G0.pt"
    torch.save({"state": float_state(m0)}, g0)
    reps = [f"A=local:{root}/A", f"B=local:{root}/B"]
    c = Coordinator(coord_args(root / "coord", reps, lr, mu, timeout, str(g0)))
    ms, opts, rs = {}, {}, {}
    for i, n in enumerate("AB"):
        ms[n] = mk_model(10 + i)  # deliberately different start: start() must snap to G0
        opts[n] = torch.optim.AdamW(ms[n].parameters(), lr=1e-2)
        rs[n] = DiLoCoReplica(root / n, n, H=5, poll_every=1, init_wait_s=5)
        rs[n].start(ms[n], None, None, 0)
    return c, ms, opts, rs, float_state(m0)


def t1(root):
    c, ms, opts, rs, G0 = setup(root / "t1", lr=1.0, mu=0.0)
    for n in "AB":
        assert maxdiff(float_state(ms[n]), G0) < 1e-7, "start did not snap to G0"
        local_steps(ms[n], opts[n], 5, seed=ord(n))
        rs[n].after_step(ms[n], None, 5)
        assert rs[n].pending is not None
    LA, LB = rs["A"].pending["snap"], rs["B"].pending["snap"]
    # A keeps training while the coordinator works (overlap)
    local_steps(ms["A"], opts["A"], 3, seed=7)
    LA_now = float_state(ms["A"])
    assert c.run_round(deadline_s=10)
    G1 = c.G
    mean = {k: (LA[k] + LB[k]) / 2 for k in LA}
    err_avg = maxdiff(G1, mean)
    scale = max(float(v.abs().max()) for v in mean.values())
    ev = rs["A"].after_step(ms["A"], None, 8)
    assert ev and ev[0]["mode"] == "merge", ev
    expect = {k: G1[k] + (LA_now[k] - LA[k]) for k in G1}
    err_merge = maxdiff(float_state(ms["A"]), expect)
    assert err_avg < 1e-3 * scale and err_merge < 1e-5, (err_avg, err_merge)
    # Nesterov reference, 3 rounds, fp64
    c2, ms2, opts2, rs2, G0b = setup(root / "t1b", lr=0.7, mu=0.9)
    Gref = {k: v.double() for k, v in G0b.items()}
    mref = {k: torch.zeros_like(v) for k, v in Gref.items()}
    step = 0
    for rnd in range(3):
        snaps = {}
        for n in "AB":
            local_steps(ms2[n], opts2[n], 5, seed=100 * rnd + ord(n))
            rs2[n].after_step(ms2[n], None, step + 5)
            snaps[n] = rs2[n].pending["snap"]
        dq = {}
        for n in "AB":
            d = torch.load(root / "t1b" / n / "outbox" / f"delta_{n}.pt", weights_only=False)["q"]
            dq[n] = {k: v.double() * s for k, (v, s) in d.items()}
        assert c2.run_round(deadline_s=10)
        for k in Gref:
            avg = (dq["A"][k] + dq["B"][k]) / 2
            mref[k] = 0.9 * mref[k] + avg
            Gref[k] = Gref[k] - 0.7 * (avg + 0.9 * mref[k])
        step += 5
        for n in "AB":
            ev = rs2[n].after_step(ms2[n], None, step)
            assert ev and ev[0]["mode"] == "merge" and ev[0]["sync_round"] == rnd + 1, ev
    err_nest = max(float((c2.G[k].double() - Gref[k]).abs().max()) for k in Gref)
    assert err_nest < 1e-5, err_nest
    return {"avg_max_abs_err": err_avg, "avg_rel_err": err_avg / scale, "merge_max_abs_err": err_merge,
            "nesterov_3round_max_abs_err_vs_fp64": err_nest}, (c2, ms2, opts2, rs2, root / "t1b")


def t2(ctx):
    c2, ms2, opts2, rs2, root = ctx
    # uninterrupted copy of the coordinator dir, then run one more round both ways
    shutil.copytree(root / "coord", root / "coord_copy")
    for n in "AB":
        local_steps(ms2[n], opts2[n], 5, seed=900 + ord(n))
        rs2[n].after_step(ms2[n], None, 20)
    a = c2.a
    cA = Coordinator(argparse.Namespace(**{**vars(a), "state_dir": str(root / "coord")}))  # "restart"
    assert cA.round == 3 and maxdiff(cA.m, c2.m) == 0.0 and maxdiff(cA.G, c2.G) == 0.0
    assert cA.run_round(deadline_s=10)
    cB = Coordinator(argparse.Namespace(**{**vars(a), "state_dir": str(root / "coord_copy")}))
    cB.reps = cA.reps
    cB.consumed = dict(c2.consumed)
    assert cB.run_round(deadline_s=10)
    err = maxdiff(cA.G, cB.G)
    assert err == 0.0, err
    # replica resume from its ckpt state
    stA = rs2["A"].state_dict()
    r_new = DiLoCoReplica(root / "A", "A", H=5, poll_every=1, init_wait_s=1)
    m_new = mk_model(99)
    with torch.no_grad():
        for (k, v), (_, w) in zip(m_new.state_dict().items(), ms2["A"].state_dict().items()):
            v.copy_(w)
    evs = r_new.start(m_new, None, stA, 20)
    ok = r_new.anchor_round >= stA["anchor_round"] and r_new.anchor is not None
    applied = [e for e in evs if e.get("event") == "sync_apply"]
    # A had a pending post (seq unresolved) included in round 4 -> snapshot lost -> hard apply, never double count
    assert ok and applied and applied[0]["mode"] == "hard", evs
    return {"coord_restart_round": 3, "coord_resume_vs_uninterrupted_max_abs": err,
            "replica_resume": {"anchor_round_saved": stA["anchor_round"], "anchor_round_after": r_new.anchor_round,
                               "resume_apply_mode": applied[0]["mode"]}}


def t3(root):
    c, ms, opts, rs, G0 = setup(root / "t3", lr=0.7, mu=0.9, timeout=2.0)
    local_steps(ms["A"], opts["A"], 5, seed=1)
    rs["A"].after_step(ms["A"], None, 5)
    LB_anchor = {k: v.clone() for k, v in rs["B"].anchor.items()}
    t = time.time()
    closed = c.run_round(deadline_s=20)
    dt = time.time() - t
    assert closed and dt < 10, (closed, dt)
    meta = json.loads((root / "t3" / "B" / "inbox" / "global_r000001.json").read_text())
    assert meta["missing"] == ["B"] and meta["included"] == {"A": 1}
    # B was "dead": it trained 7 steps, never posted; now it carries all its progress
    local_steps(ms["B"], opts["B"], 7, seed=2)
    LB = float_state(ms["B"])
    ev = rs["B"].after_step(ms["B"], None, 10)
    assert ev and ev[0]["mode"] == "carry", ev
    exp = {k: c.G[k] + (LB[k] - LB_anchor[k]) for k in LB}
    err = maxdiff(float_state(ms["B"]), exp)
    assert err < 1e-6
    # a stale-anchored delta from B must be ignored by the coordinator
    rs["B"].anchor_round = 0
    rs["B"]._post(ms["B"], 11)
    rs["B"].anchor_round = 1
    closed2 = c.run_round(deadline_s=3)
    assert not closed2, "stale delta must not close a round"
    return {"timeout_s": 2.0, "round_closed_after_s": round(dt, 2), "missing": meta["missing"],
            "carry_max_abs_err": err, "stale_delta_ignored": True}




def test_diloco_average_nesterov_merge_and_resume(tmp_path):
    r1, ctx = t1(tmp_path)
    assert r1["avg_rel_err"] < 1e-3 and r1["merge_max_abs_err"] < 1e-5
    assert r1["nesterov_3round_max_abs_err_vs_fp64"] < 1e-5
    r2 = t2(ctx)
    assert r2["coord_resume_vs_uninterrupted_max_abs"] == 0.0
    assert r2["replica_resume"]["resume_apply_mode"] == "hard"


def test_diloco_dead_replica_does_not_hang(tmp_path):
    r3 = t3(tmp_path)
    assert r3["missing"] == ["B"] and r3["round_closed_after_s"] < 10 and r3["stale_delta_ignored"]
