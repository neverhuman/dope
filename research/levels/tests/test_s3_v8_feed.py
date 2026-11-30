"""The V8 trainer runs on factory episodes: real views with fresh splits, FIT-only native tensors."""
from __future__ import annotations

import json

import numpy as np
import pytest

from research.levels import s3_episode_factory as ef
from research.levels.s3_v8_feed import FactoryFeed, feed_start_step
from research.levels.s3_view_builder import ViewConfig
from research.levels.tests.s3_view_fixtures import NARROW

torch = pytest.importorskip("torch")
from research.levels import s3_v8_trainer as tr  # noqa: E402  (needs torch)

SEED = 20261123
FIXTURES = "research.levels.tests.s3_view_fixtures"


def _spec(batch: int):
    return ef.FactorySpec(seed=SEED, corpus=f"{FIXTURES}:make_corpus", sampler=f"{FIXTURES}:make_sampler",
                          sampler_kwargs=dict(NARROW, multilabel_view_prob=0.0, batch_size=batch),
                          view=ViewConfig(emit="raw"), stage="research.levels.s3_episode_factory:native_v8")


def test_feed_serves_deterministic_episodes_for_any_producer_count():
    with FactoryFeed(_spec(6), 6, 2, start_step=1, max_loss_fit=64, max_loss_qry=32) as a:
        first = [a(step, b) for step in (1, 2) for b in range(6)]
        st = a.stats()
    with FactoryFeed(_spec(6), 6, 4, start_step=1, max_loss_fit=64, max_loss_qry=32) as b:
        again = [b(step, i) for step in (1, 2) for i in range(6)]
    for x, y in zip(first, again):
        assert x["packet"] == y["packet"] and x["split_sig"] == y["split_sig"]
        assert np.array_equal(x["X_fit"], y["X_fit"])
    assert all(ep["X_fit"].shape[0] <= 64 and ep["X_qry"].shape[0] <= 32 for ep in first)
    assert st["served"] == 12 and st["substituted"] == 0 and not st["failures"]
    # Twelve episodes in two steps are twelve distinct splits.
    assert len({ep["split_sig"] for ep in first}) == 12


def test_v8_trainer_steps_on_factory_episodes(tmp_path):
    args = tr.parse_args([
        "--out-dir", str(tmp_path), "--steps", "3", "--episodes-per-step", "2", "--d-model", "32",
        "--n-heads", "2", "--n-enc-layers", "1", "--n-dec-layers", "1", "--n-syn", "64", "--save-every", "3",
        "--contrastive-prob", "0", "--seed", "7",
    ])
    with FactoryFeed(_spec(2), 2, 2, start_step=1, max_loss_fit=128, max_loss_qry=64,
                     log_path=tmp_path / "feed.jsonl") as feed:
        result = tr.train_v8(args, episode_provider=feed)
        assert feed.stats()["served"] == 6
    rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3]
    assert all(np.isfinite(r["grad_norm"]) for r in rows)
    assert result["steps_done"] == 3 and (tmp_path / "latest.pt").is_file()


def test_resume_start_counts_accumulated_micro_batches():
    assert feed_start_step(0, 1) == 1 and feed_start_step(0, 4) == 1
    assert feed_start_step(250, 1) == 251
    # 250 optimizer steps of 4 micro-batches used feed steps 1..1000
    assert feed_start_step(250, 4) == 1001
    assert feed_start_step(250, None) == 251


def test_refused_slot_does_not_consume_neighbor():
    feed = FactoryFeed.__new__(FactoryFeed)
    feed._step, feed._slots = 1, {0: "forced_failure", 1: {}}
    with pytest.raises(ef.FactoryError, match="feed_slot_refused"):
        feed(1, 0)


def test_real_slot_quota_and_exhaustion():
    from research.levels.tests.s3_view_fixtures import make_corpus, make_sampler
    from research.levels.s3_counter_sampler import SamplerError

    corpus = make_corpus()
    sampler = make_sampler(corpus, batch_size=4, all_real=True, quotas=(2, 1, 1, 0, 0),
                           multilabel_view_prob=0, max_attempts=1)
    plan = sampler.plan_step(9, 1)
    assert [s.task for s in plan] == ["regression", "regression", "binary", "multiclass"]
    assert all(s.kind == "real" for s in plan)
    with pytest.raises(SamplerError, match="exhausted"):
        sampler.retry(9, plan[0])
    with pytest.raises(SamplerError, match="infeasible"):
        make_sampler(corpus, batch_size=4, all_real=True, quotas=(1, 1, 1, 0, 1))


def test_consumed_uniqueness_and_restore():
    from research.levels.s3_v8_run_state import EpisodeLedger, membership_digest

    digest = membership_digest([1, 2], [3])
    assert digest == membership_digest([2, 1], [3]) != membership_digest([3], [1, 2])
    ep = dict(table_digest="a"*64, view_seed=7, split_sig="0"*16,
              membership_digest=digest, task="binary", family_stem="fixture", kind="real")
    ledger = EpisodeLedger("pinned")
    ledger.consume(ep)
    for changes in ({}, {"view_seed": 8}, {"view_seed": 8, "split_sig": "1"*16},
                    {"membership_digest": "e"*64, "split_sig": "1"*16}):
        resumed = EpisodeLedger("pinned")
        resumed.restore(ledger.snapshot(), 1)
        with pytest.raises(ValueError, match="repeats"):
            resumed.consume(dict(ep, **changes))
    with pytest.raises(ValueError, match="identity or cursor"):
        EpisodeLedger("changed").restore(ledger.snapshot(), 1)


def test_atomic_pair_interruption_and_readonly_milestone(tmp_path):
    from research.levels.s3_v8_run_state import rolling_pair

    def write(step, fail=False):
        with rolling_pair(tmp_path, step) as slot:
            (slot / "latest.pt").write_bytes(str(step).encode())
            if fail:
                raise RuntimeError("injected")
            (slot / "latest_ema.safetensors").write_bytes(str(step).encode())
    write(2000)
    with pytest.raises(RuntimeError, match="injected"):
        write(2001, True)
    for name in ("latest.pt", "latest_ema.safetensors"):
        assert (tmp_path / name).read_bytes() == b"2000"
    write(2001)
    milestone, = (tmp_path / "milestones").glob("k2000-*.safetensors")
    assert milestone.read_bytes() == b"2000" and milestone.stat().st_mode & 0o222 == 0
    assert (tmp_path / "latest_ema.safetensors").read_bytes() == b"2001"


def test_missing_resume_fails(tmp_path):
    args = tr.parse_args(["--out-dir", str(tmp_path), "--resume"])
    with pytest.raises(FileNotFoundError, match="latest.pt"):
        tr.train_v8(args)


def test_crash_before_checkpoint_switch_replays_exact_updates(tmp_path, monkeypatch):
    from research.levels import s3_v8_run_state as state
    from research.levels.s3_v8_priors import sample_v8_prior_episode

    def provider(step, slot):
        ep = sample_v8_prior_episode(np.random.default_rng(step), n_fit=48, n_qry=32)
        ep.update(kind="real", table_digest="b"*64, view_seed=step,
                  split_sig=f"{step:016x}", membership_digest=f"{step:064x}",
                  task="regression", family_stem="fixture")
        return ep

    def run(root, *flags):
        args = tr.parse_args(["--out-dir", str(root), "--steps", "3", "--episodes-per-step", "1",
                              "--grad-accum-steps", "2", "--save-every", "1", "--n-syn", "32",
                              "--d-model", "32", "--n-enc-layers", "1", "--n-dec-layers", "1",
                              "--torch-threads", "1", *flags])
        return tr.train_v8(args, provider, state.EpisodeLedger("fixture"))

    clean, crash = tmp_path / "clean", tmp_path / "crash"
    run(clean)
    run(crash, "--stop-at-step", "1")
    replace = state.os.replace

    def interrupt(src, dst):
        if dst == crash / ".v4-current":
            raise RuntimeError("simulated power loss")
        return replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(state.os, "replace", interrupt)
        with pytest.raises(RuntimeError, match="simulated power loss"):
            run(crash, "--resume")
    assert torch.load(crash / "latest.pt", weights_only=False)["step"] == 1
    run(crash, "--resume")
    a, b = (torch.load(d / "latest.pt", weights_only=False) for d in (clean, crash))
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name])
        assert torch.equal(a["emas"]["0.999"][name], b["emas"]["0.999"][name])
    assert a["counters"] == b["counters"] and b["counters"]["optimizer_steps"] == 3
    assert a["episode_ledger"]["records"] == b["episode_ledger"]["records"]
    assert b["episode_ledger"]["cursor"] == 6


def test_exposure_cap_flag_is_all_real_only(tmp_path):
    from research.levels.s3_v8_feed import main

    for flags in (["--exposure-cap", "6"], ["--all-real", "2", "1", "1", "--exposure-cap", "0"]):
        with pytest.raises(ValueError, match="exposure-cap requires all-real"):
            main(["--arena", str(tmp_path / "arena"), *flags, "--", "--out-dir", str(tmp_path / "run")])


def test_exposure_cap_decides_all_real_feasibility():
    from research.levels.tests.s3_view_fixtures import make_corpus, make_sampler
    from research.levels.s3_counter_sampler import SamplerError

    corpus = make_corpus()
    kw = dict(batch_size=4, all_real=True, quotas=(2, 1, 1, 0, 0), multilabel_view_prob=0, max_attempts=1)
    with pytest.raises(SamplerError, match="infeasible"):
        make_sampler(corpus, exposure_cap=0.5, **kw)
    plan = make_sampler(corpus, exposure_cap=6.0, **kw).plan_step(9, 1)
    assert [s.task for s in plan] == ["regression", "regression", "binary", "multiclass"]


def test_v8_capacity_covers_the_largest_payload_arrays():
    from research.levels.s3_episode_native import v8_capacity

    fit, qry, w = 4096, 1024, 48
    arrays = 4 * fit * w + 4 + 4 * qry * w * 2 + 4 * (fit + qry) + (fit + qry) * w  # X_fit, X_qry, Z_qry, y, masks
    assert v8_capacity(fit, qry) >= arrays + 4 * w * w * 20
    assert v8_capacity(3456, 1024) > 1521958  # measured native_v8 payload that overflowed the old bound
