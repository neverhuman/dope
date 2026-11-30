"""All-real coverage (v4b): family visit weights, prefix upweights and redraw on exhaustion."""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from research.levels.s3_counter_sampler import TASKS, CorpusIndex, CounterSampler, SamplerConfig, SamplerError
from research.levels.s3_v8_feed import coverage_options
from research.levels.tests.test_s3_counter_sampler import _rows

SEED = 20261130


@pytest.fixture(scope="module")
def root():
    with tempfile.TemporaryDirectory(prefix="dope-v4b-") as tmp:
        with open(Path(tmp) / "index.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in _rows())
        yield Path(tmp)


def _cfg(root: Path, **kw) -> SamplerConfig:
    return SamplerConfig(batch_size=8, quotas=(5, 2, 1, 0, 0), all_real=True, exposure_cap=6.0, arena=str(root), **kw)


def _seen(sampler: CounterSampler, steps: int) -> dict[int, int]:
    seen: dict[int, int] = {}
    for step in range(steps):
        for spec in sampler.plan_step(SEED, step):
            seen[spec.table_id] = seen.get(spec.table_id, 0) + 1
    return seen


def _family_tables(index: CorpusIndex, stem: str) -> set[int]:
    return {int(t) for t in index.eligible if str(index.family_ids[index.table_family[t]]).startswith(stem)}


def test_weights_off_keeps_the_plan_and_power_zero_is_identity(root):
    index = CorpusIndex.load(root)
    base, same = CounterSampler(index, _cfg(root)), CounterSampler(index, _cfg(root, family_weight_power=0.0))
    assert all(base.plan_step(SEED, t) == same.plan_step(SEED, t) for t in range(300))
    assert all(s.vfam is None for s in base.strata)


def test_square_root_weights_show_every_table_of_a_large_family(root):
    index = CorpusIndex.load(root)
    big = _family_tables(index, "lineage_big_b")  # 55 binary tables in one family
    assert len(big) == 55
    plain, weighted = CounterSampler(index, _cfg(root)), CounterSampler(index, _cfg(root, family_weight_power=0.5))
    s = weighted.strata[TASKS.index("binary")]
    fam = int(index.table_family[next(iter(big))])
    assert int(s.vmult[fam]) == 8 and int((s.vfam == fam).sum()) == 8
    steps = -(-7 * s.size // s.quota)  # ceil(55 / 8) = 7 weighted epochs
    seen_plain, seen_w = _seen(plain, steps), _seen(weighted, steps)
    assert len(big & set(seen_w)) == 55 > 2 * len(big & set(seen_plain))
    # Singleton families keep one visit per epoch, and every planned table matches its stratum task.
    assert int(s.vmult[s.vfam].min()) == 1
    for step in range(50):
        for spec in weighted.plan_step(SEED, step):
            assert spec.task in (TASKS[int(index.task[spec.table_id])], "multilabel")


def test_prefix_upweight_multiplies_visits_and_is_validated(root):
    index = CorpusIndex.load(root)
    up = CounterSampler(index, _cfg(root, family_upweights=(("openml_src", 4.0),)))
    reg = up.strata[TASKS.index("regression")]
    fams = {int(index.table_family[t]) for t in _family_tables(index, "openml_src") if int(index.task[t]) == 0}
    assert fams and all(int(reg.vmult[f]) == 4 for f in fams)
    with pytest.raises(SamplerError, match="family_weights"):
        CounterSampler(index, _cfg(root, family_upweights=(("x", 0.0),)))
    with pytest.raises(SamplerError, match="family_weights"):
        CounterSampler(index, dataclasses.replace(_cfg(root, family_weight_power=0.5), all_real=False,
                                                  quotas=SamplerConfig().quotas, batch_size=64))


def test_redraw_replaces_an_exhausted_table_with_another_of_the_same_task(root):
    index = CorpusIndex.load(root)
    strict, redraw = CounterSampler(index, _cfg(root)), CounterSampler(index, _cfg(root, redraw_on_exhaust=True))
    spec = next(s for s in strict.plan_step(SEED, 3) if s.stratum == "regression")
    a, b = spec, spec
    for _ in range(strict.cfg.max_attempts - 1):
        a, b = strict.retry(SEED, a), redraw.retry(SEED, b)
        assert a == b and a.table_id == spec.table_id
    with pytest.raises(SamplerError, match="all_real_slot_exhausted"):
        strict.retry(SEED, a)
    tables = set()
    for _ in range(redraw.cfg.max_redraws):
        b = redraw.retry(SEED, b)
        assert b.kind == "real" and b.stratum == "regression" and int(index.task[b.table_id]) == 0
        assert b.n_fit >= 16 and b.attempt >= redraw.cfg.max_attempts
        tables.add(b.table_id)
    assert len(tables) > 1
    with pytest.raises(SamplerError, match="all_real_slot_exhausted"):
        redraw.retry(SEED, b)


def _ns(**kw) -> argparse.Namespace:
    base = dict(family_weight_power=None, family_upweight=[], max_family_visits=None, redraw_on_exhaust=False,
                family_weight_basis="")
    base.update(kw)
    return argparse.Namespace(**base)


def test_feed_coverage_flags_parse_and_validate():
    assert coverage_options(_ns()) == {}
    got = coverage_options(_ns(family_weight_power=0.5, family_upweight=["actuarial:=6", "a=b=2"],
                               max_family_visits=32, redraw_on_exhaust=True))
    assert got == {"family_weight_power": 0.5, "family_upweights": (("actuarial:", 6.0), ("a=b", 2.0)),
                   "max_family_visits": 32, "redraw_on_exhaust": True}
    for bad in (_ns(family_weight_power=1.5), _ns(family_upweight=["noeq"]), _ns(family_upweight=["x=0"]),
                _ns(max_family_visits=0)):
        with pytest.raises(ValueError):
            coverage_options(bad)


def test_weight_basis_lets_derived_views_share_their_parent_weight(root):
    index = CorpusIndex.load(root)
    big = _family_tables(index, "lineage_big_b")
    fam = int(index.table_family[next(iter(big))])
    stem = str(index.family_ids[fam])
    (root / "family_parents.json").write_text(json.dumps({"families": {stem: {"binary": 1}}}), encoding="utf-8")
    plain = CounterSampler(index, _cfg(root, family_weight_power=0.5))
    based = CounterSampler(index, _cfg(root, family_weight_power=0.5, family_weight_basis="family_parents.json"))
    sb, sp = based.strata[TASKS.index("binary")], plain.strata[TASKS.index("binary")]
    # 55 tables but one parent: one visit per epoch, rotating through all 55 views.
    assert int(sp.vmult[fam]) == 8 and int(sb.vmult[fam]) == 1
    # Families missing from the basis keep their table count.
    others = [f for f in sp.fams.tolist() if int(sp.vfam[f]) != fam]
    assert all(int(sb.vmult[int(sp.vfam[f])]) == int(sp.vmult[int(sp.vfam[f])]) for f in others[:50])
    with pytest.raises(SamplerError, match="family_weight_basis"):
        CounterSampler(index, _cfg(root, family_weight_basis="family_parents.json"))
    with pytest.raises(SamplerError, match="family_weight_basis"):
        CounterSampler(index, _cfg(root, family_weight_power=0.5, family_weight_basis="missing.json"))
    ns = argparse.Namespace(family_weight_power=0.5, family_upweight=[], max_family_visits=None,
                            redraw_on_exhaust=False, family_weight_basis="family_parents.json")
    assert coverage_options(ns)["family_weight_basis"] == "family_parents.json"
    with pytest.raises(ValueError):
        coverage_options(argparse.Namespace(**{**vars(ns), "family_weight_power": None}))
