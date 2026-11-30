"""Feed ``SingleEncV8`` training from the parallel episode factory (training-coupled batch code).

Every episode is a fresh random split of a real arena table; the DSE8 packet, the receiver
decoder's inputs and the evidence bank are computed from that episode's FIT rows by the Rust
``native_v8`` stage inside the factory's producer processes, so the trainer never builds an
episode itself and nothing row-derived is cached.

The trainer asks ``provider(step, b)`` for episode ``b`` of optimizer step ``step``; it is ring
slot ``b`` of that step, so the sampler's batch is exactly ``episodes_per_step`` and its strata
(which own contiguous slot ranges) keep their quotas. A refused slot (a counted, value-free code)
aborts before the trainer consumes it; the stream stays a pure
function of (seed, step) for any producer count, and a resumed run replays it exactly.

Only the rows that enter the loss are capped (``max_loss_fit`` / ``max_loss_qry``, an evenly
spaced subset in row order); the packet and the evidence already used every FIT row.

    python -m research.levels.s3_v8_feed --arena DIR --producers 4 [--producer-cpus 0,1,2,3] \\
        -- <s3_v8_trainer arguments>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import fcntl
import hashlib
import sys
import time
from typing import Any, Sequence

import numpy as np

from . import s3_episode_factory as ef

LOSS_KEYS_FIT = ("X_fit", "y_fit", "M_fit")
LOSS_KEYS_QRY = ("X_qry", "y_qry", "M_qry", "Z_qry")


def _cap_rows(ep: dict[str, Any], keys: Sequence[str], cap: int) -> None:
    n = ep[keys[0]].shape[0]
    if cap <= 0 or n <= cap:
        return
    idx = np.linspace(0, n - 1, cap).round().astype(np.int64)
    for key in keys:
        if key in ep:
            ep[key] = ep[key][idx]


class FactoryFeed:
    """``episode_provider`` for ``s3_v8_trainer.train_v8`` backed by an ``EpisodeFactory``.

    ``spec``'s sampler must plan ``episodes_per_step`` slots per step (see ``v8_factory_spec``).
    """

    def __init__(self, spec: ef.FactorySpec, episodes_per_step: int, producers: int, *, start_step: int = 1,
                 cpus: Sequence[int] | None = None, max_loss_fit: int = 1024, max_loss_qry: int = 512,
                 timeout: float = 3600.0, log_path: str | Path | None = None, capacity: int | None = None,
                 ahead_steps: int = 2) -> None:
        # The ring's n_slots (= slots per step * ahead steps) must divide among the producers.
        ahead = max(2, ahead_steps)
        while (episodes_per_step * ahead) % producers:
            ahead += 1
        self.episodes_per_step = episodes_per_step
        self.max_loss_fit, self.max_loss_qry, self.timeout = max_loss_fit, max_loss_qry, timeout
        cap = capacity or ef.v8_capacity(4096, 1024)
        self.factory = ef.EpisodeFactory(spec, episodes_per_step, producers, cap, start_step=start_step,
                                         ahead_steps=ahead, cpus=cpus)
        self._step = -1
        self._slots: dict[int, dict[str, Any] | str] = {}
        self.failures: dict[str, int] = {}
        self.served = self.substituted = self.masked_fit = self.masked_qry = 0
        self._log = open(log_path, "a", buffering=1) if log_path else None

    def _slot(self, step: int, slot: int) -> dict[str, Any] | str:
        if slot not in self._slots:
            try:
                self._slots[slot] = self.factory.get(step, slot, timeout=self.timeout)["episode"]
            except ef.EpisodeFailed as exc:
                code = str(exc) or "failed"
                self.failures[code] = self.failures.get(code, 0) + 1
                self._slots[slot] = code
        return self._slots[slot]

    def __call__(self, step: int, b: int) -> dict[str, Any]:
        if step != self._step:
            self._finish_step()
            self._step, self._slots = step, {}
        got = self._slot(step, b)
        if isinstance(got, str):
            raise ef.FactoryError(f"feed_slot_refused:{got}")
        ep = dict(got)
        _cap_rows(ep, LOSS_KEYS_FIT, self.max_loss_fit)
        _cap_rows(ep, LOSS_KEYS_QRY, self.max_loss_qry)
        self.served += 1
        self.masked_fit += int(ep.get("fit_masked", 0))
        self.masked_qry += int(ep.get("qry_masked", 0))
        return ep

    def _finish_step(self) -> None:
        if self._log is not None and self._step >= 0:
            refused = sum(1 for v in self._slots.values() if not isinstance(v, dict))
            self._log.write(json.dumps({"step": self._step, "refused": refused, "failures": self.failures,
                                        "substituted": self.substituted, "t": round(time.time(), 1)}) + "\n")

    def stats(self) -> dict[str, Any]:
        st = self.factory.stats()
        st.update(served=self.served, substituted=self.substituted, failures=dict(self.failures),
                  masked_fit=self.masked_fit, masked_qry=self.masked_qry)
        return st

    def close(self) -> None:
        self._finish_step()
        self.factory.close()
        if self._log is not None:
            self._log.close()

    def __enter__(self) -> "FactoryFeed":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def feed_start_step(done_steps: int, grad_accum: int | None = 1) -> int:
    """First feed step after ``done_steps`` optimizer steps: the trainer asks for feed step
    ``(step - 1) * grad_accum + ga + 1``, so a resumed ring skips every micro-batch already used."""
    return max(0, done_steps) * max(1, int(grad_accum or 1)) + 1


def v8_factory_spec(arena: str, seed: int, episodes_per_step: int, budget: int = 2048,
                    normalized_only: bool = False, code_tier: int = 0,
                    reserve_dpa_wrapper: bool = False, **sampler: Any) -> ef.FactorySpec:
    """The v3 preset (``ef.V3_SAMPLER``), planning ``episodes_per_step`` slots, with the ``native_v8`` stage."""
    spec = ef.v3_spec(arena, seed, batch_size=episodes_per_step, budget=budget, **sampler)
    kwargs: dict[str, Any] = {"budget": budget, "normalized_only": normalized_only}
    if code_tier > 0 or reserve_dpa_wrapper:
        kwargs["code_tier"] = int(code_tier)
        kwargs["reserve_dpa_wrapper"] = bool(reserve_dpa_wrapper)
    return dataclasses.replace(spec, stage=f"{ef.__name__}:native_v8", stage_kwargs=kwargs)


def coverage_options(a: argparse.Namespace) -> dict[str, Any]:
    """Sampler fields of the all-real coverage flags that were given (empty when none were)."""
    out: dict[str, Any] = {}
    if a.family_weight_power is not None:
        if not 0.0 <= a.family_weight_power <= 1.0:
            raise ValueError("family-weight-power must be in [0, 1]")
        out["family_weight_power"] = float(a.family_weight_power)
    if a.family_upweight:
        ups = []
        for item in a.family_upweight:
            prefix, sep, mult = item.rpartition("=")
            if not sep or not prefix or not float(mult) > 0:
                raise ValueError("family-upweight expects PREFIX=MULT with MULT > 0")
            ups.append((prefix, float(mult)))
        out["family_upweights"] = tuple(ups)
    if a.max_family_visits is not None:
        if a.max_family_visits < 1:
            raise ValueError("max-family-visits must be positive")
        out["max_family_visits"] = int(a.max_family_visits)
    if a.redraw_on_exhaust:
        out["redraw_on_exhaust"] = True
    basis = getattr(a, "family_weight_basis", "")
    if basis:
        if a.family_weight_power is None or "/" in basis:
            raise ValueError("family-weight-basis needs family-weight-power and a file name inside the arena")
        out["family_weight_basis"] = basis
    return out


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arena", required=True)
    ap.add_argument("--all-real", nargs=3, type=int, metavar=("REG", "BIN", "MULTI"),
                    help="exact real task slots per microbatch; enables audited rolling checkpoints")
    ap.add_argument("--producers", type=int, default=4)
    ap.add_argument("--producer-cpus", default="", help="comma list, one CPU per producer")
    ap.add_argument("--ahead-steps", type=int, default=2, help="ring look-ahead steps (>= 2)")
    ap.add_argument("--max-loss-fit", type=int, default=1024)
    ap.add_argument("--max-loss-qry", type=int, default=512)
    ap.add_argument("--normalized-only", action="store_true")
    ap.add_argument("--code-tier", type=int, default=0, choices=[0, 1, 2, 3],
                    help="reserve exact TAG_CODE + TAG_WEIGHTS_FP bytes for Tier 1/2/3 (32/64/128 B)")
    ap.add_argument("--reserve-dpa-wrapper", action="store_true",
                    help="also deduct exact DPA1 header + V7Schema wrapper overhead before DSE8 layout selection")
    ap.add_argument("--reserve-code-bytes", type=int, default=0,
                    help="alias mapping 32/64/128 -> --code-tier 1/2/3 with --reserve-dpa-wrapper")
    ap.add_argument("--exposure-cap", type=float, default=None,
                    help="all-real only: per-family visit-rate cap of each stratum relative to regression "
                         "(sampler default 2.0); needed when a task has far fewer families than regression")
    ap.add_argument("--family-weight-power", type=float, default=None,
                    help="all-real only: visit a family ceil(n_tables ** power) times per epoch (0..1), so "
                         "every table of a large family is seen; 0.5 is the v4b setting")
    ap.add_argument("--family-upweight", action="append", default=[], metavar="PREFIX=MULT",
                    help="all-real only: multiply the visits of families whose id starts with PREFIX")
    ap.add_argument("--max-family-visits", type=int, default=None,
                    help="all-real only: cap on visits per family and epoch (sampler default 64)")
    ap.add_argument("--family-weight-basis", default="",
                    help="all-real only: JSON file in the arena dir (family_stem -> {task: n_parents}) used "
                         "instead of the table count, so derived views share their parent's weight")
    ap.add_argument("--allow-ungated-arena", action="store_true",
                    help="all-real only: run without a PASS NEARCOPY_GATE.json (tests/smoke only; recorded in the run identity)")
    ap.add_argument("--redraw-on-exhaust", action="store_true",
                    help="all-real only: a table that cannot give a view after max attempts is replaced by "
                         "another real table of the same task instead of stopping the run")
    a = ap.parse_args(argv[:split])
    from . import s3_v8_trainer as tr  # imports torch: only the leader does, never a producer

    targs = tr.parse_args(argv[split + 1:])
    out = Path(targs.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.all_real is not None:
        with (out / ".v4-run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return _run(a, targs, out, tr)
    return _run(a, targs, out, tr)


def _run(a, targs, out, tr):
    from .s3_v8_run_state import EpisodeLedger
    from .s3_episode_native import ffi_path
    from .s3_flat_corpus import verify

    sampler = {}
    ledger = None
    if a.exposure_cap is not None and (a.all_real is None or not a.exposure_cap > 0):
        raise ValueError("exposure-cap requires all-real and a positive value")
    coverage = coverage_options(a)
    if coverage and a.all_real is None:
        raise ValueError("family weights and redraw-on-exhaust require all-real")
    if targs.resume and not (out / "latest.pt").is_file():
        raise FileNotFoundError("resume requires latest.pt")
    if a.all_real is not None:
        if not targs.resume and (out / "latest.pt").exists():
            raise ValueError("existing checkpoint requires --resume")
        if min(a.all_real) < 0 or sum(a.all_real) != targs.episodes_per_step:
            raise ValueError("all-real quotas must sum to episodes-per-step")
        if targs.prior_mix_prob or targs.ckpt_every or targs.save_every <= 0 or targs.sync_dir:
            raise ValueError("all-real requires a real feed, positive save cadence and independent rolling checkpoints")
        if targs.grad_accum_steps <= 0:
            raise ValueError("grad-accum-steps must be positive")
        sampler.update(all_real=True, quotas=(*a.all_real, 0, 0))
        if a.exposure_cap is not None:
            sampler.update(exposure_cap=float(a.exposure_cap))
        sampler.update(coverage)
        runtime = {"out_dir", "run_name", "resume", "stop_at_step", "max_wall_s", "save_every"}
        arena_meta = verify(a.arena)
        # Hard content gate: all-real training only runs on an arena with a PASS near-copy receipt against the
        # evaluation pools (DEV/CONFIRM, held-out), bound to this arena's index checksum.
        from .s3_nearcopy_gate import require as nearcopy_require
        if getattr(a, "allow_ungated_arena", False):
            gate = {"ungated": True}
        else:
            gate = nearcopy_require(a.arena, arena_meta)
        identity = dict(arena=arena_meta, quotas=a.all_real, nearcopy_gate=gate,
                        limits=[a.max_loss_fit, a.max_loss_qry], normalized_only=a.normalized_only,
                        reservation=[a.code_tier, a.reserve_code_bytes, a.reserve_dpa_wrapper],
                        ffi=hashlib.sha256(ffi_path().read_bytes()).hexdigest(),
                        trainer={k: v for k, v in vars(targs).items() if k not in runtime})
        if a.exposure_cap is not None:
            identity["exposure_cap"] = float(a.exposure_cap)
        if coverage:
            identity["coverage"] = {k: [list(x) for x in v] if k == "family_upweights" else v
                                    for k, v in coverage.items()}
            if coverage.get("family_weight_basis"):
                identity["coverage"]["family_weight_basis_sha256"] = hashlib.sha256(
                    (Path(a.arena) / coverage["family_weight_basis"]).read_bytes()).hexdigest()
        ledger = EpisodeLedger(identity)
    done = 0
    if getattr(targs, "resume", False) and (out / "latest.pt").is_file():
        import torch

        done = int(torch.load(out / "latest.pt", map_location="cpu", weights_only=False)["step"])
    start = feed_start_step(done, getattr(targs, "grad_accum_steps", 1))
    cpus = [int(c) for c in a.producer_cpus.split(",") if c != ""] or None
    code_tier = int(a.code_tier)
    reserve_dpa = bool(a.reserve_dpa_wrapper)
    if code_tier == 0 and int(a.reserve_code_bytes) > 0:
        code_tier = 3 if a.reserve_code_bytes >= 128 else (2 if a.reserve_code_bytes >= 64 else 1)
        reserve_dpa = True
    spec = v8_factory_spec(a.arena, targs.seed, targs.episodes_per_step, budget=int(targs.budget_bytes),
                           normalized_only=a.normalized_only, code_tier=code_tier,
                           reserve_dpa_wrapper=reserve_dpa, **sampler)
    with FactoryFeed(spec, targs.episodes_per_step, a.producers, start_step=start, cpus=cpus,
                     max_loss_fit=a.max_loss_fit, max_loss_qry=a.max_loss_qry,
                     ahead_steps=int(a.ahead_steps), log_path=out / "feed.jsonl") as feed:
        result = tr.train_v8(targs, episode_provider=feed, ledger=ledger)
        result["feed"] = feed.stats()
        if ledger is not None:
            result["feed"].update(consumed=len(ledger.records), tasks=dict(ledger.tasks),
                                  families=dict(ledger.families))
    (out / "feed-summary.json").write_text(json.dumps(result["feed"], indent=2, sort_keys=True, default=str))
    print(json.dumps({k: v for k, v in result.items() if k != "last_metrics"}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
