"""Consumed-episode state and atomic rolling checkpoints for the all-real V8 trainer."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
import hashlib
import os
import re
from pathlib import Path
import struct

import numpy as np


def membership_digest(fit_rows, qry_rows):
    """Bind roles and sorted physical indices, independent of row presentation order."""
    digest = hashlib.sha256(b"dope.fit-qry-membership/v1\0")
    for rows in (fit_rows, qry_rows):
        ordered = np.sort(np.asarray(rows, dtype="<i8"))
        digest.update(struct.pack("<Q", len(ordered)))
        digest.update(ordered.tobytes())
    return digest.hexdigest()


class EpisodeLedger:
    """The checkpoint owns the authoritative prefix; speculative RAM entries die on restart."""

    def __init__(self, identity):
        self.identity = identity
        self.records = []
        self.seeds = set()
        self.splits = set()
        self.memberships = set()
        self.tasks = Counter()
        self.families = Counter()

    def consume(self, ep):
        if ep["kind"] != "real":
            raise ValueError("all-real feed received a non-real episode")
        self._append((ep["table_digest"], ep["view_seed"], ep["split_sig"],
                      ep["membership_digest"], ep["task"], ep["family_stem"]))

    def _append(self, record):
        table, seed, split, membership, task, family = record
        if (not re.fullmatch(r"[0-9a-f]{64}", table) or not re.fullmatch(r"[0-9a-f]{16}", split)
                or not re.fullmatch(r"[0-9a-f]{64}", membership) or type(seed) is not int
                or not 0 <= seed < 2**64 or not family or task not in ("regression", "binary", "multiclass")):
            raise ValueError("invalid consumed episode identity")
        if ((table, seed) in self.seeds or (table, split) in self.splits
                or (table, membership) in self.memberships):
            raise ValueError("consumed episode repeats a seed, split or physical membership")
        self.records.append(record)
        self.seeds.add((table, seed))
        self.splits.add((table, split))
        self.memberships.add((table, membership))
        self.tasks[task] += 1
        self.families[family] += 1

    def snapshot(self):
        return dict(identity=self.identity, cursor=len(self.records), records=self.records,
                    tasks=dict(self.tasks), families=dict(self.families))

    def restore(self, state, expected_cursor):
        if (self.records or state["identity"] != self.identity or state["cursor"] != expected_cursor
                or len(state["records"]) != expected_cursor):
            raise ValueError("consumed episode ledger identity or cursor mismatch")
        for record in state["records"]:
            self._append(record)
        if self.tasks != state["tasks"] or self.families != state["families"]:
            raise ValueError("consumed episode counts mismatch")


MILESTONES = (2000, 4000, 8000)


def bind_milestone(root, step):
    if step not in MILESTONES:
        return
    ema = root / "latest_ema.safetensors"
    digest = hashlib.sha256(ema.read_bytes()).hexdigest()
    folder = root / "milestones"
    folder.mkdir(exist_ok=True)
    path = folder / f"k{step}-{digest}.safetensors"
    existing = list(folder.glob(f"k{step}-*.safetensors"))
    if existing and (existing != [path] or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
        raise ValueError("milestone digest mismatch")
    if not existing:
        os.link(ema.resolve(), path)
    path.chmod(0o444)
    with path.open("rb") as f:
        os.fsync(f.fileno())
    _sync_directory(folder)
    _sync_directory(root)


def _sync_directory(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def rolling_pair(root: Path, step: int):
    """Publish both files with one rename. Reuse the inactive slot after an interruption."""
    current = root / ".v4-current"
    slots = [root / f".v4-slot-{i}" for i in range(2)]
    previous_slot = root / os.readlink(current) if current.is_symlink() else None
    if previous_slot is not None and previous_slot not in slots:
        raise ValueError("invalid rolling checkpoint pointer")
    slot = slots[1] if previous_slot == slots[0] else slots[0]
    slot.mkdir(exist_ok=True)
    for name in ("latest.pt", "latest_ema.safetensors"):
        alias = root / name
        target = Path(current.name) / name
        if alias.is_symlink() and Path(os.readlink(alias)) == target:
            continue
        alias.symlink_to(target)
    yield slot
    for name in ("latest.pt", "latest_ema.safetensors"):
        with (slot / name).open("rb") as f:
            os.fsync(f.fileno())
    _sync_directory(slot)
    pending = root / ".v4-next"
    if pending.is_symlink():
        pending.unlink()
    pending.symlink_to(slot.name)
    os.replace(pending, current)
    _sync_directory(root)
    bind_milestone(root, step)
    if previous_slot is not None:
        for name in ("latest.pt", "latest_ema.safetensors"):
            (previous_slot / name).unlink(missing_ok=True)

def persist_training_state(root, step, model, optimizer, scheduler, emas, np_rng, device,
                           cfg, flags, counters, ledger, dtype, decoder_capability, no_delta_w, diloco=None):
    import torch
    from .s3_v8_trainer_io import _export_state_dict_safetensors, save_full_checkpoint

    rng = {"torch": torch.get_rng_state(), "numpy": np_rng.bit_generator.state}
    if device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(device=device)
    with rolling_pair(root, step) if ledger is not None else nullcontext(root) as folder:
        if ledger is not None:
            with torch.random.fork_rng(devices=[]):
                _export_state_dict_safetensors(cfg, emas["0.999"], folder / "ema.part", dtype=dtype,
                                               decoder_capability=decoder_capability, assert_zero_delta_w=no_delta_w)
            (folder / "ema.part").replace(folder / "latest_ema.safetensors")
        state = None
        if ledger is not None:
            state = ledger.snapshot()
            state["ema_sha256"] = hashlib.sha256((folder / "latest_ema.safetensors").read_bytes()).hexdigest()
        save_full_checkpoint(folder / "latest.pt", model, optimizer, scheduler, emas, step, rng, cfg,
                             run_flags=flags, counters=counters,
                             episode_ledger=state, diloco=diloco)

def restore_consumed(ledger, checkpoint, folder, episodes_per_update):
    state = checkpoint["episode_ledger"]
    actual = hashlib.sha256((folder / "latest_ema.safetensors").read_bytes()).hexdigest()
    if actual != state["ema_sha256"]:
        raise ValueError("latest EMA differs from the checkpoint")
    ledger.restore(state, checkpoint["step"] * episodes_per_update)
    bind_milestone(folder, checkpoint["step"])
