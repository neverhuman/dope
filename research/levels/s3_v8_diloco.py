"""DiLoCo weight sharing for SingleEncV8 replicas (DOPE v4c): synchronous averaged outer loop, overlapped.

Ported from the W04 regression trainer (w04_diloco.py / w04_diloco_coord.py, same protocol and tests).
Replaces the legacy per-worker async `--sync-dir` path (s3_v7_entropy.diloco_sync_step), which applied each
worker's delta on its own instead of averaging, was refused in all-real mode, and kept no sync state in the
rolling checkpoint.

Protocol (files, atomic renames):
  <dir>/outbox/delta_<name>.pt|json   replica pseudo-gradient (anchor - local), per-tensor scaled fp16
  <dir>/inbox/global_rNNNNNN.pt|json  global weights after outer round N (json = ready marker)
Replica: H local AdamW steps on its own fresh-split episode feed, post delta, keep training; on the next global
move to G + (L_now - L_post) (merge) or G + (L_now - anchor) if the round closed without it (carry).
Coordinator: average deltas anchored on the current round (timeout -> proceed with those present),
Nesterov outer SGD, save state (global, momentum, round, consumed seqs), publish.

Run the coordinator:  python3 -m research.levels.s3_v8_diloco --state-dir D --init-global G0.pt \
                          --replica s1=local:RUN1/diloco --replica s2=local:RUN2/diloco ...
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

FMT = "dope.v8.diloco/v1"


def float_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items() if v.is_floating_point()}


def quantize(delta: dict[str, torch.Tensor]) -> dict:
    """Per-tensor scaled fp16: q = fp16(d / s), s = absmax / 32768 (rel. err ~5e-4 of absmax)."""
    out = {}
    for k, d in delta.items():
        amax = float(d.abs().max()) if d.numel() else 0.0
        s = amax / 32768.0 if amax > 0 else 1.0
        out[k] = ((d / s).to(torch.float16), s)
    return out


def dequantize(q: dict) -> dict[str, torch.Tensor]:
    return {k: v.float() * s for k, (v, s) in q.items()}


def tnorm(sd: dict[str, torch.Tensor]) -> float:
    return float(sum(float(v.double().pow(2).sum()) for v in sd.values()) ** 0.5)


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_text(text: str, path: Path) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def global_meta_path(inbox: Path, r: int) -> Path:
    return inbox / f"global_r{r:06d}.json"


def global_pt_path(inbox: Path, r: int) -> Path:
    return inbox / f"global_r{r:06d}.pt"


def list_globals(inbox: Path) -> list[int]:
    out = []
    for p in inbox.glob("global_r*.json"):
        try:
            out.append(int(p.stem.split("_r")[1]))
        except Exception:
            pass
    return sorted(out)


def _ema_list(ema) -> list:
    if ema is None:
        return []
    return list(ema) if isinstance(ema, (list, tuple)) else [ema]


class DiLoCoReplica:
    def __init__(self, sync_dir: str | Path, name: str, H: int = 500, poll_every: int = 10,
                 init_wait_s: float = 120.0, stale_factor: float = 2.0, export_init: bool = False):
        self.dir = Path(sync_dir)
        self.inbox = self.dir / "inbox"
        self.outbox = self.dir / "outbox"
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.H = int(H)
        self.poll_every = max(1, int(poll_every))
        self.init_wait_s = float(init_wait_s)
        self.stale_steps = int(stale_factor * self.H)
        self.anchor: dict[str, torch.Tensor] | None = None
        self.anchor_round = -1
        self.post_seq = 0
        self.pending: dict | None = None   # {seq, step, snap}; snap is never checkpointed
        self.unresolved: list[int] = []    # posted seqs not yet seen in a global
        self.mark_step = 0                 # step of last post/apply
        self.export_init = bool(export_init)
        self.last = {"sync_round": -1, "replicas_present": 0}
        self._loss_sum = 0.0
        self._loss_n = 0

    # ---------------------------------------------------------------- state
    def state_dict(self) -> dict:
        return {"fmt": FMT, "name": self.name, "H": self.H, "anchor_round": self.anchor_round,
                "post_seq": self.post_seq, "unresolved": list(self.unresolved), "mark_step": self.mark_step,
                "last": dict(self.last)}

    def _load_global(self, r: int) -> dict | None:
        p = global_pt_path(self.inbox, r)
        if not p.is_file():
            return None
        g = torch.load(p, map_location="cpu", weights_only=False)
        if int(g.get("round", -1)) != r:
            raise RuntimeError(f"{p} round mismatch {g.get('round')} != {r}")
        return g

    def _included_seq(self, r: int):
        """Seq of ours averaged into global round r (only round anchor_round+1 can include us)."""
        mp = global_meta_path(self.inbox, self.anchor_round + 1)
        if self.anchor_round + 1 <= r and mp.is_file():
            try:
                return json.loads(mp.read_text()).get("included", {}).get(self.name)
            except Exception:
                return None
        return None

    # ---------------------------------------------------------------- start
    def start(self, model, ema: dict | None, state: dict | None, step: int) -> list[dict]:
        events = []
        if state and state.get("fmt") == FMT:
            self.anchor_round = int(state.get("anchor_round", -1))
            self.post_seq = int(state.get("post_seq", 0))
            self.unresolved = [int(x) for x in state.get("unresolved", [])]
            self.mark_step = int(state.get("mark_step", step))
            if isinstance(state.get("last"), dict):
                self.last = dict(state["last"])
            if self.anchor_round >= 0:
                g = self._load_global(self.anchor_round)
                if g is not None:
                    self.anchor = g["state"]
                else:
                    events.append({"event": "sync_anchor_missing", "step": step, "anchor_round": self.anchor_round})
                    self.anchor_round = -1
        if self.export_init and state is None and not list_globals(self.inbox):
            # Fresh start, no global yet: offer our init weights; the coordinator may publish one replica's
            # init as round 0 (--init-from-replica) so every replica starts from the same point.
            atomic_save({"fmt": FMT, "name": self.name, "state": float_state(model)}, self.outbox / f"init_{self.name}.pt")
        t_end = time.time() + self.init_wait_s
        while not list_globals(self.inbox) and time.time() < t_end:
            time.sleep(2.0)
        if self.anchor is None and not list_globals(self.inbox):
            # No global yet: our own weights act as the anchor until one arrives.
            self.anchor = float_state(model)
            self.anchor_round = -1
            events.append({"event": "sync_no_global_at_start", "step": step})
        self.mark_step = min(self.mark_step, step) if state else step
        ev = self.poll(model, ema, step, force=True)
        if ev:
            events.append(ev)
        events.append({"event": "sync_start", "step": step, "name": self.name, "H": self.H,
                       "anchor_round": self.anchor_round, "post_seq": self.post_seq,
                       "unresolved": self.unresolved, "dir": str(self.dir)})
        return events

    # ---------------------------------------------------------------- apply
    def poll(self, model, ema: dict | None, step: int, force: bool = False) -> dict | None:
        if not force and step % self.poll_every:
            return None
        rounds = list_globals(self.inbox)
        if not rounds or rounds[-1] <= self.anchor_round:
            return None
        r = rounds[-1]
        g = self._load_global(r)
        if g is None:
            return None
        inc = self._included_seq(r)
        cur = None
        if self.pending is not None and inc == self.pending["seq"]:
            base, mode = self.pending["snap"], "merge"
        elif inc is not None and inc in self.unresolved:
            base, mode = None, "hard"      # included but snapshot lost (restart): never double count
        elif self.anchor is not None:
            base, mode = self.anchor, "carry"
        else:
            base, mode = None, "hard"
        G = g["state"]
        sd = model.state_dict()
        with torch.no_grad():
            if base is None:
                cur = float_state(model)
                base = cur
            sh2 = 0.0
            for k, gv in G.items():
                if k not in sd or k not in base:
                    continue
                shift = gv - base[k]
                sh2 += float(shift.double().pow(2).sum())
                sd[k].add_(shift.to(device=sd[k].device, dtype=sd[k].dtype))
                for e in _ema_list(ema):
                    if k in e and e[k].is_floating_point():
                        e[k].add_(shift.to(device=e[k].device, dtype=e[k].dtype))
        skipped = [i for i in rounds if self.anchor_round < i < r]
        self.anchor = G
        self.anchor_round = r
        self.pending = None
        self.unresolved = []
        self.mark_step = step
        meta = {}
        try:
            meta = json.loads(global_meta_path(self.inbox, r).read_text())
        except Exception:
            pass
        self.last = {"sync_round": r, "replicas_present": len(g.get("included", {}))}
        for i in list_globals(self.inbox):  # transport copies only; coordinator keeps its own state
            if i < r:
                global_pt_path(self.inbox, i).unlink(missing_ok=True)
                if i < r - 20:
                    global_meta_path(self.inbox, i).unlink(missing_ok=True)
        return {"event": "sync_apply", "step": step, "sync_round": r, "mode": mode,
                "included_us": inc, "replicas_present": len(g.get("included", {})),
                "included": g.get("included", {}), "missing": meta.get("missing", []),
                "outer_step": g.get("outer_step"), "shift_norm": round(sh2 ** 0.5, 6),
                "skipped_rounds": skipped}

    # ---------------------------------------------------------------- post
    def _post(self, model, step: int) -> dict:
        snap = float_state(model)
        delta = {k: self.anchor[k] - v for k, v in snap.items() if k in self.anchor}
        q = quantize(delta)
        seq = self.post_seq + 1
        n = tnorm(delta)
        rl = (self._loss_sum / self._loss_n) if self._loss_n else None
        self._loss_sum, self._loss_n = 0.0, 0
        atomic_save({"fmt": FMT, "name": self.name, "seq": seq, "anchor_round": self.anchor_round,
                     "step": step, "q": q}, self.outbox / f"delta_{self.name}.pt")
        atomic_text(json.dumps({"fmt": FMT, "name": self.name, "seq": seq, "anchor_round": self.anchor_round,
                                "step": step, "delta_norm": n, "round_loss": rl, "t": time.time()}), self.outbox / f"delta_{self.name}.json")
        self.post_seq = seq
        self.pending = {"seq": seq, "step": step, "snap": snap}
        self.unresolved.append(seq)
        self.mark_step = step
        return {"event": "sync_post", "step": step, "seq": seq, "anchor_round": self.anchor_round,
                "delta_norm": round(n, 6), "round_loss": rl}

    def finalize(self, model, ema, step: int, timeout_s: float = 900.0) -> list[dict]:
        """End of training: flush any pending round, post the last local steps, wait for the global that
        includes them and apply it, so every replica ends on the same averaged weights."""
        evs: list[dict] = []
        t_end = time.time() + timeout_s
        for phase in ("flush", "final"):
            if phase == "final":
                if self.anchor is None:
                    break
                evs.append(self._post(model, step))
            if self.pending is None and not self.unresolved:
                continue
            while time.time() < t_end:
                ev = self.poll(model, ema, step, force=True)
                if ev:
                    evs.append(ev)
                    break
                time.sleep(2.0)
            else:
                evs.append({"event": "sync_final_timeout", "step": step, "phase": phase})
                return evs
        evs.append({"event": "sync_final", "step": step, "sync_round": self.anchor_round})
        return evs

    def after_step(self, model, ema, step: int, loss: float | None = None) -> list[dict]:
        if loss is not None and loss == loss:
            self._loss_sum += float(loss)
            self._loss_n += 1
        evs = []
        ev = self.poll(model, ema, step)
        if ev:
            evs.append(ev)
        since = step - self.mark_step
        waiting = self.pending is not None or bool(self.unresolved)
        if waiting and since >= self.stale_steps:
            evs.append({"event": "sync_stale", "step": step, "unresolved": list(self.unresolved),
                        "since_post": since, "note": "no global within stale window; keep training and re-post"})
            # seqs stay in unresolved (if one is included later we hard-apply, never double count)
            self.pending = None
            waiting = False
            evs.append(self._post(model, step))
        elif not waiting and since >= self.H and self.anchor is not None:
            evs.append(self._post(model, step))
        return evs


# ============================================================== coordinator





def ssh_base(host: str, cp_dir: Path) -> list[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ControlMaster=auto",
            "-o", f"ControlPath={cp_dir}/cm-%r@%h-%p", "-o", "ControlPersist=600", host]


class Replica:
    def __init__(self, spec: str, cp_dir: Path):
        name, rest = spec.split("=", 1)
        host, d = rest.split(":", 1)
        self.name, self.host, self.dir = name, host, d
        self.local = host in ("local", "")
        self.cp_dir = cp_dir

    def _ssh(self, cmd: str, timeout: float = 60) -> subprocess.CompletedProcess:
        return subprocess.run(ssh_base(self.host, self.cp_dir) + [cmd], capture_output=True, text=True, timeout=timeout)

    def _scp(self, src: str, dst: str, timeout: float = 600) -> None:
        cmd = ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ControlMaster=auto",
               "-o", f"ControlPath={self.cp_dir}/cm-%r@%h-%p", "-o", "ControlPersist=600", src, dst]
        subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)

    def read_meta(self) -> dict | None:
        rel = f"{self.dir}/outbox/delta_{self.name}.json"
        try:
            if self.local:
                return json.loads(Path(rel).read_text()) if Path(rel).is_file() else None
            r = self._ssh(f"cat {shlex.quote(rel)} 2>/dev/null", timeout=30)
            return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None
        except Exception:
            return None

    def pull_delta(self, dst: Path) -> dict:
        src = f"{self.dir}/outbox/delta_{self.name}.pt"
        if self.local:
            shutil.copyfile(src, dst)
        else:
            self._scp(f"{self.host}:{src}", str(dst))
        return torch.load(dst, map_location="cpu", weights_only=False)

    def push_global(self, pt: Path, meta_text: str, r: int) -> None:
        name = f"global_r{r:06d}"
        inbox = f"{self.dir}/inbox"
        if self.local:
            Path(inbox).mkdir(parents=True, exist_ok=True)
            tmp = Path(inbox) / f".{name}.pt.tmp"
            shutil.copyfile(pt, tmp)
            os.replace(tmp, Path(inbox) / f"{name}.pt")
            atomic_text(meta_text, Path(inbox) / f"{name}.json")
            return
        self._ssh(f"mkdir -p {shlex.quote(inbox)}", timeout=30)
        self._scp(str(pt), f"{self.host}:{inbox}/.{name}.pt.tmp")
        q = shlex.quote(meta_text)
        r2 = self._ssh(f"cd {shlex.quote(inbox)} && mv .{name}.pt.tmp {name}.pt && printf %s {q} > .{name}.json.tmp && mv .{name}.json.tmp {name}.json", timeout=60)
        if r2.returncode != 0:
            raise RuntimeError(f"push to {self.name} failed: {r2.stderr[-300:]}")


def log(fp: Path, rec: dict) -> None:
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **rec}
    with open(fp, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    print(json.dumps(rec, default=str), flush=True)


class Coordinator:
    def __init__(self, a):
        self.a = a
        self.sd = Path(a.state_dir)
        self.sd.mkdir(parents=True, exist_ok=True)
        (self.sd / "cm").mkdir(exist_ok=True)
        (self.sd / "incoming").mkdir(exist_ok=True)
        self.log_p = self.sd / "coord_log.jsonl"
        self.reps = [Replica(s, self.sd / "cm") for s in a.replica]
        st_p = self.sd / "coord_state.pt"
        if st_p.is_file():
            st = torch.load(st_p, map_location="cpu", weights_only=False)
            self.round, self.G, self.m = int(st["round"]), st["global"], st["momentum"]
            self.consumed = dict(st.get("consumed", {}))
            self.outer_step = int(st.get("outer_step", 0))
            self.loss_hist = list(st.get("loss_hist", []))
            self.lr = float(st.get("lr_cur", a.outer_lr))
            log(self.log_p, {"event": "coord_resume", "round": self.round, "outer_step": self.outer_step,
                             "consumed": self.consumed, "mom_norm": tnorm(self.m)})
        else:
            if not a.init_global and not a.init_from_replica:
                raise SystemExit("no coord_state.pt and no --init-global / --init-from-replica")
            if a.init_global:
                g = torch.load(a.init_global, map_location="cpu", weights_only=False)
            else:
                src = next(r for r in self.reps if r.name == a.init_from_replica)
                if not src.local:
                    raise SystemExit("--init-from-replica needs a local replica")
                ip = Path(src.dir) / "outbox" / f"init_{src.name}.pt"
                t_end = time.time() + a.init_wait_s
                while not ip.is_file() and time.time() < t_end:
                    time.sleep(2.0)
                if not ip.is_file():
                    raise SystemExit(f"replica {src.name} never offered init weights ({ip})")
                time.sleep(1.0)
                g = torch.load(ip, map_location="cpu", weights_only=False)
                shutil.copyfile(ip, self.sd / "G0.pt")
            G = g["state"] if isinstance(g, dict) and "state" in g else g
            self.G = {k: v.float().clone() for k, v in G.items() if v.is_floating_point()}
            self.m = {k: torch.zeros_like(v) for k, v in self.G.items()}
            self.round, self.consumed, self.outer_step = 0, {}, 0
            self.loss_hist, self.lr = [], a.outer_lr
            self.save_state()
            self.publish({}, [], init=True)
            log(self.log_p, {"event": "coord_init", "round": 0, "init_global": a.init_global or f"replica:{a.init_from_replica}",
                             "n_tensors": len(self.G), "n_params": sum(v.numel() for v in self.G.values())})

    def save_state(self) -> None:
        atomic_save({"fmt": FMT, "round": self.round, "global": self.G, "momentum": self.m,
                     "consumed": self.consumed, "outer_step": self.outer_step,
                     "outer_lr": self.a.outer_lr, "outer_momentum": self.a.outer_momentum,
                     "lr_cur": self.lr, "loss_hist": self.loss_hist[-20:],
                     "replicas": [r.name for r in self.reps]}, self.sd / "coord_state.pt")

    def publish(self, included: dict, missing: list, init: bool = False, extra: dict | None = None) -> None:
        r = self.round
        pt = self.sd / f"global_r{r:06d}.pt"
        atomic_save({"fmt": FMT, "round": r, "included": included, "outer_step": self.outer_step, "state": self.G}, pt)
        meta = json.dumps({"fmt": FMT, "round": r, "included": included, "missing": missing,
                           "outer_step": self.outer_step, "init": init, **(extra or {})})
        for rep in self.reps:
            for attempt in range(3):
                try:
                    rep.push_global(pt, meta, r)
                    break
                except Exception as e:
                    log(self.log_p, {"event": "push_fail", "round": r, "replica": rep.name, "attempt": attempt, "err": repr(e)[-300:]})
                    time.sleep(5)
        for p in self.sd.glob("global_r*.pt"):  # keep latest only
            if p != pt:
                p.unlink(missing_ok=True)

    def run_round(self, deadline_s: float | None = None) -> bool:
        """Wait for deltas anchored on self.round, close the round. Returns True if a round closed."""
        a = self.a
        arrived: dict[str, dict] = {}
        first = None
        t_start = time.time()
        while True:
            for rep in self.reps:
                if rep.name in arrived:
                    continue
                meta = rep.read_meta()
                if not meta or int(meta.get("anchor_round", -9)) != self.round:
                    continue
                if int(meta.get("seq", 0)) <= int(self.consumed.get(rep.name, 0)):
                    continue
                try:
                    d = rep.pull_delta(self.sd / "incoming" / f"{rep.name}.pt")
                except Exception as e:
                    log(self.log_p, {"event": "pull_fail", "replica": rep.name, "err": repr(e)[-300:]})
                    continue
                if int(d.get("anchor_round", -9)) != self.round or int(d["seq"]) <= int(self.consumed.get(rep.name, 0)):
                    continue  # file moved on between meta and pull; take it next poll
                d["round_loss"] = meta.get("round_loss")
                arrived[rep.name] = d
                first = first or time.time()
            now = time.time()
            if len(arrived) == len(self.reps):
                break
            if first and now - first >= a.round_timeout:
                break
            if (self.sd / "STOP").exists():
                return False
            if deadline_s is not None and now - t_start >= deadline_s:
                return False
            time.sleep(a.poll_s)
        missing = [r.name for r in self.reps if r.name not in arrived]
        deltas = {n: dequantize(d["q"]) for n, d in arrived.items()}
        names = sorted(deltas)
        avg = {}
        for k in self.G:
            vs = [deltas[n][k] for n in names if k in deltas[n]]
            avg[k] = torch.stack(vs).mean(0) if vs else torch.zeros_like(self.G[k])
        mu = a.outer_momentum
        # Safety backoff (optional): if the replicas' mean training loss over this round rose by more than
        # backoff_rise vs the best of the last 3 rounds, halve the outer lr (floor) and the momentum buffer.
        rls = [float(arrived[n].get("round_loss")) for n in sorted(arrived) if arrived[n].get("round_loss") is not None]
        round_loss = sum(rls) / len(rls) if rls else None
        backoff = None
        if a.backoff_rise > 0 and round_loss is not None and len(self.loss_hist) >= 3:
            ref = min(self.loss_hist[-3:])
            if round_loss > ref * (1 + a.backoff_rise) and self.lr > a.min_outer_lr:
                old = self.lr
                self.lr = max(a.min_outer_lr, self.lr * 0.5)
                for k in self.m:
                    self.m[k].mul_(0.5)
                backoff = {"from": old, "to": self.lr, "round_loss": round_loss, "ref": ref}
        if round_loss is not None:
            self.loss_hist.append(round_loss)
        lr = self.lr
        upd2 = 0.0
        for k in self.G:
            self.m[k].mul_(mu).add_(avg[k])
            u = avg[k] + mu * self.m[k] if a.nesterov else self.m[k]
            upd2 += float((lr * u).double().pow(2).sum())
            self.G[k].sub_(lr * u)
        norms = {n: round(tnorm(deltas[n]), 6) for n in names}
        cos = None
        if len(names) == 2:
            x, y = deltas[names[0]], deltas[names[1]]
            dot = sum(float((x[k].double() * y[k].double()).sum()) for k in x if k in y)
            cos = round(dot / max(norms[names[0]] * norms[names[1]], 1e-30), 4)
        included = {n: int(arrived[n]["seq"]) for n in names}
        for n in names:
            self.consumed[n] = included[n]
        self.round += 1
        self.outer_step += 1
        self.save_state()
        rec = {"event": "round", "sync_round": self.round, "outer_step": self.outer_step,
               "replicas_present": len(names), "included": included, "missing": missing,
               "replica_steps": {n: arrived[n].get("step") for n in names},
               "delta_norms": norms, "avg_delta_norm": round(tnorm(avg), 6), "cos": cos,
               "outer_update_norm": round(upd2 ** 0.5, 6), "mom_norm": round(tnorm(self.m), 6),
               "outer_lr": lr, "outer_momentum": mu, "round_loss": round_loss, "backoff": backoff,
               "replica_round_loss": {n: arrived[n].get("round_loss") for n in names}, "wait_s": round(time.time() - (first or t_start), 1)}
        self.publish(included, missing, extra={"delta_norms": norms, "cos": cos})
        rec["publish_s"] = round(time.time() - (first or t_start) - rec["wait_s"], 1)
        log(self.log_p, rec)
        return True


def main(argv=None) -> int:
    torch.set_num_threads(int(os.environ.get("DILOCO_COORD_THREADS", "2")))
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--replica", action="append", required=True, help="name=host:sync_dir (host 'local' = same machine)")
    ap.add_argument("--init-global", default="")
    ap.add_argument("--init-from-replica", default="", help="publish this local replica's init weights as round 0")
    ap.add_argument("--init-wait-s", type=float, default=3600.0)
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--outer-momentum", type=float, default=0.9)
    ap.add_argument("--no-nesterov", dest="nesterov", action="store_false")
    ap.add_argument("--round-timeout", type=float, default=240.0)
    ap.add_argument("--poll-s", type=float, default=5.0)
    ap.add_argument("--max-rounds", type=int, default=0)
    ap.add_argument("--backoff-rise", type=float, default=0.0, help="0 = off; e.g. 0.08 halves outer lr on an 8%% loss rise")
    ap.add_argument("--min-outer-lr", type=float, default=0.1)
    a = ap.parse_args(argv)
    c = Coordinator(a)
    log(c.log_p, {"event": "coord_start", "pid": os.getpid(), "args": vars(a)})
    n = 0
    while True:
        if c.run_round():
            n += 1
            if a.max_rounds and n >= a.max_rounds:
                return 0
        if (c.sd / "STOP").exists():
            log(c.log_p, {"event": "coord_stop_file"})
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
