# experiment_c.py
"""Experiment C, Arm 1: does the local two-phase rule learn parity-3 on a one-snap-unit spring device, with a
readout that does not depend on the order of inputs?

Representability is settled by construction (snap_device.REFERENCES pass the order-independence validator),
so this is a LEARNABILITY experiment, run in stages (design section 10):
  Stage 0  gates: the references reproduce the 2026-12-25 pilot; the validator can say no; alignment at
           init holds where theory applies; no start already separates. A failure is a harness problem.
  Stage 1  tuning on seeds 100-102 only. No verdict. Its outcome is the FROZEN configuration below.
  Stage 2  the parity-3 headline, run once: seeds 0-4, three starting families, sequential and per-input
           presentation, with matched-budget and converged offline descent as controls.
  Stage 3  XOR (secondary), only if a sequential-presentation family verdict of Stage 2 is PASS.
Verdicts: tasks.classify_c_seed / tasks.verdict_c. Headline training is PHYSICS_LOCAL; controls are
OFFLINE_GRADIENT in their own audit log.

Cells run across processes and every finished row is appended to a JSONL file; re-running the same command
finishes only the missing cells (a spot interruption loses nothing).
    python experiment_c.py --stage 0 --nproc 2
    python experiment_c.py --stage 1 --configs stage1_configs_a.json --nproc 32
    python experiment_c.py --stage 2 --nproc 32"""
import argparse
import collections
import json
import multiprocessing as mp
import multiprocessing.connection
import os
import subprocess
import sys
import time
import traceback
import numpy as np
from audit import AuditLog
from snap_device import snap_device, REFERENCES, FAMILIES, family_start, BOND
from device_protocol import (validate_device, multistart_minima, parameter_tolerance, canonical_states,
                             loop_width, ramp_agreement)
from device_learning import train_mech_device, init_alignment, same_branch_nudge
from baselines import gd_baseline_device, mech_ceiling, ceiling_saturated
from tasks import parity_snap_task, classify_c_seed, verdict_c

# The Stage 1 outcome: {"beta", "eta_k", "eta_l", "epochs", "n_ramp"}. None until tuning is decided; set
# (and committed) BEFORE Stage 2 is run.
# Frozen 2026-12-25 from 24 configurations x 9 tuning cells (seeds 100-102; results/experiment_c/
# stage1a_rows.jsonl.gz, stage1b_rows.jsonl.gz) by the pre-registered rule -- most cells meeting the per-seed
# PASS conditions (8 of 9), then lower median final task error (4.6e-3). The 8-step training move agrees
# with the 24-step move to 1.4e-7 on every tuning cell of this configuration.
FROZEN = {"beta": 0.5, "eta_k": 2.0, "eta_l": 2.0, "epochs": 2000, "n_ramp": 8}

HEADLINE_SEEDS = (0, 1, 2, 3, 4)
TUNING_SEEDS = (100, 101, 102)
FAMILY_NAMES = ("blank", "over", "bistable")
PRESENTATIONS = ("sequential", "per_input")
FLOOR, SNR = 1e-3, 3.0
ALIGN_BETA, ALIGN_SIGN, ALIGN_RHO = 0.002, 0.95, 0.9      # Stage 0 gate 4 (blank and over families)
REFERENCE_REL = 0.10                                       # Stage 0 gate 1: values within 10 % of the pilot
CEILING_MAXITER = 2000
CEILING_CONFIRM_TOL = 0.01     # restart the converged control until a restart improves it by less than 1 %
QUICK = {"beta": 0.1, "eta_k": 1.0, "eta_l": 1.0, "epochs": 3, "n_ramp": 8}      # --quick: smoke tests only
CONFIG_KEYS = ("beta", "eta_k", "eta_l", "epochs", "n_ramp")


def _config(cfg):
    """Normalise a configuration: `eta` is shorthand for eta_k = eta_l."""
    c = dict(cfg)
    if "eta" in c:
        eta = c.pop("eta")
        c.setdefault("eta_k", eta); c.setdefault("eta_l", eta)
    return {q: c[q] for q in CONFIG_KEYS}


def spec_key(spec):
    return json.dumps(spec, sort_keys=True)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _validation_fields(v):
    return {key: v[key] for key in ("valid", "reason", "closed", "n_folded", "n_rest", "n_reachable",
                                    "sep_oi", "snr_oi", "sep_reset_best", "min_eig")}


def _device_summary(k, l):
    """What a (trained) device IS, in the designer's terms."""
    return {"eps_L": float(l[BOND["barL"]] - 1.0), "eps_R": float(l[BOND["barR"]] - 1.0),
            "k_bar_L": float(k[BOND["barL"]]), "k_bar_R": float(k[BOND["barR"]]),
            "kappa": float(k[BOND["driver"]]), "bias": float(l[BOND["driver"]] - 1.0),
            "k_g_L": float(k[BOND["gndL"]]), "k_g_R": float(k[BOND["gndR"]]),
            "sum_k_squared": float(np.sum(k ** 2))}


def _passes(v):
    return bool(v["valid"] and v["snr_oi"] >= SNR)


def _train_cell(spec):
    task = parity_snap_task(n_in=spec["n_in"])
    net, S, y, d = task["net"], task["patterns"], task["labels"], task["d"]
    _, k0, l0 = family_start(spec["family"], spec["seed"], n_in=spec["n_in"])
    audit = AuditLog()
    out = train_mech_device(task, k0, l0, float(spec["beta"]), float(spec["eta_k"]), float(spec["eta_l"]),
                            int(spec["epochs"]), presentation=spec["presentation"],
                            n_ramp=int(spec["n_ramp"]), order_seed=spec["seed"], audit=audit)
    k, l = out["k"], out["l"]
    v = validate_device(net, k, l, S, y, d, floor=FLOOR)
    row = _validation_fields(v)
    row["sep_traj"] = out["sep_history"][-1] if out["sep_history"] else float("nan")
    row["cls"] = classify_c_seed(row, floor=FLOOR, k=SNR)
    summ = audit.summary()
    row.update(audit_physical=bool(summ["is_physical"]),
               audit_fraction_physics_local=float(summ["fraction_physics_local"]),
               final_error=out["final_error"], best_error=out["best_error"], jump_rate=out["jump_rate"],
               cross_branch_events=out["cross_branch_events"], instability_events=out["instability_events"],
               folded_events=out["folded_events"], floor_exits=out["floor_exits"],
               relax_calls=out["relax_calls"], min_eig_train_min=float(np.min(out["min_eig_history"])),
               min_eig_train_first=float(out["min_eig_history"][0]),
               min_eig_train_last=float(out["min_eig_history"][-1]),
               k=k, l=l, k0=k0, l0=l0, device=_device_summary(k, l), device0=_device_summary(k0, l0),
               readouts_traj=out["readouts"],
               error_history=out["error_history"][::max(1, len(out["error_history"]) // 200)],
               sep_history=out["sep_history"][::max(1, len(out["sep_history"]) // 200)],
               param_history=[[e, kk, ll] for e, kk, ll in out["param_history"]])
    # the training move (n_ramp steps) must agree with the 24-step move to 1e-3 (design section 8);
    # nan (no closed reachable set to test on) is recorded and reads as "not shown to agree"
    try:
        row["ramp_max_diff"] = 0.0 if int(spec["n_ramp"]) == 24 else ramp_agreement(net, k, l, S, d, int(spec["n_ramp"]))
    except RuntimeError:
        row["ramp_max_diff"] = float("nan")
    row["ramp_agrees"] = bool(row["ramp_max_diff"] <= 1e-3)
    # does a device that became order-independent stay so under continued training? (three checkpoints)
    hist = out["param_history"]
    row["checkpoints"] = []
    for frac in (0.25, 0.5, 0.75):
        e, kk, ll = hist[min(len(hist) - 1, int(round(frac * (len(hist) - 1))))]
        vc = validate_device(net, kk, ll, S, y, d, floor=FLOOR)
        row["checkpoints"].append({"epoch": e, "valid": vc["valid"], "sep_oi": vc["sep_oi"],
                                   "max_reachable": max(vc["n_reachable"]) if vc["n_reachable"] else 0})
    if row["cls"] == "PASS":
        row["tolerance"] = parameter_tolerance(net, k, l, S, y, d, floor=FLOOR, snr=SNR)
        row["multistart"] = multistart_minima(net, k, l, S, d)
        row["same_branch_nudge"] = same_branch_nudge(task, k, l)
        row["loop_width"] = loop_width(net, k, l)
    return row


def _control_cell(spec):
    task = parity_snap_task(n_in=spec["n_in"])
    net, S, y, d = task["net"], task["patterns"], task["labels"], task["d"]
    _, k0, l0 = family_start(spec["family"], spec["seed"], n_in=spec["n_in"])
    audit = AuditLog()
    gd = gd_baseline_device(task, k0, l0, int(spec["epochs"]), float(spec["eta_k"]), lr_l=float(spec["eta_l"]),
                            n_ramp=int(spec["n_ramp"]), order_seed=spec["seed"], audit=audit)
    v_gd = validate_device(net, gd["k"], gd["l"], S, y, d, floor=FLOOR)
    ce, v_ce = _converged_descent(task, k0, l0, spec, audit)
    offline_pass = _passes(v_gd) or _passes(v_ce)
    summ = audit.summary()
    return {"offline_pass": bool(offline_pass),
            "offline_fail_saturated": bool((not offline_pass) and ce["saturated"] and v_gd["valid"]
                                           and v_ce["valid"]),
            "gd": dict(_validation_fields(v_gd), final_error=gd["final_error"],
                       instability_events=gd["instability_events"], device=_device_summary(gd["k"], gd["l"]),
                       k=gd["k"], l=gd["l"]),
            "ceiling": ce,
            "audit_fraction_physics_local": float(summ["fraction_physics_local"])}


def _converged_descent(task, k0, l0, spec, audit):
    """The converged offline control: L-BFGS-B on a scale-free objective (the raw loss is ~1e-4 and stops
    early), restarted from its best point until a restart no longer improves it (its CONVERGENCE message
    alone is not trusted), then judged by the full validator. Returns (row dict, validation)."""
    net, S, y, d = task["net"], task["patterns"], task["labels"], task["d"]
    ceil = mech_ceiling(task, k0, l0, maxiter=int(spec.get("maxiter", CEILING_MAXITER)), audit=audit,
                        scale_free=True, confirm_tol=CEILING_CONFIRM_TOL,
                        free_states=lambda n, kk, ll, P, dd: canonical_states(n, kk, ll, P, dd, steps=8))
    v = validate_device(net, ceil["k"], ceil["l"], S, y, d, floor=FLOOR)
    return dict(_validation_fields(v), final_error=ceil["final_error"], converged=bool(ceil["converged"]),
                confirmed=bool(ceil["confirmed"]), confirmations=int(ceil["confirmations"]),
                nit=int(ceil["nit"]), restarts=int(ceil["restarts"]),
                eval_fail_rate=float(ceil["eval_fail_rate"]), saturated=bool(ceiling_saturated(ceil)),
                n_evals=len(ceil["loss_trace"]), device=_device_summary(ceil["k"], ceil["l"]),
                k=ceil["k"], l=ceil["l"]), v


def _ceiling_cell(spec):
    """The converged control alone (post-review supplement: see design amendment A9)."""
    task = parity_snap_task(n_in=spec["n_in"])
    _, k0, l0 = family_start(spec["family"], spec["seed"], n_in=spec["n_in"])
    audit = AuditLog()
    ce, v = _converged_descent(task, k0, l0, spec, audit)
    ce.update(ceiling_pass=_passes(v), fail_saturated=bool((not _passes(v)) and ce["saturated"] and v["valid"]),
              audit_fraction_physics_local=float(audit.summary()["fraction_physics_local"]))
    return ce


def _start_cell(spec):
    task = parity_snap_task(n_in=spec["n_in"])
    net, S, y, d = task["net"], task["patterns"], task["labels"], task["d"]
    _, k0, l0 = family_start(spec["family"], spec["seed"], n_in=spec["n_in"])
    v = validate_device(net, k0, l0, S, y, d, floor=FLOOR)
    row = _validation_fields(v)
    row["alignment"] = init_alignment(task, k0, l0, beta=ALIGN_BETA)
    row["device0"] = _device_summary(k0, l0)
    return row


def _reference_cell(spec):
    dspec, d, expected = REFERENCES[spec["name"]]
    net, k, l = snap_device(dspec)
    task = parity_snap_task(n_in=dspec.n_in, d=d)
    v = validate_device(net, k, l, task["patterns"], task["labels"], d, floor=FLOOR)
    row = _validation_fields(v)
    ok = bool(v["valid"])
    if ok:
        ok = (np.sign(v["sep_oi"]) == np.sign(expected["sep_oi"])
              and abs(v["sep_oi"] - expected["sep_oi"]) <= REFERENCE_REL * abs(expected["sep_oi"])
              and v["n_reachable"] == expected["n_reachable"]
              and ("n_rest" not in expected or v["n_rest"] == expected["n_rest"]))
    row.update(ok=bool(ok), expected=expected, loop_width=loop_width(net, k, l))
    return row


_CELLS = {"train": _train_cell, "control": _control_cell, "start": _start_cell, "reference": _reference_cell,
          "ceiling": _ceiling_cell}


def run_cell(spec):
    """One job. Raises on an unknown kind or a bug; the pool boundary (_safe_cell) records that."""
    if spec.get("kind") not in _CELLS:
        raise ValueError(f"unknown cell kind {spec.get('kind')!r}")
    return _CELLS[spec["kind"]](spec)


def _safe_cell(spec):
    """The ONE broad catch in this experiment: at the process-pool boundary, so that one crashed cell
    cannot take the stage down. The traceback is kept and the cell is treated as errored everywhere
    (no verdict is emitted for its family; the driver exits non-zero)."""
    t0 = time.time()
    try:
        row = run_cell(spec)
    except Exception:                                   # noqa: BLE001 -- see docstring
        row = {"error": traceback.format_exc()}
    row = _jsonable(row)
    row.update(spec=spec, key=spec_key(spec), elapsed_s=time.time() - t0)
    return row


def code_version(root=None):
    """Which code this is, stamped onto every row: the commit of the checkout this file sits at the top
    of, with '+dirty' if any Python file there differs from that commit or is untracked. Failing that
    (an instance has no checkout), the stamp the launcher left beside the uploaded code, CODE_VERSION.
    Failing that, 'unknown'."""
    root = root or os.path.dirname(os.path.abspath(__file__))
    try:
        res = subprocess.run(["git", "-C", root, "rev-parse", "--show-toplevel", "HEAD"],
                             capture_output=True, text=True, timeout=60)
        lines = res.stdout.split("\n")
        if res.returncode == 0 and len(lines) >= 2 and os.path.samefile(lines[0], root):
            dirty = subprocess.run(["git", "-C", root, "status", "--porcelain", "--", "*.py"],
                                   capture_output=True, text=True, timeout=60)
            return lines[1].strip() + ("+dirty" if dirty.returncode != 0 or dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass                                             # no git here
    stamp = os.path.join(root, "CODE_VERSION")
    if os.path.exists(stamp):
        with open(stamp, encoding="utf-8") as f:
            return f.read().strip() or "unknown"
    return "unknown"


def _pool_worker(conn, worker):
    """One pool process. Cells arrive one at a time over its own pipe, so the parent always knows which
    cell a process holds."""
    while True:
        try:
            spec = conn.recv()
        except (EOFError, OSError):
            return                                       # the parent is gone
        if spec is None:
            return
        conn.send(worker(spec))


def _run_pool(todo, nproc, keep, worker):
    """Run the cells on nproc processes, calling keep(row) as each finishes. Unlike multiprocessing.Pool,
    this returns when a worker process is killed mid-cell (the operating system's out-of-memory killer, for
    one): Pool loses the cell and waits for it for ever, which held a stage until the instance's watchdog.
    Here the cell a dead process held becomes an errored row -- re-run on the next launch, like any errored
    cell -- and a new process takes its place."""
    ctx = mp.get_context("spawn" if sys.platform == "win32" else "fork")
    queue = collections.deque(todo)
    live = {}                                            # process -> (its pipe, the cell it holds, since when)

    def give(p, conn):
        spec = queue.popleft()
        try:
            conn.send(spec)
        except OSError:                                  # the process is already gone: the cell was not started
            queue.appendleft(spec)
            return False
        live[p] = (conn, spec, time.time())
        return True

    def start():
        ours, theirs = ctx.Pipe()
        p = ctx.Process(target=_pool_worker, args=(theirs, worker), daemon=True)
        p.start()
        theirs.close()                                   # only the child holds its end: its death closes the pipe
        if not give(p, ours):
            raise RuntimeError("a pool process exited before it could be given a cell")

    def retire(p, conn):
        live.pop(p, None)
        try:
            conn.send(None)
        except OSError:
            pass
        conn.close()
        p.join()

    try:
        while live or queue:
            while queue and len(live) < nproc:
                start()
            mp.connection.wait([c for c, _, _ in live.values()] + [p.sentinel for p in live], timeout=60)
            for p, (conn, spec, t0) in list(live.items()):
                alive = p.is_alive()                     # read BEFORE the pipe: a row sent just before dying is kept
                answered = False
                try:
                    if conn.poll():
                        row = conn.recv(); answered = True
                except (EOFError, OSError):
                    pass
                if answered:
                    keep(row)
                    if not (queue and give(p, conn)):
                        retire(p, conn)
                elif not alive:
                    p.join()
                    keep({"error": f"worker process died (exit code {p.exitcode}) while it held this cell and "
                                   "left no traceback; the usual cause is the operating system killing it "
                                   "(out of memory)",
                          "spec": spec, "key": spec_key(spec), "elapsed_s": time.time() - t0})
                    retire(p, conn)
    finally:
        for p, (conn, _, _) in list(live.items()):       # only on an exception: nothing is left running
            p.terminate(); p.join(); conn.close()


def _load_rows(path):
    """Rows by key; the latest row for a key wins. A line that does not parse (a row cut off mid-write by
    an interruption, or copied while it was being appended) is skipped, so its cell is simply re-run."""
    rows = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r, dict) and "key" in r:
                    rows[r["key"]] = r
    return rows


def _lacks_final_newline(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) != b"\n"


def run_cells(specs, nproc, out_path, worker=_safe_cell):
    """Run the cells not already finished in out_path (JSONL), appending each row as it completes.
    Errored rows are re-run. Returns the latest row for every requested spec. Each new row is stamped with
    the code version that produced it. `worker` is replaced only by tests (a top-level function: it is
    sent to other processes)."""
    done = {key: r for key, r in _load_rows(out_path).items() if not r.get("error")}
    todo = [s for s in specs if spec_key(s) not in done]
    rows = dict(done)
    if todo:
        cut_off = _lacks_final_newline(out_path)
        with open(out_path, "a", encoding="utf-8") as f:
            if cut_off:
                f.write("\n")                            # never glue a new row onto a damaged last line

            version = code_version()

            def keep(row):
                row["code_version"] = version
                rows[row["key"]] = row
                f.write(json.dumps(row) + "\n"); f.flush()
            if nproc <= 1:
                for s in todo:
                    keep(worker(s))
            else:
                _run_pool(todo, min(nproc, len(todo)), keep, worker)
    return [rows[spec_key(s)] for s in specs if spec_key(s) in rows]


# ----------------------------------------------------------------------------------------- stage specs
def stage0():
    specs = [{"kind": "reference", "name": name} for name in REFERENCES]
    specs += [{"kind": "start", "family": fam, "seed": s, "n_in": 3}
              for fam in FAMILY_NAMES for s in HEADLINE_SEEDS + TUNING_SEEDS]
    return specs


def _train_spec(cfg, family, presentation, seed, n_in, stage):
    return dict({"kind": "train", "stage": stage, "family": family, "presentation": presentation,
                 "seed": seed, "n_in": n_in}, **_config(cfg))


def stage1(configs):
    return [_train_spec(cfg, fam, "sequential", s, 3, 1)
            for cfg in configs for fam in FAMILY_NAMES for s in TUNING_SEEDS]


def _headline(n_in, stage, presentations, cfg=None, families=FAMILY_NAMES, seeds=HEADLINE_SEEDS, maxiter=None):
    cfg = FROZEN if cfg is None else cfg
    if cfg is None:
        raise RuntimeError("no frozen configuration: Stage 1 must be decided and FROZEN committed first")
    cfg = _config(cfg)
    specs = [_train_spec(cfg, fam, pres, s, n_in, stage)
             for fam in families for pres in presentations for s in seeds]
    for fam in families:
        for s in seeds:
            c = {"kind": "control", "stage": stage, "family": fam, "seed": s, "n_in": n_in,
                 "eta_k": cfg["eta_k"], "eta_l": cfg["eta_l"], "epochs": cfg["epochs"],
                 "n_ramp": cfg["n_ramp"]}
            if maxiter is not None:
                c["maxiter"] = maxiter
            specs.append(c)
    return specs


def stage2(cfg=None, **kw):
    return _headline(3, 2, PRESENTATIONS, cfg, **kw)


def stage3(cfg=None, **kw):
    specs = _headline(2, 3, ("sequential",), cfg, **kw)
    specs += [{"kind": "start", "family": fam, "seed": s, "n_in": 2}
              for fam in kw.get("families", FAMILY_NAMES) for s in kw.get("seeds", HEADLINE_SEEDS)]
    return specs


def ceiling_recheck(n_in, families=FAMILY_NAMES, seeds=HEADLINE_SEEDS, maxiter=None):
    """The converged control alone, from every start of the parity-3 (n_in = 3) or XOR (n_in = 2) stage."""
    stage = {3: 2, 2: 3}[n_in]
    specs = []
    for fam in families:
        for s in seeds:
            c = {"kind": "ceiling", "stage": stage, "family": fam, "seed": s, "n_in": n_in}
            if maxiter is not None:
                c["maxiter"] = maxiter
            specs.append(c)
    return specs


# ----------------------------------------------------------------------------------------- summaries
def summarize(rows, stage):
    errored = [r for r in rows if r.get("error")]
    out = {"stage": stage, "n_rows": len(rows), "n_errored": len(errored)}
    if stage == 0:
        refs = [r for r in rows if r["spec"]["kind"] == "reference"]
        starts = [r for r in rows if r["spec"]["kind"] == "start"]
        ok_rows = lambda rs: [r for r in rs if not r.get("error")]
        gates = {"references": bool(refs) and all(r.get("ok") for r in refs),
                 "starts_do_not_separate": all(r.get("valid") and r["sep_oi"] <= 0 for r in ok_rows(starts)),
                 "alignment": all(r["alignment"]["sign_match_significant"] >= ALIGN_SIGN
                                  and r["alignment"]["rho"] >= ALIGN_RHO
                                  for r in ok_rows(starts) if r["spec"]["family"] in ("blank", "over")),
                 "no_errors": not errored}
        out.update(gates=gates, passed=all(gates.values()))
    elif stage == 1:
        configs = {}
        for r in rows:
            s = r["spec"]
            key = json.dumps({q: s[q] for q in CONFIG_KEYS}, sort_keys=True)
            configs.setdefault(key, []).append(r)
        ranking = []
        for key, rs in configs.items():
            good = [r for r in rs if not r.get("error")]
            errs = [r["final_error"] for r in good if np.isfinite(r["final_error"])]
            ranking.append({"config": json.loads(key), "cells": len(rs), "errored": len(rs) - len(good),
                            "n_pass": sum(r["cls"] == "PASS" for r in good),
                            "classes": {c: sum(r["cls"] == c for r in good) for c in sorted({r["cls"] for r in good})},
                            "median_final_error": float(np.median(errs)) if errs else float("nan"),
                            "ramp_agrees": all(r.get("ramp_agrees") for r in good),
                            "cpu_hours": sum(r.get("elapsed_s", 0.0) for r in rs) / 3600.0})
        ranking.sort(key=lambda c: (-c["n_pass"], c["median_final_error"], c["config"]["epochs"]))
        out["ranking"] = ranking
    else:
        train = [r for r in rows if r["spec"]["kind"] == "train"]
        control = {(r["spec"]["family"], r["spec"]["seed"]): r for r in rows if r["spec"]["kind"] == "control"}
        dropped = sorted((r["spec"]["family"], r["spec"]["seed"]) for r in rows
                         if r["spec"]["kind"] == "start" and not r.get("error") and r["sep_oi"] > 0)
        vrows = []
        for r in train:
            s = r["spec"]
            if (s["family"], s["seed"]) in dropped:
                continue
            c = control.get((s["family"], s["seed"]), {})
            err = r.get("error") or c.get("error") or (None if c else "control cell missing")
            vrows.append({"family": s["family"], "presentation": s["presentation"], "seed": s["seed"],
                          "cls": r.get("cls"), "audit_physical": r.get("audit_physical"),
                          "offline_pass": c.get("offline_pass", False),
                          "offline_fail_saturated": c.get("offline_fail_saturated", False), "error": err})
        out.update(verdict=verdict_c(vrows), dropped_starts=dropped, rows=vrows)
    return out


def exit_code(rows, summary):
    if any(r.get("error") for r in rows):
        return 1
    if summary.get("stage") == 0 and not summary.get("passed"):
        return 1
    return 0


def _print(rows, summary):
    stage = summary["stage"]
    if stage == 0:
        print("reference          sep_oi     expected   reachable                 rest  ok")
        for r in rows:
            if r["spec"]["kind"] == "reference" and not r.get("error"):
                print(f"  {r['spec']['name']:<16}{r['sep_oi']:>+9.4f}{r['expected']['sep_oi']:>+11.4f}   "
                      f"{str(r['n_reachable']):<26}{r['n_rest']:>3}   {r['ok']}")
        print("start      seed   sep_oi   max_states  rest   sign_match   rho")
        for r in rows:
            if r["spec"]["kind"] == "start" and not r.get("error"):
                a = r["alignment"]
                print(f"  {r['spec']['family']:<9}{r['spec']['seed']:>4}{r['sep_oi']:>+10.4f}"
                      f"{max(r['n_reachable']):>8}{r['n_rest']:>9}{a['sign_match_significant']:>11.2f}{a['rho']:>9.3f}")
        print("gates:", summary["gates"], "->", "PASS" if summary["passed"] else "FAIL")
    elif stage == 1:
        for c in summary["ranking"]:
            print(f"  {c['config']}  pass {c['n_pass']}/{c['cells']}  classes {c['classes']}  "
                  f"median error {c['median_final_error']:.3e}  ramp_agrees {c['ramp_agrees']}")
    else:
        print("family    presentation seed  class        sep_oi   sep_reset  sep_traj  states  eps_L   kappa   bias")
        for r in sorted((r for r in rows if r["spec"]["kind"] == "train" and not r.get("error")),
                        key=lambda r: (r["spec"]["family"], r["spec"]["presentation"], r["spec"]["seed"])):
            s, dv = r["spec"], r["device"]
            print(f"  {s['family']:<9}{s['presentation']:<12}{s['seed']:>4}  {r['cls']:<11}{r['sep_oi']:>+9.4f}"
                  f"{r['sep_reset_best']:>+10.4f}{r['sep_traj']:>+10.4f}{max(r['n_reachable'] or [0]):>6}"
                  f"{dv['eps_L']:>+9.3f}{dv['kappa']:>8.3f}{dv['bias']:>+8.3f}")
        for key, v in summary["verdict"].items():
            print(f"  {key:<22} {v['status']:<22} {v['counts']}  offline pass {v['offline_pass']}/{v['n']}")
    for r in rows:
        if r.get("error"):
            print("ERRORED CELL:", r["spec"], "\n", r["error"].strip().splitlines()[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", type=int, required=True, choices=(0, 1, 2, 3))
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--configs", default=None,
                    help="Stage 1: JSON list of {beta, eta_k, eta_l (or eta for both), epochs, n_ramp}")
    ap.add_argument("--quick", action="store_true", help="smoke-test size (one family, one seed, 3 epochs)")
    ap.add_argument("--recheck-ceiling", action="store_true",
                    help="with --stage 2 or 3: run only the converged offline control, from every start")
    args = ap.parse_args(argv)
    out_path = args.out or f"experiment_c_stage{args.stage}_results.jsonl"
    quick = dict(cfg=QUICK, families=("over",), seeds=(7,), maxiter=5) if args.quick else {}
    if args.recheck_ceiling:
        if args.stage not in (2, 3):
            ap.error("--recheck-ceiling needs --stage 2 or 3")
        kw = dict(families=("over",), seeds=(7,), maxiter=5) if args.quick else {}
        rows = run_cells(ceiling_recheck({2: 3, 3: 2}[args.stage], **kw), args.nproc, out_path)
        print("start     seed  pass   sep_oi   task_error  confirmed  restarts_to_confirm  iterations  kappa   valid")
        for r in sorted(rows, key=lambda r: (r["spec"]["family"], r["spec"]["seed"])):
            if r.get("error"):
                print("ERRORED CELL:", r["spec"], "\n", r["error"].strip().splitlines()[-1])
                continue
            print(f"  {r['spec']['family']:<9}{r['spec']['seed']:>3}  {str(r['ceiling_pass']):<5}{r['sep_oi']:>+9.4f}"
                  f"{r['final_error']:>12.2e}  {str(r['confirmed']):<9}{r['confirmations']:>8}{r['nit']:>19}"
                  f"{r['device']['kappa']:>9.3f}   {r['valid']}")
        return 1 if any(r.get("error") for r in rows) else 0
    if args.stage == 0:
        specs = stage0()[:2] if args.quick else stage0()
    elif args.stage == 1:
        if args.quick:
            configs = [QUICK]
        else:
            with open(args.configs, encoding="utf-8") as f:
                configs = json.load(f)
        specs = stage1(configs)[:1] if args.quick else stage1(configs)
    elif args.stage == 2:
        specs = stage2(**quick)
    else:
        specs = stage3(**quick)
    t0 = time.time()
    rows = run_cells(specs, args.nproc, out_path)
    summary = summarize(rows, args.stage)
    _print(rows, summary)
    print(f"{len(rows)} cells, {time.time() - t0:.0f} s; rows in {out_path}")
    return exit_code(rows, summary)


if __name__ == "__main__":
    sys.exit(main())
