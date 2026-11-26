#!/usr/bin/env python
"""Runs the verification experiments. Raw data goes to results/<experiment>/.

    python scripts/run_experiments.py e1 e2 e3 ...      (or: all)
    python scripts/run_experiments.py e3 --quick        (shorter, for smoke-testing)

Requires the Mosquitto broker (docker compose up -d) and a trained model (python -m industry4.train).
Experiments:
  e1  nominal timing baseline (2 parts/s, 500 parts)
  e1b Nagle x delayed-ACK A/B (tcp_nodelay off vs on)
  e2x load sweep extension past saturation
  e2  load sweep: latency vs. offered rate, saturation point, stale-frame policy under overload
  e3  fault injection: defect-rate step -> DEGRADED -> STOPPED -> operator ack (8 replications)
  e4  fault injection: edge node crash (SIGKILL) / freeze (SIGSTOP) and restart; belt stop on OFFLINE on/off, stale-frame rule on/off (13 runs)
  e5  fault injection: broker outage (naive vs link-aware watchdog; stale policy; 3 replications per variant)
  e6  sensor degradation: illumination drift sweep
  e7  false-alarm check at baseline (3000 parts) with thresholds from the binomial design
  e8  Grad-CAM decoupling A/B/C: inline in the inference loop vs. own thread vs. own process (3 replications)
"""
from __future__ import annotations

import json
import signal
import sqlite3
import sys
import time
from pathlib import Path

from industry4.harness import Stack, broker_cmd, wait_broker
from industry4.config import ROOT, load_config

QUICK = "--quick" in sys.argv


def save(stack: Stack, meta: dict) -> None:
    (stack.dir / "meta.json").write_text(json.dumps(meta, indent=2))


def transitions(stack: Stack):
    con = sqlite3.connect(stack.dir / "cell_state.db")
    try:
        return con.execute("select id,t_wall,src,dst,reason from transitions order by id").fetchall()
    finally:
        con.close()


def wait_transition(stack: Stack, dst: str, after_id: int = 0, timeout: float = 60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for row in transitions(stack):
            if row[0] > after_id and row[3] == dst:
                return row
        time.sleep(0.1)
    return None


def last_tid(stack: Stack) -> int:
    tr = transitions(stack)
    return tr[-1][0] if tr else 0


def mark() -> dict:
    return {"mono_ns": time.monotonic_ns(), "wall": time.time()}


# ----------------------------------------------------------------------------- e1
def e1():
    n = 100 if QUICK else 500
    with Stack("e1_baseline") as s:
        p = s.conveyor(2.0, 0.02, count=n, run_id="e1")
        p.wait()
        time.sleep(2.5)
        save(s, {"rate": 2.0, "defect_rate": 0.02, "count": n})


# ----------------------------------------------------------------------------- e1b
def e1b():
    n = 100 if QUICK else 300
    for nd in (False, True):
        with Stack(f"e1b_nodelay_{'on' if nd else 'off'}", {"mqtt": {"tcp_nodelay": nd}}) as s:
            p = s.conveyor(10.0, 0.02, count=n, run_id="n1")
            p.wait()
            time.sleep(2.5)
            save(s, {"rate": 10.0, "tcp_nodelay": nd, "count": n})


# ----------------------------------------------------------------------------- e2
def e2():
    rates = [5, 10, 20, 40, 60, 80, 100]
    variants = [(r, 0) for r in rates] + [(80, 1500), (100, 1500)]   # (rate, max_frame_age_ms)
    if QUICK:
        variants = [(10, 0), (80, 0)]
    for rate, age in variants:
        n = int(min(800, max(200, rate * 8)))
        if QUICK:
            n = 100
        name = f"e2_rate{rate}_age{age}"
        # queue_max 200 = the deliberately oversized baseline (the shipped default is 15, see e2q)
        ov = {"model": {"max_frame_age_ms": age, "queue_max": 200}, "state_machine": {"degraded_max_reject_rate": 1.0}}
        with Stack(name, ov) as s:
            m0 = mark()
            p = s.conveyor(float(rate), 0.02, count=n, run_id=f"r{rate}")
            p.wait()
            time.sleep(4 if rate >= 60 else 2.5)
            # drain: wait until edge queue is empty (heartbeat reports it); bounded wait
            time.sleep(min(10, 0.3 * (n / 60)))
            save(s, {"rate": rate, "count": n, "max_frame_age_ms": age, "queue_max": 200, "t0": m0})
        print(f"[e2] rate {rate} age {age} done", flush=True)


def e2x():
    """Extension of e2 past the real saturation point (found after e2: capacity ~ 112/s, not the 57/s first predicted)."""
    variants = [(120, 0), (150, 0), (200, 0), (300, 0), (150, 1500), (200, 1500), (300, 1500)]
    if QUICK:
        variants = [(150, 0)]
    for rate, age in variants:
        n = int(min(1500, rate * 8))
        ov = {"model": {"max_frame_age_ms": age, "queue_max": 200}, "state_machine": {"degraded_max_reject_rate": 1.0}}
        with Stack(f"e2_rate{rate}_age{age}", ov) as s:
            m0 = mark()
            p = s.conveyor(float(rate), 0.02, count=n, run_id=f"r{rate}", pool=60)
            p.wait()
            time.sleep(6)
            time.sleep(min(15, 0.4 * (n / 60)))              # let the backlog drain
            save(s, {"rate": rate, "count": n, "max_frame_age_ms": age, "queue_max": 200, "t0": m0})
        print(f"[e2x] rate {rate} age {age} done", flush=True)


def e2q():
    """Overload with the queue bound sized from the latency budget: queue_max ~ 0.2 s / 13 ms loaded service time ~ 15 (= the
    shipped default). 10 and 20 show the sensitivity of the sizing rule."""
    variants = [(r, q) for q in (15, 10, 20) for r in (100, 150, 300)] if not QUICK else [(150, 15)]
    for rate, qmax in variants:
        n = int(min(1500, rate * 8))
        ov = {"model": {"max_frame_age_ms": 0, "queue_max": qmax}, "state_machine": {"degraded_max_reject_rate": 1.0}}
        with Stack(f"e2_rate{rate}_age0_q{qmax}", ov) as s:
            p = s.conveyor(float(rate), 0.02, count=n, run_id=f"q{rate}", pool=60)
            p.wait()
            time.sleep(8)
            save(s, {"rate": rate, "count": n, "max_frame_age_ms": 0, "queue_max": qmax})
        print(f"[e2q] rate {rate} queue_max {qmax} done", flush=True)


# ----------------------------------------------------------------------------- e3
def e3():
    reps = 2 if QUICK else 8
    rate = 10.0
    for r in range(reps):
        with Stack(f"e3_step_{r}", {"conveyor": {"seed": 1000 + r}}) as s:
            s.conveyor(rate, 0.02, run_id=f"s{r}", seed=1000 + r)
            time.sleep(13)                                     # window fills, baseline RUNNING
            tid = last_tid(s)
            onset = mark()
            s.chaos(target="conveyor", defect_rate=0.40)       # fault: process drift -> 40 % defects
            deg = wait_transition(s, "DEGRADED", tid, 30)
            stp = wait_transition(s, "STOPPED", tid, 30)
            time.sleep(3.0)                                    # belt must be halted now
            # operator repairs the process, then acknowledges
            s.chaos(target="conveyor", defect_rate=0.02)
            ack = mark()
            s.operator("ack_reset")
            rec = wait_transition(s, "RUNNING", stp[0] if stp else tid, 30)
            time.sleep(2.0)
            save(s, {"rate": rate, "seed": 1000 + r, "onset": onset, "ack": ack,
                     "degraded": deg, "stopped": stp, "recovered": rec})
        print(f"[e3] rep {r}: degraded={deg and deg[1]-onset['wall']:.2f}s stopped={stp and stp[1]-onset['wall']:.2f}s", flush=True)


# ----------------------------------------------------------------------------- e4
def e4():
    # (failure mode, max_frame_age_ms, offline_stops_line)
    #  crash  = SIGKILL: TCP closes, broker fires the LWT immediately
    #  freeze = SIGSTOP: socket stays open, only the heartbeat watchdog can notice (LWT after 1.5 x keepalive)
    #  offline_stops_line=False reproduces the earlier behaviour (belt keeps producing uninspected parts)
    reps = ([("crash", 1500, True)] * 2 + [("freeze", 1500, True)] * 2) if QUICK else (
        [("crash", 1500, True)] * 3 + [("freeze", 1500, True)] * 4
        + [("crash", 1500, False)] * 3 + [("crash", 0, False)] * 3)       # last two groups: stale-frame rule on vs. off
    for i, (mode, age, stop_line) in enumerate(reps):
        tag = f"age{age}_{'linestop' if stop_line else 'beltruns'}"
        ov = {"model": {"max_frame_age_ms": age}, "state_machine": {"offline_stops_line": stop_line}}
        with Stack(f"e4_{mode}_{i}_{tag}", ov) as s:
            s.conveyor(5.0, 0.02, run_id=f"c{i}")
            time.sleep(14)                                     # RUNNING established
            tid = last_tid(s)
            fail_wall = time.time()
            fail = mark()
            if mode == "crash":
                s.kill("edge", signal.SIGKILL)
            else:
                s.procs["edge"].send_signal(signal.SIGSTOP)
            off = wait_transition(s, "OFFLINE", tid, 30)
            left = 12 - (time.time() - fail_wall)
            if left > 0:
                time.sleep(left)
            if mode == "freeze":
                s.kill("edge", signal.SIGKILL)                 # operator/orchestrator replaces the hung node
            restart = mark()
            s.start_edge()
            ini = wait_transition(s, "INIT", off[0] if off else tid, 30)
            run = wait_transition(s, "RUNNING", off[0] if off else tid, 40)
            time.sleep(2.0)
            save(s, {"mode": mode, "stale_policy": "on" if age else "off", "max_frame_age_ms": age,
                     "offline_stops_line": stop_line, "fail": fail,
                     "fail_wall": fail_wall, "offline": off, "restart": restart,
                     "restored_init": ini, "running_again": run})
        print(f"[e4] rep {i} ({mode},{tag}): OFFLINE after {off and off[1]-fail_wall:.2f}s ({off and off[4]})", flush=True)


# ----------------------------------------------------------------------------- e5
def e5():
    # (tag, docker action, link_loss_offline, max_frame_age_ms)
    #  stop = graceful: Mosquitto flushes persistence and publishes the clients' LWTs
    #  kill = hard crash: no LWT, no persistence flush (queued QoS1 state may be lost)
    variants = [("graceful_naive", "stop", False, 0), ("graceful_failsafe_stale", "stop", True, 1500),
                ("hard_naive", "kill", False, 0), ("hard_failsafe_stale", "kill", True, 1500)]
    reps = 1 if QUICK else 3
    if QUICK:
        variants = variants[:1]
    for (tag, action, failsafe, age), rep in [(v, r) for r in range(reps) for v in variants]:
        ov = {"state_machine": {"link_loss_offline": failsafe}, "model": {"max_frame_age_ms": age}}
        with Stack(f"e5_outage_{tag}_r{rep}", ov) as s:
            s.conveyor(10.0, 0.02, run_id=f"b{tag[:4]}")
            time.sleep(13)
            tid = last_tid(s)
            t_down = mark()
            broker_cmd(action)
            time.sleep(6.0)
            t_up = mark()
            broker_cmd("start")
            wait_broker(s.cfg)
            time.sleep(14)                                     # reconnect + recovery
            # stop the conveyor first so the flow can drain and be accounted for
            s.procs[next(k for k in s.procs if k.startswith("conveyor"))].send_signal(signal.SIGTERM)
            time.sleep(8)
            save(s, {"variant": tag, "rep": rep, "docker_action": action, "link_loss_offline": failsafe,
                     "max_frame_age_ms": age, "broker_down": t_down, "broker_up": t_up,
                     "transitions_before": tid})
        print(f"[e5] {tag} r{rep} done; transitions: {[(round(t[1]-t_down['wall'],1), t[2], t[3], t[4][:28]) for t in transitions(s)]}", flush=True)


# ----------------------------------------------------------------------------- e6
def e6():
    gains = [1.0, 0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05] if not QUICK else [1.0, 0.1]
    ov = {"state_machine": {"degraded_max_reject_rate": 1.0}}    # characterisation: interlock disabled
    with Stack("e6_illumination", ov) as s:
        s.conveyor(10.0, 0.5, run_id="il")                      # 50 % real defects: measures both FN (miss) and FP
        time.sleep(3)
        marks = []
        for g in gains:
            s.chaos(target="edge", illum_gain=g)
            time.sleep(2.0)
            a = mark()
            time.sleep(8 if QUICK else 20)
            b = mark()
            marks.append({"gain": g, "a": a, "b": b})
        save(s, {"marks": marks})
    print("[e6] done", flush=True)


# ----------------------------------------------------------------------------- e7
def e7():
    n = 600 if QUICK else 3000
    with Stack("e7_false_alarm") as s:
        p = s.conveyor(30.0, 0.02, count=n, run_id="fa", seed=77)
        p.wait()
        time.sleep(4)
        save(s, {"rate": 30.0, "count": n, "defect_rate": 0.02})


# ----------------------------------------------------------------------------- e8
def e8():
    """Grad-CAM decoupling A/B/C: inline (in the inference loop) vs. own thread vs. own process, at two loads:
    'l20' (20 parts/s, 20 % defects; light: every fifth part triggers an explanation) and 'l100' (100 parts/s, 50 % defects;
    heavy: inline service time = inference + 0.5 x Grad-CAM exceeds the 10 ms arrival period, a decoupled node does not).
    Interlock disabled (degraded_max_reject_rate 1.0): this characterises the edge node only."""
    reps = 1 if QUICK else 3
    loads = {"l20": (20.0, 0.20, 200 if QUICK else 600), "l100": (100.0, 0.50, 500 if QUICK else 2000)}
    for rep in range(reps):
        for load, (rate, defect, n) in loads.items():
            for mode in ("inline", "thread", "process"):
                ov = {"model": {"explain_mode": mode}, "state_machine": {"degraded_max_reject_rate": 1.0}}
                with Stack(f"e8_explain_{mode}_{load}_r{rep}", ov) as s:
                    p = s.conveyor(rate, defect, count=n, run_id=f"x{rep}", seed=500 + rep)
                    p.wait()
                    time.sleep(4)
                    save(s, {"rate": rate, "defect_rate": defect, "count": n, "explain_mode": mode, "load": load, "rep": rep})
                print(f"[e8] rep {rep} load={load} mode={mode} done", flush=True)


EXPS = {"e1": e1, "e1b": e1b, "e2": e2, "e2x": e2x, "e2q": e2q, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "e8": e8}

if __name__ == "__main__":
    want = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not want or want == ["all"]:
        want = list(EXPS)
    cfg = load_config()
    wait_broker(cfg)
    for name in want:
        t0 = time.time()
        print(f"=== {name} ===", flush=True)
        EXPS[name]()
        print(f"=== {name} finished in {time.time()-t0:.0f}s ===", flush=True)
