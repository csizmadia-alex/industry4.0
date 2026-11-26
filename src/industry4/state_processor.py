"""State interpreter (LOGICAL part of the CPS): results -> cell state -> control decisions.

Subscribes : inspection/result, health/#, admin/operator
Publishes  : state/cell (retained), actuator/reject (per NOK part), cmd/line (retained,
             belt run/stop interlock), metrics/latency (per part)
Persists   : SQLite (transitions, parts) for audit trail and availability accounting.
"""
from __future__ import annotations

import argparse
import signal
import sqlite3
import statistics
import threading
import time
from collections import deque

from .config import abspath, load_config
from .mqttutil import Heartbeat, connect, dumps, loads, make_client, now_ns
from .state_machine import AvailabilityTracker, CellStateMachine, Params, State, Transition

SCHEMA = """
CREATE TABLE IF NOT EXISTS transitions(
  id INTEGER PRIMARY KEY, run TEXT, t_wall REAL, t_mono_ns INTEGER, src TEXT, dst TEXT, reason TEXT, reject_rate REAL);
CREATE TABLE IF NOT EXISTS parts(
  run_id TEXT, seq INTEGER, part_id TEXT, label TEXT, p_nok REAL, inference_ms REAL,
  hop1_ms REAL, queue_ms REAL, hop2_ms REAL, e2e_ms REAL, t_wall REAL, PRIMARY KEY(run_id, seq));
"""


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--fresh-db", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    sm_cfg = cfg.state_machine
    db_path = abspath(a.db or cfg.paths.sqlite_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if a.fresh_db and db_path.exists():
        db_path.unlink()
    db = sqlite3.connect(db_path, check_same_thread=False)
    db.executescript(SCHEMA)
    lock = threading.RLock()

    sm = CellStateMachine(Params.from_cfg(cfg))
    avail = AvailabilityTracker(time.time())
    counters = {"results": 0, "nok": 0, "cusum_alarms": 0, "errors": 0, "duplicates": 0, "link_losses": 0}
    lat = deque(maxlen=500)
    seen: set[tuple] = set()
    edge = {"alive": False, "last_hb": 0.0, "last_result": time.time(), "line_run": True,
            "off_since": 0.0, "probe_until": 0.0}
    link = {"up": False, "since": time.time()}
    stop = threading.Event()

    client = make_client(cfg, "processor")

    # ---------------------------------------------------------------- publishing
    def publish_state(reason: str = "periodic") -> None:
        now = time.time()
        a_prod, a_qual = avail.availability(now)
        body = {
            "state": sm.state.value, "reject_rate": round(sm.reject_rate, 4),
            "window_n": len(sm.window), "window_size": sm.p.window_size,
            "availability_producing": round(a_prod, 4), "availability_quality": round(a_qual, 4),
            "time_in_state_s": {k.value: round(v, 2) for k, v in avail.totals(now).items()},
            "cusum": round(sm.cusum.s, 3), "counters": dict(counters),
            "latency_ms": {"p50": pct(list(lat), 0.5), "p95": pct(list(lat), 0.95),
                           "p99": pct(list(lat), 0.99), "n": len(lat)},
            "line_run": edge["line_run"], "reason": reason,
            "t_wall": now, "t_mono_ns": now_ns(),
        }
        client.publish(cfg.topics.state_cell, dumps(body), qos=1, retain=True)

    def set_line(run: bool) -> None:
        edge["line_run"] = run
        client.publish(cfg.topics.cmd_line, dumps({"run": run, "t_wall": time.time()}), qos=1, retain=True)

    def apply(trs: list[Transition]) -> None:
        for tr in trs:
            avail.enter(tr.dst, tr.t)
            with lock:
                db.execute("INSERT INTO transitions(run,t_wall,t_mono_ns,src,dst,reason,reject_rate) VALUES(?,?,?,?,?,?,?)",
                           ("", tr.t, now_ns(), tr.src.value, tr.dst.value, tr.reason, tr.reject_rate))
                db.commit()
            print(f"[proc] {tr.src.value} -> {tr.dst.value} ({tr.reason})", flush=True)
            if tr.dst is State.STOPPED:
                set_line(False)                          # control decision: halt the belt
            elif tr.dst is State.OFFLINE and sm_cfg.get("offline_stops_line", False):
                edge["off_since"], edge["probe_until"] = time.time(), 0.0
                set_line(False)                          # fail-safe: no inspection path -> do not produce uninspected parts
            elif tr.src in (State.STOPPED, State.OFFLINE):
                set_line(True)                           # operator ack (STOPPED) or inspection path restored (OFFLINE)
                edge["last_result"] = time.time()        # restart the watchdog clock: the belt was idle until now
            publish_state(f"transition {tr.src.value}->{tr.dst.value}")

    # ---------------------------------------------------------------- handlers
    def on_disconnect(c, userdata, flags, rc, props=None):
        link["up"] = False
        counters["link_losses"] += 1
        print("[proc] broker link lost", flush=True)
        if sm_cfg.link_loss_offline:
            # Without the broker no verdict can reach us: the inspection path is unavailable.
            with lock:
                edge["alive"] = False                    # next fresh heartbeat/result restores
                apply(sm.on_edge_lost(time.time(), "broker link lost"))

    def on_connect(c, userdata, flags, rc, props=None):
        link["up"], link["since"] = True, time.time()
        c.subscribe([(cfg.topics.inspection_result, cfg.mqtt.qos_data),
                     (cfg.topics.inspection_error, 1),
                     (f"{cfg.topics.health}/edge", 1),
                     (cfg.topics.admin_operator, 1)])

    def on_result(body: dict, t_rx: int) -> None:
        key = (body["run_id"], body["seq"])
        with lock:
            if key in seen:                              # QoS1 may deliver duplicates
                counters["duplicates"] += 1
                return
            seen.add(key)
            nok = body["label"] == "NOK"
            counters["results"] += 1
            counters["nok"] += int(nok)
            edge["last_result"] = time.time()
            if sm.state is State.OFFLINE:
                apply(sm.on_edge_restored(time.time()))
            trs, alarm = sm.on_result(nok, time.time())
            if nok:                                      # simulated diverter command (QoS1)
                client.publish(cfg.topics.actuator_reject, dumps(
                    {"run_id": body["run_id"], "seq": body["seq"], "part_id": body["part_id"],
                     "t_emit_ns": body["t_emit_ns"], "t_cmd_ns": now_ns()}), qos=1)
            if alarm:
                counters["cusum_alarms"] += 1
                print(f"[proc] CUSUM drift alarm at part {body['part_id']}", flush=True)
            apply(trs)
            t_done = now_ns()
            hop1 = (body["t_edge_rx_ns"] - body["t_emit_ns"]) / 1e6
            qms = (body["t_infer_start_ns"] - body["t_edge_rx_ns"]) / 1e6
            hop2 = (t_rx - body["t_result_pub_ns"]) / 1e6
            e2e = (t_done - body["t_emit_ns"]) / 1e6
            lat.append(e2e)
            client.publish(cfg.topics.metrics_latency, dumps({
                "run_id": body["run_id"], "seq": body["seq"], "hop1_ms": round(hop1, 3),
                "queue_ms": round(qms, 3), "inference_ms": body["inference_ms"],
                "hop2_ms": round(hop2, 3), "e2e_ms": round(e2e, 3), "cusum_alarm": alarm}), qos=0)
            db.execute("INSERT OR IGNORE INTO parts VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       (body["run_id"], body["seq"], body["part_id"], body["label"], body["p_nok"],
                        body["inference_ms"], hop1, qms, hop2, e2e, time.time()))

    def on_message(c, userdata, msg):
        t_rx = now_ns()
        try:
            body = loads(msg.payload)
        except ValueError:
            return
        t = msg.topic
        if t == cfg.topics.inspection_result:
            on_result(body, t_rx)
        elif t == cfg.topics.inspection_error:
            counters["errors"] += 1
            if body.get("part_id"):                      # fail-safe: an uninspected part must not pass as OK
                client.publish(cfg.topics.actuator_reject, dumps(
                    {"run_id": body.get("run_id"), "seq": body.get("seq"), "part_id": body["part_id"],
                     "reason": f"uninspected:{body.get('error')}", "t_cmd_ns": now_ns()}), qos=1)
        elif t == f"{cfg.topics.health}/edge":
            with lock:
                if body.get("status") == "online":
                    edge["last_hb"] = time.time()
                    if not edge["alive"]:
                        edge["alive"] = True
                        apply(sm.on_edge_restored(time.time()))
                else:                                    # LWT or goodbye
                    edge["alive"] = False
                    apply(sm.on_edge_lost(time.time(), "edge LWT/offline message"))
        elif t == cfg.topics.admin_operator:
            if body.get("cmd") == "ack_reset":
                with lock:
                    if sm.state is State.STOPPED and not edge["alive"]:
                        # Releasing the interlock without an inspection path would run the belt uninspected.
                        print("[proc] ack_reset refused: edge node is not alive", flush=True)
                        publish_state("ack refused: edge offline")
                    else:
                        apply(sm.on_operator_reset(time.time()))

    client.on_connect, client.on_message, client.on_disconnect = on_connect, on_message, on_disconnect
    connect(client, cfg)
    hb = Heartbeat(client, cfg, "processor")
    hb.start()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    set_line(True)
    publish_state("startup")
    print(f"[proc] up, thresholds run<={sm.p.running_max} degr<={sm.p.degraded_max} window={sm.p.window_size}", flush=True)

    # ---------------------------------------------------------------- watchdog loop
    last_pub = 0.0
    while not stop.is_set():
        now = time.time()
        with lock:
            if edge["alive"] and now - edge["last_hb"] > sm_cfg.heartbeat_timeout_s:
                edge["alive"] = False
                apply(sm.on_edge_lost(now, f"edge heartbeat missing > {sm_cfg.heartbeat_timeout_s}s"))
            elif (sm.state in (State.RUNNING, State.DEGRADED) and edge["line_run"]
                  and now - edge["last_result"] > sm_cfg.result_timeout_s):
                apply(sm.on_edge_lost(now, f"no result for > {sm_cfg.result_timeout_s}s"))
            elif (sm.state is State.INIT and not edge["alive"]
                  and now - max(edge["last_hb"], edge["last_result"]) > sm_cfg.result_timeout_s):
                # INIT used to be outside both watchdogs: with no edge node ever heard from, the belt kept producing
                # uninspected parts and the cell stayed INIT for ever. No sign of life (heartbeat/result) -> OFFLINE.
                apply(sm.on_edge_lost(now, f"no edge heartbeat/result for > {sm_cfg.result_timeout_s}s in INIT"))
            elif sm.state is State.OFFLINE and edge["alive"] and sm_cfg.get("offline_stops_line", False):
                # OFFLINE with a live heartbeat = "no result" timeout (belt idle or edge inference stuck). The interlock
                # holds the belt, but only a part can produce the result that restores us -> without this the cell
                # would stay OFFLINE for ever. Release the belt briefly as a probe; no result in time -> halt again.
                if edge["line_run"]:
                    if now >= edge["probe_until"]:
                        set_line(False)
                        edge["off_since"] = now
                        print("[proc] recovery probe: no result, belt halted again", flush=True)
                elif now - edge["off_since"] > sm_cfg.get("probe_interval_s", sm_cfg.result_timeout_s):
                    edge["probe_until"] = now + sm_cfg.get("probe_window_s", 5.0)
                    set_line(True)
                    print("[proc] recovery probe: belt released to obtain one result", flush=True)
            db.commit()
        if now - last_pub >= 1.0:
            with lock:
                set_line(edge["line_run"])               # interlock is level-signalled, not only edge-signalled
                publish_state()
            last_pub = now
        stop.wait(0.25)

    hb.goodbye()
    time.sleep(0.2)
    client.loop_stop()
    client.disconnect()
    db.commit()


if __name__ == "__main__":
    main()
