"""Simulated conveyor + camera (the PHYSICAL part of the CPS).

Emits one frame per part at a constant belt rate. Images come from a pre-rendered pool
so that rendering cost stays outside the timed path (assumption A3). The
ground truth is published on a separate SIMULATION-ONLY topic; the plant
components never subscribe to it.

Run-time control (all over MQTT, i.e. the same channel an operator would use):
  cmd_line      {"run": false}                       -> belt stops (quality interlock)
  admin_chaos   {"target":"conveyor","defect_rate":0.4,"rate":10}
"""
from __future__ import annotations

import argparse
import base64
import random
import signal
import threading
import time
import uuid

from .config import abspath, load_config
from .mqttutil import Heartbeat, connect, dumps, loads, make_client, now_ns
from .synth import make_source, to_jpeg


def build_pool(cfg, per_class: int):
    src = make_source(cfg, abspath(cfg.paths.data_dir))
    pools = {"OK": [], "NOK": []}
    saved = src.defect_rate
    for truth, rate in (("OK", 0.0), ("NOK", 1.0)):
        src.defect_rate = rate
        for _ in range(per_class):
            s = src.next()
            pools[truth].append((to_jpeg(s.image, cfg.conveyor.jpeg_quality), s.defect_type))
    src.defect_rate = saved
    return pools, src.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float)
    ap.add_argument("--defect-rate", type=float)
    ap.add_argument("--count", type=int, default=0, help="stop after N parts (0 = endless)")
    ap.add_argument("--run-id", default=uuid.uuid4().hex[:8])
    ap.add_argument("--pool", type=int, default=120, help="pre-rendered images per class")
    a = ap.parse_args()

    cfg = load_config()
    rate = a.rate or cfg.conveyor.parts_per_second
    defect_rate = cfg.conveyor.defect_rate if a.defect_rate is None else a.defect_rate
    state = {"run": True, "rate": rate, "defect_rate": defect_rate}
    stop = threading.Event()
    line_known = threading.Event()                 # set once the (retained) interlock state has been received

    pools, src_name = build_pool(cfg, a.pool)
    rng = random.Random(cfg.conveyor.seed)

    client = make_client(cfg, "conveyor", persistent=False)

    def on_connect(c, userdata, flags, rc, props=None):
        c.subscribe([(cfg.topics.cmd_line, 1), (cfg.topics.admin_chaos, 1)])

    def on_message(c, userdata, msg):
        try:
            body = loads(msg.payload)
        except ValueError:
            return
        if msg.topic == cfg.topics.cmd_line:
            state["run"] = bool(body.get("run", True))
            line_known.set()
        elif body.get("target") in (None, "conveyor"):
            if "defect_rate" in body:
                state["defect_rate"] = float(body["defect_rate"])
            if "rate" in body:
                state["rate"] = float(body["rate"])

    client.on_connect, client.on_message = on_connect, on_message
    connect(client, cfg)
    hb = Heartbeat(client, cfg, "conveyor",
                   extra=lambda: {"run": state["run"], "rate": state["rate"],
                                  "defect_rate": state["defect_rate"], "source": src_name})
    hb.start()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    # A belt (re)started while the interlock is asserted must not run: wait for the retained cmd/line before the first
    # part. No retained message within the grace period = the processor never halted the line.
    line_known.wait(1.0)
    print(f"[conveyor] run_id={a.run_id} source={src_name} rate={rate}/s defect_rate={defect_rate}", flush=True)
    seq = 0
    next_t = time.monotonic()
    while not stop.is_set() and (a.count == 0 or seq < a.count):
        if not state["run"]:                       # belt halted by interlock
            time.sleep(0.05)
            next_t = time.monotonic()
            continue
        period = 1.0 / state["rate"]
        next_t += period
        delay = next_t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_t = time.monotonic()              # cannot keep up: do not burst to catch up
        if not state["run"]:                       # interlock arrived while the part was "on its way": it must not be
            continue                               # released (the loop top resets the schedule); checked right before emit
        nok = rng.random() < state["defect_rate"]
        jpeg, dtype = rng.choice(pools["NOK" if nok else "OK"])
        part_id = f"{a.run_id}-{seq:06d}"
        client.publish(cfg.topics.truth, dumps({"run_id": a.run_id, "seq": seq, "part_id": part_id,
                                                "truth": "NOK" if nok else "OK", "defect_type": dtype}),
                       qos=1)
        client.publish(cfg.topics.frame, dumps({
            "run_id": a.run_id, "seq": seq, "part_id": part_id,
            "t_emit_ns": now_ns(), "t_wall": time.time(),
            "fmt": "jpeg", "image_b64": base64.b64encode(jpeg).decode()}),
            qos=cfg.mqtt.qos_data)
        seq += 1

    # let QoS1 flush, then leave cleanly
    time.sleep(0.5)
    hb.goodbye()
    time.sleep(0.2)
    client.loop_stop()
    client.disconnect()
    print(f"[conveyor] done, {seq} parts", flush=True)


if __name__ == "__main__":
    main()
