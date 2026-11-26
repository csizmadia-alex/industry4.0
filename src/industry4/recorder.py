"""Independent observer: records every message on factory/cell1/# to JSONL.

It is the *verification* instrument, not part of the plant. Image bodies are stripped.
Each record carries the local monotonic receive time (``t_rx_ns``) so end-to-end
latency can be recomputed independently of the processor.
"""
from __future__ import annotations

import argparse
import json
import signal
import threading
import time

from .config import abspath, load_config
from .mqttutil import connect, loads, make_client, now_ns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config()
    out = abspath(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fh = open(out, "w", encoding="utf-8")
    lock = threading.Lock()
    stop = threading.Event()

    # persistent session so the broker queues QoS1 across a broker restart; wipe stale session first
    wipe = make_client(cfg, "recorder", persistent=False, client_id="cell1-recorder")
    connect(wipe, cfg)
    time.sleep(0.3)
    wipe.loop_stop()
    wipe.disconnect()

    client = make_client(cfg, "recorder", persistent=True, client_id="cell1-recorder")
    client.will_clear()

    def on_connect(c, userdata, flags, rc, props=None):
        c.subscribe("factory/cell1/#", qos=1)

    def on_message(c, userdata, msg):
        t = now_ns()
        try:
            body = loads(msg.payload)
        except ValueError:
            body = {"_raw": True}
        if isinstance(body, dict):
            body.pop("image_b64", None)
        rec = {"topic": msg.topic, "t_rx_ns": t, "t_rx_wall": time.time(), "retain": bool(msg.retain),
               "qos": msg.qos, "dup": bool(msg.dup), "body": body}
        with lock:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    client.on_connect, client.on_message = on_connect, on_message
    connect(client, cfg)
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    while not stop.is_set():
        stop.wait(0.5)
        with lock:
            fh.flush()
    client.loop_stop()
    client.disconnect()
    with lock:
        fh.close()


if __name__ == "__main__":
    main()
