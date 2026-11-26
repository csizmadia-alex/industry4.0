"""OPC UA bridge: MQTT state/cell -> typed OPC UA object, and the AcknowledgeReset method -> MQTT.

Needs the Mosquitto broker on localhost:1883; skipped otherwise. Uses its own topic prefix and
OPC UA port so it never touches a running cell.
"""
import asyncio
import socket
import threading
import time

import paho.mqtt.client as mqtt
import pytest
from asyncua import Client

from industry4.config import load_config
from industry4.mqttutil import dumps, loads
from industry4.opcua_bridge import map_state, serve

PREFIX = "factory/_opcua_test"
PORT = 48401


def _cfg():
    cfg = load_config()
    cfg["topics"] = {k: v.replace("factory/cell1", PREFIX) for k, v in cfg["topics"].items()}
    cfg["opcua"] = dict(cfg["opcua"], endpoint=f"opc.tcp://127.0.0.1:{PORT}/t")
    cfg["mqtt"] = dict(cfg["mqtt"], client_id_prefix="opcuatest")
    return cfg


def _broker_up(cfg):
    try:
        socket.create_connection((cfg["mqtt"]["host"], cfg["mqtt"]["port"]), timeout=1).close()
        return True
    except OSError:
        return False


def test_map_state_skips_missing_values():
    m = map_state({"state": "DEGRADED", "reject_rate": 0.12, "latency_ms": {"p95": None},
                   "counters": {"results": 7, "nok": 1}, "line_run": True})
    assert m == {"State": "DEGRADED", "RejectRate": 0.12, "LineRun": True,
                 "PartsInspected": 7, "PartsRejected": 1}


@pytest.mark.timeout(60)
def test_bridge_exposes_state_and_ack_method():
    cfg = _cfg()
    if not _broker_up(cfg):
        pytest.skip("MQTT broker not running")

    acks = []
    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="opcuatest-sub")
    sub.on_connect = lambda c, u, f, rc, p=None: c.subscribe(cfg.topics.admin_operator, 1)
    sub.on_message = lambda c, u, m: acks.append(loads(m.payload))
    sub.connect(cfg["mqtt"]["host"], cfg["mqtt"]["port"])
    sub.loop_start()
    pub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="opcuatest-pub")
    pub.connect(cfg["mqtt"]["host"], cfg["mqtt"]["port"])
    pub.loop_start()

    async def scenario():
        stop, ready = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(serve(cfg, stop, ready))
        await asyncio.wait_for(ready.wait(), 20)
        pub.publish(cfg.topics.state_cell, dumps({
            "state": "STOPPED", "reject_rate": 0.31, "availability_producing": 0.8,
            "availability_quality": 0.7, "line_run": False, "cusum": 3.2,
            "latency_ms": {"p95": 12.5}, "counters": {"results": 60, "nok": 15}}), qos=1, retain=True)
        # retained, like the real heartbeat: the bridge may not have subscribed yet
        pub.publish(f"{cfg.topics.health}/edge", dumps({"status": "online"}), qos=1, retain=True)
        async with Client(cfg.opcua.endpoint) as c:
            idx = await c.get_namespace_index(cfg.opcua.namespace_uri)
            cell = await c.nodes.objects.get_child([f"{idx}:Cell1"])
            vals = {}
            for _ in range(40):                          # wait for MQTT -> OPC UA propagation
                vals = {n: await (await cell.get_child([f"{idx}:{n}"])).read_value()
                        for n in ("State", "RejectRate", "LineRun", "LatencyP95Ms",
                                  "PartsInspected", "PartsRejected", "EdgeOnline")}
                if vals["State"] == "STOPPED" and vals["EdgeOnline"]:
                    break
                await asyncio.sleep(0.25)
            await cell.call_method(f"{idx}:AcknowledgeReset")
            await asyncio.sleep(0.5)
        stop.set()
        await asyncio.wait_for(task, 10)
        return vals

    try:
        vals = asyncio.run(scenario())
    finally:
        pub.publish(cfg.topics.state_cell, b"", qos=1, retain=True).wait_for_publish()
        pub.publish(f"{cfg.topics.health}/edge", b"", qos=1, retain=True).wait_for_publish()
        pub.publish(f"{cfg.topics.health}/opcua", b"", qos=1, retain=True).wait_for_publish()
        for c in (pub, sub):
            c.loop_stop()
            c.disconnect()
    assert vals == {"State": "STOPPED", "RejectRate": 0.31, "LineRun": False, "LatencyP95Ms": 12.5,
                    "PartsInspected": 60, "PartsRejected": 15, "EdgeOnline": True}
    assert any(a.get("cmd") == "ack_reset" and a.get("via") == "opcua" for a in acks)
