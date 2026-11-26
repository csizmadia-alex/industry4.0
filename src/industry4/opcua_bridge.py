"""OPC UA semantic device model of the inspection cell (bonus: OPC UA information model).

MQTT is the transport of the plant; this bridge exposes the *interpreted* cell state to an
OPC UA client (SCADA/MES) as a typed object, so the consumer needs no knowledge of the MQTT
topic layout or the JSON payloads.

    MQTT  state/cell (retained), health/edge  ──▶  InspectionCellType instance "Cell1"
    OPC UA method AcknowledgeReset()          ──▶  MQTT admin/operator {"cmd": "ack_reset"}

Information model (namespace ``opcua.namespace_uri``)::

    InspectionCellType : BaseObjectType
      State              String   INIT | RUNNING | DEGRADED | STOPPED | OFFLINE
      RejectRate         Double   ratio [0,1] over the rolling window (1 part = 1/window_size)
      AvailabilityProducing / AvailabilityQuality   Double ratio [0,1]
      LineRun            Boolean  belt interlock (false = belt halted by the state machine)
      EdgeOnline         Boolean  edge node heartbeat (health/edge)
      LatencyP95Ms       Double   [ms] end-to-end camera -> decision, p95 over the last 500 parts
      CusumScore         Double   CUSUM drift statistic (alarm threshold: state_machine.cusum_h)
      PartsInspected / PartsRejected   UInt32 counters since processor start
      AcknowledgeReset() method: the human-in-the-loop release of a quality STOP

Run:  python -m industry4.opcua_bridge      (endpoint: opcua.endpoint, default opc.tcp://127.0.0.1:4840)
Security (A5): anonymous, no encryption — development setting; on a real network the method
would need authentication and an authorisation check.
"""
from __future__ import annotations

import asyncio
import signal
import time

from asyncua import Server, ua

from .config import load_config
from .mqttutil import Heartbeat, connect, dumps, loads, make_client

# (browse name, UA type, initial value, mandatory modelling rule, description incl. unit)
VARIABLES = [
    ("State", ua.VariantType.String, "INIT", "cell state: INIT|RUNNING|DEGRADED|STOPPED|OFFLINE"),
    ("RejectRate", ua.VariantType.Double, 0.0, "ratio [0,1], rolling window of window_size parts"),
    ("AvailabilityProducing", ua.VariantType.Double, 0.0, "ratio [0,1]: time in RUNNING+DEGRADED / total"),
    ("AvailabilityQuality", ua.VariantType.Double, 0.0, "ratio [0,1]: time in RUNNING / total"),
    ("LineRun", ua.VariantType.Boolean, True, "belt interlock; false = halted by the state machine"),
    ("EdgeOnline", ua.VariantType.Boolean, False, "edge node heartbeat present"),
    ("LatencyP95Ms", ua.VariantType.Double, 0.0, "ms, camera->decision p95 over the last 500 parts"),
    ("CusumScore", ua.VariantType.Double, 0.0, "CUSUM drift statistic (dimensionless)"),
    ("PartsInspected", ua.VariantType.UInt32, 0, "count since processor start"),
    ("PartsRejected", ua.VariantType.UInt32, 0, "count of NOK verdicts since processor start"),
]


def map_state(body: dict) -> dict[str, object]:
    """state/cell payload -> {OPC UA variable name: value}; missing/None entries are skipped."""
    c = body.get("counters") or {}
    out = {
        "State": body.get("state"),
        "RejectRate": body.get("reject_rate"),
        "AvailabilityProducing": body.get("availability_producing"),
        "AvailabilityQuality": body.get("availability_quality"),
        "LineRun": body.get("line_run"),
        "LatencyP95Ms": (body.get("latency_ms") or {}).get("p95"),
        "CusumScore": body.get("cusum"),
        "PartsInspected": c.get("results"),
        "PartsRejected": c.get("nok"),
    }
    return {k: v for k, v in out.items() if v is not None}


async def serve(cfg, stop: asyncio.Event, ready: asyncio.Event | None = None) -> None:
    oc = cfg.opcua
    server = Server()
    await server.init()
    server.set_endpoint(oc.endpoint)
    server.set_server_name("Casting inspection cell")
    idx = await server.register_namespace(oc.namespace_uri)

    cell_type = await server.nodes.base_object_type.add_object_type(idx, "InspectionCellType")
    for name, vt, init, desc in VARIABLES:
        v = await cell_type.add_variable(idx, name, ua.Variant(init, vt))
        await v.set_modelling_rule(True)
        await v.write_attribute(ua.AttributeIds.Description, ua.DataValue(ua.Variant(
            ua.LocalizedText(desc), ua.VariantType.LocalizedText)))
    cell = await server.nodes.objects.add_object(idx, "Cell1", cell_type.nodeid)
    nodes = {name: await cell.get_child([f"{idx}:{name}"]) for name, *_ in VARIABLES}
    types = {name: vt for name, vt, *_ in VARIABLES}

    loop = asyncio.get_running_loop()
    client = make_client(cfg, "opcua", persistent=False)
    inbox: asyncio.Queue = asyncio.Queue()

    async def acknowledge_reset(parent):
        client.publish(cfg.topics.admin_operator, dumps({"cmd": "ack_reset", "via": "opcua"}), qos=1)
        return [ua.Variant(True, ua.VariantType.Boolean)]

    await cell.add_method(idx, "AcknowledgeReset", acknowledge_reset, [], [ua.VariantType.Boolean])

    def on_connect(c, userdata, flags, rc, props=None):
        c.subscribe([(cfg.topics.state_cell, 1), (f"{cfg.topics.health}/edge", 1)])

    def on_message(c, userdata, msg):
        try:
            body = loads(msg.payload)
        except ValueError:                               # empty retained clear etc.
            return
        loop.call_soon_threadsafe(inbox.put_nowait, (msg.topic, body))

    client.on_connect, client.on_message = on_connect, on_message
    connect(client, cfg)
    hb = Heartbeat(client, cfg, "opcua")
    hb.start()

    async with server:
        print(f"[opcua] up at {oc.endpoint}  ns={oc.namespace_uri}", flush=True)
        if ready is not None:
            ready.set()
        while not stop.is_set():
            try:
                topic, body = await asyncio.wait_for(inbox.get(), 0.25)
            except asyncio.TimeoutError:
                continue
            if topic == cfg.topics.state_cell:
                values = map_state(body)
            else:                                        # health/edge
                values = {"EdgeOnline": body.get("status") == "online"}
            for name, val in values.items():
                await nodes[name].write_value(ua.Variant(val, types[name]))
        hb.goodbye()
        time.sleep(0.2)
        client.loop_stop()
        client.disconnect()


def main() -> None:
    cfg = load_config()

    async def runner():
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(s, stop.set)
        await serve(cfg, stop)

    asyncio.run(runner())


if __name__ == "__main__":
    main()
