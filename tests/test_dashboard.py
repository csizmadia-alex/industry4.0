"""Dashboard (the HUMAN part of the CPS) under Streamlit's headless AppTest, against a real broker.

Uses an isolated topic prefix so it never touches a running cell. Checks that
  * the published cell state is rendered (state banner, reject-rate metric),
  * a STOPPED cell offers the operator acknowledgement, and clicking it publishes `ack_reset` on MQTT,
  * a RUNNING cell offers no acknowledgement button.
"""
import json
import os
import socket
import time
from pathlib import Path

import paho.mqtt.client as mqtt
import pytest
from streamlit.testing.v1 import AppTest

from industry4.config import ROOT, load_config

PREFIX = "factory/_dashboard_test"
STALE_S = 10.0
CFG0 = load_config()


def _broker_up():
    try:
        socket.create_connection((CFG0.mqtt.host, CFG0.mqtt.port), timeout=1).close()
        return True
    except OSError:
        return False


pytestmark = [pytest.mark.skipif(not _broker_up(), reason="MQTT broker not running (docker compose up -d)"),
              pytest.mark.timeout(120)]


def _state(state: str, rate: float) -> dict:
    return {"state": state, "reject_rate": rate, "window_n": 50, "window_size": 50,
            "availability_producing": 0.97, "availability_quality": 0.9,
            "time_in_state_s": {}, "cusum": 0.0,
            "counters": {"results": 120, "nok": 15, "cusum_alarms": 1, "errors": 0, "duplicates": 0, "link_losses": 0},
            "latency_ms": {"p50": 8.0, "p95": 12.5, "p99": 15.0, "n": 100},
            "line_run": state != "STOPPED", "reason": "test", "t_wall": time.time(), "t_mono_ns": time.monotonic_ns()}


@pytest.fixture()
def app(monkeypatch):
    topics = {k: v.replace("factory/cell1", PREFIX) for k, v in CFG0["topics"].items()}
    monkeypatch.setenv("CELL_CONFIG_OVERRIDE", json.dumps({"topics": topics, "mqtt": {"client_id_prefix": "dashtest"},
                                                         "dashboard": {"stale_after_s": STALE_S}}))
    pub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dashtest-pub-{time.time_ns()}")
    pub.connect(CFG0.mqtt.host, CFG0.mqtt.port, 10)
    pub.loop_start()
    got: list[dict] = []
    sub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dashtest-sub-{time.time_ns()}")
    sub.on_message = lambda c, u, m: got.append(json.loads(m.payload))
    sub.connect(CFG0.mqtt.host, CFG0.mqtt.port, 10)
    sub.subscribe(topics["admin_operator"], qos=1)
    sub.loop_start()
    at = AppTest.from_file(str(ROOT / "src" / "industry4" / "dashboard.py"), default_timeout=15)
    yield at, pub, topics, got
    pub.publish(topics["state_cell"], b"", qos=1, retain=True).wait_for_publish()
    for c in (pub, sub):
        c.loop_stop()
        c.disconnect()


def _run_until(at, pred, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        at.run()
        if pred(at):
            return True
        time.sleep(0.5)
    return False


def _banner(at, text):
    return any(text in m.value for m in at.markdown)


def test_stopped_state_is_shown_and_operator_ack_is_published(app):
    at, pub, topics, got = app
    pub.publish(topics["state_cell"], json.dumps(_state("STOPPED", 0.31)), qos=1, retain=True).wait_for_publish()
    assert _run_until(at, lambda a: _banner(a, "LEÁLLÍTVA")), "STOPPED banner never rendered"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Selejtarány (ablak)"] == "31.0 %"
    assert metrics["Késleltetés p95"].startswith("12")
    btn = [b for b in at.button if "ack_reset" in b.label]
    assert btn, "no operator acknowledgement button while STOPPED"
    btn[0].click()
    at.run()
    t0 = time.time()
    while not got and time.time() - t0 < 5:
        time.sleep(0.1)
    assert got and got[0] == {"cmd": "ack_reset"}


def test_running_state_has_no_ack_button(app):
    at, pub, topics, _ = app
    pub.publish(topics["state_cell"], json.dumps(_state("RUNNING", 0.02)), qos=1, retain=True).wait_for_publish()
    assert _run_until(at, lambda a: _banner(a, "FUT"))
    assert not [b for b in at.button if "ack_reset" in b.label]


def test_stale_state_is_not_shown_as_current_and_offers_no_ack(app):
    """Processor dies/hangs while the broker stays up: the retained last state must not look live."""
    at, pub, topics, _ = app
    st = _state("RUNNING", 0.02)
    pub.publish(topics["state_cell"], json.dumps(st), qos=1, retain=True).wait_for_publish()
    assert _run_until(at, lambda a: _banner(a, "FUT")), "fresh state not rendered"
    assert _run_until(at, lambda a: _banner(a, "ISMERETLEN"), timeout=STALE_S + 8), "stale state still shown as current"
    assert not _banner(at, "✔ FUT")
    # a STOPPED state that went stale must not offer a (useless, misleading) acknowledgement either
    st = _state("STOPPED", 0.4)
    st["t_wall"] -= 60
    pub.publish(topics["state_cell"], json.dumps(st), qos=1, retain=True).wait_for_publish()
    assert _run_until(at, lambda a: _banner(a, "ISMERETLEN") and _banner(a, "STOPPED"))
    assert not [b for b in at.button if "ack_reset" in b.label]
