"""Thin MQTT helpers: client factory, LWT/heartbeat, JSON payloads, time stamps.

Time base: ``time.monotonic_ns()`` is CLOCK_MONOTONIC on Linux and is shared by
all processes on the same host, so one-way latencies between processes can be
computed from monotonic stamps (engineering assumption A1 in the report).
Wall-clock stamps (``t_wall``) are only for human-readable logs.
"""
from __future__ import annotations

import json
import socket
import threading
import time
import uuid
from typing import Callable

import paho.mqtt.client as mqtt

from .config import Cfg


def now_ns() -> int:
    return time.monotonic_ns()


def dumps(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode()


def loads(payload: bytes):
    return json.loads(payload.decode())


def make_client(cfg: Cfg, component: str, persistent: bool | None = None,
                client_id: str | None = None) -> mqtt.Client:
    """Create a client with an LWT on ``<health>/<component>``.

    persistent=True  -> clean_session=False with a stable client id, so the
    broker queues QoS1 messages while this subscriber is disconnected.
    """
    if persistent is None:
        persistent = bool(cfg.mqtt.persistent_sessions)
    cid = client_id or (f"{cfg.mqtt.client_id_prefix}-{component}" if persistent
                        else f"{cfg.mqtt.client_id_prefix}-{component}-{uuid.uuid4().hex[:6]}")
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid,
                         clean_session=not persistent)
    client.will_set(f"{cfg.topics.health}/{component}",
                    dumps({"component": component, "status": "offline", "t_wall": time.time()}),
                    qos=1, retain=True)
    client.reconnect_delay_set(min_delay=1, max_delay=2)
    if cfg.mqtt.get("tcp_nodelay", True):
        # Without this, a small PUBLISH written shortly after a small PUBACK waits for the peer's
        # delayed ACK (~40 ms on Linux): Nagle's algorithm x delayed ACK.
        client.on_socket_open = lambda c, u, sock: sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return client


def connect(client: mqtt.Client, cfg: Cfg) -> None:
    """Blocking-ish connect that tolerates the broker not being up yet."""
    while True:
        try:
            client.connect(cfg.mqtt.host, cfg.mqtt.port, keepalive=cfg.mqtt.keepalive_s)
            break
        except OSError:
            time.sleep(0.5)
    client.loop_start()


class Heartbeat(threading.Thread):
    """Publishes retained ``online`` health messages once per second."""

    def __init__(self, client: mqtt.Client, cfg: Cfg, component: str,
                 extra: Callable[[], dict] | None = None, period_s: float = 1.0):
        super().__init__(daemon=True)
        self.client, self.cfg, self.component = client, cfg, component
        self.extra, self.period_s = extra, period_s
        self._halt = threading.Event()

    def run(self) -> None:
        topic = f"{self.cfg.topics.health}/{self.component}"
        while not self._halt.is_set():
            body = {"component": self.component, "status": "online",
                    "t_wall": time.time(), "t_mono_ns": now_ns()}
            if self.extra:
                body.update(self.extra())
            self.client.publish(topic, dumps(body), qos=1, retain=True)
            self._halt.wait(self.period_s)

    def stop(self) -> None:
        self._halt.set()

    def goodbye(self) -> None:
        self.stop()
        self.client.publish(f"{self.cfg.topics.health}/{self.component}",
                            dumps({"component": self.component, "status": "offline",
                                   "t_wall": time.time()}), qos=1, retain=True)
