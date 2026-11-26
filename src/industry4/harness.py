"""Experiment harness: starts/stops the cell components as subprocesses and injects faults.

Every experiment gets its own output folder (results/<name>/) with component logs, the
recorder JSONL and the processor SQLite DB, so each figure in the report can be traced to
raw data.
"""
from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from .config import ROOT, abspath, load_config
from .mqttutil import dumps


_CPU = Path("/sys/devices/system/cpu")


def _read(p: Path) -> str | None:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def cpu_env() -> dict:
    """Static facts about the measuring machine (the timing results depend on them: assumption A7)."""
    cpus = sorted(_CPU.glob("cpu[0-9]*/cpufreq"))
    first = cpus[0] if cpus else None
    env = {"platform": platform.platform(), "python": platform.python_version(), "nproc": os.cpu_count(),
           "governor": _read(first / "scaling_governor") if first else None,
           "energy_performance_preference": _read(first / "energy_performance_preference") if first else None,
           "cpuinfo_min_khz": _read(first / "cpuinfo_min_freq") if first else None,
           "cpuinfo_max_khz": _read(first / "cpuinfo_max_freq") if first else None,
           "loadavg_at_start": os.getloadavg()}
    try:
        import torch
        env["torch"] = torch.__version__
    except ImportError:
        pass
    return env


class FreqSampler(threading.Thread):
    """Samples the per-core CPU frequency (kHz) at ~2 Hz into cpufreq.csv: columns t_wall, mean, min, max."""

    def __init__(self, out: Path, period: float = 0.5):
        super().__init__(daemon=True)
        self.out, self.period, self._stop_evt = out, period, threading.Event()

    def run(self) -> None:
        files = sorted(_CPU.glob("cpu[0-9]*/cpufreq/scaling_cur_freq"))
        if not files:
            return
        with open(self.out, "w") as fh:
            fh.write("t_wall,mean_khz,min_khz,max_khz\n")
            while not self._stop_evt.is_set():
                vals = [int(v) for v in (_read(f) for f in files) if v and v.isdigit()]
                if vals:
                    fh.write(f"{time.time():.3f},{sum(vals)/len(vals):.0f},{min(vals)},{max(vals)}\n")
                    fh.flush()
                self._stop_evt.wait(self.period)

    def stop(self) -> None:
        self._stop_evt.set()


def broker_cmd(action: str) -> None:
    subprocess.run(["docker", action, "cell1-mqtt-broker"], check=True, capture_output=True)


def wait_broker(cfg, timeout=30) -> None:
    import socket
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            socket.create_connection((cfg.mqtt.host, cfg.mqtt.port), timeout=1).close()
            return
        except OSError:
            time.sleep(0.3)
    raise TimeoutError("broker not reachable")


def _oneshot(cfg, cid, clean=True, will=None):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid, clean_session=clean)
    c.connect(cfg.mqtt.host, cfg.mqtt.port, 10)
    c.loop_start()
    return c


def clear_broker_state(cfg) -> None:
    """Remove persistent sessions and retained messages left by earlier runs."""
    for comp in ("processor", "edge", "recorder"):
        c = _oneshot(cfg, f"{cfg.mqtt.client_id_prefix}-{comp}", clean=True)
        time.sleep(0.15)
        c.loop_stop()
        c.disconnect()
    c = _oneshot(cfg, "cell1-harness-clear")
    for t in (cfg.topics.state_cell, cfg.topics.cmd_line,
              f"{cfg.topics.health}/edge", f"{cfg.topics.health}/processor",
              f"{cfg.topics.health}/conveyor", f"{cfg.topics.health}/recorder"):
        c.publish(t, b"", qos=1, retain=True)
    time.sleep(0.3)
    c.loop_stop()
    c.disconnect()


class Stack:
    def __init__(self, name: str, override: dict | None = None):
        self.name = name
        self.dir = abspath(load_config().paths.results_dir) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.override = override or {}
        self.env = dict(os.environ)
        self.env["CELL_CONFIG_OVERRIDE"] = json.dumps(self.override)
        self.env["PYTHONUNBUFFERED"] = "1"
        self.procs: dict[str, subprocess.Popen] = {}
        self.sampler: FreqSampler | None = None
        self.cfg = None
        self._pub = None

    # -------------------------------------------------------------- lifecycle
    def _spawn(self, key: str, args: list[str], env_extra: dict | None = None) -> subprocess.Popen:
        log = open(self.dir / f"{key}.log", "w")
        env = dict(self.env)
        env.update(env_extra or {})
        p = subprocess.Popen([sys.executable, "-m", *args], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT)
        self.procs[key] = p
        return p

    def _wait_log(self, key: str, needle: str, timeout=60) -> None:
        t0 = time.time()
        f = self.dir / f"{key}.log"
        while time.time() - t0 < timeout:
            if f.exists() and needle in f.read_text():
                return
            if self.procs[key].poll() is not None:
                raise RuntimeError(f"{key} exited early:\n{f.read_text()}")
            time.sleep(0.2)
        raise TimeoutError(f"{key}: no '{needle}' in {timeout}s")

    def start(self, recorder=True, edge=True, processor=True) -> "Stack":
        os.environ["CELL_CONFIG_OVERRIDE"] = self.env["CELL_CONFIG_OVERRIDE"]
        self.cfg = load_config()
        wait_broker(self.cfg)
        clear_broker_state(self.cfg)
        (self.dir / "env.json").write_text(json.dumps(cpu_env(), indent=2))
        self.sampler = FreqSampler(self.dir / "cpufreq.csv")
        self.sampler.start()
        if recorder:
            self._spawn("recorder", ["industry4.recorder", "--out", str((self.dir / "rec.jsonl").relative_to(ROOT))])
            time.sleep(1.0)
        if processor:
            self._spawn("processor", ["industry4.state_processor", "--db",
                                      str((self.dir / "cell_state.db").relative_to(ROOT)), "--fresh-db"])
            self._wait_log("processor", "[proc] up")
        if edge:
            self.start_edge()
        self._pub = _oneshot(self.cfg, "cell1-harness-pub")
        return self

    def start_edge(self) -> None:
        key = "edge"
        n = 1
        while key in self.procs and self.procs[key].poll() is None:
            raise RuntimeError("edge already running")
        if key in self.procs:                         # restart -> keep the old log
            (self.dir / "edge.log").rename(self.dir / f"edge.{int(time.time())}.log")
        self._spawn(key, ["industry4.edge_classifier"])
        self._wait_log(key, "[edge] model")
        time.sleep(1.2)                               # first heartbeat

    def conveyor(self, rate: float, defect_rate: float, count: int = 0, run_id: str = "run",
                 seed: int | None = None, pool: int = 80) -> subprocess.Popen:
        key = f"conveyor-{run_id}"
        env_extra = {}
        if seed is not None:
            ov = json.loads(self.env["CELL_CONFIG_OVERRIDE"])
            ov.setdefault("conveyor", {})["seed"] = seed
            env_extra["CELL_CONFIG_OVERRIDE"] = json.dumps(ov)
        p = self._spawn(key, ["industry4.conveyor_producer", "--rate", str(rate), "--defect-rate",
                              str(defect_rate), "--count", str(count), "--run-id", run_id,
                              "--pool", str(pool)], env_extra)
        self._wait_log(key, "[conveyor] run_id")
        return p

    def chaos(self, **kw) -> float:
        """Publish a fault-injection command; returns the monotonic ns stamp of the publish."""
        t = time.monotonic_ns()
        self._pub.publish(self.cfg.topics.admin_chaos, dumps(kw), qos=1).wait_for_publish()
        return t

    def operator(self, cmd: str) -> int:
        t = time.monotonic_ns()
        self._pub.publish(self.cfg.topics.admin_operator, dumps({"cmd": cmd}), qos=1).wait_for_publish()
        return t

    def kill(self, key: str, sig=signal.SIGKILL) -> int:
        t = time.monotonic_ns()
        self.procs[key].send_signal(sig)
        self.procs[key].wait()
        return t

    def stop(self) -> None:
        if self.sampler is not None:
            self.sampler.stop()
            self.sampler = None
        if self._pub is not None:
            self._pub.loop_stop()
            self._pub.disconnect()
            self._pub = None
        order = [k for k in self.procs if k.startswith("conveyor")] + ["edge", "processor", "recorder"]
        for k in order:
            p = self.procs.get(k)
            if p and p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in self.procs.values():
            try:
                p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                p.kill()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
