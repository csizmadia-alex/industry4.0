"""Best-effort asynchronous worker for the Grad-CAM explanations (keeps them off the decision path).

The edge's inference loop must never wait for an explanation: `submit()` returns immediately, the work runs in its
own thread, and when the worker is busy the newest explanation request is dropped (an explanation is nice-to-have,
a late decision is not). Counters are exposed for the heartbeat so the loss is visible.
"""
from __future__ import annotations

import queue
import threading
from typing import Any, Callable


class AsyncExplainer:
    def __init__(self, work: Callable[[Any], None], maxsize: int = 4, name: str = "explainer"):
        self._work = work
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.submitted = 0
        self.dropped = 0
        self.done = 0
        self.failed = 0

    def start(self) -> "AsyncExplainer":
        self._thread.start()
        return self

    def submit(self, item: Any) -> bool:
        """Non-blocking. Returns False (and counts a drop) when the worker is saturated."""
        self.submitted += 1
        try:
            self._q.put_nowait(item)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                self._work(item)
                self.done += 1
            except Exception as exc:                         # an explanation failure must never hurt the node
                self.failed += 1
                print(f"[explainer] failed: {exc}", flush=True)

    def stop(self, timeout: float = 3.0) -> None:
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout)

    def stats(self) -> dict:
        return {"explain_submitted": self.submitted, "explain_dropped": self.dropped,
                "explain_done": self.done, "explain_failed": self.failed}


# --------------------------------------------------------------------------- process variant
def _explain_process_main(q, ready, done, failed) -> None:
    """Child process: own interpreter (no GIL contention with the inference loop), own model, own MQTT publisher."""
    import multiprocessing as mp
    import socket
    import uuid

    import paho.mqtt.client as mqtt

    from .config import abspath, load_config
    from .model import Classifier
    from .mqttutil import dumps

    cfg = load_config()
    from PIL import Image
    clf = Classifier(abspath(cfg.model.checkpoint_path), cfg.model.image_size, cfg.model.torch_threads)
    clf.explain(Image.new("L", (300, 300), 100))              # warm-up (first Grad-CAM call is slow)
    cli = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                      client_id=f"{cfg.mqtt.client_id_prefix}-explain-{uuid.uuid4().hex[:6]}", clean_session=True)
    if cfg.mqtt.get("tcp_nodelay", True):
        cli.on_socket_open = lambda c, u, sock: sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    cli.connect(cfg.mqtt.host, cfg.mqtt.port, keepalive=cfg.mqtt.keepalive_s)
    cli.loop_start()
    heat_dir = abspath(cfg.paths.heatmaps_dir)
    heat_dir.mkdir(parents=True, exist_ok=True)
    parent = mp.parent_process()
    ready.set()
    while True:
        try:
            job = q.get(timeout=1.0)
        except Exception:                                      # queue.Empty: check that the edge node is still alive
            if parent is not None and not parent.is_alive():
                break                                          # edge was killed (SIGKILL): do not linger as an orphan
            continue
        if job is None:
            break
        try:
            img, frame, label, p_nok = job
            overlay, cam_ms = clf.explain(img)
            path = heat_dir / f"{frame['part_id']}.jpg"
            overlay.save(path, quality=80)
            cli.publish(cfg.topics.inspection_explanation, dumps({
                "run_id": frame["run_id"], "seq": frame["seq"], "part_id": frame["part_id"],
                "label": label, "p_nok": round(p_nok, 5), "gradcam_ms": round(cam_ms, 2),
                "path": str(path.relative_to(abspath("."))) if path.is_relative_to(abspath(".")) else str(path)}),
                qos=0)
            with done.get_lock():
                done.value += 1
        except Exception as exc:
            with failed.get_lock():
                failed.value += 1
            print(f"[explainer-proc] failed: {exc}", flush=True)
    cli.loop_stop()
    cli.disconnect()


class ProcessExplainer:
    """Same interface as AsyncExplainer, but the work runs in a separate PROCESS.

    A thread was tried first and measured worse than inline (report e8): Grad-CAM's Python-heavy work and the
    inference thread contend for the GIL. A process has its own GIL and its own model (and hooks)."""

    def __init__(self, maxsize: int = 4):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")                          # fork + torch threads is unsafe
        self._q = ctx.Queue(maxsize=maxsize)
        self._ready = ctx.Event()
        self._done = ctx.Value("i", 0)
        self._failed = ctx.Value("i", 0)
        self._proc = ctx.Process(target=_explain_process_main, args=(self._q, self._ready, self._done, self._failed),
                                 daemon=True, name="gradcam")
        self.submitted = 0
        self.dropped = 0

    def start(self, wait_ready_s: float = 90.0) -> "ProcessExplainer":
        self._proc.start()
        if not self._ready.wait(wait_ready_s):
            raise RuntimeError("Grad-CAM process did not become ready")
        return self

    def submit(self, item: Any) -> bool:
        self.submitted += 1
        try:
            self._q.put_nowait(item)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def stop(self, timeout: float = 3.0) -> None:
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._proc.join(timeout)
        if self._proc.is_alive():
            self._proc.terminate()
        self._q.close()
        self._q.join_thread()

    def stats(self) -> dict:
        return {"explain_submitted": self.submitted, "explain_dropped": self.dropped,
                "explain_done": self._done.value, "explain_failed": self._failed.value}
