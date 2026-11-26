"""Edge node: frame subscriber -> CNN inference -> result publisher (TRANSDUCER role).

Design decisions (timing facet, see report):
* The MQTT network thread only enqueues; inference runs in a worker thread, so the
  keep-alive is never starved by a slow model.
* The input queue is bounded (backpressure). Overflow drops the OLDEST frame and
  publishes an error record, so overload is visible instead of silently growing latency.
* The result is published BEFORE Grad-CAM, and Grad-CAM runs in a separate PROCESS (`model.explain_mode: process`)
  with its own model copy (Grad-CAM's forward hooks on a shared model would corrupt concurrent inference) behind a
  small bounded queue: explainability delays neither this part's decision nor the next part's inference. When the
  explainer is saturated, requests are dropped and counted (heartbeat `explain_dropped`). `thread` and `inline` exist
  only for the A/B/C measurement e8 (a thread contends for the GIL; inline blocks the inference loop).
"""
from __future__ import annotations

import base64
import queue
import signal
import threading
import time

from .config import abspath, load_config
from .explainer import AsyncExplainer, ProcessExplainer
from .model import Classifier
from .mqttutil import Heartbeat, connect, dumps, loads, make_client, now_ns
from .synth import from_jpeg


def main() -> None:
    cfg = load_config()
    clf = Classifier(abspath(cfg.model.checkpoint_path), cfg.model.image_size, cfg.model.torch_threads)
    # warm-up: first torch call is much slower than steady state (excluded from measurements)
    from PIL import Image
    warm = Image.new("L", (300, 300), 100)
    for _ in range(3):
        clf.predict(warm)
    mode = cfg.model.get("explain_mode", "process")

    q: queue.Queue = queue.Queue(maxsize=cfg.model.queue_max)
    stats = {"rx": 0, "dropped": 0, "stale": 0, "processed": 0}
    chaos = {"extra_delay_ms": 0.0, "illum_gain": 1.0}
    heat_dir = abspath(cfg.paths.heatmaps_dir)
    heat_dir.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    client = make_client(cfg, "edge")

    xclf = None
    if mode == "process":
        explainer = ProcessExplainer(maxsize=4).start()
    else:
        # same process: own model instance, so the Grad-CAM hooks never see the inference thread's forward passes
        xclf = Classifier(abspath(cfg.model.checkpoint_path), cfg.model.image_size, cfg.model.torch_threads)
        xclf.explain(warm)

        def explain_job(job) -> None:
            img, frame, label, p_nok = job
            overlay, cam_ms = xclf.explain(img)
            path = heat_dir / f"{frame['part_id']}.jpg"
            overlay.save(path, quality=80)
            client.publish(cfg.topics.inspection_explanation, dumps({
                "run_id": frame["run_id"], "seq": frame["seq"], "part_id": frame["part_id"],
                "label": label, "p_nok": round(p_nok, 5), "gradcam_ms": round(cam_ms, 2),
                "path": str(path.relative_to(abspath("."))) if path.is_relative_to(abspath(".")) else str(path)}),
                qos=0)

        explainer = AsyncExplainer(explain_job, maxsize=4).start()
    def on_connect(c, userdata, flags, rc, props=None):
        c.subscribe([(cfg.topics.frame, cfg.mqtt.qos_data), (cfg.topics.admin_chaos, 1)])

    def on_message(c, userdata, msg):
        t_rx = now_ns()
        if msg.topic == cfg.topics.admin_chaos:
            try:
                body = loads(msg.payload)
            except ValueError:
                return
            if body.get("target") in (None, "edge"):
                if "extra_delay_ms" in body:                 # processing slowdown (overload injection)
                    chaos["extra_delay_ms"] = float(body["extra_delay_ms"])
                if "illum_gain" in body:                     # sensor degradation: illumination drift
                    chaos["illum_gain"] = float(body["illum_gain"])
            return
        stats["rx"] += 1
        try:
            q.put_nowait((msg.payload, t_rx))
        except queue.Full:
            try:
                old, _ = q.get_nowait()                   # drop oldest
                dropped = loads(old)
                c.publish(cfg.topics.inspection_error,
                          dumps({"run_id": dropped["run_id"], "seq": dropped["seq"],
                                 "part_id": dropped["part_id"], "error": "queue_overflow_dropped"}), qos=1)
            except queue.Empty:
                pass
            stats["dropped"] += 1
            q.put_nowait((msg.payload, t_rx))

    client.on_connect, client.on_message = on_connect, on_message
    connect(client, cfg)
    hb = Heartbeat(client, cfg, "edge", extra=lambda: {**stats, **explainer.stats(), "queue": q.qsize(),
                                                      "model": clf.version})
    hb.start()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    lo, hi = cfg.model.gradcam_low_confidence_band
    print(f"[edge] model={clf.version} threads={cfg.model.torch_threads} queue_max={cfg.model.queue_max}", flush=True)

    while not stop.is_set():
        try:
            payload, t_rx = q.get(timeout=0.2)
        except queue.Empty:
            continue
        frame = loads(payload)
        t_start = now_ns()
        max_age = cfg.model.max_frame_age_ms
        if max_age and (t_start - frame["t_emit_ns"]) / 1e6 > max_age:
            # the part has already passed the diverter: a late verdict is worse than none
            stats["stale"] += 1
            client.publish(cfg.topics.inspection_error,
                           dumps({"run_id": frame["run_id"], "seq": frame["seq"], "part_id": frame["part_id"],
                                  "error": "stale_dropped",
                                  "age_ms": round((t_start - frame["t_emit_ns"]) / 1e6, 1)}), qos=1)
            continue
        try:
            img = from_jpeg(base64.b64decode(frame["image_b64"]))
            if chaos["illum_gain"] != 1.0:
                from PIL import ImageEnhance
                img = ImageEnhance.Brightness(img).enhance(chaos["illum_gain"])
            p_nok, infer_ms = clf.predict(img)
        except Exception as exc:                          # malformed frame must not kill the node
            client.publish(cfg.topics.inspection_error,
                           dumps({"run_id": frame.get("run_id"), "seq": frame.get("seq"),
                                  "part_id": frame.get("part_id"), "error": f"decode/inference: {exc}"}), qos=1)
            continue
        if chaos["extra_delay_ms"]:
            time.sleep(chaos["extra_delay_ms"] / 1000.0)
        label = "NOK" if p_nok >= cfg.model.decision_threshold else "OK"
        t_pub = now_ns()
        client.publish(cfg.topics.inspection_result, dumps({
            "run_id": frame["run_id"], "seq": frame["seq"], "part_id": frame["part_id"],
            "label": label, "p_nok": round(p_nok, 5), "inference_ms": round(infer_ms, 3),
            "model": clf.version, "queue_depth": q.qsize(),
            "t_emit_ns": frame["t_emit_ns"], "t_edge_rx_ns": t_rx,
            "t_infer_start_ns": t_start, "t_result_pub_ns": t_pub}), qos=cfg.mqtt.qos_data)
        stats["processed"] += 1
        if label == "NOK" or lo <= p_nok <= hi:           # explanation: best effort, off the decision path
            job = (img, {k: frame[k] for k in ("part_id", "run_id", "seq")}, label, p_nok)   # no 40 kB image_b64 to pickle
            if mode != "inline":
                explainer.submit(job)
            else:                                         # experiment e8 only: the old, blocking behaviour
                try:
                    explain_job(job)
                except Exception as exc:
                    print(f"[edge] gradcam failed: {exc}", flush=True)

    explainer.stop()
    hb.goodbye()
    time.sleep(0.2)
    client.loop_stop()
    client.disconnect()


if __name__ == "__main__":
    main()
