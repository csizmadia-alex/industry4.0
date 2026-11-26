"""The Grad-CAM worker must never block the caller (the inference loop of the edge node)."""
import threading
import time

from industry4.explainer import AsyncExplainer


def test_submit_never_blocks_and_saturation_drops_newest():
    gate = threading.Event()
    done = []

    def slow(item):
        gate.wait(5)                     # a worker stuck in a long Grad-CAM
        done.append(item)

    ex = AsyncExplainer(slow, maxsize=2).start()
    t0 = time.perf_counter()
    accepted = [ex.submit(i) for i in range(10)]
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, "submit() blocked the caller"
    # 1 item in the worker + 2 in the queue at most (the worker may not have picked the first one yet)
    assert 2 <= sum(accepted) <= 3
    assert ex.dropped == 10 - sum(accepted) and ex.dropped >= 7
    gate.set()
    ex.stop()
    assert ex.done == sum(accepted) and sorted(done) == [i for i, a in enumerate(accepted) if a]


def test_worker_failure_is_contained_and_counted():
    def boom(item):
        if item == 1:
            raise RuntimeError("cam failed")

    ex = AsyncExplainer(boom, maxsize=8).start()
    for i in range(3):
        ex.submit(i)
    time.sleep(0.3)
    ex.stop()
    assert ex.failed == 1 and ex.done == 2
    assert set(ex.stats()) == {"explain_submitted", "explain_dropped", "explain_done", "explain_failed"}
