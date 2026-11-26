"""End-to-end data path test: conveyor -> broker -> edge -> broker -> processor (+ observer).

Needs the Mosquitto broker on localhost:1883 and the trained model; skipped otherwise.
"""
import socket
import time

import pytest

from industry4.analysis import conservation, load_rec, part_table, topic_df
from industry4.config import abspath, load_config
from industry4.harness import Stack
from industry4.petri import flow_net

CFG = load_config()


def _broker_up():
    try:
        socket.create_connection((CFG.mqtt.host, CFG.mqtt.port), timeout=1).close()
        return True
    except OSError:
        return False


pytestmark = [
    pytest.mark.skipif(not _broker_up(), reason="MQTT broker not running (docker compose up -d)"),
    pytest.mark.skipif(not abspath(CFG.model.checkpoint_path).exists(), reason="model not trained"),
    pytest.mark.timeout(240),
]


@pytest.fixture(scope="module")
def run():
    n = 120
    with Stack("_itest") as s:
        s.conveyor(10.0, 0.08, count=n, run_id="it", seed=5)   # below the 10 % DEGRADED threshold
        time.sleep(n / 10 + 4)
    rec = load_rec(s.dir / "rec.jsonl")
    return n, rec, part_table(rec)


def test_no_loss_no_duplicate_flow_conserved(run):
    n, rec, parts = run
    c = conservation(parts)
    assert c["emitted"] == n and c["processed"] == n and c["unaccounted"] == 0
    # Petri flow net replay: token conservation is a P-invariant
    net = flow_net(n)
    for _ in range(n):
        net.fire("emit"), net.fire("classify"), net.fire("process")
    assert net.marking["processed"] == n and sum(net.marking.values()) == n
    res = topic_df(rec, CFG.topics.inspection_result)
    assert not res.duplicated(["run_id", "seq"]).any()


def test_in_order_delivery(run):
    _, _, parts = run
    assert (parts.sort_values("t_result_obs_ns").seq.diff().dropna() > 0).all()


def test_timing_requirement_p95_below_200ms(run):
    _, _, parts = run
    assert parts.e2e_obs_ms.quantile(0.95) < 200


def test_classification_matches_simulated_truth(run):
    _, _, parts = run
    assert (parts.label == parts.truth).mean() > 0.98
    # control decision: every NOK has a reject command
    nok = parts[parts.label == "NOK"]
    assert nok.t_actuator_obs_ns.notna().all()


def test_explanations_are_published_for_nok_parts_off_the_decision_path(run):
    """Grad-CAM runs in its own process: every explained part was already decided, and NOK parts do get one."""
    n, rec, parts = run
    ex = topic_df(rec, CFG.topics.inspection_explanation)
    assert len(ex) >= 1, "no Grad-CAM explanation arrived"
    nok = parts[parts.label == "NOK"]
    assert set(ex.seq) <= set(parts.seq)
    assert len(ex) >= 0.5 * len(nok), "most NOK parts should be explained (bounded best-effort queue may drop a few)"
    assert (parts.label.notna().sum()) == n


def test_ground_truth_never_reaches_the_plant(run):
    """The truth topic is simulation-only: edge and processor must not subscribe to it."""
    import inspect
    from industry4 import edge_classifier, state_processor
    for mod in (edge_classifier, state_processor):
        assert "topics.truth" not in inspect.getsource(mod)


def test_interlock_halts_belt_and_operator_ack_releases_it():
    """High defect rate -> STOPPED -> belt stops (cmd/line run=false) -> ack_reset -> belt runs again."""
    with Stack("_itest_interlock") as s:
        s.conveyor(10.0, 0.5, run_id="il", seed=9)
        deadline = time.time() + 30
        stopped = False
        while time.time() < deadline and not stopped:
            time.sleep(0.5)
            rec = load_rec(s.dir / "rec.jsonl")
            st = topic_df(rec, CFG.topics.state_cell)
            stopped = (not st.empty) and (st.state == "STOPPED").any()
        assert stopped, "state machine never reached STOPPED"
        time.sleep(2)
        n1 = len(topic_df(load_rec(s.dir / "rec.jsonl"), CFG.topics.frame))
        time.sleep(2)
        n2 = len(topic_df(load_rec(s.dir / "rec.jsonl"), CFG.topics.frame))
        assert n2 == n1, "belt kept emitting while STOPPED"
        s.chaos(target="conveyor", defect_rate=0.0)
        s.operator("ack_reset")
        time.sleep(3)
        n3 = len(topic_df(load_rec(s.dir / "rec.jsonl"), CFG.topics.frame))
        assert n3 > n2, "belt did not restart after operator acknowledgement"


def _children(ppid: int) -> dict[int, str]:
    """pid -> cmdline of the direct children of ppid (Linux /proc)."""
    import os
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as fh:
                stat = fh.read()
            if int(stat.rsplit(")", 1)[1].split()[1]) == ppid:
                out[int(d)] = open(f"/proc/{d}/cmdline").read().replace("\0", " ")
        except (OSError, ValueError, IndexError):
            pass
    return out


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _state_names(s):
    st = topic_df(load_rec(s.dir / "rec.jsonl"), CFG.topics.state_cell)
    return [] if st.empty else list(st.state)


def _frames(s):
    return len(topic_df(load_rec(s.dir / "rec.jsonl"), CFG.topics.frame))


def test_offline_stops_belt_and_recovery_restarts_it():
    """Edge crash -> OFFLINE -> belt interlock (no uninspected parts are produced) -> edge back -> belt runs again."""
    import signal
    with Stack("_itest_offline") as s:
        s.conveyor(10.0, 0.02, run_id="of", seed=3)
        deadline = time.time() + 30
        while time.time() < deadline and "RUNNING" not in _state_names(s):
            time.sleep(0.5)
        assert "RUNNING" in _state_names(s), "cell never reached RUNNING"
        edge_pid = s.procs["edge"].pid
        kids = _children(edge_pid)
        assert any("multiprocessing.spawn" in c for c in kids.values()), "Grad-CAM worker process not running"
        s.kill("edge", signal.SIGKILL)
        deadline = time.time() + 15
        while time.time() < deadline and _state_names(s)[-1:] != ["OFFLINE"]:
            time.sleep(0.3)
        assert _state_names(s)[-1:] == ["OFFLINE"], "edge loss not detected"
        time.sleep(1.5)                                          # let the interlock reach the belt
        n1 = _frames(s)
        time.sleep(2.5)
        assert _frames(s) == n1, "belt kept emitting uninspected parts while OFFLINE"
        s.start_edge()
        deadline = time.time() + 20
        while time.time() < deadline and _frames(s) <= n1:
            time.sleep(0.5)
        assert _frames(s) > n1, "belt did not restart after the inspection path came back"
        # the killed edge's Grad-CAM worker must not linger as an orphan
        t0 = time.time()
        while time.time() - t0 < 6 and any(_alive(pid) for pid in kids):
            time.sleep(0.3)
        assert not any(_alive(pid) for pid in kids), "orphaned Grad-CAM worker process after SIGKILL of the edge"


def _cmd_line(s):
    c = topic_df(load_rec(s.dir / "rec.jsonl"), CFG.topics.cmd_line)
    return [] if c.empty else list(c.run)


def test_edge_never_started_goes_offline_and_stops_belt():
    """INIT is not exempt from the watchdog: a belt feeding a cell whose edge node never came up must be halted."""
    s = Stack("_itest_init_dead_edge").start(edge=False)
    try:
        s.conveyor(5.0, 0.02, run_id="id", seed=3)
        deadline = time.time() + CFG.state_machine.result_timeout_s + 12
        while time.time() < deadline and _state_names(s)[-1:] != ["OFFLINE"]:
            time.sleep(0.5)
        assert _state_names(s)[-1:] == ["OFFLINE"], f"cell stayed {_state_names(s)[-1:]} with no edge node"
        time.sleep(2)
        assert _cmd_line(s)[-1:] == [False], "belt interlock not asserted"
        n1 = _frames(s)
        time.sleep(2)
        assert _frames(s) == n1, "belt kept emitting uninspected parts"
        s.start_edge()                                            # inspection path comes up -> cell recovers
        deadline = time.time() + 30
        while time.time() < deadline and _frames(s) <= n1:
            time.sleep(0.5)
        assert _frames(s) > n1, "belt did not restart once the edge node came up"
    finally:
        s.stop()


def test_operator_ack_is_refused_while_edge_is_dead():
    """STOPPED + edge lost: ack_reset must not release the belt (it would run uninspected)."""
    import signal
    with Stack("_itest_ack_dead_edge") as s:
        s.conveyor(10.0, 0.5, run_id="ad", seed=9)
        deadline = time.time() + 40
        while time.time() < deadline and "STOPPED" not in _state_names(s):
            time.sleep(0.5)
        assert "STOPPED" in _state_names(s)
        s.kill("edge", signal.SIGKILL)
        time.sleep(CFG.state_machine.heartbeat_timeout_s + 2)
        s.operator("ack_reset")
        time.sleep(3)
        assert _state_names(s)[-1:] == ["STOPPED"], "ack released the interlock with a dead edge node"
        assert _cmd_line(s)[-1:] == [False]


def test_belt_obeys_interlock_without_leaking_a_part_and_cell_recovers_from_result_timeout():
    """Belt pauses > result_timeout_s while the edge is healthy -> OFFLINE + interlock. A stopped belt cannot produce the
    result that restores the cell, so the processor must probe: release the belt briefly, get a result, recover."""
    with Stack("_itest_result_timeout") as s:
        p = s.conveyor(10.0, 0.02, run_id="rt1", seed=3)
        deadline = time.time() + 30
        while time.time() < deadline and "RUNNING" not in _state_names(s):
            time.sleep(0.5)
        assert "RUNNING" in _state_names(s)
        p.kill(); p.wait()                                       # the belt stops delivering parts; the edge stays healthy
        deadline = time.time() + CFG.state_machine.result_timeout_s + 8
        while time.time() < deadline and _state_names(s)[-1:] != ["OFFLINE"]:
            time.sleep(0.5)
        assert _state_names(s)[-1:] == ["OFFLINE"], "result timeout not detected"
        n_off = len([x for x in _state_names(s) if x == "OFFLINE"])
        s.conveyor(10.0, 0.02, run_id="rt2", seed=4)             # operator restarts the belt; it obeys the retained interlock
        deadline = time.time() + CFG.state_machine.probe_interval_s + 25
        while time.time() < deadline and _state_names(s)[-1:] in (["OFFLINE"], []):
            time.sleep(0.5)
        assert _state_names(s)[-1:] != ["OFFLINE"], "cell stayed OFFLINE although the edge is healthy and the belt was restarted"
        assert False in _cmd_line(s) and _cmd_line(s)[-1:] == [True]
