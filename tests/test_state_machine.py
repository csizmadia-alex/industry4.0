import random

import pytest

from industry4.petri import cell_net, flow_net, replay_cell_log
from industry4.state_machine import (AvailabilityTracker, CellStateMachine, Cusum, Params,
                                     State)


def feed(sm, pattern, t0=0.0, dt=0.5):
    out, t = [], t0
    for nok in pattern:
        trs, _ = sm.on_result(nok, t)
        out += trs
        t += dt
    return out


def sm():
    return CellStateMachine(Params(window_size=50, running_max=0.10, degraded_max=0.25,
                                   hysteresis=3, min_fill=20))


def test_no_verdict_before_min_fill():
    m = sm()
    feed(m, [False] * 19)
    assert m.state is State.INIT


def test_init_to_running_after_hysteresis():
    m = sm()
    trs = feed(m, [False] * 22)           # fill=20 at part 20, then 2 more evals -> 3 consecutive
    assert [t.dst for t in trs] == [State.RUNNING]


def test_single_outlier_does_not_flap():
    m = sm()
    feed(m, [False] * 40)
    assert m.state is State.RUNNING
    trs = feed(m, [True] + [False] * 30)  # 1/50 = 2 %, far below threshold
    assert trs == [] and m.state is State.RUNNING


def test_degraded_then_stopped_latches_until_operator():
    m = sm()
    feed(m, [False] * 40)
    feed(m, [True] * 8 + [False] * 8)     # >10 % -> DEGRADED
    assert m.state is State.DEGRADED
    feed(m, [True] * 30)                  # >25 % -> STOPPED
    assert m.state is State.STOPPED
    # results while stopped must not release the latch
    assert feed(m, [False] * 100) == [] and m.state is State.STOPPED
    trs = m.on_operator_reset(99.0)
    assert [t.dst for t in trs] == [State.INIT] and not m.window


def test_hysteresis_requires_consecutive_evaluations():
    m = CellStateMachine(Params(window_size=10, running_max=0.2, degraded_max=0.5,
                                hysteresis=3, min_fill=10))
    feed(m, [False] * 12)
    assert m.state is State.RUNNING
    # one NOK -> rate 0.1 (still RUNNING); two -> 0.2 (<=0.2 RUNNING); three -> 0.3 DEGRADED target
    feed(m, [True, True, True])           # target DEGRADED for exactly 1 evaluation...
    assert m.state is State.RUNNING       # ...hysteresis holds it back
    feed(m, [True, True])                 # 2nd and 3rd consecutive DEGRADED evaluation
    assert m.state is State.DEGRADED


def test_edge_lost_and_restored():
    m = sm()
    feed(m, [False] * 30)
    assert [t.dst for t in m.on_edge_lost(1.0, "x")] == [State.OFFLINE]
    assert feed(m, [True] * 5) == []      # OFFLINE ignores results for state purposes
    assert [t.dst for t in m.on_edge_restored(2.0)] == [State.INIT]


def test_stopped_is_not_overridden_by_edge_loss():
    m = sm()
    feed(m, [False] * 30 + [True] * 40)
    assert m.state is State.STOPPED
    assert m.on_edge_lost(1.0, "x") == []


def test_availability_accounting():
    a = AvailabilityTracker(0.0)
    a.enter(State.RUNNING, 10.0)          # INIT 10 s
    a.enter(State.DEGRADED, 70.0)         # RUNNING 60 s
    a.enter(State.STOPPED, 90.0)          # DEGRADED 20 s
    prod, qual = a.availability(110.0)    # STOPPED 20 s
    assert prod == pytest.approx(80 / 110) and qual == pytest.approx(60 / 110)


def test_cusum_detects_step_faster_than_window():
    rng = random.Random(1)
    c = Cusum(0.03, 0.05, 2.5)
    n_alarm = None
    for i in range(300):
        if c.update(rng.random() < 0.40):
            n_alarm = i + 1
            break
    assert n_alarm is not None and n_alarm < 30
    # and stays quiet on baseline 2 %: expected drift is negative
    c2, fa = Cusum(0.03, 0.05, 2.5), 0
    rng = random.Random(2)
    for _ in range(5000):
        fa += c2.update(rng.random() < 0.02)
    assert fa <= 5


def test_false_alarm_probability_matches_binomial():
    """Design check of the thresholds: P(rate > 0.10 | p=0.02, N=50) must be ~1e-3 or less."""
    from math import comb
    p, n = 0.02, 50
    k_min = int(0.10 * n) + 1                       # > 5 NOK of 50 -> 6
    tail = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(k_min, n + 1))
    assert tail < 1e-3
    # the original draft thresholds (5 %) would have flapped: this documents why they changed
    k_old = int(0.05 * n) + 1
    tail_old = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(k_old, n + 1))
    assert tail_old > 1e-2


# ------------------------------------------------------------------ Petri nets
def test_cell_net_is_safe_and_deadlock_free():
    net = cell_net()
    seen, bounded, dead = net.reachable()
    assert bounded and dead == []
    assert net.max_tokens() == 1                   # 1-safe: exactly one state at a time
    assert len(seen) == 5                          # every state reachable


def test_stopped_only_left_through_operator_reset():
    net = cell_net()
    outs = [t for t in net.transitions if t.startswith("STOPPED->")]
    assert outs == ["STOPPED->INIT"]


def test_replay_detects_illegal_transition():
    ok = [("INIT", "RUNNING"), ("RUNNING", "STOPPED"), ("STOPPED", "INIT"), ("INIT", "RUNNING")]
    assert replay_cell_log(ok) == []
    bad = [("INIT", "RUNNING"), ("RUNNING", "STOPPED"), ("STOPPED", "RUNNING")]
    assert replay_cell_log(bad)


def test_flow_net_token_conservation():
    n = 25
    net = flow_net(n)
    for _ in range(n):
        net.fire("emit")
    for _ in range(20):
        net.fire("classify")
    for _ in range(3):
        net.fire("drop")
    for _ in range(17):
        net.fire("process")
    assert sum(net.marking.values()) == n          # P-invariant
    assert net.marking["frame_inflight"] == 2 and net.marking["result_inflight"] == 3
    with pytest.raises(ValueError):                # source exhausted: emit is not enabled
        net.fire("emit")


def test_belt_does_not_emit_after_interlock_arrives_during_the_inter_part_wait():
    """Regression: the run flag was checked before the sleep and the part published after it, so one part escaped each halt."""
    import inspect
    from industry4 import conveyor_producer
    src = inspect.getsource(conveyor_producer.main)
    emit_at = src.index("topics.truth")
    sleep_at = src.index("time.sleep(delay)")
    recheck = src[sleep_at:emit_at]
    assert 'if not state["run"]' in recheck, "run flag must be re-checked between the wait and the emit"
