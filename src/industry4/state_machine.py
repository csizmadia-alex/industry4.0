"""Pure (I/O-free) cell-state logic: rolling reject rate, hysteresis state machine,
availability accounting and a CUSUM drift detector.

States
  INIT      too few parts in the window for a verdict
  RUNNING   reject rate <= running_max
  DEGRADED  running_max < rate <= degraded_max          (line keeps running, operator warned)
  STOPPED   rate > degraded_max -> line interlock; LATCHED until the operator acknowledges
  OFFLINE   edge node lost (heartbeat / result timeout); leaves only via ``restore``

The legal transition set is mirrored by the Petri net in petri.py, and the
recorded transition log is replayed through that net during verification.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class State(str, Enum):
    INIT = "INIT"
    RUNNING = "RUNNING"
    DEGRADED = "DEGRADED"
    STOPPED = "STOPPED"
    OFFLINE = "OFFLINE"


AVAILABLE = (State.RUNNING, State.DEGRADED)    # the cell is producing / inspecting


@dataclass
class Params:
    window_size: int = 50
    running_max: float = 0.10
    degraded_max: float = 0.25
    hysteresis: int = 3
    min_fill: int = 20
    cusum_p0: float = 0.03
    cusum_k: float = 0.05
    cusum_h: float = 2.5

    @classmethod
    def from_cfg(cls, cfg) -> "Params":
        s = cfg.state_machine
        return cls(s.window_size, s.running_max_reject_rate, s.degraded_max_reject_rate,
                   s.hysteresis_evals, s.min_window_fill, s.get("cusum_p0", 0.03),
                   s.cusum_k, s.cusum_h)


@dataclass
class Transition:
    t: float
    src: State
    dst: State
    reason: str
    reject_rate: float | None = None


class Cusum:
    """One-sided upper CUSUM on the per-part NOK indicator (anomaly / drift detector)."""

    def __init__(self, p0: float, k: float, h: float):
        self.p0, self.k, self.h, self.s = p0, k, h, 0.0

    def update(self, nok: bool) -> bool:
        self.s = max(0.0, self.s + (1.0 if nok else 0.0) - self.p0 - self.k)
        if self.s > self.h:
            self.s = 0.0
            return True
        return False


class AvailabilityTracker:
    """Integrates time spent in each state from the transition stream."""

    def __init__(self, t0: float, state: State = State.INIT):
        self.t0 = t0
        self.cur, self.since = state, t0
        self.acc = {s: 0.0 for s in State}

    def enter(self, state: State, t: float) -> None:
        self.acc[self.cur] += max(0.0, t - self.since)
        self.cur, self.since = state, t

    def totals(self, t_now: float) -> dict[State, float]:
        acc = dict(self.acc)
        acc[self.cur] += max(0.0, t_now - self.since)
        return acc

    def availability(self, t_now: float) -> tuple[float, float]:
        """(A_producing, A_quality): share of time RUNNING|DEGRADED, and RUNNING only."""
        acc = self.totals(t_now)
        total = sum(acc.values())
        if total <= 0:
            return 0.0, 0.0
        return (acc[State.RUNNING] + acc[State.DEGRADED]) / total, acc[State.RUNNING] / total


@dataclass
class CellStateMachine:
    p: Params = field(default_factory=Params)
    state: State = State.INIT

    def __post_init__(self):
        self.window: deque[bool] = deque(maxlen=self.p.window_size)
        self._cand: State | None = None
        self._cand_n = 0
        self.cusum = Cusum(self.p.cusum_p0, self.p.cusum_k, self.p.cusum_h)

    # ---- helpers -------------------------------------------------------
    @property
    def reject_rate(self) -> float:
        return sum(self.window) / len(self.window) if self.window else 0.0

    def _target(self) -> State | None:
        if len(self.window) < self.p.min_fill:
            return None
        r = self.reject_rate
        if r <= self.p.running_max:
            return State.RUNNING
        if r <= self.p.degraded_max:
            return State.DEGRADED
        return State.STOPPED

    def _go(self, dst: State, t: float, reason: str) -> Transition:
        tr = Transition(t, self.state, dst, reason, self.reject_rate)
        self.state = dst
        self._cand, self._cand_n = None, 0
        return tr

    # ---- events --------------------------------------------------------
    def on_result(self, nok: bool, t: float) -> tuple[list[Transition], bool]:
        """Feed one classification. Returns (transitions, cusum_alarm)."""
        alarm = self.cusum.update(nok)
        self.window.append(nok)
        if self.state in (State.OFFLINE, State.STOPPED):
            return [], alarm                      # latched states ignore results
        tgt = self._target()
        if tgt is None or tgt == self.state:
            self._cand, self._cand_n = None, 0
            return [], alarm
        if tgt == self._cand:
            self._cand_n += 1
        else:
            self._cand, self._cand_n = tgt, 1
        if self._cand_n >= self.p.hysteresis:
            reason = f"rate {self.reject_rate:.3f} over {len(self.window)} parts"
            return [self._go(tgt, t, reason)], alarm
        return [], alarm

    def on_edge_lost(self, t: float, reason: str) -> list[Transition]:
        if self.state in (State.OFFLINE, State.STOPPED):
            return []
        return [self._go(State.OFFLINE, t, reason)]

    def on_edge_restored(self, t: float) -> list[Transition]:
        if self.state is not State.OFFLINE:
            return []
        self.window.clear()                       # stale evidence is discarded
        self.cusum.s = 0.0
        return [self._go(State.INIT, t, "edge restored")]

    def on_operator_reset(self, t: float) -> list[Transition]:
        """Human acknowledgement releases the quality-stop latch."""
        if self.state is not State.STOPPED:
            return []
        self.window.clear()
        self.cusum.s = 0.0
        return [self._go(State.INIT, t, "operator ack/reset")]
