"""Minimal place/transition Petri nets used as *verification* models.

Two nets are provided:

* ``cell_net()``  - one token walks over the cell states; its transitions are the
  legal moves of CellStateMachine. A recorded transition log is replayed through it
  (conformance check): any illegal move, e.g. STOPPED -> RUNNING without operator
  acknowledgement, is a violation. The net is 1-safe and its reachability set is
  enumerated to prove there is no deadlock (``STOPPED`` is left only via ``reset``).
* ``flow_net()``  - token conservation of the data path: every emitted frame must end
  in exactly one of {processed, dropped}. ``sum(marking)`` is a P-invariant.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class PetriNet:
    marking: dict[str, int]
    transitions: dict[str, tuple[dict[str, int], dict[str, int]]]   # name -> (pre, post)
    _initial: dict[str, int] = field(init=False)

    def __post_init__(self):
        self._initial = dict(self.marking)

    def enabled(self, m: dict[str, int] | None = None) -> list[str]:
        m = self.marking if m is None else m
        return [t for t, (pre, _) in self.transitions.items()
                if all(m.get(p, 0) >= n for p, n in pre.items())]

    def fire(self, t: str, m: dict[str, int] | None = None) -> dict[str, int]:
        inplace = m is None
        m = self.marking if inplace else dict(m)
        pre, post = self.transitions[t]
        if not all(m.get(p, 0) >= n for p, n in pre.items()):
            raise ValueError(f"transition {t!r} not enabled in {self._fmt(m)}")
        for p, n in pre.items():
            m[p] -= n
        for p, n in post.items():
            m[p] = m.get(p, 0) + n
        return m

    @staticmethod
    def _fmt(m):
        return {p: n for p, n in m.items() if n}

    def reachable(self, limit: int = 10_000) -> tuple[set[tuple], bool, list[dict]]:
        """BFS over the reachability graph. Returns (markings, is_bounded_by_limit, deadlocks)."""
        key = lambda m: tuple(sorted(m.items()))
        seen = {key(self._initial)}
        q = deque([dict(self._initial)])
        dead = []
        while q:
            m = q.popleft()
            en = self.enabled(m)
            if not en:
                dead.append(self._fmt(m))
            for t in en:
                nm = self.fire(t, m)
                k = key(nm)
                if k not in seen:
                    if len(seen) >= limit:
                        return seen, False, dead
                    seen.add(k)
                    q.append(nm)
        return seen, True, dead

    def max_tokens(self) -> int:
        seen, _, _ = self.reachable()
        return max(n for k in seen for _, n in k)


def cell_net() -> PetriNet:
    S = ["INIT", "RUNNING", "DEGRADED", "STOPPED", "OFFLINE"]
    legal = [
        ("INIT", "RUNNING"), ("INIT", "DEGRADED"), ("INIT", "STOPPED"),
        ("RUNNING", "DEGRADED"), ("DEGRADED", "RUNNING"),
        ("RUNNING", "STOPPED"), ("DEGRADED", "STOPPED"),
        ("STOPPED", "INIT"),                                         # operator reset only
        ("INIT", "OFFLINE"), ("RUNNING", "OFFLINE"), ("DEGRADED", "OFFLINE"),
        ("OFFLINE", "INIT"),                                         # edge restored
    ]
    tr = {f"{a}->{b}": ({a: 1}, {b: 1}) for a, b in legal}
    return PetriNet({s: int(s == "INIT") for s in S}, tr)


def replay_cell_log(transitions: list[tuple[str, str]]) -> list[str]:
    """Replay (src, dst) pairs; returns list of violation messages (empty = conformant)."""
    net = cell_net()
    bad = []
    for i, (src, dst) in enumerate(transitions):
        t = f"{src}->{dst}"
        if t not in net.transitions:
            bad.append(f"#{i}: {t} is not a legal transition")
            continue
        try:
            net.fire(t)
        except ValueError as e:
            bad.append(f"#{i}: {e}")
    return bad


def flow_net(n_parts: int) -> PetriNet:
    return PetriNet(
        {"source": n_parts, "frame_inflight": 0, "result_inflight": 0, "processed": 0, "dropped": 0},
        {
            "emit": ({"source": 1}, {"frame_inflight": 1}),
            "classify": ({"frame_inflight": 1}, {"result_inflight": 1}),
            "drop": ({"frame_inflight": 1}, {"dropped": 1}),
            "process": ({"result_inflight": 1}, {"processed": 1}),
        },
    )
