import numpy as np

from industry4.config import load_config
from industry4.synth import SyntheticSource, from_jpeg, render, to_jpeg


def test_render_is_deterministic():
    a = np.asarray(render(5, True, "blowhole").image)
    b = np.asarray(render(5, True, "blowhole").image)
    assert (a == b).all()


def test_defect_changes_the_image():
    ok = np.asarray(render(9, False).image).astype(int)
    nok = np.asarray(render(9, True, "shrinkage").image).astype(int)
    assert np.abs(ok - nok).max() > 20


def test_jpeg_roundtrip_size_and_payload_budget():
    s = render(1, False)
    data = to_jpeg(s.image, 85)
    assert from_jpeg(data).size == (300, 300)
    assert len(data) < 60_000               # frame stays far below MQTT's 256 MB limit and LAN MTU concerns


def test_source_defect_rate_is_respected():
    src = SyntheticSource(seed=3, defect_rate=0.3)
    n = 400
    k = 0
    for _ in range(n):
        s = src.next()
        k += s.truth == "NOK"
    assert 0.2 < k / n < 0.4


def test_config_loads_and_topics_share_prefix():
    cfg = load_config()
    assert cfg.topics.frame.startswith("factory/cell1/")
    assert cfg.state_machine.running_max_reject_rate < cfg.state_machine.degraded_max_reject_rate
