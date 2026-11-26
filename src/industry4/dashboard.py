"""Streamlit operator dashboard (the HUMAN part of the CPS).

streamlit run src/industry4/dashboard.py

Subscribes to the same MQTT topics as any other consumer and offers the operator's two
decisions as MQTT commands: acknowledge/reset a quality stop, and inject faults for demos.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from industry4.config import abspath, load_config
from industry4.mqttutil import connect, dumps, loads, make_client

CFG = load_config()
T = CFG.topics
STALE_AFTER_S = float(CFG.get("dashboard", {}).get("stale_after_s", 3.0))   # state is published at 1 Hz
REQ_P95_MS = 200.0           # timing requirement from the design notes (p95 emit -> decision)
STATE_STYLE = {"RUNNING": ("#1a7f37", "✔ FUT"), "DEGRADED": ("#9a6700", "⚠ ROMLOTT"),
               "STOPPED": ("#cf222e", "■ LEÁLLÍTVA (operátori nyugtázás kell)"),
               "OFFLINE": ("#6e7781", "✖ OFFLINE (peremcsomópont nem elérhető)"),
               "INIT": ("#0969da", "… INICIALIZÁLÁS")}


@st.cache_resource
def bus():
    """One MQTT subscriber per server process, shared by all browser sessions."""
    shared = {"state": None, "health": {}, "lat": deque(maxlen=600), "parts": deque(maxlen=300),
              "expl": None, "events": deque(maxlen=50), "hist": deque(maxlen=900),
              "lock": threading.Lock(), "connected": False, "state_rx": 0.0}
    cli = make_client(CFG, f"dashboard-{int(time.time())}", persistent=False)

    def on_connect(c, u, f, rc, p=None):
        shared["connected"] = True
        c.subscribe([(T.state_cell, 1), (f"{T.health}/#", 1), (T.metrics_latency, 0),
                     (T.inspection_result, 1), (T.inspection_explanation, 0)])

    def on_disconnect(c, u, f, rc, p=None):
        shared["connected"] = False

    def on_message(c, u, msg):
        try:
            b = loads(msg.payload)
        except ValueError:
            return
        with shared["lock"]:
            if msg.topic == T.state_cell:
                prev = shared["state"]
                shared["state"] = b
                shared["state_rx"] = time.time()
                shared["hist"].append((b["t_wall"], b["reject_rate"], b["state"]))
                if b.get("reason", "").startswith("transition"):
                    shared["events"].appendleft((b["t_wall"], b["reason"], b["reject_rate"]))
            elif msg.topic.startswith(T.health + "/"):
                shared["health"][msg.topic.rsplit("/", 1)[1]] = (b.get("status"), time.time())
            elif msg.topic == T.metrics_latency:
                shared["lat"].append((time.time(), b["e2e_ms"]))
            elif msg.topic == T.inspection_result:
                shared["parts"].append((time.time(), b["part_id"], b["label"], b["p_nok"]))
            elif msg.topic == T.inspection_explanation:
                shared["expl"] = b

    cli.on_connect, cli.on_disconnect, cli.on_message = on_connect, on_disconnect, on_message
    connect(cli, CFG)
    shared["client"] = cli
    return shared


def publish(topic: str, body: dict) -> None:
    bus()["client"].publish(topic, dumps(body), qos=1)


def render() -> None:
    d = bus()
    with d["lock"]:
        s = d["state"]
        rx = d["state_rx"]
        lat = list(d["lat"])
        parts = list(d["parts"])
        hist = list(d["hist"])
        health = dict(d["health"])
        expl = d["expl"]
        events = list(d["events"])
    if not d["connected"] or s is None:
        st.warning("Nincs adat: a bróker vagy az állapotértelmező nem érhető el.")
        return

    # Fail-safe display: the state processor publishes every second. If the last state is older than that (processor
    # dead or hung while the broker is up, or a stale retained message), never show it as if it were current.
    now = time.time()
    age = max(now - rx, now - s.get("t_wall", 0.0))
    stale = age > STALE_AFTER_S
    color, label = STATE_STYLE.get(s["state"], ("#6e7781", s["state"]))
    if stale:
        color, label = "#6e7781", f"? ISMERETLEN — az állapotértelmező {age:.0f} s óta nem jelentkezik (utolsó: {s['state']})"
    st.markdown(f"<div style='background:{color};color:white;padding:14px 18px;border-radius:8px;"
                f"font-size:1.6rem;font-weight:600'>{label}</div>", unsafe_allow_html=True)
    if s["state"] == "STOPPED" and not stale:
        if st.button("Operátori nyugtázás / újraindítás (ack_reset)", type="primary"):
            publish(T.admin_operator, {"cmd": "ack_reset"})

    lms = s["latency_ms"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Selejtarány (ablak)", f"{s['reject_rate']*100:.1f} %",
              help=f"{s['window_n']}/{s['window_size']} alkatrész; DEGRADED > "
                   f"{CFG.state_machine.running_max_reject_rate*100:.0f} %, STOPPED > "
                   f"{CFG.state_machine.degraded_max_reject_rate*100:.0f} %")
    c2.metric("Rendelkezésre állás (termel)", f"{s['availability_producing']*100:.1f} %")
    c3.metric("Rendelkezésre állás (minőségi)", f"{s['availability_quality']*100:.1f} %")
    c4.metric("Késleltetés p95", f"{lms['p95']:.0f} ms" if lms["p95"] else "–",
              delta=(f"{lms['p95']-REQ_P95_MS:+.0f} ms a követelményhez" if lms["p95"] else None),
              delta_color="inverse")
    c5.metric("Feldolgozott / NOK", f"{s['counters']['results']} / {s['counters']['nok']}",
              help=f"CUSUM drift riasztások: {s['counters']['cusum_alarms']}")

    left, right = st.columns(2)
    with left:
        st.subheader("Végpontok közötti késleltetés")
        if lat:
            df = pd.DataFrame(lat, columns=["t", "ms"])
            fig = go.Figure(go.Scatter(x=pd.to_datetime(df.t, unit="s"), y=df.ms, mode="lines", name="e2e [ms]"))
            fig.add_hline(y=REQ_P95_MS, line_dash="dash", annotation_text="p95 követelmény 200 ms")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="ms")
            st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Gördülő selejtarány")
        if hist:
            df = pd.DataFrame(hist, columns=["t", "rate", "state"])
            fig = go.Figure(go.Scatter(x=pd.to_datetime(df.t, unit="s"), y=df.rate * 100, mode="lines"))
            fig.add_hline(y=CFG.state_machine.running_max_reject_rate * 100, line_dash="dot", annotation_text="DEGRADED")
            fig.add_hline(y=CFG.state_machine.degraded_max_reject_rate * 100, line_dash="dash", annotation_text="STOPPED")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="%")
            st.plotly_chart(fig, width="stretch")

    a, b, c = st.columns([1, 1, 1])
    with a:
        st.subheader("Utolsó Grad-CAM")
        if expl:
            path = abspath(expl["path"])
            if path.exists():
                st.image(str(path), caption=f"{expl['part_id']} · {expl['label']} · p_NOK={expl['p_nok']:.2f}")
        else:
            st.caption("Még nem volt NOK vagy bizonytalan darab.")
    with b:
        st.subheader("Komponensek")
        # dashboard instances publish a (retained) LWT too; they are not plant components, hide the stale ones
        rows = [{"komponens": k, "állapot": v[0], "utolsó jel (s)": round(time.time() - v[1], 1)}
                for k, v in sorted(health.items()) if not k.startswith("dashboard-")]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.subheader("Utolsó darabok")
        st.dataframe(pd.DataFrame(parts[-8:][::-1], columns=["t", "part", "címke", "p_NOK"]).drop(columns="t"),
                     hide_index=True, width="stretch")
    with c:
        st.subheader("Állapotátmenetek")
        if events:
            st.dataframe(pd.DataFrame([(time.strftime("%H:%M:%S", time.localtime(t)), r.replace("transition ", ""), f"{x*100:.1f} %")
                                       for t, r, x in events[:8]], columns=["idő", "átmenet", "ráta"]),
                         hide_index=True, width="stretch")


def sidebar() -> None:
    e = CFG.economics
    st.sidebar.header("Gazdasági becslés (műszakra)")
    parts = st.sidebar.number_input("Alkatrész / műszak", 100, 100000, int(e.parts_per_shift))
    dr = st.sidebar.slider("Valós hibaarány", 0.0, 0.2, float(e.defect_rate), 0.005)
    hm = st.sidebar.slider("Emberi mulasztási arány", 0.0, 0.5, float(e.human_miss_rate), 0.01)
    am = st.sidebar.slider("AI mulasztási arány (FELTÉTELEZÉS)", 0.0, 0.5, float(e.ai_miss_rate), 0.005,
                           help="Alapérték: a Kaggle `test` felosztáson mért 0,66 % (3/453); más kamerára/megvilágításra nem általánosítható (jelentés 7.7).")
    saved = parts * dr * (hm - am) * e.cnc_cost_per_part_eur
    st.sidebar.metric("Megspórolt CNC-költség / műszak", f"{saved:,.0f} €")
    st.sidebar.caption(f"= {parts}·{dr:.3f}·({hm:.2f}−{am:.3f})·{e.cnc_cost_per_part_eur:.0f} €")

    with st.sidebar.expander("Hibainjektálás (demó)"):
        rate = st.slider("Hibaarány a szalagon", 0.0, 1.0, 0.02, 0.01)
        if st.button("Beállít"):
            publish(T.admin_chaos, {"target": "conveyor", "defect_rate": rate})
        gain = st.slider("Megvilágítás-drift (gain)", 0.05, 1.0, 1.0, 0.05)
        if st.button("Drift alkalmaz"):
            publish(T.admin_chaos, {"target": "edge", "illum_gain": gain})


def main() -> None:
    st.set_page_config(page_title="Öntödei minőségellenőrző cella", layout="wide")
    st.title("Öntödei minőségellenőrző cella — élő állapot")
    sidebar()
    st.fragment(run_every=1.0)(render)()


main()
