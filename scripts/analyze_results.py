#!/usr/bin/env python
"""Turns raw experiment data (results/<exp>/) into docs/figures/*.png and results/summary.json.

    python scripts/analyze_results.py            # everything that exists
Every number quoted in docs/jelentes.md comes from results/summary.json.
"""
from __future__ import annotations

import json
import re
import sqlite3
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from industry4.analysis import conservation, load_rec, part_table, percentile_table, topic_df
from industry4.config import ROOT, load_config
from industry4.petri import replay_cell_log
from industry4.state_machine import CellStateMachine, Params, State

R = ROOT / "results"
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CFG = load_config()
SUMMARY: dict = {}

# validated reference palette, categorical slots 1-3 (light surface)
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2de"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
                     "savefig.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})


def have(name: str) -> bool:
    return (R / name / "rec.jsonl").exists() and (R / name / "meta.json").exists()


def meta(name: str) -> dict:
    return json.loads((R / name / "meta.json").read_text())


def trans(name: str) -> pd.DataFrame:
    con = sqlite3.connect(R / name / "cell_state.db")
    try:
        return pd.read_sql_query("select * from transitions order by id", con)
    finally:
        con.close()


def dbparts(name: str) -> pd.DataFrame:
    con = sqlite3.connect(R / name / "cell_state.db")
    try:
        return pd.read_sql_query("select * from parts order by seq", con)
    finally:
        con.close()


def cpu_stats(name: str) -> dict:
    """CPU frequency/governor during one experiment (harness.FreqSampler + env.json); {} if not recorded."""
    out: dict = {}
    ef = R / name / "env.json"
    if ef.exists():
        e = json.loads(ef.read_text())
        out.update({k: e.get(k) for k in ("governor", "energy_performance_preference", "cpuinfo_max_khz")})
    cf = R / name / "cpufreq.csv"
    if cf.exists():
        d = pd.read_csv(cf)
        if len(d):
            # the *busiest* core is the one running inference: mean over samples of the per-sample maximum
            out.update({"freq_busiest_core_mean_mhz": round(float(d.max_khz.mean()) / 1000, 0),
                        "freq_all_cores_mean_mhz": round(float(d.mean_khz.mean()) / 1000, 0),
                        "freq_min_mhz": round(float(d.min_khz.min()) / 1000, 0),
                        "freq_max_mhz": round(float(d.max_khz.max()) / 1000, 0), "freq_samples": int(len(d))})
    return out


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


# ============================================================================ e1
def do_e1():
    if not have("e1_baseline"):
        return
    rec = load_rec(R / "e1_baseline" / "rec.jsonl")
    p = part_table(rec)
    comp = {c: percentile_table(p[c]) for c in ["hop1_ms", "queue_ms", "edge_ms", "hop2_ms", "e2e_obs_ms", "act_ms"]}
    st = trans("e1_baseline")
    flow = conservation(p)
    db = dbparts("e1_baseline")
    # clock sanity: observer-side vs processor-side e2e must agree within the decision cost
    SUMMARY["e1"] = {"components_ms": comp, "flow": flow, "processor_e2e_ms": percentile_table(db.e2e_ms),
                     "cell_log_violations": replay_cell_log(list(zip(st.src, st.dst))),
                     "transitions": st[["src", "dst", "reason"]].values.tolist(),
                     "classifier_agreement_with_truth": float((p.label == p.truth).mean()),
                     "jitter_e2e_ms_std": comp["e2e_obs_ms"].get("std")}
    inter = np.diff(p.t_emit_ns.values) / 1e6
    SUMMARY["e1"]["emit_period_ms"] = percentile_table(inter)
    SUMMARY["e1"]["cpu"] = cpu_stats("e1_baseline")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    x = p.e2e_obs_ms.dropna()
    ax[0].hist(x, bins=40, color=BLUE, alpha=.9)
    for k_, (q, lab) in enumerate(((50, "p50"), (95, "p95"), (99, "p99"))):
        v = np.percentile(x, q)
        ax[0].axvline(v, color=INK, lw=.8, ls="--")
        ax[0].text(v, ax[0].get_ylim()[1] * (.95 - .09 * k_), f" {lab} {v:.1f} ms", fontsize=8)
    ax[0].set_xlabel("emit → eredmény megfigyelve [ms]")
    ax[0].set_ylabel("darab")
    ax[0].set_title("Végpontok közötti késleltetés (2 db/s, n=%d)" % len(x), loc="left", fontsize=9)
    parts_ = [("hop1_ms", "frame: szalag→edge"), ("queue_ms", "edge-sor"), ("edge_ms", "dekódolás+inferencia"),
              ("hop2_ms", "eredmény: edge→megfigyelő")]
    left = 0
    cols = [BLUE, ORANGE, AQUA, VIOLET]
    for (c, lab), col in zip(parts_, cols):
        v = comp[c]["mean"]
        ax[1].barh([0], [v], left=left, color=col, edgecolor="#fcfcfb", linewidth=2, label=f"{lab} {v:.1f} ms")
        left += v
    ax[1].set_yticks([])
    ax[1].set_xlabel("átlagos idő [ms]")
    ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.3), frameon=False, fontsize=8, ncol=1)
    ax[1].set_title("Késleltetés-bontás (átlag)", loc="left", fontsize=9)
    ax[1].grid(axis="y", visible=False)
    save(fig, "e1_baseline.png")


# ============================================================================ e1b
def do_e1b():
    if not (have("e1b_nodelay_off") and have("e1b_nodelay_on")):
        return
    out = {}
    fig, ax = plt.subplots(figsize=(7, 2.6))
    cols = [BLUE, ORANGE, AQUA, VIOLET]
    labs = {"hop1_ms": "frame: szalag→edge", "queue_ms": "edge-sor", "edge_ms": "dekódolás+inferencia",
            "hop2_ms": "eredmény: edge→megfigyelő"}
    for i, tag in enumerate(("off", "on")):
        p = part_table(load_rec(R / f"e1b_nodelay_{tag}" / "rec.jsonl"))
        out[tag] = {c: percentile_table(p[c]) for c in list(labs) + ["e2e_obs_ms"]}
        left = 0
        for (c, lab), col in zip(labs.items(), cols):
            v = out[tag][c]["mean"]
            ax.barh([i], [v], left=left, color=col, edgecolor="#fcfcfb", linewidth=2, label=lab if i == 0 else None)
            left += v
        ax.text(left + 1, i, f"{left:.0f} ms", va="center", fontsize=8)
    ax.set_yticks([0, 1], ["TCP_NODELAY kikapcsolva\n(Nagle + késleltetett ACK)", "TCP_NODELAY bekapcsolva"])
    ax.set_xlabel("átlagos késleltetés [ms], 10 db/s")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.35), frameon=False, ncol=2, fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "e1b_nagle.png")
    SUMMARY["e1b"] = out


# ============================================================================ e2
def do_e2():
    runs = []
    for d in sorted(R.glob("e2_rate*_age*")):
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        p = part_table(load_rec(d / "rec.jsonl"))
        pr = p[p.label.notna()]
        offered = (len(p) - 1) / ((p.t_emit_ns.max() - p.t_emit_ns.min()) / 1e9)
        span = (pr.t_result_obs_ns.max() - pr.t_result_obs_ns.min()) / 1e9
        fl = conservation(p)
        runs.append({"rate": m["rate"], "age": m["max_frame_age_ms"], "queue_max": m.get("queue_max", 200), "offered": offered,
                     "throughput": len(pr) / span if span > 0 else np.nan, "e2e": percentile_table(pr.e2e_obs_ms),
                     "queue": percentile_table(pr.queue_ms), "edge": percentile_table(pr.edge_ms), "flow": fl,
                     "cpu": cpu_stats(d.name)})
    if not runs:
        return
    SUMMARY["e2"] = runs
    base = [r for r in runs if r["age"] == 0 and r["rate"] == 100 and r["queue_max"] == 200]
    es = base[0]["edge"]["mean"] if base else np.nan
    cap = 1000.0 / es if es == es else np.nan
    SUMMARY["e2_capacity_pred_per_s"] = cap
    # governor hypothesis: does the service time follow the CPU frequency across load levels?
    pts = [(r["cpu"].get("freq_busiest_core_mean_mhz"), r["edge"]["mean"]) for r in runs
           if r["age"] == 0 and r["queue_max"] == 200 and r["cpu"].get("freq_busiest_core_mean_mhz")]
    if len(pts) >= 4:
        x, y = np.array(pts, dtype=float).T
        SUMMARY["e2_service_time_vs_cpu_freq"] = {"n_runs": len(pts), "pearson_r": float(np.corrcoef(x, y)[0, 1]),
                                                   "freq_mhz_range": [float(x.min()), float(x.max())],
                                                   "service_ms_range": [float(y.min()), float(y.max())]}

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4))
    runs.sort(key=lambda r: (r["rate"], r["age"], r["queue_max"]))
    a = [r for r in runs if r["age"] == 0 and r["queue_max"] == 200]
    b = [r for r in runs if r["age"] != 0 and r["rate"] >= 120]
    c = [r for r in runs if r["queue_max"] != 200]
    qsizes = sorted({r["queue_max"] for r in c})
    for q, col, lab in (("p50", BLUE, "p50"), ("p95", ORANGE, "p95"), ("p99", AQUA, "p99")):
        ax[0].plot([r["rate"] for r in a], [r["e2e"][q] for r in a], "-o", color=col, lw=1.6, ms=4, label=lab)
    if b:
        ax[0].plot([r["rate"] for r in b], [r["e2e"]["p95"] for r in b], "s", color=ORANGE, ms=6, mfc="none",
                   label="p95, elavult-keret szabály (1,5 s)")
    for qs, (mk, col) in zip(qsizes, (("D", AQUA), ("v", VIOLET), ("^", MUTED))):
        cc = [r for r in c if r["queue_max"] == qs]
        ax[0].plot([r["rate"] for r in cc], [r["e2e"]["p95"] for r in cc], mk, color=col, ms=6,
                   label=f"p95, sorhossz {qs}" + (" (alapértelmezett)" if qs == CFG.model.queue_max else ""))
    ax[0].axhline(200, color=INK, lw=.8, ls="--")
    ax[0].text(300, 235, "követelmény: p95 < 200 ms", fontsize=8, ha="right")
    if cap == cap:
        ax[0].axvline(cap, color=MUTED, lw=.8, ls=":")
        ax[0].text(cap, 12, f" 1/E[S|terhelt] = {cap:.0f} db/s", fontsize=8, color=MUTED)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("felkínált terhelés [db/s]")
    ax[0].set_ylabel("emit → eredmény [ms]")
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    ax[0].set_title("Késleltetés a terhelés függvényében", loc="left", fontsize=9)
    mx = max(r["offered"] for r in runs)
    ax[1].plot([0, mx], [0, mx], color=MUTED, lw=.8, ls=":")
    ax[1].plot([r["offered"] for r in a], [r["throughput"] for r in a], "-o", color=BLUE, ms=4, lw=1.6,
               label="feldolgozott")
    for i_, r in enumerate([r for r in a if r["flow"]["dropped_overflow"]]):
        ax[1].annotate(f"{r['flow']['dropped_overflow']} eldobva", (r["offered"], r["throughput"]), fontsize=7,
                       xytext=(-18, -14 - 10 * (i_ % 2)), textcoords="offset points")
    ax[1].set_xlabel("felkínált terhelés [db/s]")
    ax[1].set_ylabel("feldolgozott [db/s]")
    ax[1].set_title("Átbocsátás és telítődés", loc="left", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8)
    save(fig, "e2_load_sweep.png")


# ============================================================================ Monte Carlo helpers
def mc_step_detection(n_trials=2000, p0=0.02, p1=0.40, seed=1):
    rng = np.random.default_rng(seed)
    P = Params.from_cfg(CFG)
    out = {"degraded": [], "stopped": [], "cusum": []}
    for _ in range(n_trials):
        sm = CellStateMachine(P)
        for _ in range(150):
            sm.on_result(bool(rng.random() < p0), 0.0)
        sm.cusum.s = 0.0
        k = 0
        got = {}
        while "stopped" not in got and k < 400:
            k += 1
            trs, alarm = sm.on_result(bool(rng.random() < p1), float(k))
            for t in trs:
                if t.dst is State.DEGRADED and "degraded" not in got:
                    got["degraded"] = k
                if t.dst is State.STOPPED:
                    got["stopped"] = k
            if alarm and "cusum" not in got:
                got["cusum"] = k
        for key in out:
            if key in got:
                out[key].append(got[key])
    return {k: np.array(v) for k, v in out.items()}


def mc_false_alarms(running_max, degraded_max, n=1_000_000, p=0.02, seed=3):
    rng = np.random.default_rng(seed)
    sm = CellStateMachine(Params(window_size=50, running_max=running_max, degraded_max=degraded_max,
                                 hysteresis=3, min_fill=20))
    x = rng.random(n) < p
    n_deg = n_stop = 0
    prev = sm.state
    for i, v in enumerate(x):
        trs, _ = sm.on_result(bool(v), float(i))
        for t in trs:
            if t.dst is State.DEGRADED:
                n_deg += 1
            if t.dst is State.STOPPED:
                n_stop += 1
                sm.on_operator_reset(float(i))
    return {"parts": n, "degraded_transitions": n_deg, "stopped_transitions": n_stop,
            "false_alarms_per_1000_parts": (n_deg + n_stop) / n * 1000}


# ============================================================================ e3
def do_e3():
    reps = sorted(R.glob("e3_step_*"))
    rows = []
    for d in reps:
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        rec = load_rec(d / "rec.jsonl")
        p = part_table(rec)
        db = dbparts(d.name)
        tr = trans(d.name)
        on = m["onset"]
        onset_seq = int((p.t_emit_ns <= on["mono_ns"]).sum())     # first seq emitted after the fault command
        row = {"rep": d.name, "onset_seq": onset_seq}
        for key, dst in (("degraded", "DEGRADED"), ("stopped", "STOPPED")):
            t = m[key]
            if t:
                k = int((db.t_wall <= t[1]).sum())
                row[f"{key}_parts"] = k - onset_seq
                row[f"{key}_s"] = t[1] - on["wall"]
        ml = topic_df(rec, CFG.topics.metrics_latency)
        if not ml.empty:
            al = ml[(ml.cusum_alarm == True)]               # noqa: E712
            post = al[al.seq >= onset_seq]
            row["cusum_parts"] = int(post.seq.min() - onset_seq + 1) if len(post) else None
            row["cusum_false_alarms_before_onset"] = int((al.seq < onset_seq).sum())
        # belt halt: the largest gap in emission = the interlock
        te = p.sort_values("seq").t_emit_ns.values
        gaps = np.diff(te)
        g = int(np.argmax(gaps))
        row["halt_gap_s"] = float(gaps[g] / 1e9)
        halted_seq = g                                         # last seq emitted before the halt
        if m["stopped"]:
            kstop = int((db.t_wall <= m["stopped"][1]).sum())
            row["parts_after_stop_decision"] = halted_seq + 1 - kstop
        truth_nok = p[(p.seq >= onset_seq) & (p.seq <= halted_seq)].truth.eq("NOK").sum()
        row["defective_parts_before_halt"] = int(truth_nok)
        row["recovered_s"] = (m["recovered"][1] - m["ack"]["wall"]) if m["recovered"] else None
        row["log_violations"] = replay_cell_log(list(zip(tr.src, tr.dst)))
        row["label_matches_truth"] = float((p.label.dropna() == p.truth[p.label.notna()]).mean())
        rows.append(row)
    if not rows:
        return
    df = pd.DataFrame(rows)
    mc = mc_step_detection()
    SUMMARY["e3"] = {"reps": rows,
                     "observed": {c: percentile_table(df[c].dropna()) for c in
                                  ["degraded_parts", "stopped_parts", "cusum_parts", "degraded_s", "stopped_s",
                                   "parts_after_stop_decision", "defective_parts_before_halt", "recovered_s"] if c in df},
                     "monte_carlo": {k: percentile_table(v) for k, v in mc.items()},
                     "analytic_expectation_parts": {"degraded": (round(0.10 * 50) + 1 - 1) / 0.40 + 2,
                                                    "stopped": (int(0.25 * 50) + 1 - 1) / 0.40 + 2}}
    # figure: one run timeline + detection distributions
    first = [d for d in reps if (d / "meta.json").exists()][0]
    rec = load_rec(first / "rec.jsonl")
    m = json.loads((first / "meta.json").read_text())
    st = topic_df(rec, CFG.topics.state_cell)
    st = st[~st.retain] if "retain" in st else st
    t0 = m["onset"]["wall"]
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
    ax[0].plot(st.t_wall - t0, st.reject_rate * 100, color=BLUE, lw=1.6)
    ax[0].axhline(CFG.state_machine.running_max_reject_rate * 100, color=MUTED, ls=":", lw=.9)
    ax[0].axhline(CFG.state_machine.degraded_max_reject_rate * 100, color=MUTED, ls="--", lw=.9)
    ax[0].text(-12.8, CFG.state_machine.running_max_reject_rate * 100 + .8, "DEGRADED küszöb 10 %", fontsize=7.5, color=MUTED)
    ax[0].text(-12.8, CFG.state_machine.degraded_max_reject_rate * 100 + .8, "STOPPED küszöb 25 %", fontsize=7.5, color=MUTED)
    ax[0].axvline(0, color=ORANGE, lw=1.2)
    ax[0].text(-12.8, 18, "hiba: 2 % → 40 %\n(t = 0)", color=ORANGE, fontsize=8)
    for key, lab in (("degraded", "DEGRADED"), ("stopped", "STOPPED")):
        if m[key]:
            x = m[key][1] - t0
            ax[0].axvline(x, color=INK, lw=.8)
            ax[0].text(x + .1, 3 if key == "degraded" else 10, lab, fontsize=8, rotation=90, va="bottom")
    if m["recovered"]:
        ax[0].axvline(m["ack"]["wall"] - t0, color=AQUA, lw=1.2)
        ax[0].text(m["ack"]["wall"] - t0 + .2, 14, "operátori\nnyugtázás", color=AQUA, fontsize=8)
    ax[0].set_xlabel("idő a hibabeadástól [s]")
    ax[0].set_ylabel("gördülő selejtarány [%]")
    ax[0].set_title("Egy futás idővonala (10 db/s)", loc="left", fontsize=9)
    data, labs, cols = [], [], []
    for key, lab in (("degraded", "DEGRADED"), ("stopped", "STOPPED"), ("cusum", "CUSUM")):
        if key in mc and len(mc[key]):
            data.append(mc[key]); labs.append(lab)
    pos = np.arange(len(data))
    bp = ax[1].boxplot(data, positions=pos, widths=.5, orientation='vertical', showfliers=False, patch_artist=True,
                       medianprops=dict(color=INK), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
    for b_ in bp["boxes"]:
        b_.set(facecolor="#d6e4f7", edgecolor=MUTED)
    for i, key in enumerate(("degraded", "stopped", "cusum")):
        col = f"{key}_parts"
        if col in df and i < len(data):
            v = df[col].dropna().values
            ax[1].scatter(np.full(len(v), pos[i]) + np.linspace(-.12, .12, len(v)), v, color=ORANGE, s=18, zorder=3)
    ax[1].set_xticks(pos, labs)
    ax[1].set_ylabel("észlelési késleltetés [darab a hiba után]")
    ax[1].set_title("Mért (pont) vs. Monte-Carlo (doboz, n=2000)", loc="left", fontsize=9)
    save(fig, "e3_step_fault.png")

    # false-alarm design figure
    old = mc_false_alarms(0.05, 0.20)
    new = mc_false_alarms(0.10, 0.25)
    SUMMARY["false_alarm_mc"] = {"old_thresholds_5_20": old, "new_thresholds_10_25": new}


# ============================================================================ e4
def do_e4():
    rows = []
    for d in sorted(R.glob("e4_*")):
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        p = part_table(load_rec(d / "rec.jsonl"))
        db = dbparts(d.name)
        off, ini, run = m["offline"], m["restored_init"], m["running_again"]
        restart_wall = m["restart"]["wall"]
        # parts that arrived while the edge was gone and were handled after restart
        post = p[(p.t_emit_ns > m["fail"]["mono_ns"])]
        fl = conservation(p)
        late = db[db.t_wall >= restart_wall]
        down = p[(p.t_emit_ns > m["fail"]["mono_ns"]) & (p.t_emit_ns < m["restart"]["mono_ns"])]
        row = {"rep": d.name, "mode": m["mode"], "stale_policy": m["stale_policy"],
               "offline_stops_line": m.get("offline_stops_line", False),
               "emitted_while_edge_down": int(len(down)),
               "emitted_after_offline_decision": int((down.t_emit_ns > (m["fail"]["mono_ns"] + (off[1] - m["fail_wall"]) * 1e9)).sum()) if off else None,
               "detect_s": off[1] - m["fail_wall"] if off else None, "mechanism": off[4] if off else None,
               "offline_to_init_s": ini[1] - off[1] if ini and off else None,
               "restart_cmd_to_init_s": ini[1] - restart_wall if ini else None,
               "init_to_running_s": run[1] - ini[1] if run and ini else None,
               "flow": fl, "max_e2e_ms_after_restart": float(late.e2e_ms.max()) if len(late) else None,
               "n_processed_late": int((late.e2e_ms > 1500).sum()) if len(late) else 0}
        rows.append(row)
    if not rows:
        return
    SUMMARY["e4"] = rows
    df = pd.DataFrame(rows)
    groups = {}
    for (mode, stop_line, stale), g in df.groupby(["mode", "offline_stops_line", "stale_policy"]):
        groups[f"{mode}|belt_stops_on_offline={stop_line}|stale_rule={stale}"] = {
            "n": int(len(g)),
            "detect_s": percentile_table(g.detect_s.dropna()) if g.detect_s.notna().any() else None,
            "emitted_while_edge_down": percentile_table(g.emitted_while_edge_down),
            "emitted_after_offline_decision": percentile_table(g.emitted_after_offline_decision.dropna()),
            "n_processed_late_gt_1500ms": percentile_table(g.n_processed_late),
            "max_e2e_ms_after_restart": percentile_table(g.max_e2e_ms_after_restart.dropna()),
            "init_to_running_s": percentile_table(g.init_to_running_s.dropna()),
            "restart_cmd_to_init_s": percentile_table(g.restart_cmd_to_init_s.dropna())}
    SUMMARY["e4_groups"] = groups
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    for i, (mode, col) in enumerate((("crash", BLUE), ("freeze", ORANGE))):
        v = df[df["mode"] == mode].detect_s.dropna().values
        ax.scatter(np.full(len(v), i) + np.linspace(-.08, .08, max(len(v), 1))[:len(v)], v, color=col, s=26, zorder=3)
        if len(v):
            ax.text(i + .15, v.mean(), f"átl. {v.mean():.2f} s", fontsize=8, va="center")
    hb = CFG.state_machine.heartbeat_timeout_s
    ax.axhspan(hb - 1.0, hb + .25, color="#d6e4f7", alpha=.6, lw=0)
    ax.text(-.4, hb - .8, f"várt (freeze): heartbeat-timeout {hb} s ± 1 s periódus", fontsize=7.5, color=MUTED)
    ax.axhline(1.5 * CFG.mqtt.keepalive_s, color=MUTED, ls=":", lw=.9)
    ax.text(-.4, 1.5 * CFG.mqtt.keepalive_s + .1, "bróker LWT várt ideje (1,5 × keepalive, nem mért)", fontsize=7.5, color=MUTED)
    ax.set_xticks([0, 1], ["crash (SIGKILL)\nTCP megszakad → LWT", "freeze (SIGSTOP)\nnémán hallgat → heartbeat"])
    ax.set_xlim(-.5, 1.6)
    ax.set_ylabel("OFFLINE-észlelés a hibától [s]")
    ax.grid(axis="x", visible=False)
    save(fig, "e4_edge_failure.png")


# ============================================================================ e5
def do_e5():
    rows, tl = [], {}
    for d in sorted(R.glob("e5_outage_*")):
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        db = dbparts(d.name)
        tr = trans(d.name)
        log = (d / next(f.name for f in d.glob("conveyor-*.log"))).read_text()
        emitted = int(re.search(r"done, (\d+) parts", log).group(1)) if re.search(r"done, (\d+) parts", log) else None
        counters = None
        rec = load_rec(d / "rec.jsonl")
        st = topic_df(rec, CFG.topics.state_cell)
        if not st.empty:
            counters = st.iloc[-1].filter(like="counters.").to_dict()
        down = m["broker_down"]["wall"]
        up = m["broker_up"]["wall"]
        offs = tr[tr.dst == "OFFLINE"]
        o1 = offs[offs.t_wall >= down - 1].head(1)
        back = tr[(tr.src == "OFFLINE") & (tr.t_wall > (o1.t_wall.iloc[0] if len(o1) else down))].head(1)
        errs = (counters or {}).get("counters.errors", 0)
        proc_n = int(len(db))
        row = {"variant": m["variant"], "rep": m.get("rep", 0), "docker": m["docker_action"], "outage_s": up - down,
               "emitted": emitted, "processed": proc_n, "errors_stale_or_overflow": int(errs),
               "lost_unaccounted": (emitted - proc_n - int(errs)) if emitted is not None else None,
               "offline_after_s": float(o1.t_wall.iloc[0] - down) if len(o1) else None,
               "offline_reason": o1.reason.iloc[0] if len(o1) else None,
               "offline_duration_s": float(back.t_wall.iloc[0] - o1.t_wall.iloc[0]) if len(o1) and len(back) else None,
               "max_e2e_ms": float(db.e2e_ms.max()), "p50_e2e_ms": float(db.e2e_ms.median()),
               "n_late_gt_1s": int((db.e2e_ms > 1000).sum()),
               "log_violations": replay_cell_log(list(zip(tr.src, tr.dst))),
               "link_losses": (counters or {}).get("counters.link_losses")}
        rows.append(row)
        if m.get("rep", 0) == 0:
            tl[m["variant"]] = (db.assign(t=db.t_wall - down), down, up)
    if not rows:
        return
    SUMMARY["e5"] = rows
    g5 = {}
    for v, g in pd.DataFrame(rows).groupby("variant"):
        g5[v] = {"n": int(len(g)), "offline_after_s": percentile_table(g.offline_after_s.dropna()) if g.offline_after_s.notna().any() else None,
                 "reasons": g.offline_reason.value_counts().to_dict(),
                 "lost_unaccounted_per_run": [int(x) for x in g.lost_unaccounted], "max_e2e_ms": percentile_table(g.max_e2e_ms),
                 "n_late_gt_1s": percentile_table(g.n_late_gt_1s), "errors_stale_or_overflow": percentile_table(g.errors_stale_or_overflow)}
    SUMMARY["e5_groups"] = g5
    order = ["graceful_naive", "graceful_failsafe_stale", "hard_naive", "hard_failsafe_stale"]
    tl = {k: tl[k] for k in order if k in tl}
    titles = {"graceful_naive": "kontrollált leállás · naiv", "graceful_failsafe_stale": "kontrollált leállás · fail-safe + elavult-szabály",
              "hard_naive": "kemény leállás · naiv", "hard_failsafe_stale": "kemény leállás · fail-safe + elavult-szabály"}
    n = len(tl)
    fig, axs = plt.subplots(1, n, figsize=(2.9 * n, 3.0), sharey=True, squeeze=False)
    for ax, (name, (db, down, up)) in zip(axs[0], tl.items()):
        ax.axvspan(0, up - down, color="#f3d9cf", lw=0)
        ax.plot(db.t, db.e2e_ms, ".", color=BLUE, ms=2.5)
        ax.set_yscale("log")
        ax.set_title(titles[name].replace(" · ", "\n"), loc="left", fontsize=8)
        ax.set_xlabel("idő a kieséstől [s]")
        ax.text(.2, .03, "bróker le", fontsize=7.5, color=ORANGE, transform=ax.get_xaxis_transform())
    axs[0][0].set_ylabel("e2e késleltetés [ms]")
    save(fig, "e5_broker_outage.png")


# ============================================================================ e6
def do_e6():
    if not have("e6_illumination"):
        return
    m = meta("e6_illumination")
    p = part_table(load_rec(R / "e6_illumination" / "rec.jsonl"))
    rows = []
    for mk in m["marks"]:
        w = p[(p.t_emit_ns >= mk["a"]["mono_ns"]) & (p.t_emit_ns <= mk["b"]["mono_ns"]) & p.label.notna()]
        nok, ok = w[w.truth == "NOK"], w[w.truth == "OK"]
        rows.append({"gain": mk["gain"], "n": len(w), "fn_rate": float((nok.label == "OK").mean()) if len(nok) else None,
                     "fp_rate": float((ok.label == "NOK").mean()) if len(ok) else None,
                     "n_nok": len(nok), "n_ok": len(ok),
                     "uncertain_frac": float(((w.p_nok >= 0.02) & (w.p_nok <= 0.98)).mean()),
                     "mean_p_nok_on_ok_parts": float(ok.p_nok.mean()) if len(ok) else None,
                     "mean_p_nok_on_nok_parts": float(nok.p_nok.mean()) if len(nok) else None})
    SUMMARY["e6"] = rows
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0))
    ax[0].plot(df.gain, df.fn_rate * 100, "-o", color=ORANGE, ms=4, lw=1.6)
    ax[0].plot(df.gain, df.fp_rate * 100, "-o", color=BLUE, ms=4, lw=1.6)
    ax[0].text(.95, 88, "mulasztás (FN)", color=ORANGE, fontsize=8)
    ax[0].text(.95, 14, "hamis riasztás (FP)", color=BLUE, fontsize=8)
    ax[0].set_xscale("log")
    ax[0].invert_xaxis()
    ax[0].set_xlabel("megvilágítás (gain, 1 = névleges)")
    ax[0].set_ylabel("hibaarány [%]")
    ax[0].set_title("Osztályozási hiba a megvilágítás-drift alatt", loc="left", fontsize=9)
    ax[1].plot(df.gain, df.uncertain_frac * 100, "-o", color=AQUA, ms=4, lw=1.6)
    ax[1].plot(df.gain, df.fn_rate * 100, "-o", color=ORANGE, ms=4, lw=1.0, alpha=.6)
    ax[1].text(.95, 92, "bizonytalan darabok aránya (truth nélkül mérhető)", color=AQUA, fontsize=7.5)
    ax[1].text(.95, 83, "mulasztás (FN, csak truth-tal mérhető)", color=ORANGE, fontsize=7.5)
    ax[1].set_xscale("log")
    ax[1].invert_xaxis()
    ax[1].set_xlabel("megvilágítás (gain)")
    ax[1].set_ylabel("arány [%]")
    ax[1].set_title("Korai jelző a csendes mulasztáshoz", loc="left", fontsize=9)
    save(fig, "e6_illumination.png")


# ============================================================================ e7
def do_e7():
    if not have("e7_false_alarm"):
        return
    m = meta("e7_false_alarm")
    rec = load_rec(R / "e7_false_alarm" / "rec.jsonl")
    p = part_table(rec)
    tr = trans("e7_false_alarm")
    ml = topic_df(rec, CFG.topics.metrics_latency)
    t_last = float(dbparts("e7_false_alarm").t_wall.max())
    in_run = tr[tr.t_wall <= t_last + 0.5]
    SUMMARY["e7"] = {"parts": int(p.label.notna().sum()), "transitions": in_run[["src", "dst", "reason"]].values.tolist(),
                     # components are shut down after the last part: the edge's goodbye is logged as OFFLINE (teardown, not a fault)
                     "teardown_transitions": tr[tr.t_wall > t_last + 0.5][["src", "dst", "reason"]].values.tolist(),
                     "false_state_changes_in_run": int(len(in_run[~((in_run.src == "INIT") & (in_run.dst == "RUNNING"))])),
                     "cusum_alarms": int((ml.cusum_alarm == True).sum()) if not ml.empty else None,   # noqa: E712
                     "observed_reject_rate": float((p.label == "NOK").mean()),
                     "truth_defect_rate": float((p.truth == "NOK").mean()),
                     "label_matches_truth": float((p.label.dropna() == p.truth[p.label.notna()]).mean())}


# ============================================================================ e8
def do_e8():
    dirs = sorted(d for d in R.glob("e8_explain_*") if (d / "meta.json").exists())
    if not dirs:
        return
    pooled, per_run = {}, []
    for d in dirs:
        m = json.loads((d / "meta.json").read_text())
        p = part_table(load_rec(d / "rec.jsonl"))
        pr = p[p.label.notna()]
        fl = conservation(p)
        key, load = m["explain_mode"], m["load"]
        pooled.setdefault((load, key), []).append(pr)
        ex = topic_df(load_rec(d / "rec.jsonl"), CFG.topics.inspection_explanation)
        per_run.append({"run": d.name, "load": load, "variant": key, "rate": m["rate"], "defect_rate": m["defect_rate"],
                        "e2e_p95_ms": float(pr.e2e_obs_ms.quantile(.95)), "flow": fl,
                        "explanations_published": int(len(ex)),
                        "gradcam_ms_mean": float(ex.gradcam_ms.mean()) if len(ex) else None,
                        "nok_parts": int((pr.label == "NOK").sum()),
                        "cpu": cpu_stats(d.name)})
    SUMMARY["e8"] = {"runs": per_run,
                     "pooled": {f"{load}_{k}": {"parts": int(sum(len(x) for x in v)),
                                               "e2e_obs_ms": percentile_table(pd.concat(v).e2e_obs_ms),
                                               "queue_ms": percentile_table(pd.concat(v).queue_ms)}
                                for (load, k), v in pooled.items()},
                     "dropped_overflow_total": {f"{load}_{k}": int(sum(r["flow"]["dropped_overflow"] for r in per_run
                                                                       if r["variant"] == k and r["load"] == load))
                                                for (load, k) in pooled},
                     "emitted_total": {f"{load}_{k}": int(sum(r["flow"]["emitted"] for r in per_run
                                                              if r["variant"] == k and r["load"] == load))
                                       for (load, k) in pooled}}
    loads = [l for l in ("l20", "l100") if any(k[0] == l for k in pooled)]
    titles = {"l20": "20 db/s, 20 % hiba", "l100": "100 db/s, 50 % hiba"}
    labs = {"inline": "Grad-CAM a következtető szálban", "thread": "külön szálban (GIL)", "process": "külön folyamatban"}
    fig, axes = plt.subplots(1, len(loads), figsize=(6.4 * len(loads) / 1.4, 3.1), squeeze=False)
    for ax, load in zip(axes[0], loads):
        modes = [k for k in ("inline", "thread", "process") if (load, k) in pooled]
        w = .8 / max(len(modes), 1)
        for i, (key, col) in enumerate(zip(modes, (ORANGE, VIOLET, BLUE))):
            t = SUMMARY["e8"]["pooled"][f"{load}_{key}"]["e2e_obs_ms"]
            for j, q in enumerate(("p50", "p95", "p99")):
                x = j + (i - (len(modes) - 1) / 2) * w
                ax.bar(x, t[q], width=w * .92, color=col, label=labs[key] if (j == 0 and ax is axes[0][0]) else None)
                ax.text(x, t[q] * 1.04, f"{t[q]:.0f}", ha="center", fontsize=7.5)
        ax.set_xticks([0, 1, 2], ["p50", "p95", "p99"])
        ax.set_title(titles[load], loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("emit → eredmény [ms]")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Grad-CAM leválasztása", x=0.01, ha="left", fontsize=9)
    save(fig, "e8_explain_decoupling.png")


if __name__ == "__main__":
    for fn in (do_e1, do_e1b, do_e2, do_e3, do_e4, do_e5, do_e6, do_e7, do_e8):
        try:
            fn()
            print("ok", fn.__name__, flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print("FAILED", fn.__name__, exc, flush=True)
    cm = R / "classifier_metrics.json"
    if cm.exists():
        SUMMARY["classifier"] = json.loads(cm.read_text())
    (R / "summary.json").write_text(json.dumps(SUMMARY, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("summary written")
