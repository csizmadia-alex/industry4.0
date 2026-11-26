"""Offline analysis of recorder logs (the evidence side of the report)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config


def load_rec(path: str | Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue                                    # truncated last line after SIGTERM
    return pd.DataFrame(rows)


def topic_df(rec: pd.DataFrame, topic: str) -> pd.DataFrame:
    sub = rec[rec.topic == topic]
    if sub.empty:
        return pd.DataFrame()
    body = pd.json_normalize(sub["body"].tolist())
    body.index = sub.index
    out = pd.concat([sub[["t_rx_ns", "t_rx_wall", "retain", "dup"]], body], axis=1)
    return out


def percentile_table(x: pd.Series | np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return {}
    return {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "min": float(x.min()), "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)),
            "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def part_table(rec: pd.DataFrame) -> pd.DataFrame:
    """One row per part: emit stamp, observer-side receive stamps and latency decomposition (ms)."""
    cfg = load_config()
    T = cfg.topics
    fr = topic_df(rec, T.frame)
    rs = topic_df(rec, T.inspection_result)
    tr = topic_df(rec, T.truth)
    ac = topic_df(rec, T.actuator_reject)
    er = topic_df(rec, T.inspection_error)
    key = ["run_id", "seq"]
    parts = tr[key + ["truth", "defect_type"]].drop_duplicates(key) if not tr.empty else pd.DataFrame(columns=key)
    if not fr.empty:
        f = fr[key + ["t_emit_ns", "t_rx_ns"]].drop_duplicates(key).rename(columns={"t_rx_ns": "t_frame_obs_ns"})
        parts = parts.merge(f, on=key, how="outer")
    if not rs.empty:
        r = rs.drop_duplicates(key)[key + ["label", "p_nok", "inference_ms", "queue_depth", "t_edge_rx_ns",
                                          "t_infer_start_ns", "t_result_pub_ns", "t_rx_ns"]]
        r = r.rename(columns={"t_rx_ns": "t_result_obs_ns"})
        parts = parts.merge(r, on=key, how="left")
    if not ac.empty:
        a = ac.drop_duplicates(key)[key + ["t_rx_ns"]].rename(columns={"t_rx_ns": "t_actuator_obs_ns"})
        parts = parts.merge(a, on=key, how="left")
    if not er.empty:
        e = er.drop_duplicates(key)[key + ["error"]]
        parts = parts.merge(e, on=key, how="left")
    for col in ("error", "t_actuator_obs_ns", "label", "p_nok", "inference_ms", "t_edge_rx_ns",
                "t_infer_start_ns", "t_result_pub_ns", "t_result_obs_ns", "t_emit_ns", "t_frame_obs_ns"):
        if col not in parts:
            parts[col] = np.nan
    if "t_emit_ns" in parts:
        parts["hop1_ms"] = (parts.t_edge_rx_ns - parts.t_emit_ns) / 1e6          # emit -> edge callback
        parts["queue_ms"] = (parts.t_infer_start_ns - parts.t_edge_rx_ns) / 1e6  # waiting for the worker
        parts["edge_ms"] = (parts.t_result_pub_ns - parts.t_infer_start_ns) / 1e6  # decode + inference + publish call
        parts["hop2_ms"] = (parts.t_result_obs_ns - parts.t_result_pub_ns) / 1e6  # edge -> broker -> observer
        parts["e2e_obs_ms"] = (parts.t_result_obs_ns - parts.t_emit_ns) / 1e6     # emit -> result seen by observer
        parts["act_ms"] = (parts.t_actuator_obs_ns - parts.t_emit_ns) / 1e6      # emit -> reject command seen
        parts["frame_obs_ms"] = (parts.t_frame_obs_ns - parts.t_emit_ns) / 1e6   # emit -> frame seen by observer
    return parts.sort_values(["run_id", "seq"]).reset_index(drop=True)


def conservation(parts: pd.DataFrame) -> dict:
    """Flow-net check: every emitted frame must end as exactly one of processed / dropped / stale."""
    n = len(parts)
    processed = int(parts.label.notna().sum())
    dropped = int((parts.error == "queue_overflow_dropped").sum())
    stale = int((parts.error == "stale_dropped").sum())
    other = int(parts.error.notna().sum()) - dropped - stale
    lost = n - processed - dropped - stale - other
    return {"emitted": n, "processed": processed, "dropped_overflow": dropped, "dropped_stale": stale,
            "other_error": other, "unaccounted": lost}


def transitions_from_db(db_path: str | Path) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query("select * from transitions order by id", con)
    finally:
        con.close()


def state_series(rec: pd.DataFrame) -> pd.DataFrame:
    st = topic_df(rec, load_config().topics.state_cell)
    if st.empty:
        return st
    return st[~st.retain | (st.index > st.index.min())]
