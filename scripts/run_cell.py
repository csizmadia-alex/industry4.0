#!/usr/bin/env python
"""Starts the demo cell: processor + edge + conveyor (Ctrl-C stops everything).

    python scripts/run_cell.py [--rate 2] [--defect-rate 0.02] [--opcua]
Open the dashboard in a second terminal:  make dashboard
"""
import argparse
import signal
import subprocess
import sys
import time

from industry4.config import ROOT
from industry4.harness import clear_broker_state, wait_broker
from industry4.config import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--rate", default="2")
ap.add_argument("--defect-rate", default="0.02")
ap.add_argument("--opcua", action="store_true", help="also start the OPC UA bridge (opc.tcp://127.0.0.1:4840)")
a = ap.parse_args()
cfg = load_config()
wait_broker(cfg)
clear_broker_state(cfg)
procs = [subprocess.Popen([sys.executable, "-m", m, *args], cwd=ROOT) for m, args in (
    ("industry4.state_processor", []), ("industry4.edge_classifier", []))]
if a.opcua:
    procs.append(subprocess.Popen([sys.executable, "-m", "industry4.opcua_bridge"], cwd=ROOT))
time.sleep(8)                                   # model warm-up before the belt starts
procs.append(subprocess.Popen([sys.executable, "-m", "industry4.conveyor_producer", "--rate", a.rate,
                               "--defect-rate", a.defect_rate], cwd=ROOT))
try:
    signal.pause()
except KeyboardInterrupt:
    pass
finally:
    for p in procs:
        p.send_signal(signal.SIGTERM)
    for p in procs:
        p.wait(timeout=10)
