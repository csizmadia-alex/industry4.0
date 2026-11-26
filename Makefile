PY ?= .venv/bin/python

.PHONY: setup broker train test run experiments analyze dashboard opcua clean-state leakage pack-results unpack-results

setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"

broker:
	docker compose up -d

train:            ## ~4 min on CPU; writes models/*.pt and results/classifier_metrics.json
	$(PY) -m industry4.train

test:
	$(PY) -m pytest tests -q

run:              ## starts the whole cell in the foreground (Ctrl-C stops everything); dashboard: make dashboard
	$(PY) scripts/run_cell.py

experiments:      ## all verification experiments (~75 min); single ones: python scripts/run_experiments.py e3
	$(PY) scripts/run_experiments.py all

analyze:          ## raw data -> docs/figures/*.png + results/summary.json
	$(PY) scripts/analyze_results.py

opcua:            ## OPC UA bridge (needs a running cell): opc.tcp://127.0.0.1:4840/industry4/cell1
	$(PY) -m industry4.opcua_bridge

dashboard:
	$(PY) -m streamlit run src/industry4/dashboard.py

leakage:          ## train/test duplicate audit + re-evaluation of the shipped model -> results/dataset_leakage.json
	$(PY) scripts/check_dataset_leakage.py

pack-results:     ## raw experiment data (results/<exp>/) -> results/raw_results.tar.xz (versioned, so summary.json is auditable)
	cd results && tar -cJf raw_results.tar.xz e[0-9]*/

unpack-results:   ## restore results/<exp>/ from the archive (then `make analyze` reproduces summary.json and the figures)
	tar -C results -xJf results/raw_results.tar.xz
