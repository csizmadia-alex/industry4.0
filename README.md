# Öntödei minőségellenőrző cella — MQTT-alapú CPS

Ipar 4.0 kurzus, önálló mérnöki projekt (megajánlott jegy). Egy szimulált öntödei minőségellenőrző cella: a szalagról érkező impeller-képeket egy peremcsomóponton futó CNN (MobileNetV3-small, feltételes Grad-CAM) osztályozza, az eredmény MQTT-n jut el egy állapotértelmezőhöz, amely hiszterézises állapotgéppel cellaállapotot és rendelkezésre állást számol, **vezérlési döntést hoz** (selejtező parancs, szalag-interlock), egy Streamlit műszerfal pedig élőben megjeleníti, és az operátor nyugtázását fogadja.

**A teljes műszaki jelentés: [`docs/jelentes.md`](docs/jelentes.md)** (probléma, rendszerhatár, CPS-besorolás, szempont-facet érvelés, verifikációs eredmények, gazdasági érték, korlátok).

## Architektúra

```
szimulált szalag + kamera ──frame──▶ ┌────────┐ ──frame──▶ edge: CNN-inferencia ──result──▶ ┌────────┐ ──▶ állapotgép (SQLite napló)
 (conveyor_producer.py)   QoS1       │ Mosquitto │              (edge_classifier.py)   QoS1  │ Mosquitto │      │
        ▲                            └────────┘   Grad-CAM (külön folyamat) ─explanation▶     └────────┘      ├─▶ actuator/reject  (selejtező parancs)
        │                                                                                                    ├─▶ cmd/line (retained: szalag-interlock)
        └──────────────── cmd/line (STOPPED ⇒ szalag leáll) ◀────────────────────────────────────────────────┘   ├─▶ state/cell (retained)
operátor ──admin/operator "ack_reset"──▶ állapotgép                                                              └─▶ metrics/latency
független megfigyelő (recorder.py) a factory/cell1/# teljes forgalmát naplózza ──▶ verifikáció / ábrák
```

| Modul | Szerep (CPS-kategória) |
|---|---|
| `conveyor_producer.py` | szimulált szalag + kamera (fizikai) |
| `edge_classifier.py` | CNN-átalakító: kép → (címke, p_NOK) (jelátalakító) |
| `state_processor.py`, `state_machine.py` | állapotértelmezés, döntés (logikai) |
| `dashboard.py` | operátori felület (emberi) |
| `recorder.py`, `harness.py`, `analysis.py` | verifikációs műszerezés (nem része a gyártócellának) |
| `opcua_bridge.py` | OPC UA szemantikus eszközmodell: a cellaállapot típusos objektumként (`InspectionCellType`), `AcknowledgeReset` metódussal (interfész) |
| `petri.py` | Petri-háló modellek: állapotgép-megfelelőség és adatáram-megmaradás ellenőrzése |

## Előfeltételek

Python ≥ 3.11, Docker (+ Compose) a Mosquitto brokerhez. GPU nem kell; CPU-n tesztelve (Linux, Python 3.14, torch 2.14).

## Indítás (lépésről lépésre)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # pontos verziók: requirements.lock
docker compose up -d               # MQTT broker (localhost:1883)
                                   # a betanított modell (models/mobilenet_v3_small_casting_v1.pt, SHA-256: models/README.md)
                                   # a tárolóban van; újratanítás (opcionális, ~4 perc CPU-n, adat kell a data/README.md szerint):
                                   #   python -m industry4.train   -> models/*.pt, results/classifier_metrics.json
make test                          # 38 teszt: 22 egység + 16 broker-alapú (integráció, OPC UA, műszerfal; ~2 perc)
python scripts/run_cell.py         # a cella: processor + edge + szalag (Ctrl-C leállít)
make dashboard                     # másik terminálban: http://localhost:8501
make opcua                         # opcionális, külön terminálban (vagy: run_cell.py --opcua): OPC UA információmodell,
                                   # opc.tcp://127.0.0.1:4840/industry4/cell1 (jelentés 7.10)
```

Az operátor a műszerfalon nyugtázhatja a minőségi leállítást; a „Hibainjektálás” panelen a szalagon lévő hibaarány és a megvilágítás-drift állítható — így a demó élőben mutatja: normál működés → DEGRADED → STOPPED (a szalag leáll) → nyugtázás → újraindulás. Peremcsomópont-kiesésnél (OFFLINE) a szalag szintén leáll (`state_machine.offline_stops_line`), és a kapcsolat helyreálltakor magától indul újra.

**Műszerfal (valódi futásból, `docs/figures/`):**

| Normál működés (RUNNING) | Minőségi leállítás (STOPPED, nyugtázásra vár) |
|---|---|
| ![dashboard_running](docs/figures/dashboard_running.png) | ![dashboard_stopped](docs/figures/dashboard_stopped.png) |

A műszerfalat automatikus teszt is fedi (`tests/test_dashboard.py`: Streamlit `AppTest` valódi brokeren; állapot megjelenítése, `ack_reset` publikálása).

## Verifikáció és mérések reprodukálása

```bash
python scripts/run_experiments.py all      # ~75 perc; egyenként: e1 e1b e2 e3 e4 e5 e6 e7 e8
python scripts/analyze_results.py          # -> docs/figures/*.png, results/summary.json
```

| Kísérlet | Mit mér |
|---|---|
| e1 | névleges (2 db/s) késleltetés-bontás, jitter, megmaradás |
| e1b | Nagle × késleltetett ACK A/B (`mqtt.tcp_nodelay`) |
| e2 | terhelés-sweep, telítődési pont, elavult-keret szabály túlterhelésnél |
| e3 | hibainjektálás: hibaarány-ugrás → DEGRADED → STOPPED → nyugtázás (8 ismétlés) vs. Monte-Carlo és analitikus várakozás |
| e4 | peremcsomópont-hiba: crash (SIGKILL) vs. lefagyás (SIGSTOP), újraindulás; szalagleállítás OFFLINE-ra be/ki; elavult-keret szabály be/ki (13 futás) |
| e5 | brokerkiesés: kontrollált és kemény leállás, naiv vs. fail-safe kezelés, veszteség-elszámolás (3 ismétlés / változat) |
| e6 | érzékelő-degradáció: megvilágítás-drift, FN/FP |
| e7 | téves riasztás alapállapotban (élő + Monte-Carlo) |
| e8 | Grad-CAM leválasztása a döntési útról: a ciklusban / külön szálban / külön folyamatban, könnyű (20 db/s) és nehéz (100 db/s, 50 % hiba) terhelésnél |

Minden kísérlet a tárolóban lévő modellel és a szintén a tárolóban lévő valós képekkel (`data/raw/casting_data/`) fut; a futások mellett CPU-frekvencia- és governor-napló készül (`results/<kísérlet>/cpufreq.csv`, `env.json`), mert az időzítési eredmények gépfüggők.

A nyers adatok (`results/<kísérlet>/rec.jsonl`, `cell_state.db`, komponens-naplók) a **`results/raw_results.tar.xz`** archívumban vannak verziókövetve, így a `summary.json` és az ábrák újrafuttatás nélkül is ellenőrizhetők:

```bash
make unpack-results                        # archívum -> results/<kísérlet>/
python scripts/analyze_results.py          # nyers adat -> results/summary.json + docs/figures/*.png
make pack-results                          # új futás után: results/<kísérlet>/ -> archívum
```

Az adatszivárgási vizsgálat (`make leakage`, ~20 s) a `results/dataset_leakage.json`-t állítja elő.

## Adathalmaz

A kamerajel forrása a [Casting product image data](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) (Kaggle, CC BY-NC-ND 4.0). A kód által használt `data/raw/casting_data/{train,test}/` (87 MB, változtatás nélküli másolat) a tárolóban van, így klónozás után nincs külön letöltés ([`data/README.md`](data/README.md): licenc, eredeti forrás). A szalag (`conveyor.source: auto`) és a tanítás (`python -m industry4.train`, `--data auto|real|synthetic`) automatikusan ezt használja; a **procedurális impeller-képgenerátor** (`synth.py`) csak akkor lép be, ha a mappa hiányzik.

A modell a hivatalos `train` felosztáson tanul (15 % validáció), és a hivatalos `test` felosztáson (715 kép) mért eredménye: **99,6 % pontosság, 3 mulasztás / 453 hibás darab (FN = 0,66 %, 95 % CI 0,2–1,9 %), 0 téves riasztás / 262 jó darab**. A felosztás azonos eloszlású (azonos kamera, megvilágítás, beállítás), ezért az érték optimista a más üzemre való átvitelre nézve. **Szivárgás-ellenőrzés** (`scripts/check_dataset_leakage.py`): a `test` 64 képe bájtra azonos egy tanítóképpel (mind jó darab), további 18 közel azonos; ezek nélkül a mulasztás 3/444 (0,68 %, 95 % CI 0,23–1,97 %), vagyis a mulasztási arányt a szivárgás nem torzítja. Az összes kísérlet (e1–e8) valós képekkel és a tárolóban lévő modellel futott, az e1–e7 egy kötegben, azonos energiaprofillal; az órajel ennek ellenére futásonként változik (1,4–3,8 GHz), ezért az abszolút időzítési számok gépállapot-függők.

## Könyvtárszerkezet

```
config/config.yaml   minden paraméter (kísérleti felülírás: CELL_CONFIG_OVERRIDE env, JSON)
src/industry4/       a komponensek     tests/   egység- és integrációs tesztek
scripts/             run_cell, run_experiments, analyze_results, check_dataset_leakage
models/              betanított ellenőrzőpont + eredete     results/  raw_results.tar.xz + summary.json + dataset_leakage.json
docs/                jelentés + ábrák (műszerfal-képernyőképek is)
mosquitto/           broker-konfiguráció   docker-compose.yml
```
