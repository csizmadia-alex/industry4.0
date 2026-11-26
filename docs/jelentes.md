# Öntödei minőségellenőrző cella — műszaki jelentés

*Ipar 4.0 kurzus, önálló mérnöki feladat. Minden itt szereplő szám a `results/summary.json`-ból származik, amelyet `scripts/analyze_results.py` állít elő a nyers mérési naplókból (`results/<kísérlet>/`). A jelentés végén (10–11. fejezet) a korlátok és a követelmény-megfelelés.*

## 0. Összefoglaló

Egy szimulált öntödei minőségellenőrző cellát építettem MQTT-n: **szalag/kamera → publikáló → Mosquitto → peremcsomópont (CNN) → Mosquitto → állapotértelmező (állapotgép, döntés) → műszerfal / selejtező-parancs / szalag-interlock**, független megfigyelővel (recorder), hibainjektáló kísérleti keretrendszerrel és Petri-háló alapú megfelelőség-ellenőrzéssel.

| Állítás | Bizonyíték | Fejezet |
|---|---|---|
| Szalagtól döntésig **p95 = 13,8 ms, p99 = 15,0 ms** névleges terhelésnél valós képekkel (követelmény: p95 < 200 ms), veszteség és duplikátum nélkül (500/500); ugyanez a kísérlet más gépállapotokban p95 = 12,7–63 ms-ot adott (a 7. fejezet bevezetője) | e1 | 7.1 |
| A Nagle-algoritmus × késleltetett ACK **közel négyszeresére** növelte a késleltetést (átlag 12,0 → 45,5 ms; az eredmény-átvitel 0,9 → 33,1 ms); `TCP_NODELAY`-jel javítva | e1b (A/B) | 7.2 |
| Telítődés ≈ 230 db/s-nál (terhelt szolgáltatási idő ≈ 4,3 ms); felette a késleltetést a **sorhossz** korlátozza (p95 ≈ sorhossz × szolgáltatási idő): 300 db/s-nál 200 elemes sorral p95 = 789 ms, 15 elemessel 55 ms, az ár 24 % veszteség. A sort a legrosszabb szolgáltatási időből kell méretezni | e2, e2x, e2q | 7.3 |
| Hibaarány-ugrásnál a cella **~1,9 s alatt DEGRADED, ~3,8 s alatt STOPPED**, a szalag leáll, az operátor nyugtáz — az észlelési késleltetés a Monte-Carlo modellnél 1–2 σ-val (3,5–4,3 darab, ~0,4 s) hosszabb | e3 (8 ismétlés) | 7.4 |
| Peremcsomópont-kiesés: crash 0,024 s, lefagyás 3,58 s alatt észlelve (két külön mechanizmus); OFFLINE-ra a szalag leáll: a kiesés alatt kibocsátott nem ellenőrzött darabok száma 60 → 1–2 (crash), lefagyásnál 19 (az észlelési ablak) | e4 (13 futás) | 7.5 |
| Brokerkiesés: a link-tudatos fail-safe 0,03 s alatt jelez (a naiv kemény leállásnál 3,53 s), 12 futásban nulla elveszett üzenet | e5 (4 × 3 futás) | 7.6 |
| A megvilágítás-drift **csendes mulasztást** okoz, amit a selejtarány-alapú állapotgép nem lát: valós képeken már a névleges fény felénél 23 %, harmadánál 95 % a mulasztás; a bizonytalan konfidenciák aránya korai jelző | e6 (valós képek) | 7.7 |
| A küszöbök binomiális tervezése 73-szor kevesebb téves riasztást ad (0,043 vs 3,1 / 1000 db) | Monte-Carlo (10⁶ db) + e7 (3000 db, 0 téves) | 7.8 |
| A Grad-CAM-ot a döntési ciklusból kiemelve (külön szál vagy folyamat) 100 db/s, 50 % hiba mellett 0 eldobott keret és p95 12–13 ms; a ciklusban futtatva 21 % (1257/6000) elvész és p95 = 155 ms | e8 (2 terhelés × 3 változat × 3 ismétlés) | 7.11 |
| A teszt-felosztás 64 képe bájtra azonos egy tanítóképpel (mind jó darab); ezek nélkül a mulasztási arány 0,68 % (3/444), a leírt 0,66 % tehát nem szivárgásból ered | `check_dataset_leakage.py` | 10. |

**Az adatról, előre:** a kamerajel a Kaggle öntvény-adathalmaz valós képei (a hivatalos `test` felosztáson 99,6 % pontosság, 3 mulasztás / 453 hibás, 0 téves riasztás / 262 jó darab; FN = 0,66 %, 95 % CI 0,2–1,9 %). Ez azonos eloszlású felosztás (azonos kamera és megvilágítás), ezért más üzemre vonatkozóan optimista. **Minden kísérlet (e1–e8) valós képekkel és a tárolóban lévő, ellenőrzőösszeggel azonosított modellel futott** (`models/README.md`). Az időzítési számok gépállapot-függők (a futások közötti órajel 1,4–3,8 GHz), a relatív következtetések (A/B különbségek, mechanizmusok) nem — ld. a 7. fejezet bevezetőjét.

---

## 1. Probléma és rendszerhatár

**Probléma.** A nyers öntvények (szivattyú-impellerek) felületi hibáinak (légzárvány, pórus, zsugorodási repedés, sorja) szemrevételezése emberi ellenőrökkel megbízhatatlan, a továbbjutó hibás darab drága CNN-gépidőt és szerszámkopást okoz. Cél: automatizált, nyomon követhető ellenőrzés, amely a hibaészlelést valós idejű adatárammá alakítja, a cella állapotát (rendelkezésre állását) ebből vezeti le, és **dönt** (selejtezés, szalagleállítás), miközben az ember kézben tartja az újraindítást.

**Rendszerhatár.**

| Bent | Kint (kimondott feltételezés) |
|---|---|
| szimulált szalag + kamera, edge-inferencia, MQTT-útvonal (broker, topic-séma, QoS), állapotértelmezés, döntési logika, műszerfal, naplózás, verifikációs műszerezés | valódi kamera/megvilágítás, valódi PLC és pneumatikus selejtező (csak MQTT-parancsként létezik), több gépes óraszinkron, hálózati biztonság |

## 2. CPS-komponensek besorolása

| Komponens | Kategória | Indoklás |
|---|---|---|
| `conveyor_producer.py` (szalag + kamera) | **fizikai** | a valós folyamatot (alkatrész a kamera alatt, hibaarány) képviseli; állandó szalagsebesség, a szalag az interlockra leáll |
| `edge_classifier.py` (CNN) | **jelátalakító** | nyers jelet (kép) diszkrét, értelmezhető állapotjelzővé (címke, p_NOK) alakít; Grad-CAM = magyarázat |
| Mosquitto | **logikai** | nem alakít adatot, csak továbbít; a QoS-garanciák itt élnek |
| `state_processor.py`, `state_machine.py`, `petri.py` | **logikai** | gördülő statisztika, hiszterézises állapotgép, CUSUM, döntés (selejtező-parancs, interlock) |
| műszerfal + operátor | **emberi** | látja az állapotot (ha a legutóbbi állapot > 3 s-nál régebbi, a sáv szürke „ISMERETLEN”, nem a régi, zöld állapotot mutatja); **egyedül ő** oldhatja fel a minőségi leállítást (`ack_reset`) — ez a rendszer legfontosabb emberi döntési pontja |
| selejtező aktuátor | **fizikai** (szimulált) | csak `actuator/reject` MQTT-parancsként jelenik meg |
| `opcua_bridge.py` | **logikai** (protokoll-átjáró) | az értelmezett cellaállapotot típusos OPC UA objektumként teszi közzé; nem hoz saját döntést, az `AcknowledgeReset` metódus az operátori nyugtázást MQTT-re fordítja (7.10) |
| `recorder.py`, `harness.py` | *műszerezés* | nem része a gyártócellának; független megfigyelő |

## 3. Architektúra és adatút

```
szalag/kamera ──frame(QoS1)──▶ Mosquitto ──▶ edge: dekódolás → CNN → result ──(QoS1)──▶ Mosquitto ──▶ állapotértelmező
     ▲                                         └─ Grad-CAM (aszinkron, külön topic)                       │  ├─ actuator/reject (NOK, vagy fail-safe "uninspected")
     └──────────── cmd/line (retained; STOPPED ⇒ run=false) ◀────────────────────────────────────────────┘  ├─ state/cell (retained, 1 Hz + átmenetkor)
operátor ──admin/operator{"cmd":"ack_reset"}──▶                                                              └─ metrics/latency, SQLite napló
opcua_bridge: state/cell, health/edge ──▶ OPC UA „Cell1” (InspectionCellType); AcknowledgeReset() ──▶ admin/operator
recorder: factory/cell1/# teljes forgalma → JSONL (verifikáció)           sim/truth: SZIMULÁCIÓ-ONLY ground truth, a gyártó-komponensek nem iratkoznak fel rá
```

**Topic-séma** (`config/config.yaml`): `camera/frame`, `inspection/result`, `inspection/explanation`, `inspection/error`, `state/cell`★, `actuator/reject`, `cmd/line`★, `metrics/latency`, `health/<komponens>`★ (LWT), `admin/chaos`, `admin/operator` (★ = retained). Adat- és állapotüzenetek QoS1, a késleltetési metrika és a Grad-CAM QoS0 (veszteség-tűrő).

**Állapotgép** (`state_machine.py`): `INIT → RUNNING ⇄ DEGRADED → STOPPED`, `OFFLINE`. 50 darabos gördülő ablak; DEGRADED > 10 %, STOPPED > 25 % selejtarány; 3 egymást követő kiértékelés hiszterézis; min. 20 darab ablak a verdikthez. **STOPPED reteszelt**: csak az operátor nyugtázása oldja (és ekkor az ablak törlődik). OFFLINE: peremcsomópont-kiesés (heartbeat 4 s, LWT), brokerkapcsolat elvesztése, vagy az eredmények elmaradása (10 s). A watchdog az **INIT** állapotot is lefedi: ha 10 s-ig nincs sem heartbeat, sem eredmény, a cella OFFLINE-ra vált és a szalag leáll (az átvizsgálás előtt az INIT kimaradt a figyelésből — lásd 7.5). Edge nélkül a STOPPED feloldása (`ack_reset`) **elutasított**: a szalagot nem lehet ellenőrzés nélkül újraindítani. OFFLINE állapotban élő heartbeat mellett a processzor **próbaindítást** végez: 10 s-onként 5 s-ra felengedi a szalagot, hogy egyetlen eredmény visszaállíthassa a cellát; különben a leállított szalag soha nem adna eredményt, és a cella végleg OFFLINE-ban maradna.

## 4. Adat eredete — mit jelent a szám

| Jel | Mértékegység | Mintavétel | Forrás | Bizonytalanság |
|---|---|---|---|---|
| `t_emit_ns` | ns (monoton óra) | darabonként | publikáló, közvetlenül a `publish` előtt | egy hoszt monoton órája, így a komponensek közötti különbség értelmes (A1); felbontás ≪ 1 µs, a mérést a Python-ütemezés zavarja: a kibocsátási periódus szórása 0,09 ms (e1) |
| `label`, `p_nok` | kategorikus, [0,1] | darabonként | CNN softmax | kalibrálatlan; a Kaggle `test` felosztáson (n=715) 3 FN, 0 FP → azonos eloszláson belül érvényes, más kamerára/üzemre **nem általánosítható** (A2); a megvilágítás-driftre mért érzékenység a 7.7 fejezetben |
| `inference_ms` | ms | darabonként | `perf_counter` a modell körül | terhelés- és gépállapot-függő: az edge-idő (dekódolás + inferencia) e1-ben 8,1 ms átlag; e2-ben 8,1–8,2 ms ≤ 20 db/s, 4,1–4,4 ms ≥ 40 db/s mellett (7.3) |
| `e2e_obs_ms` | ms | darabonként | recorder: megfigyelő-oldali fogadás − `t_emit` | a megfigyelő saját callback-késése is benne van (~0,1–1 ms); a processzor saját mérése p95-nél 14,6 vs 13,8 ms, p99-nél 33,9 vs 15,0 ms (tartalmazza az állapotfrissítést és a parancs-publikálást) |
| `reject_rate` | arány [0,1] | gördülő ablak (N=50) | állapotgép | ablakméret-függő simítás: 1 darab = 2 százalékpont |
| `availability_*` | arány | folyamatos | állapotgép-átmenetek időintegrálja | az INIT idő nem rendelkezésre álló; `producing` = RUNNING+DEGRADED, `quality` = RUNNING |

## 5. Kimondott mérnöki feltételezések

| # | Feltételezés | Következmény, ha sérül |
|---|---|---|
| A1 | Minden komponens egy hoszton fut; a monoton óra közös | elosztott telepítésnél a késleltetés csak PTP/NTP-s óraszinkronnal mérhető |
| A2 | A kamerajel a Kaggle öntvény-adathalmaz képei (minden kísérlet valós képekkel fut; a `synth.py` képgenerátor csak tartalék, ha a képek nincsenek letöltve); a szalag a `test` felosztásból, 80–120 képes előrenderelt készletből mintavételez | a CNN-eredmények azonos eloszlású felosztásra érvényesek; más kamera/megvilágítás esetén újramérendő |
| A3 | A szalag előre renderelt képkészletből (120 kép/osztály) mintavételez | a renderelés költsége kikerül az időzített útvonalból; a képek ismétlődnek |
| A4 | Késleltetési követelmény: **p95 < 200 ms** (kamera→diverter 0,5 m, 0,5 m/s → ~1 s úthossz, a döntési keret a 20 %-a) | más szalagsebességnél a keret újraszámolandó |
| A5 | Anonymous, titkosítatlan MQTT és OPC UA (fejlesztői környezet; a `docker-compose.yml` a brókert csak a `127.0.0.1:1883` címre köti — korábban `0.0.0.0` volt, vagyis a helyi hálózaton bárki küldhetett `admin/chaos` vagy `ack_reset` üzenetet; nincs külső hálózat) | éles telepítésnél TLS + hitelesítés + ACL kötelező; az OPC UA `AcknowledgeReset` hitelesítés nélkül bárkinek elérhető lenne |
| A6 | A selejtező aktuátor szimulált (MQTT-parancs) | a valós aktuátor-visszajelzés (nyugtázás) nincs modellezve |
| A7 | A mérőgép: 12 mag, `intel_pstate`, governor `powersave`, EPP `balance_performance`, hálózati táp; az órajel futásonként 1,4–3,8 GHz (turbó, hőmérséklet) | az abszolút időzítési értékek (7.1, 7.3, 7.11) gépállapot-függők; minden futás mellé `env.json` + `cpufreq.csv` készül |

## 6. Szempont-facet érvelés

### 6.1 IDŐZÍTÉS — követelmény → megvalósítás → bizonyíték

* **Követelmény:** a szalagtól a döntésig p95 < 200 ms névleges terhelésnél (A4); túlterhelésnél a késleltetés korlátos és a veszteség *látható*; nincs elavult döntés.
* **Megvalósítás:** (i) a hálózati szál csak sorba tesz, az inferencia külön szálon fut, így a keep-alive nem éhezik; (ii) **korlátos bemeneti sor** (15 elem, a késleltetési keretből és a szolgáltatási időből méretezve, 7.3), túlcsordulásnál a legrégebbi keret eldobódik és hibaüzenet megy (a veszteség látható); (iii) **elavult-keret szabály**: 1,5 s-nál régebbi keretet az edge nem osztályoz; (iv) a Grad-CAM az eredmény *után*, külön topicon, **külön folyamatban** (saját modellpéldány, saját MQTT-kliens) fut, a beadás nem blokkol és telítődéskor a legújabb kérést dobja el — a döntést nem lassítja (7.11, e8; egy korábbi változatban a következtető ciklusban futott, ez volt a hiba); (v) `TCP_NODELAY` (7.2); (vi) minden üzenet monoton időbélyeget visz, a recorder független méréssel ellenőriz.
* **Bizonyíték:** 7.1–7.3, 7.11.

### 6.2 MEGBÍZHATÓSÁG / HIBATŰRÉS — követelmény → megvalósítás → bizonyíték

* **Követelmény:** minden kiesés (peremcsomópont, bróker, érzékelő-degradáció, folyamat-drift) észlelhető legyen; a cella **fail-safe** állapotba kerüljön (nem ellenőrzött darab nem mehet át „jóként"); minden darab pontosan egyszer kerüljön elszámolásra.
* **Megvalósítás:** LWT + heartbeat watchdog, brokerkapcsolat-vesztés = OFFLINE (okmegnevezéssel), az INIT-re is kiterjedő eredmény-/heartbeat-watchdog, próbaindításos visszatérés az OFFLINE-ból, a nyugtázás elutasítása edge nélkül, a műszerfal elavulás-jelzése (a legutóbbi állapot > 3 s: szürke „ISMERETLEN” sáv, nincs nyugtázó gomb), a szalag az interlockot a várakozás és a kibocsátás között is ellenőrzi és indulás előtt megvárja a retained `cmd/line` üzenetet, reteszelt minőségi leállítás operátori nyugtázással, `uninspected` karantén-parancs eldobott/elavult keretre, QoS1 + duplikátum-szűrés (`run_id, seq`), Petri-háló alapú napló-megfelelőség és megmaradás-ellenőrzés.
* **Bizonyíték:** 7.4–7.8.

---

## 7. Verifikáció és eredmények

**Módszer.** Egy független megfigyelő (`recorder.py`) naplózza a teljes forgalmat; a ground truth külön, szimulációs topicon megy, amelyre a gyártó-komponensek nem iratkoznak fel (tesztelt: `test_ground_truth_never_reaches_the_plant`). A kísérleteket `scripts/run_experiments.py` futtatja, a hibákat a `harness.py` injektálja (`SIGKILL`/`SIGSTOP`, `docker stop/kill`, MQTT-n küldött chaos-parancsok).

**Adat és gépállapot.** Minden kísérlet (e1–e8) valós (Kaggle) képekkel és a tárolóban lévő modellel futott. Az e1–e7 egyetlen, megszakítás nélküli kötegben, hálózati tápon, ugyanazzal az energiaprofillal (governor `powersave`, EPP `balance_performance`; ezt minden futás `env.json`-ja rögzíti). Az e8-at a terhelés újratervezése után (7.11) külön, ugyanebben a konfigurációban futtattam újra. **A gép tényleges órajele ettől még nem állandó:** a futásonkénti átlagos legnagyobb magfrekvencia 1,4–3,8 GHz között mozog (`cpufreq.csv`), ezért az abszolút időzítési értékek gépállapot-függők; az A/B különbségek és a mechanizmusok robusztusabbak. Korábban egy vegyes állapotú köteget is lefuttattam (részben akkumulátoron, részben `power-saver` profilban, ~1,2 GHz): ugyanaz az e1 ott p95 = 63 ms, az e8 pedig mindhárom változatnál túlterhelt volt. Mivel a futások nem voltak összehasonlíthatók, azt a köteget eldobtam és a teljeset megismételtem; a fejlesztés közbeni többi mérés (p95 12,7 és 25,9 ms) szintén más gépállapotban készült. Ezek nyers adata nincs archiválva, ezért csak tájékoztató jellegűek.

**Tesztek:** 38 automatikus teszt, mind zöld — 22 egység (állapotgép, hiszterézis, rendelkezésre állás, CUSUM, binomiális küszöb-ellenőrzés, Petri-hálók, képgenerátor/konfiguráció, az aszinkron explainer) és 16 brókerrel futó integrációs (megmaradás, sorrend, időzítés, ground-truth-szeparáció, interlock + nyugtázás, OFFLINE-ra szalagleállítás és az árva Grad-CAM-folyamat kezelése, INIT-ben elhalt edge → OFFLINE + szalagleállítás, nyugtázás elutasítása halott edge mellett, visszatérés eredmény-időtúllépés után, elavult állapot a műszerfalon, Grad-CAM-üzenetek, OPC UA híd, műszerfal).

### 7.1 Névleges működés (e1: 2 db/s, 500 darab, valós képek)

![e1](figures/e1_baseline.png)

| Szakasz | átlag | p95 | p99 |
|---|---|---|---|
| szalag → edge (frame) | 1,45 ms | 2,2 | 2,4 |
| edge-sor | 0,28 ms | 0,46 | 0,58 |
| dekódolás + inferencia | 8,1 ms | 11,5 | 12,3 |
| edge → megfigyelő (eredmény) | 0,65 ms | 0,78 | 0,82 |
| **végpontok közötti** | **10,5 ms** | **13,8** | **15,0** (max 17,1) |

* **Gépállapot-függés.** A p95 ugyanennek a kísérletnek a fejlesztés közbeni többi mérésében 12,7 / 25,9 / 63,2 ms volt (más energiaprofil és órajel; nyers adatuk nincs archiválva). A követelmény (200 ms) mindegyikben teljesült, de a névleges késleltetés gépállapottól függően ~5×-ösen ingadozik: a 13,8 ms **egy** gépállapot értéke, nem az architektúra állandója. Ennek a futásnak a CPU-adatai: governor `powersave`, EPP `balance_performance`, a legnagyobb mag átlagos frekvenciája 1437 MHz (396–4400 MHz), az összes magé 685 MHz — 2 db/s mellett a gép nagyrészt tétlen, a magok alacsony órajelről ébrednek.
* **Jitter:** az e2e szórása 1,5 ms; a kibocsátás periódusa 500,00 ± 0,09 ms — a forrás-jitter elhanyagolható, az ingadozás az inferenciából jön.
* **Követelmény: teljesül** ~14× tartalékkal (13,8 vs 200 ms), a legrosszabb látott gépállapotban is >3× tartalékkal (63 ms).
* **Megmaradás:** 500 kibocsátott = 500 feldolgozott, 0 duplikátum, 0 elveszett; a napló Petri-háló szerint megfelelő (0 szabálytalan átmenet); az osztályozó a ground truth-tal 100 %-ban egyezett (6 NOK darabra 6 selejtező-parancs, szalagtól a parancsig 11,2 ms átlag).

### 7.2 Nagle × késleltetett ACK (e1b: 10 db/s, 300 darab, A/B)

![e1b](figures/e1b_nagle.png)

**Észrevétel:** egy korábbi mérésnél az eredmény-átvitel („hop2") átlaga ~24 ms volt egy kis, helyi üzenetnél, miközben az e2e szórása csak ~1 ms és az `edge_ms`–`hop2_ms` korreláció −0,987 volt — vagyis az eredmény egy fix időpontban hagyta el a csomópontot (az a nyers adat már nincs meg). **Hipotézis:** az edge a keret PUBACK-ját azonnal kiküldi, a kis eredmény-PUBLISH-t ~15 ms-mal később írja a socketre; a Nagle-algoritmus visszatartja, amíg az előző csomagra ACK nem jön, a bróker kernelje pedig ~40 ms-ig késlelteti az ACK-et. (Egy izolált, egy-kliensű mérés *nem* mutatta ki — ott nincs előzetes kis csomag; a hatás csak az edge forgalmi mintázatában jelentkezik.) **Ellenőrzés:** `mqtt.tcp_nodelay` kapcsoló, A/B (a jelenlegi, archivált futásokból):

| | e2e átlag | p95 | hop2 átlag (p50) |
|---|---|---|---|
| `TCP_NODELAY` ki | 45,5 ms | 46,6 | 33,1 ms (33,4) |
| `TCP_NODELAY` be | 12,0 ms | 15,8 | 0,87 ms (0,7) |

A kapcsoló egyedül 33,5 ms-ot ad (az e2e átlaga ~3,8×-ére nő). A hipotézis a mérés alapján megerősítve, bár a kernel-szintű ACK-időzítést közvetlenül (pcap) nem néztem; az `edge_ms`–`hop2_ms` korreláció ebben a futásban −0,55 (az előző −0,987 más gépállapotban kapott érték). A beállítás alapértelmezett.

### 7.3 Terhelés-sweep és telítődés (e2, e2x, e2q)

![e2](figures/e2_load_sweep.png)

Sweep 200 elemes („gyakorlatilag végtelen") sorral, hogy a telítődés a sor korlátja nélkül látszódjon:

| Felkínált db/s | 5 | 10 | 20 | 40 | 60 | 80 | 100 | 120 | 150 | 200 | 300 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p50 [ms] | 10,9 | 11,2 | 10,1 | 5,8 | 5,8 | 5,6 | 5,4 | 5,4 | 5,5 | 5,3 | 669 |
| p95 [ms] | 15,8 | 15,8 | 12,8 | 6,8 | 7,0 | 7,2 | 8,1 | 8,9 | 8,8 | 11,6 | 789 |
| p99 [ms] | 49 | 18 | 14 | 26 | 10 | 13 | 11 | 11 | 11 | 18 | 838 |
| eldobott (túlcsordulás) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 158 |

* **Szolgáltatási idő terhelésfüggő, de nem az órajel miatt.** Az edge-idő p50-e 8,1–8,2 ms ≤ 20 db/s-nál és 4,1–4,4 ms ≥ 40 db/s-nál, ezért az e2e p50 *csökken* 11 → 5–6 ms-ra, ahogy a terhelés nő. Hipotézisem (a `powersave` governor alacsony terhelésnél lassú órajelen futtat) a frekvencia-naplóval **nem igazolódott**: 20 db/s-nál a legnagyobb mag átlagfrekvenciája 2776 MHz, 40 db/s-nál 2752 MHz — gyakorlatilag azonos, a szolgáltatási idő mégis kétszeres; a futásonkénti szolgáltatási idő és frekvencia korrelációja r = −0,46 (n = 11, gyenge). Marad a feltevés, hogy alacsony terhelésnél a magok inaktív állapotból ébrednek (C-state, szálkészlet-ébredés, hideg gyorsítótár) — ezt nem mértem, **nem bizonyított**; a 0,5 s-os frekvencia-mintavétel is durva.
* **Kapacitás:** a terhelt szolgáltatási időből (≈ 4,3 ms) 1/S ≈ 232 db/s; a mérés egyezik: 200 db/s-ig az átbocsátás a felkínált értéket követi (199,3), 300 db/s-nál ~210–230 db/s-on platózik. Az alacsony terhelés szolgáltatási idejéből számolt becslés (1/8,1 ms ≈ 123 db/s) alulbecsülne — a kapacitást a terhelt szolgáltatási időből kell számolni.
* **Túlterhelés (300 db/s) — a sorméret hatása (e2q):**

| Sorhossz | 10 | 15 | 20 | 200 |
|---|---|---|---|---|
| p95 [ms] | 38,9 | 55,2 | 74,1 | 788,8 |
| p99 [ms] | 42,6 | 58,7 | 81,9 | 837,9 |
| eldobott / 1500 | 383 (26 %) | 356 (24 %) | 439 (29 %) | 158 (11 %) |

  A késleltetést a sor hossza szabja meg: p95 ≈ sorhossz × 3,7–3,9 ms ≈ sorhossz × terhelt szolgáltatási idő, mind a négy mérésben. A 200 elemes sor a követelmény (200 ms) ~4-szerese, a 10–20 elemes sorok teljesítik. Az ár a veszteség: ≈ 24–29 % (a kapacitás feletti rész: 1 − 230/300 = 23 %); minden eldobott keret `inspection_error` → `uninspected` karantén-parancsot kap (fail-safe), tehát a veszteség látható, nem néma. A 200-as sorban a 5 s-os futás alatt a sor még csak töltődik, ezért a veszteség kisebb (11 %): ez véges futás hatása, a késleltetés rovására. 150 db/s-nál (a kapacitás alatt) a 10/15/20 elemes sor egyaránt 0 veszteséggel p95 = 7–9 ms.
* **Az elavult-keret szabály (1,5 s) a túlterhelésen nem segít:** a 200 elemes sorban a várakozás legfeljebb ~0,86 s, így a szabály nem is lép működésbe (`dropped_stale` = 0; p95 844 vs 789 ms). Szerepe a kiesés utáni torlódás kezelése (7.5), nem a tartós túlterhelés.
* **Sorméret-szabály:** `queue_max ≤ késleltetési keret / szolgáltatási idő`. A keret 0,2 s; ebben a mérésben (4,3 ms) ez 46 elem, a fejlesztés közben látott leglassabb gépállapotban (~13 ms) 15 elem. A 15-öt választottam (`config.yaml`), hogy a keret minden látott gépállapotban teljesüljön. Ebben a gyors állapotban ez konzervatív (p95 55 ms, a keret 28 %-a, felesleges veszteséggel); a lassú állapotban a 20 elemes sor 100 db/s-nál p95 = 233 ms-ot adott (ez a mérés nincs archiválva). A szabály a gépállapot-változást követve újraméretezendő, vagy a sor idő-alapú korlátozása (az elavult-szabály szigorítása) a robusztusabb megoldás.

### 7.4 Hibaarány-ugrás: DEGRADED → STOPPED → nyugtázás (e3: 10 db/s, 8 ismétlés)

![e3](figures/e3_step_fault.png)

A 2 % → 40 % hibaarány-ugrás a szalagon (folyamat-drift szimulációja); a darabokat az osztályozó a ground truth-tal egyezően címkézte (8/8 futásban 100 %, valós képeken), így az állapotgép viselkedése a bemenet ismert statisztikájához mérhető.

| Mutató (a hiba után) | Mért átlag ± szórás (n=8) | Monte-Carlo (n=2000) | Analitikus becslés |
|---|---|---|---|
| DEGRADED, darab | 18,5 ± 4,8 | 15,0 ± 5,2 | 14,5 |
| STOPPED, darab | 37,8 ± 8,4 | 33,5 ± 7,5 | 32 |
| CUSUM-riasztás, darab | 9,9 ± 4,5 | 8,3 ± 4,4 | – |
| DEGRADED, idő | 1,91 ± 0,47 s | | |
| STOPPED, idő | 3,83 ± 0,84 s | | |

* **Eltérés a modelltől:** a mért érték a Monte-Carlo-modelltől pozitív irányban tér el: +3,5 / +4,3 / +1,6 darab (DEGRADED / STOPPED / CUSUM), ami az átlag hibájához (szórás/√8) mérve 2,1σ / 1,4σ / 1,0σ. Egy kis (~0,3–0,4 s) rendszeres késés **lehetséges** (a modell nem tartalmazza a feldolgozási lánc alatt úton lévő darabokat), de n = 8-nál nem megállapított; az okot nem vizsgáltam. Az észlelési idő nagyságrendje és a modell alakja egyezik. (Korábban egy szintetikus képes, második nyolcas futással is összevontam; annak nyers adata már nincs meg, ezért csak a most archivált nyolc ismétlést állítom.)
* **Szalag-interlock:** a STOPPED-döntés után **pontosan 2 darab** (0,2 s) kerül még ki, 8/8 futásban; a szalag ezután leáll (3,06–3,17 s szünet a naplóban), az operátori nyugtázás után 2,25 s (7 futás), ill. 3,24 s (1 futás) múlva újra RUNNING (≈ 20 darab ablaktöltés + 3 kiértékelés).
* **A hibaészlelés ára:** a hiba kezdete és a szalag leállása között **13–15 valóban hibás darab** készül (átlag 14,1). A CUSUM ~4× gyorsabban jelez, mint az ablak-küszöb (9,9 vs 37,8 darab), 0 téves riasztás a hiba előtt (8/8). **Ez a CUSUM-riasztás nincs bekötve a vezérlésbe** — csak jelez. Ha egy előzetes „tartás" kiváltására használnánk, a becsült hibás darabszám ~0,40 × 10 ≈ 4 volna (számítás, **nem mért**).
* **Petri-hálós megfelelőség:** mind a 8 futás állapotátmenet-naplója 0 szabálytalan átmenettel illeszkedik a cellahálóra.

### 7.5 Peremcsomópont-kiesés (e4: 5 db/s; crash = SIGKILL, freeze = SIGSTOP)

![e4](figures/e4_edge_failure.png)

13 futás, négy változat: hibamód × „OFFLINE-ra leáll-e a szalag" (`state_machine.offline_stops_line`) × elavult-keret szabály (1,5 s) be/ki. A kiesés crash-nél ~15,5 s, lefagyásnál ~12 s tart.

| Hibamód | Szalag OFFLINE-ra | Elavult-szabály | n | OFFLINE-észlelés | Kiesés alatt kibocsátott (nem ellenőrzött) | >1,5 s késéssel feldolgozott | Legrégebbi feldolgozott döntés | Újraindítás → INIT → RUNNING |
|---|---|---|---|---|---|---|---|---|
| crash | leáll | be | 3 | 0,024 s | **1,3** (1–2) | 0 | 36 ms | 3,55 s → +4,46 s |
| crash | tovább megy | be | 3 | 0,024 s | 60 | 0 | 1,36 s | 3,55 s → +2,88 s |
| crash | tovább megy | ki | 3 | 0,023 s | 60 | **9** | **15,6 s** | 3,57 s → +1,08 s |
| freeze | leáll | be | 4 | **3,58 s** | 19 | 0 | 45 ms | 3,60 s → +4,45 s |

* **Két külön észlelési mechanizmus:** crash (SIGKILL) → a TCP lezárul → a bróker azonnal publikálja az LWT-t (0,024 s); freeze (SIGSTOP) → a socket nyitva marad, csak a heartbeat-watchdog jelez (4 s timeout, 1 s periódus → várt 3,0–4,25 s; mért 3,57–3,58 s). A lefagyás (és a néma hálózati megszakadás) a veszélyesebb, mert a bróker LWT-je is csak 1,5 × keepalive = 7,5 s-nál jönne (nem mért, a keepalive-ból számolt érték).
* **Szalagleállítás OFFLINE-ra (új, implementálva és mérve):** az OFFLINE átmenetre a processzor `cmd/line run=false`-t publikál, a szalag leáll, és a kapcsolat helyreálltakor (OFFLINE → INIT) magától indul újra. Crash-nél a kiesés alatt kibocsátott nem ellenőrzött darabok száma így 60 → 1–2 (a kiesés és az észlelés közti ~24 ms). Lefagyásnál az észlelési ablak (3,58 s ≈ 19 darab) a minimum: ennyi nem ellenőrzött darab mehet át, mielőtt a rendszer tud a kiesésről — ezt csak gyorsabb észlelés (rövidebb heartbeat-időtúllépés) csökkentené, a hamis OFFLINE kockázatának árán. Az ára a leállás: a RUNNING-ba visszatérés ~4,5 s (a 20 darabos ablak újratöltése 5 db/s-on), míg a szalag tovább menve ~2,9 s.
* **Utólagos átvizsgálás: három hézag, amelyet az e4-mérések nem láttak (javítva, tesztekkel).** Az e1–e8 archivált nyers adatai a javítások *előtti* kódból származnak; az alábbiak automatikus tesztekkel igazoltak, a kísérleteket nem futtattam újra.
  * **INIT kimaradt a watchdogból.** Élő méréssel: edge nélkül, 5 db/s szalaggal a cella 15 s-ig INIT-ben maradt — 75 keret ment ki, nem volt eredmény, hiba, OFFLINE vagy interlock. A C5 állítás tehát INIT-ben nem állt. Javítás: INIT-ben is OFFLINE, ha 10 s-ig nincs heartbeat/eredmény; a teszt: `test_edge_never_started_goes_offline_and_stops_belt`. Ugyanide tartozik, hogy STOPPED alatt kiesett edge mellett az operátori nyugtázás a szalagot ellenőrzés nélkül indította volna: most elutasítja a processzor (`test_operator_ack_is_refused_while_edge_is_dead`).
  * **A szalag egy darabot kiengedett minden leállításkor.** A futásjelzőt a várakozás *előtt* ellenőriztem, a kibocsátás utána történt, így az interlock beérkezése után még egy darab elindult; az újraindított szalag pedig a retained `cmd/line` megérkezése előtt is termelt. Az e4 „1–2 nem ellenőrzött darab” értékét ez részben magyarázhatja (5 db/s-on a ~24 ms-os crash-ablakba átlagosan ~0,1 darab esik, tehát a mért 1–2 nagyobb részét valószínűleg a szivárgás adja): a számot a javított kóddal nem mértem újra.
  * **Az OFFLINE-ból nem volt visszatérés, ha a szalag állt.** Az eredmény-időtúllépés (a szalag 10 s-nál tovább nem ad darabot, az edge él) OFFLINE-t és szalagleállítást okoz; a leállított szalag viszont nem ad eredményt, ami visszaállítaná a cellát. Ezt a korábbi szalag-szivárgás elfedte (a kiszivárgott keret véletlenül visszaállított). A szivárgás javítása után élő mérés: a szalag újraindítása után 35 s-mal is OFFLINE maradt. Javítás: próbaindítás (lásd 3. fejezet). **Ára:** élő heartbeat mellett elakadt edge-nél (a heartbeat külön szálon fut) 10 s-onként legfeljebb 5 s-nyi nem ellenőrzött darab mehet át; az alternatíva az örökös kizárás volt. Teszt: `test_belt_obeys_interlock_without_leaking_a_part_and_cell_recovers_from_result_timeout`.
* **Torlódás kezelése (elavult-keret szabály):** szabály nélkül az edge újraindulás után a felgyülemlett keretekből 9-et feldolgoz, akár 15,6 s késéssel (62 további keretet a 15 elemes sor eldob), és az **állapotgép régi darabok verdiktjéből** áll vissza RUNNING-ra 1,08 s alatt, miközben azok a darabok rég elhagyták a cellát. A szabály ezt kizárja (~71 keret eldobva elavultként vagy túlcsordulással, a legrégebbi feldolgozott döntés 1,36 s); az ára: a kiesés alatt kibocsátott ~60 darab nem ellenőrzött, ezek `uninspected` karantén-parancsot kapnak. A kis sor (15) önmagában is korlátozza a hátralékot, ezért a szabály nélküli eset is jobb, mint 200 elemes sorral lenne (itt nem mértem).
* **Megmaradás:** a 13 futásból 11-ben minden keret elszámolt (feldolgozott + elavult/eldobott); 2 futásban (crash_9, freeze_3) 1–1 keret nem: mindkettő a futás utolsó (legnagyobb `seq`) kerete, amely a leállításkor még úton volt — teardown-artefaktum, nem futás közbeni veszteség.

### 7.6 Brokerkiesés (e5: 10 db/s, 6,2 s bróker-leállás; n=3 változatonként)

![e5](figures/e5_broker_outage.png)

| Változat | OFFLINE ennyi idő után | Ok a naplóban | Feldolgozott / eldobott / elveszett (átlag, kibocsátott ≈ 335) | Legrégebbi feldolgozott döntés (3 futás) |
|---|---|---|---|---|
| kontrollált (`docker stop`), naiv | 0,027 s | *edge LWT* | 280 / 54 / **0** | 6,98 · 7,02 · 7,04 s |
| kontrollált, fail-safe + elavult-szabály | 0,027 s | *edge LWT* | 280 / 55 / **0** | 1,45 · 7,02 · 7,02 s |
| kemény (`docker kill`), **naiv** | **3,53 s** | heartbeat hiányzik | 281 / 54 / **0** | 7,02 · 7,02 · 7,04 s |
| kemény, **fail-safe** + elavult-szabály | **0,03 s** (0,02–0,04) | **broker link lost** | 280 / 55 / **0** | 1,42 · 1,43 · 7,03 s |

* A **kemény** leállásnál a naiv kezelés 3,5 s-ig „RUNNING"-nak hiszi a cellát, miközben nem lát semmit; a fail-safe (a brokerkapcsolat elvesztése = az ellenőrző útvonal nem áll rendelkezésre) 0,03 s alatt jelez, és **megnevezi az okot**. Ez a két változat egyetlen valódi különbsége: az észlelési idő.
* **Cáfolt feltevésem:** először a watchdogot gondoltam a hibának (téves OFFLINE-t jelez, amikor az edge él). A mérés mást mutatott: a **kontrollált** leállásnál a Mosquitto maga publikálja a kliensek LWT-jét (+0,03 s), ez még a kapcsolat megszakadása *előtt* eléri a processzort. Az OFFLINE állapot így is **helyes** (a cella tényleg nem tud ellenőrizni), csak az *ok* hamis („edge LWT" a „bróker leállt" helyett). A „link-tudatos" elnyomást ezért elvetettem.
* **Elveszett üzenet: 0 mind a 12 futásban**, a kemény kilövésnél is. Ez azonos terhelésű (10 db/s) futások eredménye; nem állítom, hogy a QoS1 + perzisztens session kemény leállásnál általában veszteségmentes (a bróker memóriájában a kilövés pillanatában útban lévő üzenetek elveszhetnek; a publikálók a kiesés alatt kliens-oldalon sorba tesznek, ezért itt nem volt mi elvesszen).
* **Korrekció egy korábbi állításomhoz.** Egyetlen futás alapján azt írtam, hogy az elavult-szabály a legrégebbi döntést 7 s-ról 1,5 s-ra vágja. Három ismétléssel ez nem áll: a szabályos 6 futásból 3-ban (és mind a 6 naivban) 7,0 s a legrégebbi döntés. A részletes bontás (seq 131: edge-idő 8 ms, de az eredmény-átvitel, „hop2" 7001 ms) mutatja az okot: a leállás pillanatában éppen osztályozott keret **már kész eredménye** az edge kliensoldali sorában vár, amíg a bróker vissza nem tér. Az elavult-szabály az edge *bemenetét* szűri, ezt nem érinti; hogy a 7 s-os eredmény megjelenik-e, attól függ, volt-e keret a feldolgozásban a leállás pillanatában. Valódi védelem a döntés korának ellenőrzése a processzoron lenne — ez **nincs implementálva**. A késve (>1 s) érkező döntések száma 5–6 (szabállyal) vs 6–7 (naiv): a 15 elemes sor a hátralékot a szabály nélkül is korlátozza.

### 7.7 Érzékelő-degradáció: megvilágítás-drift (e6: 10 db/s, 50 % hibaarány, 91–110 NOK + 90–107 OK / szint, valós képek)

![e6](figures/e6_illumination.png)

| Megvilágítás (gain) | 1,0 | 0,5 | 0,3 | 0,2 | 0,15 | 0,1 | 0,07 | 0,05 |
|---|---|---|---|---|---|---|---|---|
| mulasztás FN [%] | 1 | 22,9 | 95,2 | 100 | 100 | 100 | 100 | 100 |
| téves riasztás FP [%] | 0 | 2,1 | 0 | 0 | 0 | 0 | 0 | 0 |
| bizonytalan darabok (0,02 < p_NOK < 0,98) [%] | 7 | 63,5 | 99,5 | 100 | 84 | 14 | 10 | 19 |

* **Csendes hiba:** a drift **mulasztást** okoz, nem hamis riasztást. Mivel az állapotgép a *selejtarányt* figyeli, a degradáció alatt az **csökken**: 2 % hibaaránynál gain 0,5-nél a megfigyelt selejtarány ≈ 0,02 × (1 − 0,229) ≈ 1,5 %, gain 0,3-nál ≈ 0,1 % — a cella RUNNING marad, miközben a hibák 23 %, ill. 95 %-a átmegy. **Az állapotgép önmagában nem képes észlelni az érzékelő romlását** (ez nem hiba az állapotgépben, hanem a megfigyelhetőség korlátja).
* **A valós képeken a modell sokkal érzékenyebb a megvilágításra, mint a szintetikuson:** a korábbi szintetikus e6-ban (nyers adata nincs archiválva) gain 0,5-nél 0 %, 0,3-nál 5,8 %, 0,1-nél 72,5 % volt a mulasztás; a valós képeken ezek 22,9 %, 95,2 % és 100 %. A szintetikus eredmény tehát a valós kamerára **nem** vihető át (A2) — a mechanizmus (csendes FN) igen, a küszöbök nem. A mért FN nominális fénynél (1 %, 1/100) egyezik a `test` felosztáson mért 0,66 %-kal.
* **Korai jelző:** a bizonytalan (nem szélsőséges p_NOK) darabok aránya a truth ismerete nélkül mérhető, és a valós képeken már gain 0,5-nél 63,5 %-ra ugrik (nominális 7 % mellett), miközben a mulasztás még „csak" 23 %. **Korlát:** nem monoton — gain ≤ 0,1-nél a modell magabiztosan „OK"-ra telít (átlag p_NOK ≈ 0,02, a sáv alatt), és az arány 10–19 %-ra esik vissza, vagyis a legsúlyosabb degradáció a jelzőn *kevésbé* látszik; csak a korai szakaszra használható, a küszöb nincs kalibrálva, és nincs bekötve a rendszerbe. A nominális alapszint 7 % (valós képeken), ezt a küszöb kalibrálásakor figyelembe kell venni.
* **Mintaszám:** ~100 NOK / szint, így az FN-becslés legrosszabb esetben (50 % körül) ±10 százalékpont (95 % CI). Egyetlen futás, egyetlen megvilágítás-modell (szorzó); a valós drift (pl. egyenlőtlen árnyékolás, lámpa-öregedés) nem ezt a modellt követi.

### 7.8 Téves riasztás alapállapotban (küszöbtervezés + e7)

Az eredeti vázlat 5 % / 20 % küszöbe 50 darabos ablaknál 2 % alap-selejt mellett **P(≥3 NOK / 50) ≈ 7,8 %**-ot ad kiértékelésenként — flapping. A küszöböket binomiális számítással 10 % / 25 %-ra emeltem (P(≥6 / 50) ≈ 4,8·10⁻⁴; ez egységtesztben rögzített: `test_false_alarm_probability_matches_binomial`).

| | DEGRADED-átmenet / 1000 darab | STOPPED | műszakonként (4000 db) |
|---|---|---|---|
| régi 5 % / 20 % (Monte-Carlo, 10⁶ db) | 3,135 | 0 | ~12,5 |
| **új 10 % / 25 %** (Monte-Carlo, 10⁶ db) | **0,043** | 0 | ~0,17 |
| **új, élő futás (e7: 3000 db, 30 db/s)** | **0** (várt: 0,13) | 0 | – |

Az élő futás 0 téves átmenetet és 0 CUSUM-riasztást adott (megfigyelt selejtarány 1,93 % = a truth 1,93 %). A régi küszöbökkel a várt ~9 téves átmenet lett volna; az élő futás a tervezési döntést támogatja, de önmagában (várt 0,13 az újnál) az új küszöbök pontos rátáját nem méri — azt a Monte-Carlo adja.

### 7.9 Petri-hálós modellezés

* **Cellahálo** (`petri.cell_net`): 5 hely, 12 átmenet, 1-biztonságos, a elérhetőségi gráf 5 jelölés, **nincs holtpont**; a STOPPED helyből egyetlen átmenet vezet ki (`STOPPED→INIT`, operátori nyugtázás). Az összes rögzített átmenetnapló (e1, e3 ×8, e5 ×12) **0 szabálytalanságot** adott a hálóra visszajátszva.
* **Adatáram-háló** (`petri.flow_net`): a keretek megmaradása P-invariáns (`kibocsátott = feldolgozott + eldobott + úton`); ezt az integrációs teszt és az `analysis.conservation` ellenőrzi.

### 7.10 OPC UA szemantikus eszközmodell (`opcua_bridge.py`)

Az MQTT-topicok és JSON-payloadok csak a cella belső szerződései; egy SCADA/MES kliensnek típusos, böngészhető modell kell. A híd a `state/cell` (retained) és a `health/edge` üzeneteit egy `InspectionCellType` típusú OPC UA objektumra (`Cell1`) képezi le (namespace `urn:industry4:casting-inspection-cell`):

| Változó | Típus | Jelentés / egység |
|---|---|---|
| `State` | String | INIT · RUNNING · DEGRADED · STOPPED · OFFLINE |
| `RejectRate` | Double | arány [0,1], gördülő ablak (N=50) |
| `AvailabilityProducing`, `AvailabilityQuality` | Double | arány [0,1] (4. fejezet definíciói) |
| `LineRun` | Boolean | szalag-interlock (false = az állapotgép leállította) |
| `EdgeOnline` | Boolean | peremcsomópont-heartbeat |
| `LatencyP95Ms` | Double | ms, szalag → döntés, utolsó 500 darab |
| `CusumScore` | Double | CUSUM-statisztika (dimenziótlan) |
| `PartsInspected`, `PartsRejected` | UInt32 | darabszám a processzor indulása óta |
| `AcknowledgeReset()` | metódus | operátori nyugtázás → MQTT `admin/operator` `{"cmd":"ack_reset","via":"opcua"}` |

A változók a típuson *kötelező* (modellezési szabály) elemek, a mértékegység a `Description` attribútumban szerepel. A híd csak a processzor már meghozott döntését tükrözi; saját döntést nem hoz, és a szalag vezérlését nem érinti — a nyugtázás is a processzor állapotgépén megy keresztül, így a STOPPED reteszelése (C6) ugyanúgy érvényes.

**Bizonyíték:** integrációs teszt (`tests/test_opcua_bridge.py`): valódi brokeren közzétett állapotüzenet → az OPC UA kliens a típusos értékeket olvassa (STOPPED, 0,31, LineRun=false, p95 = 12,5 ms, 60/15 darab, EdgeOnline), a metódushívás pedig megjelenik az MQTT-n `ack_reset` üzenetként. Élő cellával (szalag + edge + processzor, 5 db/s) egyszeri kézi próba: RUNNING, p95 = 15,8 ms, 37 feldolgozott darab került át az OPC UA csomópontokra.

**Hatókör és hézag:** a híd egyirányú leképezés + egy metódus, **nem** OPC UA PubSub, és nem szabványos companion specification (nincs NodeSet2 XML export); a MQTT → OPC UA terjedési késleltetést **nem mértem**; a végpont névtelen és titkosítatlan (A5, csak loopbackre köt) — a metódus éles környezetben hitelesítést és jogosultság-ellenőrzést igényelne.

### 7.11 A Grad-CAM leválasztása a döntési útról (e8)

![e8](figures/e8_explain_decoupling.png)

**Hiba, amit az átvilágítás talált:** a jelentés korábban „aszinkron" Grad-CAM-ot állított, de a kód a következtető ciklusban számolta (head-of-line blocking: minden magyarázott darab késleltette a következő kereteket). Javítás: `explainer.py` — a beadás nem blokkol, korlátos sor, telítődéskor a legújabb kérést dobja el, a számlálók (`explain_submitted/dropped/done/failed`) a heartbeatben látszanak. Három változat (`model.explain_mode`): **inline** (a ciklusban, a régi viselkedés), **thread** (külön szál), **process** (külön folyamat, saját modellpéldány és MQTT-kliens; az edge SIGKILL-je esetén a gyerekfolyamat magától kilép, tesztelt).

**Mérés:** két terhelés × három változat × 3 ismétlés (18 futás), a szalag-interlock kikapcsolva (az edge-csomópontot jellemzi): `l20` = 20 db/s, 20 % hibás (600 darab); `l100` = 100 db/s, 50 % hibás (2000 darab). Az első tervezésű e8 (csak 20 db/s) ezen a gépen nem különböztette meg a változatokat, mert a terhelés túl kicsi volt; a `l100` az inline szolgáltatási időt (inferencia + 0,5 × Grad-CAM) a 10 ms-os érkezési periódus fölé viszi.

| Terhelés | Változat | e2e p50 / p95 / p99 [ms] | Eldobott keret |
|---|---|---|---|
| 20 db/s, 20 % | inline | 10 / 12 / 17 | 0 / 1800 |
| | thread | 10 / 13 / 16 | 0 / 1800 |
| | process | 10 / 13 / 15 | 0 / 1800 |
| 100 db/s, 50 % | **inline** | **146 / 155 / 161** | **1257 / 6000 (21 %)** |
| | thread | 9 / 13 / 21 | 0 / 6000 |
| | process | 8 / 12 / 15 | 0 / 6000 |

* **Könnyű terhelésnél nincs különbség** (a Grad-CAM átlag 16 ms × 20 % × 20/s ≈ 6 % kihasználtság).
* **Nehéz terhelésnél az inline változat telítődik:** a kihasználtság ρ ≈ 100/s × (4,3 + 0,5 × 16) ms ≈ 1,2, a várt veszteség 1 − 1/1,2 ≈ 19 %; mért: 21 % (415 / 415 / 427 elvesztett keret a három ismétlésben), p95 = 155 ms ≈ 15 elemes sor × ~10 ms. A leválasztott változatok ρ ≈ 0,43–0,5 mellett nem veszítenek.
* **Szál vs folyamat: ebben a gépállapotban nincs mérhető különbség** (p95 13 vs 12 ms, p99 21 vs 15 ms). A feltevésem, hogy a GIL miatt a szál rosszabb lesz, **nem igazolódott** (a PyTorch a nehéz műveletek alatt elengedi a GIL-t). A `process` marad az alapértelmezés az elszigeteltség miatt (a magyarázat összeomlása vagy lefagyása nem érinti a következtető interpretert), az ára a második modellpéldány memóriája és az indítási idő.
* **Best-effort:** a magyarázat a NOK és bizonytalan darabok ~98–99 %-ához elkészült (thread 918/934, process 925/934 az egyik ismétlésben), a veszteség a számlálókban látszik és a döntést nem érinti. Az inline változat minden magyarázatot elkészít — a keretek 21 %-ának elvesztése árán.
* **Hatókör:** a leválasztás nem teremt kapacitást, csak megakadályozza, hogy a magyarázat elvegye a döntési út kapacitását. A korábbi, eldobott vegyes kötegben (`power-saver`, ~1,2 GHz, kapacitás ≈ 62 db/s) mindhárom változat túlterhelt volt már 20 db/s-nál is (p95 ≈ 730–780 ms; nem archivált).

---

## 8. Mérnöki / gazdasági érték

* **Állásidő és minőség:** a hibás darabok észlelése 1,9–3,8 s alatt, szalag-leállítással; 13–15 hibás darab készül a drift kezdete és a leállás között (mért); a minőségi leállítás csak operátori nyugtázással szűnik meg (nincs csendes újraindulás).
* **Nyomonkövethetőség:** minden darab teljes útvonala (kibocsátás, verdikt, Grad-CAM, parancs, SQLite napló) azonosítóval rekonstruálható; a Grad-CAM a NOK és a bizonytalan darabokra indokolja a döntést.
* **Rendelkezésre állás:** a téves leállások és riasztások a küszöbtervezéssel ~73-ad részre csökkentek (7.8).
* **Költség (becslés, a paraméterek *feltételezések*, `config.economics`):** 4000 db/műszak × 2 % hiba = 80 hibás; emberi mulasztás 15 % → 12 átjut; az AI mulasztása **0,66 % (mért: 3/453 a Kaggle `test` felosztáson, 95 % CI 0,2–1,9 %)** → 0,5; megmentett CNC-költség = 80 × (0,15 − 0,0066) × 38 € ≈ **436 € / műszak** (a CI felső végével, 1,9 %-kal: ≈ 397 €). **Két fenntartás:** (i) a 15 %-os emberi mulasztás irodalmi feltételezés, nem mérés; (ii) a mért 0,66 % csak névleges megvilágításra érvényes — a 7.7 szerint gain 0,5-nél az AI mulasztása 22,9 % lenne, ami a 15 %-os emberi értéknél *rosszabb* (80 × (0,15 − 0,229) × 38 € ≈ **−240 € / műszak**). A gazdasági érték tehát a megvilágítás stabilitásának és a 7.7-beli korai jelzőnek a bekötésén múlik. Üzleti terv nem része a munkának.

## 9. Igazolási érvelés (kivonat: állítás → bizonyíték → hatókör)

| # | Állítás | Bizonyíték | Hatókör / hézag |
|---|---|---|---|
| C1 | Névleges terhelésnél p95 < 200 ms | e1 (p95 13,8 ms, n=500); más gépállapotokban 12,7–63 ms (nem archivált) | egy hoszt; a névleges érték gépállapottól függően ~5×-ösen ingadozik |
| C2 | Túlterhelésnél a késleltetés korlátos és a veszteség látható | e2/e2x/e2q (p95 ≈ sorhossz × szolgáltatási idő), e8 | a sorméret a legrosszabb szolgáltatási időhöz hangolt; gyors gépen konzervatív |
| C3 | Hibaarány-eltolódást 1,9/3,8 s alatt észlel és leállít | e3 (8 ismétlés) + Monte-Carlo + analitikus (a modellnél +3,5–4,3 darab, 1–2σ) | csak 2 %→40 % lépcső; lassú drift nincs mérve |
| C4 | Minden darab elszámolt | e1–e8 (megmaradás, Petri-invariáns) | 2 futásban az utolsó, úton lévő keret nem szerepel (teardown) |
| C5 | Kiesés után fail-safe állapot, nem ellenőrzött darab nem megy át „jóként"; edge-kiesésre a szalag leáll (INIT-ben is, és a nyugtázás edge nélkül elutasított) | e4 (60 → 1–2 nem ellenőrzött darab; a szalag-szivárgás javítása előtti kód), e5, integrációs tesztek (INIT, nyugtázás-elutasítás, visszatérés) | lefagyásnál az észlelési ablak (19 darab) marad; brokerkiesésnél a leállító parancs nem juthat el a szalaghoz (10. fejezet) |
| C6 | Operátori nyugtázás nélkül nincs újraindulás | tesztek + Petri-háló + e3 | – |
| C7 | A selejtarány-alapú monitor érzékelő-degradációt nem lát | e6 (valós képek; gain 0,5-nél 23 %, 0,3-nál 95 % mulasztás) | egy megvilágítás-modell, ~100 minta/szint |
| C8 | A Grad-CAM nem lassítja a döntést | e8 (100 db/s, 50 % hiba: 0 vs 21 % veszteség, p95 12–13 vs 155 ms) | szál ≈ folyamat ebben a gépállapotban; a magyarázat best-effort |
| C9 | A mulasztási arányt a teszt/tanító átfedés nem torzítja | `check_dataset_leakage.py`: 64 bájtazonos kép (mind jó), kizárásukkal 3/444 | a közel-duplikátum-küszöb közelítés (korreláció ≥ 0,999) |

## 10. Korlátok és nyitott kérdések

1. **Adat (A2).** A CNN a Kaggle-halmaz hivatalos felosztásán 99,6 %-os (3 FN / 453, 0 FP / 262), de ez azonos eloszlású felosztás: ugyanaz a kamera és megvilágítás, ezért más üzemre optimista. **Szivárgás-ellenőrzés** (`scripts/check_dataset_leakage.py`, `results/dataset_leakage.json`): a `test` 64 képe bájtra azonos egy tanítóképpel (mind jó darab), további 18 közel azonos (32×32-es bélyegkép korreláció ≥ 0,999; a küszöböt a tanító→tanító alapszinthez kalibráltam); ezek nélkül a mulasztás 3/444 (0,68 %, 95 % CI 0,23–1,97 %), vagyis a mulasztási arányt a szivárgás nem torzítja, a jó-osztályú pontosságot kissé szépíti. A modellt egyszer tanítottam (egy mag, CPU, a súlyok bitre nem reprodukálhatók — ezért van az ellenőrzőösszeggel azonosított ellenőrzőpont a tárolóban), konfidencia-intervallum nincs a tanítás szórására. A kamera-előfeldolgozás (szürkeárnyalat, JPEG q85) a valós szalagon más lenne.
2. **Szalag-fail-safe hézagok.** Az OFFLINE-ra a szalag leáll (7.5), de (a) edge-lefagyásnál az észlelési ablak alatt (3,6 s, ~19 darab) a darabok nem ellenőrzöttek; (b) **brokerkiesésnél a leállító parancs maga is a brókeren menne**, így nem jut el a szalaghoz — a szalag oldali fail-safe (a `cmd/line` retained üzenet vagy a heartbeat elmaradásán alapuló önálló leállás) nincs implementálva; e5-ben a kiesés alatt kibocsátott ~55 keret `error`-ral zárult; (c) a processzor nem ellenőrzi a beérkező döntés korát (7.6, 7 s-os késői eredmény); (d) a próbaindítás (3. fejezet) miatt élő heartbeat mellett elakadt edge-nél 10 s-onként legfeljebb 5 s-nyi nem ellenőrzött darab mehet át; (e) az INIT-watchdog az élő heartbeatű, de eredményt nem adó edge-et INIT-ben nem észleli (egy álló szalagtól nem különböztethető meg) — RUNNING/DEGRADED állapotban a 10 s-os eredmény-időtúllépés ezt fedi.
3. **A CUSUM csak jelez**, nincs a vezérlésbe kötve; a 7.4-beli hibás-darab-csökkenés számítás, nem mérés.
4. **Mintaszámok.** e3: 8; e4: 3 + 3 + 3 + 4; e5: 3/változat; e6: ~100/szint; e8: 3/cella. Ezek a mechanizmusokat igazolják, nem szoros konfidencia-intervallumokat adnak. A brokerkiesés veszteségmentessége 12 azonos terhelésű futásból nem általánosítható.
5. **Időmérés.** Egy hoszt, közös monoton óra (A1); a megfigyelő callback-késése benne van. Az időzítési értékek gépállapot-függők (A7): a névleges p95 a látott gépállapotokban 12,7–63 ms. A frekvencia-napló a szolgáltatási idő terhelésfüggését **nem** magyarázza (7.3), az ok nem bizonyított; a Nagle-hatást sem igazoltam pcap-pel.
6. **Biztonság.** Anonymous, titkosítatlan MQTT (A5); a `admin/chaos` és `admin/operator` topicra bárki írhat — éles környezetben ez elfogadhatatlan (TLS, ACL, operátori hitelesítés). A bróker portja mostantól csak a loopbackre van kötve (a LAN-ról nem érhető el), de ez nem hitelesítés: egy helyi folyamat továbbra is küldhet bármit. TLS/ACL/operátori hitelesítést **nem implementáltam**, csak dokumentáltam.
7. **Nem implementált, ajánlott folytatás:** OPC UA PubSub és NodeSet-alapú companion specification (az egyszerű információmodell megvan: 7.10), PLC-integráció, digitális iker (a szimulált folyamat nem iker), a döntés korának ellenőrzése a processzoron, szalag-oldali fail-safe, a drift-jelző kalibrálása, a sorméret automatikus méretezése a mért szolgáltatási időből.

## 11. Reprodukálhatóság és követelmény-megfelelés

**Reprodukálás:** lásd a [`README.md`](../README.md) — `docker compose up -d`, `pip install -e ".[dev]"` (pontos verziók: `requirements.lock`), `python -m industry4.train`, `make test`, `python scripts/run_experiments.py all`, `python scripts/analyze_results.py`. A modell tanítása magozott, de CPU-n többszálúan az egyes súlyok bitre pontosan nem garantáltak; ezért a betanított ellenőrzőpont verziókövetett (`models/`, SHA-256 a `models/README.md`-ben). **Nyers adat:** a `results/raw_results.tar.xz` (9,6 MB, 81 futás: `rec.jsonl`, `cell_state.db`, komponens-naplók, `meta.json`, `env.json`, `cpufreq.csv`) verziókövetett; `make unpack-results && make analyze` újrafuttatás nélkül előállítja a `results/summary.json`-t és az ábrákat. A kísérletek újrafuttatása (`make experiments`) ~75 perc, és a gép állapotától függően más abszolút időzítést ad (A7).

| Követelmény | Teljesítés |
|---|---|
| A. probléma, rendszerhatár | 1. fejezet |
| A. CPS-besorolás (logikai/fizikai/jelátalakító/emberi) | 2. fejezet |
| A. szempont-facet (követelmény → megvalósítás → bizonyíték) | 6. fejezet: időzítés és megbízhatóság |
| A. mért jelek, architektúra, feltételezések | 3., 4., 5. fejezet |
| A. megvalósítás, verifikáció, értelmezés | 7. fejezet, 38 teszt, 9 kísérlet (e1, e1b, e2–e8) |
| B. publish/subscribe adatút valódi adatárammal | MQTT (Mosquitto), szalag → publikáló → bróker → feliratkozó (edge, processzor) → állapotértelmezés → műszerfal + vezérlési döntés |
| 1. Adat eredete | 4. fejezet |
| 2. Verifikáció (teszt, napló, időzítésmérés, hibainjektálás) | 7. fejezet |
| 3. Rendszertervezési érvelés | 6. fejezet |
| 4. Mérnöki érték | 8. fejezet |
| 5. Reprodukálhatóság | 11. fejezet, `README.md`, `Makefile`, `requirements.lock`, `config/` |
| 6. Jelentés / demó | ez a jelentés + élő műszerfal (`make dashboard`) |
| Külön elismerés | OPC UA információmodell (7.10), Petri-háló (7.9), anomáliadetektálás (CUSUM, 7.4), késleltetés- és ingadozásvizsgálat (7.1–7.3), igazolási érvelés (9.), hibainjektálás (7.4–7.7), adatszivárgás-vizsgálat (10.), a Grad-CAM leválasztásának A/B/C mérése (7.11) |
