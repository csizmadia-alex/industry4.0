# Rendszertervezési jegyzetek (1. heti vázlat)

> **Elavult vázlat (1. heti állapot).** A végleges műszaki jelentés: [`jelentes.md`](jelentes.md). Ez a fájl csak a kezdeti tervet őrzi; a küszöbök (5 %/20 % → 10 %/25 %), a mérési eredmények és a feltételezések azóta változtak, az irányadó a jelentés.

## 1. Probléma megfogalmazása

Az öntödei CNC-megmunkálás előtt a nyers öntvények (szivattyú-impellerek) felületi hibáinak (légzárvány, tűszúrásnyi pórus, zsugorodási üreg) emberi szemrevételezéssel történő szűrése dokumentáltan 70–85%-os pontosságú (Drury-féle vizuális ellenőrzési kutatások). A hibás darabok, amik átjutnak, drága megmunkálási gépidőt és szerszámkopást okoznak, mielőtt a végellenőrzésen kiderülne a hiba. A cél egy automatizált, nyomon követhető minőségellenőrző cella, amely a hibaészlelést valós idejű adatárammá alakítja, és a cella állapotát (rendelkezésre állását) ebből az adatfolyamból vezeti le.

## 2. Rendszerhatár

**Bent van a rendszerhatáron:**
- szimulált szalag/alkatrész-adagolás (Kaggle képekből, ütemezve)
- edge-inferencia (képosztályozás + Grad-CAM)
- MQTT-alapú adatátvitel (broker, topic-séma)
- állapotértelmező logika (cellaállapot state machine)
- megjelenítés (Streamlit dashboard)
- naplózás/verifikáció

**Kívül esik a rendszerhatáron (explicit mérnöki feltételezésként kimondva):**
- valódi kamera/megvilágítás hardver
- valódi PLC/pneumatikus selejtező aktuátor (csak szimulált digitális kimenetként jelenik meg)
- elosztott (több gépes) telepítés óra-szinkronizációja — a teljes rendszer egyetlen fejlesztői gépen fut

## 3. CPS-komponens besorolás

| Komponens | Kategória | Indoklás |
|---|---|---|
| Szimulált szalag/alkatrész-adagoló (`conveyor_producer.py`) | Fizikai | A valós folyamatot (alkatrész megjelenése a kamera alatt) reprezentálja, ütemezett kibocsátással |
| Kamera-szimuláció + betanított CNN osztályozó (`edge_classifier.py`) | Jelátalakító | A nyers jelet (kép) diszkrét, értelmezhető állapotjelzővé (label, confidence) alakítja |
| MQTT broker (Mosquitto) | Logikai | Az adatút közvetítő eleme, nem alakít adatot, csak továbbít |
| Állapotértelmező (`state_processor.py`) | Logikai | Gördülő statisztikát számol, állapotgépet vezet, döntést hoz a cella állapotáról |
| Streamlit dashboard + operátor | Emberi | Az operátor itt látja az állapotot, itt hozhat felülbírálási döntést |

## 4. Mért jelek (folyamatosan bővül)

| Jel | Mértékegység | Mintavétel | Forrás | Bizonytalanság |
|---|---|---|---|---|
| `label` (OK/NOK) | kategorikus | eseményvezérelt (1 kép/alkatrész) | CNN kimenet | modell tévesztési ráta (FN/FP a teszthalmazon mérve) |
| `confidence` | [0,1] valószínűség | eseményvezérelt | softmax kimenet | kalibrálatlan lehet — kalibrációs görbével vizsgálandó |
| `inference_ms` | ezredmásodperc | eseményvezérelt | `time.perf_counter()` | mérési zaj (CPU-terhelés-függő) |
| `reject_rate_window` | arány [0,1] | gördülő ablak (N=50 db vagy 60 mp) | state_processor számítás | ablakméret-függő simítás |

## 5. Szempont-facet érvelés — IDŐZÍTÉS (vázlat, 7–8. héten mérési eredményekkel bővül)

- **Követelmény**: a végpontok közötti (kép-kibocsátástól dashboard-frissítésig) latencia maradjon a ciklusidő alatt (kiindulási cél: p95 < 200 ms egyetlen fejlesztői gépen, konfigurálható szalagsebesség mellett), és a rendszer broker-kiesés esetén se veszítsen adatot (QoS1).
- **Megvalósítás**: minden komponens monoton (`perf_counter`) és wall-clock időbélyeget ír a payloadba; QoS1 + persistent session a kritikus topicokon; Last Will and Testament (LWT) minden komponensre a hirtelen leállás észleléséhez.
- **Bizonyíték** *(7–8. héten töltendő ki)*: mért p50/p95/p99 latencia és jitter több terhelési szinten; hibainjektálási forgatókönyvek (broker-kiesés, subscriber-túlterhelés) előtte-utána összehasonlítása.

## 6. Mérnöki feltételezések (folyamatosan bővül)

1. Egyetlen fejlesztői gépen fut minden komponens — nincs elosztott óra-szinkronizációs probléma.
2. A kamera és a fizikai szalag szimulált; a Kaggle-képek helyettesítik a valós kamerajelet.
3. Az anonymous MQTT-hozzáférés elfogadható, mert a broker nincs kitéve külső hálózatnak (fejlesztői/demó környezet).
4. A Grad-CAM csak NOK vagy alacsony konfidenciájú OK esetén fut le (throughput vs. magyarázhatóság mérnöki döntés).
