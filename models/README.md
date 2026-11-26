# Betanított modell

| | |
|---|---|
| Fájl | `mobilenet_v3_small_casting_v1.pt` (6,2 MB, verziókövetett — a tároló tanítás nélkül is futtatható) |
| SHA-256 | `6b4706a3448bc0b7e76e2ecbfb361e953f417f4df2794892ef311bb401334bba` |
| Architektúra | MobileNetV3-small, 1 csatornás (szürkeárnyalatos) bemenet 224×224, 2 osztály |
| Adat | **valós** Kaggle öntvény-képek (`data/README.md`), hivatalos `train` felosztás, 15 % validáció |
| Tanítás | `python -m industry4.train`, 6 epoch, mag = 7, CPU |
| Eredmény (`test`, n = 715) | 450 TP / 3 FN / 0 FP / 262 TN — pontosság 99,6 %, mulasztás 0,66 % |

**Elnevezés.** A fájl korábban `mobilenet_v3_small_synth_v1.pt` néven szerepelt (a szintetikus képgenerátorral készült első változat neve), pedig a súlyok már a valós képeken tanultak. A félrevezető név miatt átneveztem, és a fájlba írt `version` mezőt is javítottam (a súlyok változatlanok).

**Reprodukálhatóság.** A tanítás magozott, de CPU-n, többszálúan a súlyok bitre pontosan nem reprodukálhatók; ezért van az ellenőrzőösszeggel azonosított ellenőrzőpont a tárolóban. Újratanítás után a `results/classifier_metrics.json` és a jelentés számai (mulasztási arány, 7.7 és 8. fejezet) újraellenőrzendők, a kísérletek (`make experiments`) újrafuttatandók.

**Adatszivárgás.** A `test` felosztás 64 képe bájtra azonos egy tanítóképpel (mind jó darab), további 18 közel azonos (korrelációs küszöb, ld. a szkriptet). A mulasztási arányra ennek nincs hatása (3/444, `results/dataset_leakage.json`, `scripts/check_dataset_leakage.py`, jelentés 10. fejezet).
