# Adathalmaz

**Forrás:** [Casting Product Image Data for Quality Inspection](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) (Kaggle, ravirajsinh45).

7284+ db 300×300 px RGB kép szivattyú-impeller öntvényekről (TechnoCast, Rajkot, India), két osztály:
- `ok_front` — hibátlan darab
- `def_front` — hibás darab (blow hole, pinhole, burr, shrinkage, öntési hiba)

Ez a rendszerben a **szimulált kamera-jel** forrása: a `conveyor_producer.py` ezekből a fájlokból "generál" ütemezett kibocsátású eseményeket, a valódi ipari szalag/kamera helyett (lásd a projektjelentés "mérnöki feltételezések" fejezetét).

## Verziókövetés

A kód által használt `data/raw/casting_data/{train,test}/` (87 MB, 300×300 px, **változtatás nélküli másolat**) a tárolóban van, így a repó klónozás után azonnal fut valós képekkel, és a tanítás/kísérletek reprodukálhatók. Licenc: CC BY-NC-ND 4.0 (forrás: fent; szerző: ravirajsinh45 / TechnoCast) — a másolat kizárólag nem kereskedelmi, oktatási célú, a képek módosítás nélkül maradnak. A Kaggle-csomag másik mappája (`casting_512x512`, 34 MB) a kódban nem szerepel, ezért nincs verziókövetve.

## Letöltés (csak ha a `data/raw/casting_data/` hiányzik)

1. Kaggle fiók + API kulcs (`kaggle.json`) a `~/.kaggle/` mappában — lásd: https://www.kaggle.com/docs/api
2. ```bash
   pip install kaggle
   kaggle datasets download -d ravirajsinh45/real-life-industrial-dataset-of-casting-product -p data/raw --unzip
   ```
3. Ellenőrzés: `data/raw/casting_data/train/{ok_front,def_front}` és `data/raw/casting_data/test/{ok_front,def_front}` mappáknak létre kell jönniük.
