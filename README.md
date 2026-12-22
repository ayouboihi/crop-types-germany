# Which crop grows here, and how early can Sentinel-2 tell?

**From which month can Sentinel-2 tell the crop of a field, how sure is it, and does that still hold in a new year and in another federal state?**
178,000 field seasons in North Rhine-Westphalia (2023–2026) and Brandenburg (2026), with the crop each farmer declared, compared with Sentinel-2 images from October to September.

**[Interactive map](https://ayouboihi.github.io/crop-types-germany/)**

![Mean F1 by month for the three tests](figures/f1_by_month.png)

## Main results

All scores come from fields in 10 km blocks the model never saw during training. Ranges are 2.5–97.5 % over 1000 resamplings of whole blocks.

- **By the end of July, 96 % of fields are right in a new year.** Trained on NRW 2023–2025, tested on NRW 2026: 95.7 % of fields right (94.7–96.4 %), mean F1 over 10 crops 0.92. By the end of May it is 85 % (F1 0.75), by the end of June 94 % (F1 0.90).
- **Each crop has its own month.** In NRW 2026 the F1 passes 0.8 at the end of March for rapeseed, grassland and winter barley, April for winter wheat, May for maize, June for rye and triticale and sugar beet, and July for potatoes and legumes. Spring cereals (335 fields) never get there.
- **The model knows when it is sure.** At the end of July it gives 84 % of NRW 2026 fields at least 90 % certainty, and 99.3 % of these answers are right. In Brandenburg it is sure about only 55 % of fields, but those are still 98 % right.
- **Another state is clearly harder.** In Brandenburg 83 % of fields are right at the end of July (81–85 %), mean F1 0.74 (0.68–0.78). Rye is often taken for wheat (166 of 1,320 rye fields), and sunflowers, common there and almost absent in NRW, are mostly taken for potatoes (155 of 250 fields). Sugar beet (19 fields) and potatoes (60) are too rare in the Brandenburg blocks to judge.
- **Images after July add little and can hurt in a new year.** For XGBoost alone, NRW 2026 drops from F1 0.91 at the end of July to 0.87 at the end of September, mostly maize and potatoes. A plausible reason is harvest and field work after July, which differ from year to year.
- **Models**: the average of XGBoost and a small transformer is best or equal in every test (July, NRW 2026: F1 0.92; XGBoost 0.91, transformer 0.91, Random Forest 0.88). The differences are small and mostly inside the ranges. The average was chosen after seeing the test scores, so its small lead is not a clean result.

![F1 per crop and month, NRW 2026](figures/f1_per_crop_nrw2026.png)

## Data

| Data | Source | Use |
|---|---|---|
| Field parcels with declared crop, NRW 2023–2026 | Landwirtschaftskammer NRW (LWK-TSCHLAG, historic and current), dl-de/by-2-0 | labels, field outlines |
| Field parcels with declared crop, Brandenburg 2026 | GeoBasis-DE/LGB (Antragsdaten), dl-de/by-2-0 | labels for the state test |
| Sentinel-2 L2A, 7 bands at 20 m | Copernicus, via Microsoft Planetary Computer | time series per field |

Crop codes mean the same in both states and all years (checked in `scripts/check_codes.py`). They are grouped into 11 classes: winter wheat, winter barley, rye and triticale, rapeseed, maize, sugar beet, potatoes, spring cereals, legumes, grass and clover, and other crops. Fallow, strips, permanent crops and forest are left out.

## Method

1. **Fields** (`01_parcels.py`): parcels of at least 1 ha. The inner part (20 m from the edge) is used, so mixed pixels at borders do not count.
2. **Test blocks** (`02_blocks.py`): 40 blocks of 10 × 10 km in NRW in four Sentinel-2 tiles, split into four groups; 30 blocks in Brandenburg, used only for testing.
3. **Time series** (`03_series.py`, `s2.py`): for every image from 1 October to 30 September with less than 65 % clouds, the median of each band over the field. Clouds and their shadows are masked with the scene classification, widened by 40 m; a date counts only if at least half the field is clear. The median field has about 40 clear dates in 2025 and 2026, 29 in 2023 and 21 in 2024.
4. **10-day steps** (`data.py`): 36 steps per season, gaps filled by straight lines between clear steps, plus five indices (NDVI, red-edge, moisture, SWIR ratio, and one for yellow rapeseed flowers).
5. **Models** (`04_train.py`, `05_net.py`, `05b_mix.py`): Random Forest and XGBoost per cut-off month; one small transformer for all months that learns with the later steps hidden at random and ignores cloudy steps. Training uses at most 4,000–5,000 fields per class from three of the four NRW groups, 2023–2025. Every field is predicted by the models that did not see its group.
6. **Scores** (`06_report.py`, `07_figures.py`, `08_export_map.py`): accuracy, F1 per crop, certainty, ranges over blocks, figures and map files.

## Limits

- The declared crop is taken as true. Declarations can be wrong, and some parcels hold more than one crop.
- Only fields of at least 1 ha in the test blocks; small fields and field edges are not tested.
- NRW 2024 had almost no clear images from February to April, and 2023 and 2024 have fewer images in the archive. The scores for an early cut-off depend a lot on the weather of the year.
- Brandenburg is one year and 30 blocks. Another state would need its own crops (sunflowers) in training.
- "Other crops" mixes many crops and is left out of the mean F1.

## Earlier work

Crop types from Sentinel-2 in Germany are well studied: yearly national maps by the Thünen Institute (Blickensdörfer et al. 2022), DLR work on early and national mapping (Asam et al. 2022), Orynbaikyzy et al. 2022 on transfer between regions, and Weilandt et al. 2023 (Remote Sensing 15, 799) on early-season classification and transfer in Brandenburg, Mecklenburg-Western Pomerania and Thuringia. This project does not offer a new method. It is an open, repeatable test on current data (up to 2026) of how early each crop is known in NRW, with testing on unseen blocks, an unseen year and an unseen state.

## Run it

```bash
./run.sh scripts/01_parcels.py nrw2023 nrw2024 nrw2025 nrw2026 bb2026
./run.sh scripts/02_blocks.py
./run.sh scripts/03_series.py 0 2 & ./run.sh scripts/03_series.py 1 2   # about 3 hours, can be stopped and restarted
./run.sh scripts/04_train.py "" rf,xgb
ENV=torchenv ./run.sh scripts/05_net.py
./run.sh scripts/05b_mix.py
./run.sh scripts/06_report.py mix && ./run.sh scripts/07_figures.py mix && ./run.sh scripts/08_export_map.py mix
```

The parcel files are downloaded by hand from the open-data portals of NRW and Brandenburg into `data/raw/`. Sentinel-2 images are read directly from the Planetary Computer.

## Licence and credits

Code: MIT. Parcel data: © Landwirtschaftskammer NRW and © GeoBasis-DE/LGB, dl-de/by-2-0, processed. Contains modified Copernicus Sentinel data 2022–2026. Map tiles © Esri.

Ayoub Oihi, December 2026
