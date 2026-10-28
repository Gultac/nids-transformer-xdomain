# Table 1. Datasets after cleaning

| Dataset | Scenario | Features | Raw rows | Duplicates removed | Label conflicts removed | Other rows removed | Rows after cleaning | Attack share | Train used | Val used | Test used | DA pool |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CIC-IDS2017 | A | 61 | 2,313,810 | 114,801 | 406 | 4,841 | 2,193,762 | 0.152 | 698,480 | 149,668 | 329,058 | 500,000 |
| CSE-CIC-IDS2018 | A | 61 | 6,659,532 | 585,392 | 1,088 | 118,606 | 5,954,446 | 0.203 | 866,426 | 185,657 | 893,161 | 500,000 |
| NF-UNSW-NB15-v3 | B | 46 | 2,365,424 | 1,302,367 | 2,510 | 0 | 1,060,547 | 0.089 | 566,180 | 121,317 | 159,077 | 500,000 |
| NF-ToN-IoT-v3 | B | 46 | 27,520,260 | 23,381,971 | 92,522 | 0 | 4,045,767 | 0.768 | 768,060 | 164,579 | 606,861 | 500,000 |
| NF-CSE-CIC-IDS2018-v3 | B | 46 | 20,115,529 | 10,796,388 | 41,311 | 492,750 | 8,785,080 | 0.087 | 743,833 | 159,386 | 1,000,000 | 500,000 |

- Other rows removed: dropped classes (PortScan, Heartbleed, Infiltration), known-invalid classes and rows with negative counter/timing values (scenario A).
- Splits: stratified 70/15/15 of the cleaned rows; train/val capped (benign 500k, 100k per family, water-filling); NF-CSE-CIC-IDS2018-v3 test sampled with fraction 0.757 for classes with at least 10,000 test rows. DA pool: unlabeled target rows for T3/T4/T5 and target standardization, disjoint from the test set.
- Attack share: share of non-benign rows after cleaning (all families, including Other in scenario B).
