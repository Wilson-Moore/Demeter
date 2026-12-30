# Demeter: real-time pest detection and recognition on a phone

**Goal:** detect and recognise 7 pests with YOLOv8n in an offline Android app.

| Class | Species | IP102 XML number |
|---|---|---|
| 0 | Cicadellidae | 101 |
| 1 | black cutworm | 18 |
| 2 | cabbage army worm | 38 |
| 3 | grub | 14 |
| 4 | Adristyrannus | 87 |
| 5 | Icerya purchasi | 76 |
| 6 | Nezara viridula  | n/a |

## Setup

Optional [uv](https://docs.astral.sh/uv/).

    uv add pillow

## Data layout (not included in the submission)

    data/IP102/            VOC2007: Annotations/, ImageSets/, JPEGImages/
    Nezara_Viridula/
      JPEGImages/Adult/    50 photos
      JPEGImages/Nymph/    50 photos
      Annotations/         100 YOLO .txt files

## Rebuild the dataset

Run from the project root. The scripts are in `src/demeter/utils/`.

**1. Convert IP102** (stops if `dataset/` already exists)

    uv run src/demeter/utils/convert_ip102.py data/IP102/

Test comes from `test.txt`. Val is about 15% of each class's boxes from `trainval.txt` (seed 42). The rest is train.

| Split | Images | Boxes for classes 0 to 5 |
|---|---|---|
| train | 772 | 258, 125, 108, 234, 71, 137 |
| val | 141 | 45, 22, 19, 41, 12, 24 |
| test | 271 | 97, 49, 43, 67, 20, 44 |

**2. Add Nezara** (once, after step 1)

    uv run src/demeter/utils/add_nezara.py data/Nezara_Viridula dataset

60 / 15 / 25 photos (seed 42), balanced between adults and nymphs. The class is set to 6. The assignment is saved in `dataset/nezara_parts.csv`.

**3. Create `dataset/data.yaml`** with `path`, `train: train.txt`, `val: val.txt`, `test: test.txt` and the 7 class names above.

**Rule:** the test set is never edited, moved or re-annotated.