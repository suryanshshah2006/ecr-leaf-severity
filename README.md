# Shortcut learning in label-free leaf disease severity ranking

Code, run logs and results for the paper *"Shortcut Learning in Label-Free Leaf Disease Severity Ranking: Diagnosis, Evaluation Protocol and an Equal-Size Crop Remedy"* (S. Shah, A. Lawaniya, A. Pal; Manipal University Jaipur).

## Setup
```bash
pip install torch torchvision opencv-python-headless numpy scipy matplotlib
# PlantVillage colour + segmented images (only these two folders are needed)
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/spMohanty/PlantVillage-Dataset data/pv
cd data/pv && git sparse-checkout set --no-cone 'raw/color/*' 'raw/segmented/*' && git checkout master && cd ../..
# ImageNet weights (timm "ResNet strikes back" A1 checkpoints)
mkdir -p weights && cd weights
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth
curl -LO https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth
```
Paths are set at the top of `src/common.py` (`ROOT`, `OUT`) and in `Ranker` (weights folder).

## Reproduce
```bash
cd src
python prep.py 160                 # splits (seed 42), random-size crops, proxy counts
python prep_eq.py 0.6              # equal-size crops (ECR); also 0.4, 0.8
python prep_eq.py 0.6 train_notomato
python proxystats.py; python pctflip.py
# one training run (see table below for every condition)
python train.py I_s0 --proxy v6 --cvc --nofvc --seed 0 --train train_eq
python analyze.py; python stats.py; python dupcheck.py
python train.py XI_s0 --proxy v6 --cvc --nofvc --seed 0 --train train_eq --savemodel   # for xai.py
python xai.py
# anomaly baselines + PlantDoc field test (clone PlantDoc first)
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset ../data/plantdoc
python baselines.py
```
Training resumes from per-epoch checkpoints; `runq.sh SECONDS` runs a queue file (`queue.txt`: one `NAME flags` per line) until the time budget is spent.

| ID | Flags |
|---|---|
| A | `--proxy v1` |
| B | `--proxy v5 --filter` |
| C | `--proxy v6 --filter` |
| D | `--proxy v1 --cvc` |
| E | `--proxy v6 --filter --cvc` |
| F | `--proxy v6 --filter --cvc --train train_notomato` |
| G | `--proxy v1 --split pair` |
| H | `--proxy v6 --cvc --nofvc` |
| I (ECR) | `--proxy v6 --cvc --nofvc --train train_eq` |
| J40 / J80 | as I with `--train train_eq40` / `train_eq80` |
| K | as I with `--nopretrain` |
| L | as I with `--train train_eq_notomato` |
| V | `--proxy v1 --cvc --nofvc --train train_eq` |
| R50A / R50I | A / I with `--arch resnet50 --epochs 6` |

Seeds 0, 1, 2 (`--seed`). All results in the paper are generated from `results/*.json`.

## Results folder
`run_<ID>_s<seed>.json` holds per-epoch losses, validation accuracy, test scores, AUC and framing score. `summary.json`, `stats.json`, `xai.json` hold the aggregates, paired-bootstrap tests and attribution scores reported in the paper.

## Licence
Add a licence before publishing (for example MIT for code). PlantVillage images are not redistributed here.
