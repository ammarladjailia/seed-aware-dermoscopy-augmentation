# Activate your Python environment before running make (see README.md).
PYTHON ?= python
PYTEST ?= pytest

.PHONY: splits dedup test debug-run train-all predictions

splits:        ## lesion-grouped HAM10000 splits (data/splits/)
	$(PYTHON) scripts/make_splits.py --config configs/data.yaml

dedup:         ## ISIC 2019 near-duplicate screening, checked against output/
	$(PYTHON) scripts/dedup_isic2019.py --out-dir output/rebuilt --check

test:          ## unit tests
	$(PYTEST) -v

debug-run:     ## smoke test: 200 samples, 2 epochs
	$(PYTHON) scripts/train.py --model resnet50 --aug classic --seed 0 --debug

train-all:     ## 3 backbones x 12 policies x 5 seeds = 180 models (GPU)
	$(PYTHON) scripts/run_all.py --models resnet50 efficientnet_b0 deit_small --augs all --seeds 0 1 2 3 4

predictions:   ## cached per-image probabilities on HAM10000 Test and ISIC 2019 dedup
	$(PYTHON) scripts/cache_predictions.py
