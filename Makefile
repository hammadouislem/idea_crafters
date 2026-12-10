PY ?= python

.PHONY: all features train survival economics explain robustness export test web zip clean

all: features train survival economics explain robustness export

features:   ## load -> leakage checks -> features (cached in outputs/cache)
	$(PY) -m src.build_features
train:      ## repeated stratified CV, ablation, CatBoost blend, submission.csv
	$(PY) -m src.train
survival:   ## period-by-period retention
	$(PY) -m src.survival
economics:  ## unit economics + viability grid
	$(PY) -m src.economics
explain:    ## SHAP, segment gaps, action sizing
	$(PY) -m src.explain
robustness: ## bootstrap CIs, tail sensitivity, bundle pricing, quiz paradox
	$(PY) -m src.robustness
export:     ## JSON for web/ + slide charts
	$(PY) -m src.export_web
test:
	$(PY) -m pytest -q tests
web:
	cd web && npm install && npm run build
zip:
	$(PY) -m src.make_zip
clean:
	rm -rf outputs/cache outputs/*.json outputs/*.csv
