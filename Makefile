# ==========================================================================================
# Credit Risk Analytics Dashboard — reproduction targets
#
#   make all       generate data, run the pipeline, execute the notebook, run the tests
#   make data      Phase 1 only
#   make pipeline  Phase 2 (headless script)
#   make notebook  Phase 2 (execute the .ipynb in place, so committed outputs stay fresh)
#   make test      Phase 3 + data contracts
#   make clean     remove generated artefacts
# ==========================================================================================

PYTHON ?= python3
NOTEBOOK = notebooks/credit_risk_pipeline.ipynb

.PHONY: all install data pipeline notebook sync test lint clean

all: data pipeline test

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) src/generate_data.py

pipeline:
	$(PYTHON) src/run_pipeline.py

notebook:
	jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=900 $(NOTEBOOK)

# Regenerate the notebook from the percent-format script (single source of truth).
sync:
	jupytext --to notebook --output $(NOTEBOOK) src/run_pipeline.py

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src tests || true

clean:
	rm -rf data/processed/*.csv reports/figures/*.png models/*.pkl models/*.json
	rm -rf .pytest_cache __pycache__ src/__pycache__ tests/__pycache__
	@echo "Cleaned. Run 'make all' to rebuild everything."
