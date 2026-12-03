.PHONY: setup demo etl train eval serve test lint docker-build

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -r requirements-dev.txt

demo:
	$(PYTHON) -m src.data.etl --input data/fixtures/sample_sales_data.csv --output-dir data
	$(PYTHON) -m src.models.train --data-dir data --models-dir models

full-run:
	$(PYTHON) scripts/generate_sample_data.py --output data/raw/sales_data.csv
	$(PYTHON) -m src.data.etl --input data/raw/sales_data.csv --output-dir data
	$(PYTHON) scripts/evaluate_baselines.py --data-dir data --models-dir models --docs-dir docs

etl:
	$(PYTHON) -m src.data.etl

train:
	$(PYTHON) -m src.models.train

eval:
	$(PYTHON) scripts/evaluate_baselines.py

serve:
	uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

lint:
	ruff check .

test:
	pytest --cov=src --cov-report=term-missing

docker-build:
	docker build -t retail-forecasting-inventory-health .
