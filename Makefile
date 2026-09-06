.PHONY: install test lint base experiments figures clean all

install:
	pip install -e ".[dev]"

test:
	python -m pytest tests/ -v

lint:
	ruff check prometheus tests scripts

base:
	python scripts/train_base.py

experiments:
	python scripts/run_experiments.py

figures:
	python scripts/make_figures.py

all: lint test base experiments figures

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__ .pytest_cache .ruff_cache *.egg-info build dist
