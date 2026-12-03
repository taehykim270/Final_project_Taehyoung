# Recipe lines must start with a TAB.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: reproduce setup setup-optional test profile clean

reproduce:            # fresh clone -> everything
	$(MAKE) setup
	$(MAKE) clean
	$(MAKE) test

setup:
	test -d .venv || python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements.txt
	.venv/bin/python -m pip install -e .

setup-optional: setup  # FAISS reference implementation for cross-check tests
	.venv/bin/python -m pip install -r requirements-optional.txt

test:
	$(PYTHON) -m pytest -q

profile:              # timing table and cProfile of EMeans.fit (docs/BASELINE.md)
	$(PYTHON) benchmarks/profile_fit.py

clean:
	rm -f results/raw/*.csv results/raw/*.json results/tables/*.csv
	rm -f results/figures/*.pdf results/figures/*.png
	find . -name "__pycache__" -type d -not -path "./.venv/*" -prune -exec rm -rf {} +
