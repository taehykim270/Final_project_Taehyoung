# Recipe lines must start with a TAB.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

RAW       := results/raw/benchmark.csv
SUMMARY   := results/tables/loss_time.csv
FIG       := results/figures/loss_vs_time.pdf
BENCH_SRC := benchmarks/config.py benchmarks/dgp.py benchmarks/methods.py \
             benchmarks/run.py $(wildcard src/emeans/*.py)

.PHONY: reproduce setup setup-optional all simulate analyze figures quick \
        demo test profile clean

reproduce:            # fresh clone -> everything
	$(MAKE) setup
	$(MAKE) clean
	$(MAKE) test
	$(MAKE) all

setup:
	test -d .venv || python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements.txt
	.venv/bin/python -m pip install -e .

setup-optional: setup  # FAISS reference implementation for cross-check tests
	.venv/bin/python -m pip install -r requirements-optional.txt

all: figures

simulate: $(RAW)      # full benchmark, about 12 minutes (docs/ADEMP.md)
$(RAW): $(BENCH_SRC)
	$(PYTHON) -m benchmarks.run

analyze: $(SUMMARY)
$(SUMMARY): $(RAW) benchmarks/summarize.py
	$(PYTHON) -m benchmarks.summarize

figures: $(FIG)
$(FIG): $(SUMMARY) benchmarks/figures.py
	$(PYTHON) -m benchmarks.figures

quick:                # whole benchmark pipeline at small size, a few seconds
	$(PYTHON) -m benchmarks.run --quick
	$(PYTHON) -m benchmarks.summarize --quick
	$(PYTHON) -m benchmarks.figures --quick

demo:                 # run notebooks/demo.ipynb top to bottom, about 15 seconds
	$(PYTHON) -m nbconvert --to notebook --execute --inplace notebooks/demo.ipynb

test:
	$(PYTHON) -m pytest -q

profile:              # timing table and cProfile of EMeans.fit (docs/BASELINE.md)
	$(PYTHON) benchmarks/profile_fit.py

clean:
	rm -f results/raw/*.csv results/raw/*.json results/tables/*.csv
	rm -f results/figures/*.pdf results/figures/*.png
	find . -name "__pycache__" -type d -not -path "./.venv/*" -prune -exec rm -rf {} +
