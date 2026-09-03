# Thin wrapper over make.py (the portable runner — `make` is absent on Windows).
PY ?= python

.PHONY: test eval scorecard ingest lint clean

test:
	$(PY) make.py test

eval:
	$(PY) make.py eval

scorecard:
	$(PY) make.py scorecard

ingest:
	$(PY) make.py ingest

lint:
	$(PY) make.py lint

clean:
	$(PY) make.py clean
