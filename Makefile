.PHONY: test mutate parity demo demo-cached reproduce

PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python3)

test:
	PYTHONPATH=. $(PYTHON) -m pytest tests/ -v

mutate:
	PYTHONPATH=. $(PYTHON) tests/mutate_gate.py

parity:
	PYTHONPATH=. $(PYTHON) -m pytest tests/test_train_serve_parity.py -v

demo:
	PYTHONPATH=. $(PYTHON) -m streamlit run demo/app.py

demo-cached:
	PYTHONPATH=. $(PYTHON) -m streamlit run demo/app.py -- --cached

reproduce:
	PYTHONPATH=. $(PYTHON) eval/reproduce_all.py
