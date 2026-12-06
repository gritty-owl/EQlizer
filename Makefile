.PHONY: test mutate parity demo reproduce

PYTHON := .venv/Scripts/python.exe

test:
	$(PYTHON) -m pytest tests/ -v

mutate:
	$(PYTHON) tests/mutate_gate.py

parity:
	$(PYTHON) -m pytest tests/test_train_serve_parity.py -v

demo:
	$(PYTHON) -m streamlit run demo/app.py

demo-cached:
	$(PYTHON) -m streamlit run demo/app.py -- --cached

reproduce:
	$(PYTHON) eval/reproduce_all.py
