.PHONY: install lint test app check

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests app notebooks

test:
	pytest

check: lint test

app:
	streamlit run app/streamlit_app.py
