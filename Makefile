.PHONY: test lint generate validate eval replay analyze dashboard all

PYTHON ?= python

test:
	$(PYTHON) -m pytest tests/

lint:
	$(PYTHON) -m ruff check gaugebench tests
	$(PYTHON) -m ruff format --check gaugebench tests

generate:
	$(PYTHON) -m gaugebench generate --n 600 --seed 42

validate:
	$(PYTHON) -m gaugebench validate

eval:
	$(PYTHON) -m gaugebench eval

replay:
	$(PYTHON) -m gaugebench all --n 600 --seed 42 --replay

analyze:
	$(PYTHON) -m gaugebench analyze

dashboard:
	$(PYTHON) -m gaugebench dashboard

all:
	$(PYTHON) -m gaugebench all --n 600 --seed 42 --replay
